#!/usr/bin/env python
"""Reference Python implementation of genetIC's first-order finite-temperature solve (CAMB inputs).

Same equations as the C++ solver in src/cosmology/finitetemperature.hpp (ported from monofonIC's
BaryonThermoLPTSolver, first order only). Used to check the C++ code and the CAMB conventions:
    python prototype_solver.py ft_camb_z99.txt [monofonIC_table]
prints delta_bc/delta_c, theta_bc/delta_c [h km/s/Mpc] and delta_T/delta_c at z_start for a few k, and compares with a
monofonIC CLASS-based table if given.
"""
import os
import sys
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

C_KMS, C_MS, MPC_M = 299792.458, 299792458.0, 3.085677581282e22
SIGMA_T, ME, MH, G = 6.6524587321e-29, 9.1093837015e-31, 1.6735575e-27, 6.67430e-11
ARAD = 4 * 5.670374419e-8 / C_MS
KB = 1.380649e-23
NOT4 = 3.9715  # m_He / m_H as in CLASS


class FastSpline:
    """Exact O(1) scalar evaluator for scipy CubicSpline, avoiding per-step numpy/PPoly dispatch overhead."""

    def __init__(self, x, y):
        cs = CubicSpline(x, y)
        self.x0 = float(x[0])
        self.n_seg = len(x) - 1
        dx = np.diff(x)
        self.uniform = bool(np.max(np.abs(dx - dx[0])) <= 1e-12 * abs(dx[0]))
        self.inv_dx = 1.0 / float(dx[0])
        self.x_list = x.tolist()
        self.c0 = cs.c[0].tolist()
        self.c1 = cs.c[1].tolist()
        self.c2 = cs.c[2].tolist()
        self.c3 = cs.c[3].tolist()

    def _seg(self, xv):
        idx = int((xv - self.x0) * self.inv_dx) if self.uniform else (bisect_right(self.x_list, xv) - 1)
        if idx < 0:
            idx = 0
        elif idx >= self.n_seg:
            idx = self.n_seg - 1
        return idx, xv - self.x_list[idx]

    def __call__(self, xv):
        idx, dt = self._seg(float(xv))
        return ((self.c0[idx] * dt + self.c1[idx]) * dt + self.c2[idx]) * dt + self.c3[idx]

    def val_and_deriv(self, xv):
        idx, dt = self._seg(float(xv))
        c0, c1, c2, c3 = self.c0[idx], self.c1[idx], self.c2[idx], self.c3[idx]
        return ((c0 * dt + c1) * dt + c2) * dt + c3, (3.0 * c0 * dt + 2.0 * c1) * dt + c2


def read(path):
    hdr, sec = {}, {}
    lines = open(path).read().splitlines()
    i = 0
    while i < len(lines):
        L = lines[i]
        if L.startswith("#"):
            if " = " in L:
                kk, v = L[2:].split(" = ")
                try:
                    hdr[kk.strip()] = float(v)
                except ValueError:
                    pass
            i += 1
            continue
        w = L.split()
        if w[0] == "background":
            n = int(w[1]); rows = [l for l in lines[i + 1:i + 1 + n + 1] if not l.startswith("#")][:n]
            sec["bg"] = np.array([[float(x) for x in r.split()] for r in rows]); i += n + 2
        elif w[0] == "times":
            sec["t"] = np.array([float(x) for x in lines[i + 1].split()]); i += 2
        elif w[0] == "vbc_rms":
            rows = [l for l in lines[i + 1:i + 4] if not l.startswith("#")]
            sec["vbc_rms"] = np.array([float(x) for x in rows[0].split()])
            i += 2 + (1 if lines[i + 1].startswith("#") else 0)
        elif w[0] == "modes":
            n = int(w[1]); rows = [l for l in lines[i + 1:i + 2 + n] if not l.startswith("#")][:n]
            sec["modes"] = np.array([[float(x) for x in r.split()] for r in rows]); i += n + 2
        elif w[0] == "photons":
            rows = [l for l in lines[i + 1:] if not l.startswith("#")]
            arr = np.array([[float(x) for x in r.split()] for r in rows])
            sec["dg"], sec["ug"] = arr[0::2], arr[1::2]; break
        else:
            i += 1
    return hdr, sec


def _make_bg_context(hdr, sec, vbc_start_kms=0.0, gamma=5.0 / 3):
    h, Ob, Oc, Tcmb, YHe = hdr["h"], hdr["Omega_b"], hdr["Omega_c"], hdr["T_cmb"], hdr["YHe"]
    zd, zs = hdr["z_drag"], hdr["z_start"]
    fb, fc = Ob / (Ob + Oc), Oc / (Ob + Oc)
    fHe = YHe / (4 * (1 - YHe))
    H0 = 100 * h / C_KMS
    rho_c = 3 * (100e3 * h / MPC_M) ** 2 / (8 * np.pi * G)
    nH0 = (1 - YHe) * Ob * rho_c / MH
    Ogam = 2.4728e-5 * (Tcmb / 2.7255) ** 4 / h**2
    bg = sec["bg"]; x = bg[:, 0]
    sH, sT, sxe, sop, scb = (FastSpline(x, bg[:, j]) for j in (1, 2, 3, 4, 5))
    t = sec["t"]
    t_lo, t_hi = float(t[0]), float(t[-1])
    svshape = FastSpline(t, sec["vbc_rms"] / sec["vbc_rms"][-1]) if "vbc_rms" in sec else None
    gm1 = gamma - 1
    lna_d, lna_s = -np.log1p(zd), -np.log1p(zs)
    calHs = np.exp(lna_s) * sH(lna_s)
    vel_scale = calHs * C_KMS / h
    om_pref = 1.5 * (Ob + Oc) * H0**2
    wb_he = 1 + (1 / NOT4 - 1) * YHe
    wb_xe = 1 - YHe
    wb_pref = KB / (MH * C_MS**2)
    gC_pref = (8 * SIGMA_T * ARAD / (3 * ME * C_MS)) / C_MS * MPC_M
    Rgb_pref = 4 * Ogam / (3 * Ob)
    rec_pref = nH0 / C_MS * MPC_M
    vbc_c = vbc_start_kms / C_KMS

    def back(lna):
        a = np.exp(lna)
        H, dH = sH.val_and_deriv(lna)
        dlnH = dH / H
        calH = a * H
        Tb, xe = sT(lna), sxe(lna)
        Tg = Tcmb / a
        wb = wb_pref * (wb_he + xe * wb_xe) * Tb
        gC_H = (gC_pref * Tg**4 * xe / (1 + fHe + xe)) / H
        Rgb = Rgb_pref / a
        t4 = Tb * 1e-4; t053 = t4**0.53
        alphaB = 1.14 * 4.309e-19 * t4**-0.6166 / (1 + 0.6703 * t053)
        dlnal = (-0.6166 + 0.6703 * t053 * (-0.6166 - 0.53)) / (1 + 0.6703 * t053)
        recH = (rec_pref * alphaB * xe / a**3) / H
        lc = t_lo if lna < t_lo else (t_hi if lna > t_hi else lna)
        vbc_caH = (vbc_c * svshape(lc) / calH) if (svshape is not None and vbc_c != 0.0) else 0.0
        return (1.0 / calH, om_pref / (a**3 * H**2), 2.0 + dlnH, Rgb * sop(lna) / calH,
                wb, scb(lna), gC_H * Tg / Tb, -gC_H * ((1.0 - Tg / Tb) - 0.25 * Tg / Tb),
                -gC_H * (1.0 - Tg / Tb) * (1.0 + fHe) / (1.0 + fHe + xe),
                recH, recH * dlnal, xe / (1.0 + fHe + xe), Tb, Tg, gC_H, vbc_caH)

    return dict(h=h, fb=fb, fc=fc, gm1=gm1, lna_d=lna_d, lna_s=lna_s, vel_scale=vel_scale, back=back, t=t)


def solve(hdr, sec, ks_hMpc, gamma=5.0 / 3):
    ctx = _make_bg_context(hdr, sec, 0.0, gamma)
    h, fb, fc, gm1, lna_d, lna_s, vel_scale, back, t = (
        ctx["h"], ctx["fb"], ctx["fc"], ctx["gm1"], ctx["lna_d"], ctx["lna_s"], ctx["vel_scale"], ctx["back"], ctx["t"]
    )
    md = sec["modes"]; kM = md[:, 0]
    o = dict(method="Radau", rtol=1e-8, atol=1e-11)
    out = []
    for kh in ks_hMpc:
        i = int(np.argmin(abs(np.log(kM / (kh * h)))))
        kk = float(kM[i])
        dc0, uc0, db0, ub0, dg0, dcs, ucs, dbs, ubs = md[i, 1:]
        sdg, sug = FastSpline(t, sec["dg"][i]), FastSpline(t, sec["ug"][i])
        b0 = back(lna_d)
        dT0 = 0.25 * dg0 + (1 - b0[12] / b0[13]) * dg0 - gm1 * ub0 / (b0[14] * b0[13] / b0[12])

        def jac_baro(l, Y):
            icH, om, damp, drag, _, cb2 = back(l)[:6]
            k2 = (kk * icH) ** 2
            return np.array([
                [0.0, -1.0, 0.0, 0.0],
                [-om * fc, -damp, -om * fb, 0.0],
                [0.0, 0.0, 0.0, -1.0],
                [-om * fc, 0.0, -om * fb + k2 * cb2, -(damp + drag)],
            ])

        def rhs_baro(l, Y):
            icH, om, damp, drag, _, cb2 = back(l)[:6]
            k2 = (kk * icH) ** 2
            dc, uc, db, ub = Y
            return [-uc, -om * (fc * dc + fb * db) - damp * uc, -ub,
                    -om * (fc * dc + fb * db) + k2 * cb2 * db - (damp + drag) * ub + drag * sug(l)]

        def jac_ft(l, Y):
            icH, om, damp, drag, wb, _, gCT, _, m45, recH, recHa, wchi = back(l)[:12]
            k2 = (kk * icH) ** 2
            return np.array([
                [0.0, -1.0, 0.0, 0.0, 0.0, 0.0],
                [-om * fc, -damp, -om * fb, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, -1.0, 0.0, 0.0],
                [-om * fc, 0.0, -om * fb + k2 * wb, -(damp + drag), k2 * wb, k2 * wb * wchi],
                [0.0, 0.0, 0.0, -gm1, -gCT, m45],
                [0.0, 0.0, -recH, 0.0, -recHa, -recH],
            ])

        def rhs_ft(l, Y):
            icH, om, damp, drag, wb, _, gCT, fdTdg, m45, recH, recHa, wchi = back(l)[:12]
            k2 = (kk * icH) ** 2
            dc, uc, db, ub, dT, dx = Y
            return [-uc, -om * (fc * dc + fb * db) - damp * uc, -ub,
                    -om * (fc * dc + fb * db) + k2 * wb * (db + dT + wchi * dx) - (damp + drag) * ub + drag * sug(l),
                    -gm1 * ub - gCT * dT + m45 * dx + fdTdg * sdg(l),
                    -recH * db - recHa * dT - recH * dx]

        yb = solve_ivp(rhs_baro, (lna_d, lna_s), [dc0, uc0, db0, ub0], jac=jac_baro, **o).y[:, -1]
        yf = solve_ivp(rhs_ft, (lna_d, lna_s), [dc0, uc0, db0, ub0, dT0, 0.0], jac=jac_ft, **o).y[:, -1]
        dc, uc, db, ub = yf[:4] + (np.array([dcs, ucs, dbs, ubs]) - yb)
        out.append((kk / h, (db - dc) / dc, (ub - uc) * vel_scale / dc, yf[4] / dc, (dbs - dcs) / dcs))
    return np.array(out)


def _solve_streaming_one_k(args):
    hdr, bg_arr, t_arr, vbc_rms_arr, mode_row, dg_row, ug_row, mus, vbc_start_kms, gamma = args
    sec_local = dict(bg=bg_arr, t=t_arr, vbc_rms=vbc_rms_arr)
    ctx = _make_bg_context(hdr, sec_local, vbc_start_kms, gamma)
    h, fb, fc, gm1, lna_d, lna_s, vel_scale, back, t = (
        ctx["h"], ctx["fb"], ctx["fc"], ctx["gm1"], ctx["lna_d"], ctx["lna_s"], ctx["vel_scale"], ctx["back"], ctx["t"]
    )
    kk = float(mode_row[0])
    dc0, uc0, db0, ub0, dg0, dcs, ucs, dbs, ubs = mode_row[1:]
    sdg, sug = FastSpline(t, dg_row), FastSpline(t, ug_row)
    b0 = back(lna_d)
    dT0 = 0.25 * dg0 + (1 - b0[12] / b0[13]) * dg0 - gm1 * ub0 / (b0[14] * b0[13] / b0[12])
    o = dict(method="Radau", rtol=1e-7, atol=1e-10)

    def jac_baro(l, Y):
        icH, om, damp, drag, _, cb2 = back(l)[:6]
        k2 = (kk * icH) ** 2
        return np.array([
            [0.0, -1.0, 0.0, 0.0],
            [-om * fc, -damp, -om * fb, 0.0],
            [0.0, 0.0, 0.0, -1.0],
            [-om * fc, 0.0, -om * fb + k2 * cb2, -(damp + drag)],
        ])

    def rhs_baro(l, Y):
        icH, om, damp, drag, _, cb2 = back(l)[:6]
        k2 = (kk * icH) ** 2
        dc, uc, db, ub = Y
        return [-uc, -om * (fc * dc + fb * db) - damp * uc, -ub,
                -om * (fc * dc + fb * db) + k2 * cb2 * db - (damp + drag) * ub + drag * sug(l)]

    def run_mu0():
        def jac_ft(l, Y):
            icH, om, damp, drag, wb, _, gCT, _, m45, recH, recHa, wchi = back(l)[:12]
            k2 = (kk * icH) ** 2
            return np.array([
                [0.0, -1.0, 0.0, 0.0, 0.0, 0.0],
                [-om * fc, -damp, -om * fb, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, -1.0, 0.0, 0.0],
                [-om * fc, 0.0, -om * fb + k2 * wb, -(damp + drag), k2 * wb, k2 * wb * wchi],
                [0.0, 0.0, 0.0, -gm1, -gCT, m45],
                [0.0, 0.0, -recH, 0.0, -recHa, -recH],
            ])

        def rhs_ft(l, Y):
            icH, om, damp, drag, wb, _, gCT, fdTdg, m45, recH, recHa, wchi = back(l)[:12]
            k2 = (kk * icH) ** 2
            dc, uc, db, ub, dT, dx = Y
            return [-uc, -om * (fc * dc + fb * db) - damp * uc, -ub,
                    -om * (fc * dc + fb * db) + k2 * wb * (db + dT + wchi * dx) - (damp + drag) * ub + drag * sug(l),
                    -gm1 * ub - gCT * dT + m45 * dx + fdTdg * sdg(l),
                    -recH * db - recHa * dT - recH * dx]

        return solve_ivp(rhs_ft, (lna_d, lna_s), [dc0, uc0, db0, ub0, dT0, 0.0], jac=jac_ft, **o).y[:, -1]

    def run_mu_complex(mu_val):
        def jac_12(l, YR):
            icH, om, damp, drag, wb, _, gCT, _, m45, recH, recHa, wchi, _, _, _, vbc_caH = back(l)
            k2 = (kk * icH) ** 2
            w_uc = kk * mu_val * (-fb * vbc_caH)
            w_ub = kk * mu_val * (+fc * vbc_caH)
            J = np.zeros((12, 12))
            # Real block Ar on [0:6, 0:6] and [6:12, 6:12]
            for s in (0, 6):
                J[s + 0, s + 1] = -1.0
                J[s + 1, s + 0] = -om * fc; J[s + 1, s + 1] = -damp; J[s + 1, s + 2] = -om * fb
                J[s + 2, s + 3] = -1.0
                J[s + 3, s + 0] = -om * fc; J[s + 3, s + 2] = -om * fb + k2 * wb; J[s + 3, s + 3] = -(damp + drag)
                J[s + 3, s + 4] = k2 * wb; J[s + 3, s + 5] = k2 * wb * wchi
                J[s + 4, s + 3] = -gm1; J[s + 4, s + 4] = -gCT; J[s + 4, s + 5] = m45
                J[s + 5, s + 2] = -recH; J[s + 5, s + 4] = -recHa; J[s + 5, s + 5] = -recH
            # Advection coupling: d(Re)/dt += +w * Im, d(Im)/dt += -w * Re
            for idx, wv in enumerate((w_uc, w_uc, w_ub, w_ub, w_ub, w_ub)):
                J[idx, 6 + idx] = +wv
                J[6 + idx, idx] = -wv
            return J

        def rhs_12(l, YR):
            icH, om, damp, drag, wb, _, gCT, fdTdg, m45, recH, recHa, wchi, _, _, _, vbc_caH = back(l)
            k2 = (kk * icH) ** 2
            w_uc = kk * mu_val * (-fb * vbc_caH)
            w_ub = kk * mu_val * (+fc * vbc_caH)
            dcr, ucr, dbr, ubr, dTr, dxr, dci, uci, dbi, ubi, dTi, dxi = YR
            om_r = om * (fc * dcr + fb * dbr)
            om_i = om * (fc * dci + fb * dbi)
            return [
                w_uc * dci - ucr,
                -om_r - damp * ucr + w_uc * uci,
                w_ub * dbi - ubr,
                -om_r + k2 * wb * (dbr + dTr + wchi * dxr) - (damp + drag) * ubr + w_ub * ubi + drag * sug(l),
                -gm1 * ubr - gCT * dTr + m45 * dxr + w_ub * dTi + fdTdg * sdg(l),
                -recH * dbr - recHa * dTr - recH * dxr + w_ub * dxi,
                -w_uc * dcr - uci,
                -om_i - damp * uci - w_uc * ucr,
                -w_ub * dbr - ubi,
                -om_i + k2 * wb * (dbi + dTi + wchi * dxi) - (damp + drag) * ubi - w_ub * ubr,
                -gm1 * ubi - gCT * dTi + m45 * dxi - w_ub * dTr,
                -recH * dbi - recHa * dTi - recH * dxi - w_ub * dxr,
            ]

        y0_12 = [dc0, uc0, db0, ub0, dT0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        res = solve_ivp(rhs_12, (lna_d, lna_s), y0_12, jac=jac_12, **o).y[:, -1]
        return res[:6] + 1j * res[6:]

    yb = solve_ivp(rhs_baro, (lna_d, lna_s), [dc0, uc0, db0, ub0], jac=jac_baro, **o).y[:, -1]
    yf0 = run_mu0()
    dc0_st = dcs + (yf0[0] - yb[0])
    uc0_st = ucs + (yf0[1] - yb[1])
    db0_st = dbs + (yf0[2] - yb[2])
    ub0_st = ubs + (yf0[3] - yb[3])
    dm0_st = fc * dc0_st + fb * db0_st
    um0_st = fc * uc0_st + fb * ub0_st

    nmu = len(mus)
    r_bc = np.zeros(nmu, dtype=np.complex128)
    r_th = np.zeros(nmu, dtype=np.complex128)
    r_T = np.zeros(nmu, dtype=np.complex128)
    c_bc = np.zeros(nmu, dtype=np.complex128)
    c_th = np.zeros(nmu, dtype=np.complex128)
    r_m = np.zeros(nmu, dtype=np.complex128)
    r_thm = np.zeros(nmu, dtype=np.complex128)
    for imu, mu_val in enumerate(mus):
        if mu_val == 0.0 or vbc_start_kms == 0.0:
            yf = yf0.astype(np.complex128)
        else:
            yf = run_mu_complex(abs(float(mu_val)))
            if mu_val < 0.0:
                yf = np.conj(yf)
        dYc, dYuc, dYb, dYub = yf[0] - yb[0], yf[1] - yb[1], yf[2] - yb[2], yf[3] - yb[3]
        dc, uc, db, ub = dcs + dYc, ucs + dYuc, dbs + dYb, ubs + dYub
        c_bc[imu] = (dYb - dYc) / dcs
        c_th[imu] = (dYub - dYuc) * vel_scale / dcs
        r_T[imu] = yf[4] / dc0_st
        r_bc[imu] = (db - dc) / dc0_st
        r_th[imu] = (ub - uc) * vel_scale / dc0_st
        r_m[imu] = (fc * dc + fb * db) / dm0_st
        r_thm[imu] = (fc * uc + fb * ub) / um0_st
    return kk / h, r_bc, r_th, r_T, c_bc, c_th, r_m, r_thm


def solve_streaming(hdr, sec, ks_hMpc, mus, vbc_start_kms, gamma=5.0 / 3, max_workers=8):
    """Reference complex (k, mu) coherent-streaming solve with scipy Radau (parallelised across k)."""
    if "vbc_rms" not in sec:
        raise ValueError("CAMB input lacks vbc_rms section (version 2 required for coherent streaming)")
    md = sec["modes"]; kM = md[:, 0]
    mus = np.asarray(mus, dtype=float)
    h = hdr["h"]
    tasks = []
    for kh in ks_hMpc:
        i = int(np.argmin(abs(np.log(kM / (kh * h)))))
        tasks.append((hdr, sec["bg"], sec["t"], sec["vbc_rms"], md[i], sec["dg"][i], sec["ug"][i],
                      mus, float(vbc_start_kms), float(gamma)))
    nk, nmu = len(tasks), len(mus)
    n_workers = min(max_workers, nk, os.cpu_count() or 1)
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            rows = list(pool.map(_solve_streaming_one_k, tasks))
    else:
        rows = [_solve_streaming_one_k(t_arg) for t_arg in tasks]

    k_out = np.array([row[0] for row in rows])
    ratio_bc = np.vstack([row[1] for row in rows]) if nk else np.zeros((0, nmu), dtype=np.complex128)
    ratio_th = np.vstack([row[2] for row in rows]) if nk else np.zeros((0, nmu), dtype=np.complex128)
    ratio_T = np.vstack([row[3] for row in rows]) if nk else np.zeros((0, nmu), dtype=np.complex128)
    corr_bc = np.vstack([row[4] for row in rows]) if nk else np.zeros((0, nmu), dtype=np.complex128)
    corr_th = np.vstack([row[5] for row in rows]) if nk else np.zeros((0, nmu), dtype=np.complex128)
    ratio_m = np.vstack([row[6] for row in rows]) if nk else np.zeros((0, nmu), dtype=np.complex128)
    ratio_thm = np.vstack([row[7] for row in rows]) if nk else np.zeros((0, nmu), dtype=np.complex128)
    return dict(k_hMpc=k_out, mu=mus, ratio_bc=ratio_bc, ratio_theta=ratio_th, ratio_T=ratio_T,
                corr_bc=corr_bc, corr_theta=corr_th, ratio_m=ratio_m, ratio_theta_m=ratio_thm)


if __name__ == "__main__":
    hdr, sec = read(sys.argv[1])
    ks = [0.1, 1.0, 10.0, 30.0, 100.0, 200.0, 400.0, 1000.0]
    r = solve(hdr, sec, ks)
    ref = None
    if len(sys.argv) > 2:
        f = np.loadtxt(sys.argv[2])
        ref = (np.log(f[:, 0]), (f[:, 3] - f[:, 1]) / f[:, 1], -f[:, 0] * (f[:, 7] - f[:, 6]) / f[:, 1], f[:, 8] / f[:, 1])
    print(" k[h/Mpc]  dbc/dc(FT)  CAMB-baro  | theta_bc/dc |  dT/dc" + ("   || vs monofonIC: dbc  theta  dT" if ref else ""))
    for row in r:
        s = f"{row[0]:8.2f}  {row[1]:+.5f}  {row[4]:+.5f} | {row[2]:+10.4f} | {row[3]:+.5f}"
        if ref:
            lk = np.log(row[0])
            s += "   || " + "  ".join(f"{row[j] / np.interp(lk, ref[0], ref[jj]):.4f}" for j, jj in ((1, 1), (2, 2), (3, 3)))
        print(s)
