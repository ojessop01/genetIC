#!/usr/bin/env python
"""Reference Python implementation of genetIC's first-order finite-temperature solve (CAMB inputs).

Same equations as the C++ solver in src/cosmology/finitetemperature.hpp (ported from monofonIC's
BaryonThermoLPTSolver, first order only). Used to check the C++ code and the CAMB conventions:
    python prototype_solver.py ft_camb_z99.txt [monofonIC_table]
prints delta_bc/delta_c, theta_bc/delta_c [h km/s/Mpc] and delta_T/delta_c at z_start for a few k, and compares with a
monofonIC CLASS-based table if given.
"""
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

C_KMS, C_MS, MPC_M = 299792.458, 299792458.0, 3.085677581282e22
SIGMA_T, ME, MH, G = 6.6524587321e-29, 9.1093837015e-31, 1.6735575e-27, 6.67430e-11
ARAD = 4 * 5.670374419e-8 / C_MS
KB = 1.380649e-23
NOT4 = 3.9715  # m_He / m_H as in CLASS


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


def solve(hdr, sec, ks_hMpc, gamma=5.0 / 3):
    h, Ob, Oc, Tcmb, YHe = hdr["h"], hdr["Omega_b"], hdr["Omega_c"], hdr["T_cmb"], hdr["YHe"]
    zd, zs = hdr["z_drag"], hdr["z_start"]
    fb, fc = Ob / (Ob + Oc), Oc / (Ob + Oc)
    fHe = YHe / (4 * (1 - YHe))
    H0 = 100 * h / C_KMS
    rho_c = 3 * (100e3 * h / MPC_M) ** 2 / (8 * np.pi * G)
    nH0 = (1 - YHe) * Ob * rho_c / MH
    Ogam = 2.4728e-5 * (Tcmb / 2.7255) ** 4 / h**2   # photon density parameter
    bg = sec["bg"]; x = bg[:, 0]
    sH, sT, sxe, sop, scb = (CubicSpline(x, bg[:, j]) for j in (1, 2, 3, 4, 5))
    gm1 = gamma - 1
    lna_d, lna_s = -np.log1p(zd), -np.log1p(zs)

    def back(lna):
        a = np.exp(lna); H = sH(lna); dlnH = sH(lna, 1) / H; calH = a * H
        Tb, xe = sT(lna), sxe(lna); Tg = Tcmb / a
        wb = KB / (MH * C_MS**2) * (1 + (1 / NOT4 - 1) * YHe + xe * (1 - YHe)) * Tb
        gC_H = (8 * SIGMA_T * ARAD * Tg**4 * xe / (3 * (1 + fHe + xe) * ME * C_MS)) / C_MS * MPC_M / H
        Rgb = 4 * Ogam / (3 * Ob * a)
        t4 = Tb * 1e-4; t053 = t4**0.53
        alphaB = 1.14 * 4.309e-19 * t4**-0.6166 / (1 + 0.6703 * t053)
        dlnal = (-0.6166 + 0.6703 * t053 * (-0.6166 - 0.53)) / (1 + 0.6703 * t053)
        recH = (alphaB * xe * nH0 / a**3 / C_MS * MPC_M) / H
        return dict(icH=1 / calH, om=1.5 * (Ob + Oc) * H0**2 / (a**3 * H**2), damp=2 + dlnH,
                    drag=Rgb * sop(lna) / calH, wb=wb, cb2=scb(lna), gCT=gC_H * Tg / Tb,
                    fdTdg=-gC_H * ((1 - Tg / Tb) - 0.25 * Tg / Tb),
                    m45=-gC_H * (1 - Tg / Tb) * (1 + fHe) / (1 + fHe + xe), recH=recH, recHa=recH * dlnal,
                    wchi=xe / (1 + fHe + xe), Tb=Tb, Tg=Tg, gC_H=gC_H)

    md = sec["modes"]; kM = md[:, 0]; t = sec["t"]
    out = []
    for kh in ks_hMpc:
        kk = kh * h
        i = int(np.argmin(abs(np.log(kM / kk))))
        kk = kM[i]
        dc0, uc0, db0, ub0, dg0, dcs, ucs, dbs, ubs = md[i, 1:]
        sdg, sug = CubicSpline(t, sec["dg"][i]), CubicSpline(t, sec["ug"][i])
        b0 = back(lna_d)
        dT0 = 0.25 * dg0 + (1 - b0["Tb"] / b0["Tg"]) * dg0 - gm1 * ub0 / (b0["gC_H"] * b0["Tg"] / b0["Tb"])

        def rhs_baro(l, Y):
            b = back(l); k2 = kk**2 * b["icH"]**2
            dc, uc, db, ub = Y
            return [-uc, -b["om"] * (fc * dc + fb * db) - b["damp"] * uc, -ub,
                    -b["om"] * (fc * dc + fb * db) + k2 * b["cb2"] * db - (b["damp"] + b["drag"]) * ub + b["drag"] * sug(l)]

        def rhs_ft(l, Y):
            b = back(l); k2 = kk**2 * b["icH"]**2
            dc, uc, db, ub, dT, dx = Y
            return [-uc, -b["om"] * (fc * dc + fb * db) - b["damp"] * uc, -ub,
                    -b["om"] * (fc * dc + fb * db) + k2 * b["wb"] * (db + dT + b["wchi"] * dx)
                    - (b["damp"] + b["drag"]) * ub + b["drag"] * sug(l),
                    -gm1 * ub - b["gCT"] * dT + b["m45"] * dx + b["fdTdg"] * sdg(l),
                    -b["recH"] * db - b["recHa"] * dT - b["recH"] * dx]

        o = dict(method="Radau", rtol=1e-8, atol=1e-11)
        yb = solve_ivp(rhs_baro, (lna_d, lna_s), [dc0, uc0, db0, ub0], **o).y[:, -1]
        yf = solve_ivp(rhs_ft, (lna_d, lna_s), [dc0, uc0, db0, ub0, dT0, 0.0], **o).y[:, -1]
        g = np.array([dcs, ucs, dbs, ubs]) - yb
        dc, uc, db, ub = yf[:4] + g
        calHs = np.exp(lna_s) * sH(lna_s)
        out.append((kk / h, (db - dc) / dc, (ub - uc) * calHs * C_KMS / h / dc, yf[4] / dc,
                    (dbs - dcs) / dcs))
    return np.array(out)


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
