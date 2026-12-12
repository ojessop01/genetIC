#!/usr/bin/env python
"""Checks for genetIC's first-order finite-temperature baryon-CDM modes (finite_temperature command).

Run after the parameter files have been run (run_finite_temperature_tests.sh does both). Prints PASS/FAIL lines and
exits non-zero if anything fails.

ft01  single 64^3 grid, 1 Mpc/h, z = 99, same seed for ft (finite temperature), cold (CAMB relative modes at z_IC)
      and off (relative modes off):
        - positions identical in all three (both species take the total-matter displacement)
        - masses: gas and CDM carry +f_c delta_bc and -f_b delta_bc of the same field; total mass unchanged
        - velocities: total momentum per gas/CDM pair unchanged; v_gas - v_cdm = v_bc
        - mode by mode, delta_bc(ft)/delta_bc(cold) and theta_bc(ft)/theta_bc(cold) equal the table ratio
          [X/delta_c]_FT / [X/delta_c]_CAMB (same white noise, so this is exact up to interpolation)
        - gas temperature: mean u from the table's T_b and mu; delta_T(k)/delta_bc(k) per mode equals the table ratio
        - cold and off unchanged from the binary before the port (regress_orig/, byte-identical datasets)
        - statistical comparison with monofonIC's own finite-temperature ICs (different seed) and with linear theory
        - tipsy, gadget3 and grafic outputs run; tipsy gas temperatures carry the same 1 + delta_T
ft02  zoom: gas only on the zoom level; coarse total-matter particles untouched; zoom gas gets delta_T
ft03  lpt_order 2 and 3: positions equal the cold run's; masses and temperatures equal the 1LPT finite-T run's
ft04  error cases must fail with an explanatory message
ft05  100 Mpc/h box: on BAO and larger scales the finite-temperature ICs are the CAMB-only relative-mode ICs plus
      the (there tiny) finite-temperature correction
solver  the C++ finite-temperature solve against an independent Python implementation of the same equations, and
        against the same solve with CLASS inputs (reference_monofonic_class_z99.txt, a frozen validation file)
"""
import os
import sys

import h5py
import numpy as np
from scipy.interpolate import CubicSpline

HERE = os.path.dirname(os.path.abspath(__file__))
# optional: monofonIC finite-temperature ICs of the same cosmology/box, compared statistically if present
MONOFONIC_IC = ("/cosma5/data/durham/dc-jess1/.tmp/ft_monofonic_work/hybrid_test/ics/com3_64_v0/ics_swift.hdf5")
FB = 0.04897 / 0.30964
FC = 1 - FB
H = 0.6766
A = 0.01
KB, MP = 1.380649e-29, 1.6726219e-27  # genetIC's constants (km^2 kg s^-2 K^-1, kg)
C_KMS = 299792.458

results = []


def report(name, ok, detail=""):
    results.append(ok)
    print(("PASS " if ok else "FAIL ") + name + (": " + detail if detail else ""))


def load(path):
    out = {}
    with h5py.File(path, "r") as f:
        for pt in ("PartType0", "PartType1"):
            if pt not in f or f[pt]["ParticleIDs"].shape[0] == 0:
                continue
            g = f[pt]
            ids = g["ParticleIDs"][:]
            s = np.argsort(ids)
            out[pt] = {q: g[q][:][s].astype(np.float64) for q in g if q != "ParticleIDs"}
            out[pt]["ids"] = ids[s]
    return out


def table_ratios():
    """Ratios vs ln k, each relative to its own delta_c (genetIC conventions): CAMB at z_IC, and genetIC's own
    finite-temperature solution (written next to the ICs as ft_finite_temperature.dat)."""
    c = np.loadtxt(os.path.join(HERE, "camb_ft_z99.dat"))
    sol = os.path.join(HERE, "ft01_single", "ft_finite_temperature.dat")
    f = np.loadtxt(sol)
    r = dict(lnk_c=np.log(c[:, 0]), lnk_f=np.log(f[:, 0]),
             bc_c=(c[:, 2] - c[:, 1]) / c[:, 1], th_c=c[:, 0] * C_KMS * c[:, 12] / c[:, 1],
             bc_f=f[:, 1], th_f=f[:, 2], T_f=f[:, 3], cbc_f=f[:, 4], cth_f=f[:, 5], camb=c, ft=f)
    with open(sol) as fh:
        head = "".join(l for l in fh if l.startswith("#"))
    r["Tb"] = float(head.split("mean T_b = ")[1].split()[0])
    r["mu"] = float(head.split("mu = ")[1].split()[0])
    return r


def check_solver(r):
    """genetIC's C++ solve against the Python reference (same equations, scipy Radau) and against the same solve
    with CLASS inputs (monofonIC; a different Boltzmann code)."""
    sys.path.insert(0, HERE)
    import prototype_solver as ps
    hdr, sec = ps.read(os.path.join(HERE, "ft_camb_z99.txt"))
    ks = [0.1, 1.0, 10.0, 100.0, 300.0, 1000.0]
    ref = ps.solve(hdr, sec, ks)
    worst = [0.0, 0.0, 0.0]
    for row in ref:
        i = int(np.argmin(abs(r["lnk_f"] - np.log(row[0]))))
        for j, (col, refcol) in enumerate(((r["bc_f"], 1), (r["th_f"], 2), (r["T_f"], 3))):
            worst[j] = max(worst[j], abs(col[i] / row[refcol] - 1))
    report("solver: C++ = Python reference (scipy Radau) at k = 0.1-1000 h/Mpc", max(worst) < 2e-4,
           f"max rel dev delta_bc {worst[0]:.1e}, theta_bc {worst[1]:.1e}, delta_T {worst[2]:.1e}")

    m = np.loadtxt(os.path.join(HERE, "reference_monofonic_class_z99.txt"))
    lk = np.log(m[:, 0])
    sel = (m[:, 0] > 1) & (m[:, 0] < 600)
    mono = dict(bc=(m[:, 3] - m[:, 1]) / m[:, 1], th=-m[:, 0] * (m[:, 7] - m[:, 6]) / m[:, 1], T=m[:, 8] / m[:, 1])
    dev = {q: np.max(np.abs(CubicSpline(r["lnk_f"], r[q + "_f"])(lk[sel]) / mono[q][sel] - 1)) for q in ("bc", "th", "T")}
    report("solver: CAMB-based solve = CLASS-based solve (monofonIC) at 1-600 h/Mpc",
           dev["bc"] < 1e-3 and dev["th"] < 2e-3 and dev["T"] < 5e-3,
           f"max rel dev delta_bc {dev['bc']:.1e}, theta_bc {dev['th']:.1e}, delta_T {dev['T']:.1e}")
    big = np.exp(r["lnk_f"]) < 1.0
    cb = np.max(np.abs(r["cbc_f"][big] / CubicSpline(r["lnk_c"], r["bc_c"])(r["lnk_f"][big])))
    ct = np.max(np.abs(r["cth_f"][big]) / np.max(np.abs(r["th_c"])))
    report("solver: finite-temperature correction negligible below 1 h/Mpc", cb < 1e-3 and ct < 1e-3,
           f"max |correction / CAMB delta_bc| {cb:.1e}, max |theta correction| / max|theta_bc| {ct:.1e}")
    with open(os.path.join(HERE, "reference_monofonic_class_z99.txt")) as fh:
        Tm = float(fh.read().split("T_b(z_start) [K] = ")[1].split(",")[0])
    report("solver: mean T_b from CAMB = CLASS's to 0.5%", abs(r["Tb"] / Tm - 1) < 5e-3,
           f"CAMB {r['Tb']:.3f} K, CLASS {Tm:.3f} K")


def kgrid(n, box):
    k1 = 2 * np.pi / box * np.fft.fftfreq(n, d=1.0 / n)
    kz = 2 * np.pi / box * np.arange(n // 2 + 1)
    KX, KY, KZ = np.meshgrid(k1, k1, kz, indexing="ij")
    return KX, np.sqrt(KX**2 + KY**2 + KZ**2)


def lattice(values, n):
    return np.fft.rfftn(values.reshape(n, n, n))


def binned_median(K, ratio, edges, mask=None):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (K >= lo) & (K < hi)
        if mask is not None:
            s &= mask
        out.append(np.median(ratio[s]) if s.any() else np.nan)
    return np.array(out)


def shell_mean(values, K, edges, n):
    """Mode-weighted shell average over the rfft half-space (half-plane modes counted twice)."""
    w = np.full(K.shape, 2.0)
    w[..., 0] = 1.0
    if n % 2 == 0:
        w[..., -1] = 1.0
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (K >= lo) & (K < hi)
        out.append((values[s] * w[s]).sum() / w[s].sum() if s.any() else np.nan)
    return np.array(out)


def power(field_k, K, edges, n, box):
    """Shell-averaged power of a lattice field, (Mpc/h)^3."""
    return shell_mean(np.abs(field_k)**2 * box**3 / n**6, K, edges, n)


def per_mode(K, lnk, y):
    """Table curve (natural cubic spline in ln k, as genetIC's GSL interpolator) at every mode's own |k|."""
    x = np.clip(np.log(np.where(K > 0, K, np.exp(lnk[0]))), lnk[0], lnk[-1])
    return CubicSpline(lnk, y, bc_type="natural")(x)


def genetic_curve(K, r, which):
    """What genetIC builds per mode, relative to delta_c: CAMB's own ratio plus the finite-temperature correction
    for delta_bc and theta_bc; the solved shape for delta_T."""
    if which == "bc":
        return per_mode(K, r["lnk_c"], r["bc_c"]) + per_mode(K, r["lnk_f"], r["cbc_f"])
    if which == "th":
        return per_mode(K, r["lnk_c"], r["th_c"]) + per_mode(K, r["lnk_f"], r["cth_f"])
    return per_mode(K, r["lnk_f"], r["T_f"])


def check_ft01(r):
    d = os.path.join(HERE, "ft01_single")
    n, box = 64, 1.0
    ft, cold, off = (load(os.path.join(d, x + ".hdf5")) for x in ("ft", "cold", "off"))
    g, c = "PartType0", "PartType1"

    dx = max(np.abs(a[p]["Coordinates"] - off[p]["Coordinates"]).max() for a in (ft, cold) for p in (g, c))
    report("ft01 positions identical in ft, cold and off (both species)", dx == 0, f"max |dx| = {dx:.1e}")

    mg, md = ft[g]["Masses"], ft[c]["Masses"]
    dbc_g = (mg / off[g]["Masses"] - 1) / FC
    dbc_d = -(md / off[c]["Masses"] - 1) / FB
    e = np.abs(dbc_g - dbc_d).max() / np.abs(dbc_g).max()
    report("ft01 gas and CDM masses carry +f_c and -f_b times the same delta_bc", e < 1e-4, f"max rel diff {e:.1e}")
    dm = abs((mg.sum() + md.sum()) / (off[g]["Masses"].sum() + off[c]["Masses"].sum()) - 1)
    report("ft01 total mass unchanged", dm < 1e-6, f"{dm:.1e}")
    report("ft01 all masses positive", mg.min() > 0 and md.min() > 0,
           f"gas mass rms {dbc_g.std() * FC * 100:.2f}%, min/mean {mg.min() / mg.mean():.3f}")

    p_ft = mg[:, None] * ft[g]["Velocities"] + md[:, None] * ft[c]["Velocities"]
    p_off = off[g]["Masses"][:, None] * off[g]["Velocities"] + off[c]["Masses"][:, None] * off[c]["Velocities"]
    # pair momentum changes only at second order (delta_bc * v_bc); compare with the first-order v_bc momentum scale
    vbc = ft[g]["Velocities"] - ft[c]["Velocities"]
    scale = np.abs(off[g]["Masses"][:, None] * FC * vbc).max()
    e = np.abs(p_ft - p_off).max() / scale
    report("ft01 momentum per gas/CDM pair conserved to first order", e < 0.1, f"max |dp| / (m_g f_c |v_bc|) = {e:.2e}")

    KX, K = kgrid(n, box)
    edges = np.geomspace(2 * np.pi / box * 1.5, np.pi * n / box, 13)
    kc = np.sqrt(edges[:-1] * edges[1:])
    sel = K > 0

    # delta_bc mode ratio
    bf, bcold = lattice(dbc_g, n), lattice((cold[g]["Masses"] / off[g]["Masses"] - 1) / FC, n)
    q = np.real(bf / np.where(bcold == 0, 1, bcold))
    expect = genetic_curve(K, r, "bc") / per_mode(K, r["lnk_c"], r["bc_c"])
    dev = binned_median(K, q / expect - 1, edges, sel)
    meas = binned_median(K, q, edges, sel)
    e = np.nanmax(np.abs(dev))
    report("ft01 delta_bc(ft)/delta_bc(cold) per mode = table ratio", e < 1e-3,
           f"max dev {e:.1e}; ratio {meas[0]:.4f} at k={kc[0]:.0f} ... {meas[-1]:.4f} at k={kc[-1]:.0f} h/Mpc")

    # theta_bc: v_bc x-component, modes with k_x != 0
    vf, vc = lattice(vbc[:, 0], n), lattice(cold[g]["Velocities"][:, 0] - cold[c]["Velocities"][:, 0], n)
    q = np.real(vf / np.where(vc == 0, 1, vc))
    expect = genetic_curve(K, r, "th") / per_mode(K, r["lnk_c"], r["th_c"])
    m = sel & (np.abs(KX) > 0)
    dev = binned_median(K, q / expect - 1, edges, m)
    meas = binned_median(K, q, edges, m)
    e = np.nanmax(np.abs(dev))
    report("ft01 theta_bc(ft)/theta_bc(cold) per mode = table ratio", e < 1e-3,
           f"max dev {e:.1e}; ratio {meas[0]:.4f} ... {meas[-1]:.4f}")

    # v_bc vs delta_bc in the same run, per mode: v_x = -i k_x theta / k^2, written as v / sqrt(a) (gadget convention)
    q = np.imag(vf / np.where(bf == 0, 1, bf)) * np.where(m, K**2 / np.where(KX == 0, 1, KX), 0)
    expect = genetic_curve(K, r, "th") / genetic_curve(K, r, "bc")
    const = binned_median(K, q / expect, edges, m)
    e = np.nanmax(np.abs(const / (-1 / np.sqrt(A)) - 1))
    report("ft01 v_bc/delta_bc per mode = -(theta_bc/delta_bc)_table / sqrt(a)", e < 5e-4,
           f"constant {const[0]:.5f} ... {const[-1]:.5f} (expect {-1 / np.sqrt(A):.1f}), max dev {e:.1e}")

    # gas temperature
    u = ft[g]["InternalEnergy"]
    u0 = 1.5 * r["Tb"] * KB / (MP * r["mu"])  # physical u, km^2/s^2 (Gadget/SWIFT IC convention)
    e = abs(u.mean() / u0 - 1)
    report("ft01 mean gas u from the table's T_b and mu", e < 1e-3, f"<u> = {u.mean():.4f}, expect {u0:.4f}")
    dT = u / u0 - 1
    tf = lattice(dT, n)
    q = np.real(tf / np.where(bf == 0, 1, bf))
    expect = genetic_curve(K, r, "T") / genetic_curve(K, r, "bc")
    dev = binned_median(K, q / expect - 1, edges, sel)
    meas = binned_median(K, q, edges, sel)
    e = np.nanmax(np.abs(dev))
    report("ft01 delta_T/delta_bc per mode = table ratio", e < 1e-3,
           f"max dev {e:.1e}; delta_T/delta_bc {meas[0]:.4f} ... {meas[-1]:.4f}")
    for name, run in (("cold", cold), ("off", off)):
        uc = run[g]["InternalEnergy"]
        report(f"ft01 {name}: uniform gas temperature as before", uc.std() == 0, f"u = {uc.mean():.4f}")

    # regression against the binary before the port
    for name in ("cold", "off"):
        p = os.path.join(HERE, "regress_orig", name + ".hdf5")
        if not os.path.exists(p):
            report(f"ft01 {name} byte-identical to the pre-port binary", False, "regress_orig output missing")
            continue
        o = load(p)
        new = cold if name == "cold" else off
        same = all(np.array_equal(o[pt][q], new[pt][q]) for pt in o for q in o[pt] if q != "InternalEnergy")
        report(f"ft01 {name} byte-identical to the pre-port binary (all but InternalEnergy)", same)
        ue = np.abs(new[g]["InternalEnergy"] / (o[g]["InternalEnergy"] * A) - 1).max()
        report(f"ft01 {name}: InternalEnergy = pre-port value x a (the u/a bug fix)", ue < 1e-6, f"max rel dev {ue:.1e}")

    # statistical comparison with monofonIC's finite-temperature ICs (different seed, same cosmology and box)
    if os.path.exists(MONOFONIC_IC):
        m = load(MONOFONIC_IC)
        L = 1.0  # monofonIC box = 1 Mpc/h (written in Mpc)
        idx_g = (m[g]["ids"] - m[g]["ids"].min()).astype(np.int64)
        idx_d = (m[c]["ids"]).astype(np.int64)
        order_g, order_d = np.argsort(idx_g), np.argsort(idx_d)
        mm_g = m[g]["Masses"][order_g]
        mu_ = m[g]["InternalEnergy"][order_g]
        dbc_m = (mm_g / mm_g.mean() - 1) / FC
        dT_m = mu_ / mu_.mean() - 1
        edges2 = np.geomspace(20, np.pi * n / L, 8)
        kc2 = np.sqrt(edges2[:-1] * edges2[1:])
        Pg_bc, Pm_bc = power(bf, K, edges2, n, box), power(lattice(dbc_m, n), K, edges2, n, L)
        Pg_T, Pm_T = power(tf, K, edges2, n, box), power(lattice(dT_m, n), K, edges2, n, L)
        # linear theory from CAMB (A_s normalisation) times the FT ratios
        cam = r["camb"]
        kk = cam[:, 0] * H
        d2 = 2.105e-9 * (kk / 0.05) ** (0.9665 - 1)
        Pc = 2 * np.pi**2 / kk**3 * d2 * (kk**2 * cam[:, 1]) ** 2 * H**3
        Pc_mode = np.exp(per_mode(K, np.log(cam[:, 0]), np.log(Pc)))
        lin_bc = shell_mean(Pc_mode * genetic_curve(K, r, "bc") ** 2, K, edges2, n)
        lin_T = shell_mean(Pc_mode * genetic_curve(K, r, "T") ** 2, K, edges2, n)
        print("      k [h/Mpc]      " + " ".join(f"{x:7.0f}" for x in kc2))
        for lab, arr in (("P_bc genetIC/linear", Pg_bc / lin_bc), ("P_bc monofonIC/linear", Pm_bc / lin_bc),
                         ("P_T  genetIC/linear", Pg_T / lin_T), ("P_T  monofonIC/linear", Pm_T / lin_T)):
            print(f"      {lab:22s}" + " ".join(f"{x:7.3f}" for x in arr))
        hi = kc2 > 50
        e1 = np.max(np.abs(Pg_bc[hi] / lin_bc[hi] - 1))
        e2 = np.max(np.abs(Pg_T[hi] / lin_T[hi] - 1))
        e3 = np.max(np.abs(Pg_bc[hi] / Pm_bc[hi] - 1))
        report("ft01 P_bc and P_T match linear theory above 50 h/Mpc (cosmic variance)", max(e1, e2) < 0.06,
               f"max dev P_bc {e1:.3f}, P_T {e2:.3f}")
        report("ft01 P_bc agrees with monofonIC's finite-T ICs above 50 h/Mpc (different seeds)", e3 < 0.08,
               f"max dev {e3:.3f}")
        ug, um = u.mean(), mu_.mean()
        report("ft01 mean physical gas u equals monofonIC's SWIFT ICs", abs(ug / um - 1) < 2e-3,
               f"genetIC u = {ug:.5f}, monofonIC u = {um:.5f} km^2/s^2")

    # other formats
    for fmt in ("ft_tipsy", "ft_gadget3", "ft_grafic"):
        st = open(os.path.join(d, fmt + ".status")).read().strip()
        report(f"ft01 {fmt} runs", st == "0", f"exit {st}")
    log = open(os.path.join(d, "ft_grafic.log"), errors="replace").read()
    report("ft01 grafic warns that the gas temperature is not written", "no gas temperature file" in log)
    tipsy = os.path.join(d, "ft_tipsy.tipsy")
    if os.path.exists(tipsy):
        with open(tipsy, "rb") as fh:
            hdr = np.fromfile(fh, dtype="<f8", count=1)  # genetIC writes native (little-endian) tipsy
            nb = np.fromfile(fh, dtype="<i4", count=6)
            nbody, ndim, nsph, ndark = int(nb[0]), int(nb[1]), int(nb[2]), int(nb[3])
            fh.seek(32)
            gas = np.fromfile(fh, dtype=np.dtype([("v", "<f4", 12)]), count=nsph)["v"]
        temp = gas[:, 8]
        T0 = r["Tb"]
        e = abs(temp.mean() / T0 - 1)
        dTt = temp / T0 - 1
        c0 = np.corrcoef(dTt, dT)[0, 1] if len(dTt) == len(dT) else np.nan
        report("ft01 tipsy gas temperatures = T_b (1 + delta_T)", e < 1e-3 and c0 > 0.999,
               f"<T> = {temp.mean():.3f} K (expect {T0:.3f}); corr with swift delta_T {c0:.5f}")


def check_ft02(r):
    d = os.path.join(HERE, "ft02_zoom")
    ft, cold = load(os.path.join(d, "ft.hdf5")), load(os.path.join(d, "cold.hdf5"))
    g = "PartType0"
    same_pos = all(np.array_equal(ft[p]["Coordinates"], cold[p]["Coordinates"]) for p in ft)
    report("ft02 zoom: positions identical to the CAMB relative-mode run", same_pos)
    # coarse particles (total matter) are in other part types or have the coarse mass; check they are unchanged
    pts = [p for p in ft if p != g]
    unchanged = []
    for p in pts:
        mf, mc = ft[p]["Masses"], cold[p]["Masses"]
        coarse = mf > 1.5 * np.median(ft["PartType1"]["Masses"]) if p == "PartType1" else np.ones_like(mf, bool)
        unchanged.append(np.array_equal(mf[coarse], mc[coarse]) and np.array_equal(ft[p]["Velocities"][coarse],
                                                                                   cold[p]["Velocities"][coarse]))
    report("ft02 zoom: total-matter (coarse) particles untouched", all(unchanged), f"part types {pts}")
    u = ft[g]["InternalEnergy"]
    report("ft02 zoom: gas has per-particle temperatures", u.std() / u.mean() > 1e-3,
           f"N_gas = {len(u)}, rel std {u.std() / u.mean():.4f}")


def check_ft03(r):
    d = os.path.join(HERE, "ft03_lpt")
    base = load(os.path.join(HERE, "ft01_single", "ft.hdf5"))
    for o in (2, 3):
        ft, cold = load(os.path.join(d, f"ft_o{o}.hdf5")), load(os.path.join(d, f"cold_o{o}.hdf5"))
        same_pos = all(np.array_equal(ft[p]["Coordinates"], cold[p]["Coordinates"]) for p in ft)
        report(f"ft03 lpt_order {o}: positions equal the CAMB relative-mode run", same_pos)
        e = max(np.abs(ft[p]["Masses"] / base[p]["Masses"] - 1).max() for p in ft)
        report(f"ft03 lpt_order {o}: masses equal the 1LPT finite-T run", e < 1e-6, f"{e:.1e}")
        e = np.abs(ft["PartType0"]["InternalEnergy"] / base["PartType0"]["InternalEnergy"] - 1).max()
        report(f"ft03 lpt_order {o}: gas temperatures equal the 1LPT finite-T run", e < 1e-6, f"{e:.1e}")
        dv = (ft["PartType0"]["Velocities"] - ft["PartType1"]["Velocities"]) - \
             (base["PartType0"]["Velocities"] - base["PartType1"]["Velocities"])
        scale = np.abs(base["PartType0"]["Velocities"] - base["PartType1"]["Velocities"]).max()
        report(f"ft03 lpt_order {o}: v_gas - v_cdm equals the 1LPT finite-T run", np.abs(dv).max() / scale < 1e-5,
               f"max dev / max |v_bc| = {np.abs(dv).max() / scale:.1e}")


def check_ft05(r):
    """100 Mpc/h box: on BAO and larger scales the finite-temperature ICs equal the CAMB relative-mode ICs."""
    d = os.path.join(HERE, "ft05_bigbox")
    n, box = 64, 100.0
    ft, cold, off = (load(os.path.join(d, x + ".hdf5")) for x in ("ft", "cold", "off"))
    g, c = "PartType0", "PartType1"
    KX, K = kgrid(n, box)
    sel = K > 0
    edges = np.geomspace(2 * np.pi / box, np.pi * n / box * np.sqrt(3), 12)

    def worst(fa, fb, mask):
        """max over shells of max|fa - fb| / rms(fb): a ratio per mode is meaningless where a mode is ~0"""
        out = 0.0
        for lo, hi in zip(edges[:-1], edges[1:]):
            s = mask & (K >= lo) & (K < hi)
            if s.any():
                out = max(out, np.abs(fa[s] - fb[s]).max() / np.sqrt(np.mean(np.abs(fb[s])**2)))
        return out

    bf = lattice((ft[g]["Masses"] / off[g]["Masses"] - 1) / FC, n)
    bc = lattice((cold[g]["Masses"] / off[g]["Masses"] - 1) / FC, n)
    ex = genetic_curve(K, r, "bc") / per_mode(K, r["lnk_c"], r["bc_c"])
    e0, e = worst(bf, bc, sel), worst(bf, bc * ex, sel)
    report("ft05 100 Mpc/h: delta_bc(ft) = CAMB delta_bc + finite-T correction (k = 0.06-5.4 h/Mpc)", e < 1e-4,
           f"max |difference| / rms per shell {e:.1e} (correction itself {e0:.1e})")
    vf = lattice(ft[g]["Velocities"][:, 0] - ft[c]["Velocities"][:, 0], n)
    vc = lattice(cold[g]["Velocities"][:, 0] - cold[c]["Velocities"][:, 0], n)
    ex = genetic_curve(K, r, "th") / per_mode(K, r["lnk_c"], r["th_c"])
    m = sel & (np.abs(KX) > 0)
    e0, e = worst(vf, vc, m), worst(vf, vc * ex, m)
    report("ft05 100 Mpc/h: v_bc(ft) = CAMB v_bc + finite-T correction", e < 1e-4,
           f"max |difference| / rms per shell {e:.1e} (correction itself {e0:.1e})")


def check_ft04():
    d = os.path.join(HERE, "ft04_errors")
    expect = {"error_no_camb_relative": "camb_relative with a CAMB table at the IC redshift",
              "error_wrong_z": "camb_relative with a CAMB table at the IC redshift",
              "error_mismatch": "disagrees with the CAMB table",
              "error_legacy": "cannot be combined with",
              "error_not_camb_input": "is not a genetIC finite-temperature CAMB input",
              "error_cosmology": "is for another cosmology",
              "error_vel_off": "needs streaming_velocity on"}
    for name, msg in expect.items():
        st = open(os.path.join(d, name + ".status")).read().strip()
        log = open(os.path.join(d, name + ".log"), errors="replace").read()
        report(f"ft04 {name} fails with an explanation", st != "0" and msg in log, f"exit {st}")


def main():
    r = table_ratios()
    check_solver(r)
    check_ft01(r)
    check_ft02(r)
    check_ft03(r)
    check_ft04()
    check_ft05(r)
    n_fail = results.count(False)
    print(f"\n{len(results) - n_fail} / {len(results)} checks passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
