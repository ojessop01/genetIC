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
        - off (no new commands) unchanged from the reference binary (regress_orig/, byte-identical datasets)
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
import filecmp
import os
import struct
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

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

    # Coherent-streaming solver checks (2-sigma patch): C++ vs Python scipy Radau and vs monofonIC CLASS 2-sigma table
    sol_st = os.path.join(HERE, "ft06_streaming", "stream_2sig_x_finite_temperature.dat")
    fst = np.loadtxt(sol_st)
    with open(sol_st) as fh:
        head_st = "".join(l for l in fh if l.startswith("#"))
    vbc_st = float(head_st.split("V_bc(z_start) = ")[1].split()[0])
    ks_st = [0.1, 10.0, 100.0, 300.0, 1000.0]
    py_st = ps.solve_streaming(hdr, sec, ks_st, [0.0, 0.5, 1.0], vbc_st, max_workers=5)
    worst_st0 = [0.0, 0.0, 0.0]
    worst_st1 = [0.0, 0.0, 0.0]
    lnk_st = np.log(fst[:, 0])
    for ik_s, kh_s in enumerate(py_st["k_hMpc"]):
        idx_k = int(np.argmin(abs(lnk_st - np.log(kh_s))))
        cpp_mu0 = [fst[idx_k, 1], fst[idx_k, 2], fst[idx_k, 3]]
        py_mu0 = [py_st["ratio_bc"][ik_s, 0].real, py_st["ratio_theta"][ik_s, 0].real, py_st["ratio_T"][ik_s, 0].real]
        cpp_mu1 = [fst[idx_k, 6] + 1j * fst[idx_k, 7],
                   fst[idx_k, 8] + 1j * fst[idx_k, 9],
                   fst[idx_k, 10] + 1j * fst[idx_k, 11]]
        py_mu1 = [py_st["ratio_bc"][ik_s, 2], py_st["ratio_theta"][ik_s, 2], py_st["ratio_T"][ik_s, 2]]
        for j in range(3):
            worst_st0[j] = max(worst_st0[j], abs(cpp_mu0[j] - py_mu0[j]) / max(abs(py_mu0[j]), 1e-12))
            worst_st1[j] = max(worst_st1[j], abs(cpp_mu1[j] - py_mu1[j]) / max(abs(py_mu1[j]), 1e-12))
    # Verify smooth mu-dependence at mu = 0.5 between mu = 0 and mu = 1 at high k (k = 300 h/Mpc)
    ik_hi = 3
    amp_0, amp_05, amp_1 = (abs(py_st["ratio_bc"][ik_hi, m]) for m in (0, 1, 2))
    ph_05 = abs(np.angle(py_st["ratio_bc"][ik_hi, 1] / py_st["ratio_bc"][ik_hi, 0]))
    ph_10 = abs(np.angle(py_st["ratio_bc"][ik_hi, 2] / py_st["ratio_bc"][ik_hi, 0]))
    mu05_between = (min(amp_0, amp_1) < amp_05 < max(amp_0, amp_1)) and (0.0 < ph_05 < ph_10)
    report("streaming solver: C++ = Python reference (scipy Radau, k=0.1-1000 h/Mpc, mu=0,0.5,1)",
           max(worst_st0) < 3e-4 and max(worst_st1) < 5e-4 and mu05_between,
           f"mu=0 max dev {max(worst_st0):.1e}; mu=1 delta_bc {worst_st1[0]:.1e}, theta_bc {worst_st1[1]:.1e}, delta_T {worst_st1[2]:.1e}")

    # mu = 0 columns in streaming table must match the V_bc = 0 table identically
    mu0_diff = np.max(np.abs(fst[:, :6] - r["ft"][:, :6]))
    report("streaming solver: mu = 0 table columns identical to V_bc = 0 solve", mu0_diff == 0.0,
           f"max abs diff {mu0_diff:.1e}")

    m2 = np.loadtxt(os.path.join(HERE, "reference_monofonic_class_z99_v2sig.txt"))
    dc0_class = m[:, 1]
    sel2 = (m2[:, 0] >= 1.0) & (m2[:, 0] <= 550.0)
    lk2 = np.log(m2[sel2, 0])
    dbc_m2 = ((m2[sel2, 3] - m2[sel2, 1]) + 1j * (m2[sel2, 4] - m2[sel2, 2])) / dc0_class[sel2]
    dT_m2 = (m2[sel2, 8] + 1j * m2[sel2, 9]) / dc0_class[sel2]
    reth_m2 = -m2[sel2, 0] * (m2[sel2, 7] - m2[sel2, 6]) / dc0_class[sel2]
    dbc_c2 = CubicSpline(lnk_st, fst[:, 6])(lk2) + 1j * CubicSpline(lnk_st, fst[:, 7])(lk2)
    reth_c2 = CubicSpline(lnk_st, fst[:, 8])(lk2)
    dT_c2 = CubicSpline(lnk_st, fst[:, 10])(lk2) + 1j * CubicSpline(lnk_st, fst[:, 11])(lk2)
    ed_bc = np.max(np.abs(dbc_c2 - dbc_m2)) / np.max(np.abs(dbc_m2))
    ed_th = np.max(np.abs(reth_c2 - reth_m2)) / np.max(np.abs(reth_m2))
    ed_T = np.max(np.abs(dT_c2 - dT_m2)) / np.max(np.abs(dT_m2))
    report("streaming solver: CAMB 2-sigma solve = monofonIC CLASS 2-sigma solve at 1-550 h/Mpc",
           ed_bc < 2e-3 and ed_th < 2e-3 and ed_T < 5e-3,
           f"max |diff|/peak: delta_bc {ed_bc:.2e}, Re[theta_bc] {ed_th:.2e}, delta_T {ed_T:.2e}")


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


def main_factor(K, r):
    """genetIC's factor F(k) for the barotropic (cold) relative modes: its back-scaled total matter
    T_m,main(z=0) D(z_IC)/D(0) over CAMB's own total matter at z_IC (delta_c + f_b delta_bc)."""
    z0, zi = np.loadtxt(os.path.join(HERE, "camb_ft_z0.dat")), r["camb"]
    om, ol = 0.30964, 0.69036

    def growth(a):
        hsq = om / a**3 + (1 - om - ol) / a**2 + ol
        return 2.5 * a * om / a**3 / hsq / ((om / hsq / a**3) ** (4 / 7) - ol / hsq
                                              + (1 + 0.5 * om / a**3 / hsq) * (1 + ol / hsq / 70))

    dm_main = per_mode(K, np.log(z0[:, 0]), np.log(z0[:, 6]))
    dm_ic = per_mode(K, np.log(zi[:, 0]), np.log(zi[:, 1] + FB * (zi[:, 2] - zi[:, 1])))
    return np.exp(dm_main - dm_ic) * growth(A) / growth(1.0)


def ft_factor(K, r):
    """genetIC's factor F(k) for the finite-temperature relative modes (normalised by the finite-T delta_m)."""
    return main_factor(K, r) * normalisation_ratio(K, r)


def normalisation_ratio(K, r):
    """genetIC puts the relative modes on its own delta_m normalisation with F = delta_m,genetIC / (delta_c (1 + f_b
    delta_bc/delta_c)), so between a finite-temperature run and a cold (barotropic) run with the same seed the relative
    modes differ by an extra F_ft/F_cold = (1 + f_b r_cold)/(1 + f_b r_ft), r = delta_bc/delta_c."""
    return (1 + FB * per_mode(K, r["lnk_c"], r["bc_c"])) / (1 + FB * genetic_curve(K, r, "bc"))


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
    with np.errstate(divide="ignore", invalid="ignore"):
        expect = genetic_curve(K, r, "bc") / per_mode(K, r["lnk_c"], r["bc_c"]) * normalisation_ratio(K, r)
    dev = binned_median(K, q / expect - 1, edges, sel)
    meas = binned_median(K, q, edges, sel)
    e = np.nanmax(np.abs(dev))
    report("ft01 delta_bc(ft)/delta_bc(cold) per mode = table ratio", e < 1e-3,
           f"max dev {e:.1e}; ratio {meas[0]:.4f} at k={kc[0]:.0f} ... {meas[-1]:.4f} at k={kc[-1]:.0f} h/Mpc")

    # theta_bc: v_bc x-component, modes with k_x != 0
    vf, vc = lattice(vbc[:, 0], n), lattice(cold[g]["Velocities"][:, 0] - cold[c]["Velocities"][:, 0], n)
    q = np.real(vf / np.where(vc == 0, 1, vc))
    expect = genetic_curve(K, r, "th") / per_mode(K, r["lnk_c"], r["th_c"]) * normalisation_ratio(K, r)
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

    # regression against the reference binary (no new commands: output unchanged apart from the u fix)
    for name in ("off",):
        p = os.path.join(HERE, "regress_orig", name + ".hdf5")
        if not os.path.exists(p):
            report(f"ft01 {name} byte-identical to the pre-port binary", False, "regress_orig output missing")
            continue
        o = load(p)
        new = off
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
        # genetIC puts the relative modes on its back-scaled delta_m normalisation (factor F ~ 1/1.018); monofonIC's
        # ICs carry the true amplitude at z_IC, so they are compared with genetIC divided by F^2
        f2 = ft_factor(K, r) ** 2
        lin_bc = shell_mean(Pc_mode * genetic_curve(K, r, "bc") ** 2 * f2, K, edges2, n)
        lin_T = shell_mean(Pc_mode * genetic_curve(K, r, "T") ** 2 * f2, K, edges2, n)
        f2_shell = shell_mean(f2, K, edges2, n)
        print("      k [h/Mpc]      " + " ".join(f"{x:7.0f}" for x in kc2))
        for lab, arr in (("P_bc genetIC/linear", Pg_bc / lin_bc), ("P_bc monofonIC/linear", Pm_bc * f2_shell / lin_bc),
                         ("P_T  genetIC/linear", Pg_T / lin_T), ("P_T  monofonIC/linear", Pm_T * f2_shell / lin_T)):
            print(f"      {lab:22s}" + " ".join(f"{x:7.3f}" for x in arr))
        hi = kc2 > 50
        e1 = np.max(np.abs(Pg_bc[hi] / lin_bc[hi] - 1))
        e2 = np.max(np.abs(Pg_T[hi] / lin_T[hi] - 1))
        e3 = np.max(np.abs(Pg_bc[hi] / f2_shell[hi] / Pm_bc[hi] - 1))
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
    has_ic_tempb = os.path.isfile(os.path.join(d, "ft_grafic.grafic_64", "ic_tempb"))
    has_temp_meta = os.path.isfile(os.path.join(d, "ft_grafic.grafic_temperature.txt"))
    report("ft01 grafic writes ic_tempb and temperature metadata file",
           has_ic_tempb and has_temp_meta and "wrote ic_tempb" in log)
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
    with np.errstate(divide="ignore", invalid="ignore"):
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
              "error_vel_off": "needs streaming_velocity on",
              "error_stream_no_ft": "require the finite_temperature command",
              "error_stream_both": "Cannot combine streaming_patch_sigma and streaming_patch_kms",
              "error_stream_neg_sigma": "streaming_patch_sigma must be finite and non-negative",
              "error_stream_neg_kms": "streaming_patch_kms must be finite and non-negative",
              "error_stream_zero_dir": "streaming_patch_direction must be a non-zero finite vector",
              "error_stream_dir_only": "streaming_patch_direction requires streaming_patch_sigma or streaming_patch_kms",
              "error_stream_v1_input": "version-2 finite-temperature CAMB input with vbc_rms"}
    for name, msg in expect.items():
        st = open(os.path.join(d, name + ".status")).read().strip()
        log = open(os.path.join(d, name + ".log"), errors="replace").read()
        report(f"ft04 {name} fails with an explanation", st != "0" and msg in log, f"exit {st}")


def kgrid_3d_adv(n, box, direction):
    """Return KX, KY, KZ, K and advection cosine MU matching genetIC's Nyquist convention."""
    idx = np.fft.fftfreq(n, d=1.0 / n)
    iz = np.arange(n // 2 + 1, dtype=float)
    kmin = 2 * np.pi / box
    IX, IY, IZ = np.meshgrid(idx, idx, iz, indexing="ij")
    KX, KY, KZ = IX * kmin, IY * kmin, IZ * kmin
    K = np.sqrt(KX**2 + KY**2 + KZ**2)
    nyq = n // 2 if (n % 2 == 0) else -1
    KXA = np.where(np.abs(IX) == nyq, 0.0, KX)
    KYA = np.where(np.abs(IY) == nyq, 0.0, KY)
    KZA = np.where(np.abs(IZ) == nyq, 0.0, KZ)
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    MU = np.where(K > 0, (KXA * d[0] + KYA * d[1] + KZA * d[2]) / np.where(K > 0, K, 1.0), 0.0)
    return KX, KY, KZ, K, np.clip(MU, -1.0, 1.0), (IX, IY, IZ), nyq


def solve_shells_python(vbc_kms, r, k_shells, mu_abs_list):
    """Cheap Python-reference evaluation at a handful of (|k|, |mu|) shells via 4-node cubic Lagrange in ln k."""
    import prototype_solver as ps
    hdr, sec = ps.read(os.path.join(HERE, "ft_camb_z99.txt"))
    md_k = sec["modes"][:, 0] / H
    lnk_all = np.log(md_k)
    idx_set = set()
    for ks in k_shells:
        pos = int(np.searchsorted(lnk_all, np.log(ks)))
        i0 = max(0, min(len(md_k) - 4, pos - 2))
        for q in range(4):
            idx_set.add(i0 + q)
    idx_sorted = sorted(idx_set)
    ks_nodes = md_k[idx_sorted]
    st = ps.solve_streaming(hdr, sec, ks_nodes, mu_abs_list, vbc_kms, max_workers=8)
    lnk_nodes = np.log(st["k_hMpc"])

    def lagrange4_lnk(lk, vec):
        pos = int(np.searchsorted(lnk_nodes, lk))
        i0 = max(0, min(len(lnk_nodes) - 4, pos - 2))
        xs = lnk_nodes[i0:i0 + 4]
        ys = vec[i0:i0 + 4]
        val = 0.0 + 0.0j
        for a in range(4):
            w = 1.0
            for b in range(4):
                if b != a:
                    w *= (lk - xs[b]) / (xs[a] - xs[b])
            val += w * ys[a]
        return val

    def eval_point(kv, muv):
        lk = float(np.log(kv))
        amu = abs(float(muv))
        imu = int(np.argmin(np.abs(np.asarray(mu_abs_list) - amu)))
        assert abs(mu_abs_list[imu] - amu) < 1e-12
        cbc = lagrange4_lnk(lk, st["corr_bc"][:, imu])
        cth = lagrange4_lnk(lk, st["corr_theta"][:, imu])
        rT = lagrange4_lnk(lk, st["ratio_T"][:, imu])
        rm = lagrange4_lnk(lk, st["ratio_m"][:, imu])
        rthm = lagrange4_lnk(lk, st["ratio_theta_m"][:, imu])
        if muv < 0:
            cbc, cth, rT = np.conj(cbc), np.conj(cth), np.conj(rT)
            rm, rthm = np.conj(rm), np.conj(rthm)
        bc_tot = float(per_mode(np.array([kv]), r["lnk_c"], r["bc_c"])[0]) + cbc
        th_tot = float(per_mode(np.array([kv]), r["lnk_c"], r["th_c"])[0]) + cth
        return bc_tot, th_tot, rT, rm, rthm

    return eval_point, len(ks_nodes) * len(mu_abs_list)


def check_ft06(r):
    """Coherent patch baryon-CDM streaming checks."""
    d = os.path.join(HERE, "ft06_streaming")
    ft_base = load(os.path.join(HERE, "ft01_single", "ft.hdf5"))
    off_base = load(os.path.join(HERE, "ft01_single", "off.hdf5"))
    g, c = "PartType0", "PartType1"

    # 1. V_bc = 0 bit-identical to no streaming
    for v0_name in ("v0_sigma", "v0_kms"):
        v0 = load(os.path.join(d, v0_name + ".hdf5"))
        same = all(np.array_equal(v0[pt][q], ft_base[pt][q]) for pt in ft_base for q in ft_base[pt])
        same_tab = filecmp.cmp(os.path.join(d, v0_name + "_finite_temperature.dat"),
                               os.path.join(HERE, "ft01_single", "ft_finite_temperature.dat"), shallow=False)
        report(f"ft06 {v0_name}: V_bc = 0 bit-identical to no streaming (particles + table)", same and same_tab)

    # 2. 64^3 2-sigma streaming along +x
    st2 = load(os.path.join(d, "stream_2sig_x.hdf5"))
    with open(os.path.join(d, "stream_2sig_x_finite_temperature.dat")) as fh:
        vbc_2sig = float("".join(l for l in fh if l.startswith("#")).split("V_bc(z_start) = ")[1].split()[0])
    n64, box = 64, 1.0
    u0 = 1.5 * r["Tb"] * KB / (MP * r["mu"])

    pos_paired = np.array_equal(st2[g]["Coordinates"], st2[c]["Coordinates"])
    pos_shifted = not np.array_equal(st2[g]["Coordinates"], off_base[g]["Coordinates"])
    report("ft06 2-sigma +x: gas and CDM share streaming-corrected total-matter displacements",
           pos_paired and pos_shifted)

    mg, md = st2[g]["Masses"], st2[c]["Masses"]
    all_real_pos = (np.all(np.isfinite(mg)) and np.all(np.isfinite(md)) and
                    np.all(np.isfinite(st2[g]["Velocities"])) and np.all(np.isfinite(st2[g]["InternalEnergy"])) and
                    mg.min() > 0 and md.min() > 0)
    dmass = abs((mg.sum() + md.sum()) / (off_base[g]["Masses"].sum() + off_base[c]["Masses"].sum()) - 1)
    report("ft06 2-sigma +x: real-space fields finite/real, all masses positive, total mass conserved",
           all_real_pos and dmass < 1e-6, f"min(m_g)/<m_g> = {mg.min() / mg.mean():.3f}, dM/M = {dmass:.1e}")

    # Uniform bulk velocity offsets (+f_c V_bc gas, -f_b V_bc CDM in peculiar km/s; internal units / sqrt(a))
    dv_g = (st2[g]["Velocities"] - off_base[g]["Velocities"]).mean(axis=0) * np.sqrt(A)
    dv_c = (st2[c]["Velocities"] - off_base[c]["Velocities"]).mean(axis=0) * np.sqrt(A)
    v_vec_expect = np.array([vbc_2sig, 0.0, 0.0])
    off_err = max(np.max(np.abs(dv_g - FC * v_vec_expect)), np.max(np.abs(dv_c + FB * v_vec_expect)))
    report("ft06 2-sigma +x: uniform CoM bulk velocity offsets (+f_c V_bc gas, -f_b V_bc CDM)",
           off_err < 1e-4, f"dv_gas={dv_g[0]:+.4f} km/s, dv_cdm={dv_c[0]:+.4f} km/s, max err {off_err:.1e}")

    # First-order momentum conservation (pair CoM velocity has zero box mean; global momentum matches analytic 2nd order)
    v_com_st = FB * st2[g]["Velocities"] + FC * st2[c]["Velocities"]
    v_com_mean_err = np.max(np.abs(v_com_st.mean(axis=0))) * np.sqrt(A)
    p_tot_st = (mg[:, None] * st2[g]["Velocities"] + md[:, None] * st2[c]["Velocities"]).sum(axis=0)
    dbc_st = (mg / off_base[g]["Masses"] - 1) / FC
    vbc_fluct = (st2[g]["Velocities"] - st2[c]["Velocities"]) - (v_vec_expect / np.sqrt(A))
    m_pair = off_base[g]["Masses"][0] + off_base[c]["Masses"][0]
    p_com_st = m_pair * v_com_st.sum(axis=0)
    p2_analytic = (m_pair * FB * FC * dbc_st[:, None] * (vbc_fluct + v_vec_expect / np.sqrt(A))).sum(axis=0)
    p1_scale = np.abs(off_base[g]["Masses"][:, None] * FC * (st2[g]["Velocities"] - st2[c]["Velocities"])).sum()
    p_err_2nd = np.max(np.abs((p_tot_st - p_com_st) - p2_analytic)) / p1_scale
    report("ft06 2-sigma +x: pair CoM velocity zero-mean and total momentum conserved to first order",
           v_com_mean_err < 2e-5 and p_err_2nd < 1e-5,
           f"|<f_b v_g + f_c v_c>|*sqrt(a) = {v_com_mean_err:.1e} km/s, 2nd-order residual match {p_err_2nd:.1e}")

    # Fourier mode checks on 64^3: mu = 0 plane equals no-streaming; per-mode (k, mu) matches Python solver
    KX, KY, KZ, K, MU, (IX, IY, IZ), nyq64 = kgrid_3d_adv(n64, box, (1.0, 0.0, 0.0))
    dbc_0 = (ft_base[g]["Masses"] / off_base[g]["Masses"] - 1) / FC
    dT_0 = ft_base[g]["InternalEnergy"] / u0 - 1
    vbc_0 = ft_base[g]["Velocities"] - ft_base[c]["Velocities"]
    dT_st = st2[g]["InternalEnergy"] / u0 - 1

    # Unwrapped Lagrangian displacements Psi = wrap(Coordinates - q_centroid) and CoM velocities v_m
    disp_0 = (off_base[g]["Coordinates"] - off_base[g]["Coordinates"].mean(0))  # wait: use wrapped difference vs lattice!
    c1d_64 = (np.arange(n64) + 0.5) * (box / n64)
    Q64 = np.stack(np.meshgrid(c1d_64, c1d_64, c1d_64, indexing="ij"), axis=-1).reshape(-1, 3)
    psi_0 = (off_base[g]["Coordinates"] - Q64 + 0.5 * box) % box - 0.5 * box
    psi_st = (st2[g]["Coordinates"] - Q64 + 0.5 * box) % box - 0.5 * box
    vm_0 = off_base[g]["Velocities"]

    F_dbc0, F_dbc = lattice(dbc_0, n64), lattice(dbc_st, n64)
    F_dT0, F_dT = lattice(dT_0, n64), lattice(dT_st, n64)
    F_vx0, F_vx = lattice(vbc_0[:, 0], n64), lattice(vbc_fluct[:, 0], n64)
    F_vy0, F_vy = lattice(vbc_0[:, 1], n64), lattice(vbc_fluct[:, 1], n64)
    F_psi0 = [lattice(psi_0[:, q], n64) for q in range(3)]
    F_psi = [lattice(psi_st[:, q], n64) for q in range(3)]
    F_vm0 = [lattice(vm_0[:, q], n64) for q in range(3)]
    F_vm = [lattice(v_com_st[:, q], n64) for q in range(3)]

    mu0_mask = (K > 0) & (MU == 0.0)
    e_mu0_bc = np.max(np.abs(F_dbc[mu0_mask] - F_dbc0[mu0_mask])) / np.sqrt(np.mean(np.abs(F_dbc0[mu0_mask])**2))
    e_mu0_T = np.max(np.abs(F_dT[mu0_mask] - F_dT0[mu0_mask])) / np.sqrt(np.mean(np.abs(F_dT0[mu0_mask])**2))
    e_mu0_vy = np.max(np.abs(F_vy[mu0_mask] - F_vy0[mu0_mask])) / np.sqrt(np.mean(np.abs(F_vy0[mu0_mask])**2))
    e_mu0_psi = max(np.max(np.abs(F_psi[q][mu0_mask] - F_psi0[q][mu0_mask])) for q in range(3)) / np.sqrt(
        sum(np.mean(np.abs(F_psi0[q][mu0_mask])**2) for q in range(3)))
    e_mu0_vm = max(np.max(np.abs(F_vm[q][mu0_mask] - F_vm0[q][mu0_mask])) for q in range(3)) / np.sqrt(
        sum(np.mean(np.abs(F_vm0[q][mu0_mask])**2) for q in range(3)))
    report("ft06 2-sigma +x: mu = 0 Fourier modes equal no-streaming (delta_bc, delta_T, v_bc, Psi_m, v_m)",
           max(e_mu0_bc, e_mu0_T, e_mu0_vy, e_mu0_psi, e_mu0_vm) < 2e-5,
           f"max |diff|/rms on {int(mu0_mask.sum())} modes: dbc {e_mu0_bc:.1e}, dT {e_mu0_T:.1e}, vy {e_mu0_vy:.1e}, psi {e_mu0_psi:.1e}, vm {e_mu0_vm:.1e}")

    T0_bc = genetic_curve(K, r, "bc")
    W_tc = np.where((K > 0) & (np.abs(T0_bc) > 1e-8), F_dbc0 / np.where(np.abs(T0_bc) > 1e-8, T0_bc, 1.0), 0.0)
    KXA = np.where(np.abs(IX) == nyq64, 0.0, KX)
    KYA = np.where(np.abs(IY) == nyq64, 0.0, KY)
    F_vz = lattice(vbc_fluct[:, 2], n64)
    KZA = np.where(np.abs(IZ) == nyq64, 0.0, KZ)

    # Check ALL |mu| = 1 modes ((ix, 0, 0), ix != 0) directly against C++ streaming table [mu=1] columns
    fst_tab = np.loadtxt(os.path.join(d, "stream_2sig_x_finite_temperature.dat"))
    lnk_tab = np.log(fst_tab[:, 0])
    mu1_mask = (K > 0) & (np.abs(np.abs(MU) - 1.0) < 1e-12)
    bc_mu1 = per_mode(K, r["lnk_c"], r["bc_c"]) + per_mode(K, lnk_tab, fst_tab[:, 12]) + 1j * np.sign(MU) * per_mode(K, lnk_tab, fst_tab[:, 13])
    th_mu1 = per_mode(K, r["lnk_c"], r["th_c"]) + per_mode(K, lnk_tab, fst_tab[:, 14]) + 1j * np.sign(MU) * per_mode(K, lnk_tab, fst_tab[:, 15])
    T_mu1 = per_mode(K, lnk_tab, fst_tab[:, 10]) + 1j * np.sign(MU) * per_mode(K, lnk_tab, fst_tab[:, 11])
    Rm_mu1 = per_mode(K, lnk_tab, fst_tab[:, 16]) + 1j * np.sign(MU) * per_mode(K, lnk_tab, fst_tab[:, 17])
    Rthm_mu1 = per_mode(K, lnk_tab, fst_tab[:, 18]) + 1j * np.sign(MU) * per_mode(K, lnk_tab, fst_tab[:, 19])
    vx_mu1 = -1j * KXA / np.where(K > 0, K**2 * np.sqrt(A), 1.0) * W_tc * th_mu1
    rms_bc64 = np.sqrt(np.mean(np.abs(F_dbc[K > 0])**2))
    rms_T64 = np.sqrt(np.mean(np.abs(F_dT[K > 0])**2))
    rms_v64 = np.sqrt(np.mean(np.abs(F_vx[K > 0])**2 + np.abs(F_vy[K > 0])**2 + np.abs(F_vz[K > 0])**2))
    rms_psi64 = np.sqrt(sum(np.mean(np.abs(F_psi0[q][K > 0])**2) for q in range(3)))
    rms_vm64 = np.sqrt(sum(np.mean(np.abs(F_vm0[q][K > 0])**2) for q in range(3)))
    e_mu1 = max(np.max(np.abs(F_dbc[mu1_mask] - (W_tc * bc_mu1)[mu1_mask])) / rms_bc64,
                np.max(np.abs(F_dT[mu1_mask] - (W_tc * T_mu1)[mu1_mask])) / rms_T64,
                np.max(np.abs(F_vx[mu1_mask] - vx_mu1[mu1_mask])) / rms_v64,
                np.max(np.abs(F_psi[0][mu1_mask] - (F_psi0[0] * Rm_mu1)[mu1_mask])) / rms_psi64,
                np.max(np.abs(F_vm[0][mu1_mask] - (F_vm0[0] * Rthm_mu1)[mu1_mask])) / rms_vm64)

    # Check 30 oblique 3D modes (both +mu and -mu, mu = +-2/7, +-3/7, +-6/7 across 5 shells k = 44..220 h/Mpc,
    # using 2^2 + 3^2 + 6^2 = 7^2 so all 3 components have distinct magnitudes and nonzero white noise) vs Python solver
    kf64 = 2.0 * np.pi / box
    k_shells_64 = [7.0 * m * kf64 for m in (1, 2, 3, 4, 5)]
    mu_list_64 = [2.0 / 7.0, 3.0 / 7.0, 6.0 / 7.0]
    eval_py64, n_solves_64 = solve_shells_python(vbc_2sig, r, k_shells_64, mu_list_64)
    err_bc_64 = err_T_64 = err_v_64 = err_psi_64 = err_vm_64 = 0.0
    n_checked_64 = 0
    for m_sh in (1, 2, 3, 4, 5):
        for base_ijk in ((2, 3, 6), (-2, 3, 6), (3, 6, 2), (-3, 6, 2), (6, 2, 3), (-6, 2, 3)):
            ix_m = (base_ijk[0] * m_sh) % n64
            iy_m = (base_ijk[1] * m_sh) % n64
            iz_m = base_ijk[2] * m_sh
            kv = float(K[ix_m, iy_m, iz_m])
            muv = float(MU[ix_m, iy_m, iz_m])
            w_m = complex(W_tc[ix_m, iy_m, iz_m])
            assert abs(w_m) > 0.0
            bc_p, th_p, rT_p, rm_p, rthm_p = eval_py64(kv, muv)
            err_bc_64 = max(err_bc_64, abs(F_dbc[ix_m, iy_m, iz_m] - w_m * bc_p) / rms_bc64)
            err_T_64 = max(err_T_64, abs(F_dT[ix_m, iy_m, iz_m] - w_m * rT_p) / rms_T64)
            for q, (Fv_c, KA_c) in enumerate(((F_vx, KXA), (F_vy, KYA), (F_vz, KZA))):
                vp = -1j * KA_c[ix_m, iy_m, iz_m] / (kv**2 * np.sqrt(A)) * w_m * th_p
                err_v_64 = max(err_v_64, abs(Fv_c[ix_m, iy_m, iz_m] - vp) / rms_v64)
                err_psi_64 = max(err_psi_64, abs(F_psi[q][ix_m, iy_m, iz_m] - F_psi0[q][ix_m, iy_m, iz_m] * rm_p) / rms_psi64)
                err_vm_64 = max(err_vm_64, abs(F_vm[q][ix_m, iy_m, iz_m] - F_vm0[q][ix_m, iy_m, iz_m] * rthm_p) / rms_vm64)
            n_checked_64 += 1
    report("ft06 2-sigma +x: per-mode (k, mu) exactness of delta_bc, v_bc, delta_T, Psi_m(R_m), v_m(R_theta_m)",
           e_mu1 < 2e-4 and max(err_bc_64, err_T_64, err_v_64, err_psi_64, err_vm_64) < 5e-4,
           f"|mu|=1 err {e_mu1:.1e}; {n_checked_64} oblique modes: dbc {err_bc_64:.1e}, vbc {err_v_64:.1e}, dT {err_T_64:.1e}, psi {err_psi_64:.1e}, vm {err_vm_64:.1e}")

    # Physical streaming signature: downwind phase rotation (Im(S(k,mu>0)/S_0(k)) > 0 because delta_b - delta_c ~ (e^{-ik dx_b} - 1) - (e^{+ik dx_c} - 1), wait: check complex ratio T(k, mu>0) / T(k, 0))
    band = (K >= 80.0) & (K <= 220.0) & (np.abs(F_dbc0) > 0.2 * np.sqrt(np.mean(np.abs(F_dbc0[(K >= 80) & (K <= 220)])**2)))
    par_mask = band & (np.abs(MU) > 0.8)
    perp_mask = band & (np.abs(MU) < 0.2)
    ratio_par = np.median(np.abs(F_dbc[par_mask] / F_dbc0[par_mask]))
    ratio_perp = np.median(np.abs(F_dbc[perp_mask] / F_dbc0[perp_mask]))
    phase_pos = np.median(np.angle(F_dbc[band & (MU > 0.7)] / F_dbc0[band & (MU > 0.7)]))
    phase_neg = np.median(np.angle(F_dbc[band & (MU < -0.7)] / F_dbc0[band & (MU < -0.7)]))
    report("ft06 2-sigma +x: anisotropic amplitude change and opposite phase shift for +mu vs -mu",
           abs(ratio_par - ratio_perp) > 0.05 and abs(phase_pos + phase_neg) < 1e-2 and abs(phase_pos) > 0.1,
           f"|S/S0|(|mu|>0.8)={ratio_par:.3f} vs (|mu|<0.2)={ratio_perp:.3f}; phase(+mu)={phase_pos:+.3f}, phase(-mu)={phase_neg:+.3f} rad")

    # 3. Non-axisymmetric 3D streaming (9.0 km/s along (1, 2, -1) on 32^3) + conjugate symmetry
    no32 = load(os.path.join(d, "nostream_32.hdf5"))
    st32 = load(os.path.join(d, "stream_3d_kms.hdf5"))
    n32 = 32
    dir3 = np.array([1.0, 2.0, -1.0]) / np.sqrt(6.0)
    v3_expect = 9.0 * dir3
    dv3_rel = (st32[g]["Velocities"] - st32[c]["Velocities"]).mean(axis=0) * np.sqrt(A)
    e_v3 = np.max(np.abs(dv3_rel - v3_expect))
    report("ft06 3D 9 km/s (1,2,-1): 3D vector relative bulk velocity matches V_bc",
           e_v3 < 1e-4, f"<v_g - v_c>*sqrt(a) = ({dv3_rel[0]:.4f}, {dv3_rel[1]:.4f}, {dv3_rel[2]:.4f}) km/s, err {e_v3:.1e}")

    dbc32_0 = (no32[g]["Masses"] / no32[g]["Masses"].mean() - 1) / FC
    dbc32_s = (st32[g]["Masses"] / no32[g]["Masses"].mean() - 1) / FC
    dT32_0 = no32[g]["InternalEnergy"] / u0 - 1
    dT32_s = st32[g]["InternalEnergy"] / u0 - 1
    vbc32_s = (st32[g]["Velocities"] - st32[c]["Velocities"]) - (v3_expect / np.sqrt(A))

    # Full complex 3D FFT of real-space fields to test Hermitian conjugate symmetry F(-k mod N) = conj(F(k))
    # AND explicit S(k, -mu) = conj(S(k, +mu)) on full 3D wavevectors
    full_F = np.fft.fftn(dbc32_s.reshape(n32, n32, n32))
    idx_neg = (-np.arange(n32)) % n32
    herm_err = np.max(np.abs(full_F[np.ix_(idx_neg, idx_neg, idx_neg)] - np.conj(full_F))) / np.max(np.abs(full_F))
    full_F0 = np.fft.fftn(dbc32_0.reshape(n32, n32, n32))
    nz_m = np.abs(full_F0) > 1e-3 * np.max(np.abs(full_F0))
    ratio_full = np.where(nz_m, full_F / np.where(nz_m, full_F0, 1.0), 1.0 + 0j)
    conj_transfer_err = np.max(np.abs(ratio_full[np.ix_(idx_neg, idx_neg, idx_neg)][nz_m] - np.conj(ratio_full[nz_m])))
    report("ft06 3D 9 km/s (1,2,-1): Hermitian symmetry and S(k, -mu) = conj(S(k, +mu))",
           herm_err < 1e-13 and conj_transfer_err < 1e-5,
           f"Hermitian err {herm_err:.1e}, transfer conj err {conj_transfer_err:.1e}")

    KX3, KY3, KZ3, K3, MU3, (IX3, IY3, IZ3), nyq32 = kgrid_3d_adv(n32, box, dir3)
    F3_dbc0, F3_dbc = lattice(dbc32_0, n32), lattice(dbc32_s, n32)
    F3_dT0, F3_dT = lattice(dT32_0, n32), lattice(dT32_s, n32)
    mu0_3d = (K3 > 0) & (np.abs(MU3) < 1e-14)
    e_mu0_3d = max(np.max(np.abs(F3_dbc[mu0_3d] - F3_dbc0[mu0_3d])) / np.sqrt(np.mean(np.abs(F3_dbc0[mu0_3d])**2)),
                   np.max(np.abs(F3_dT[mu0_3d] - F3_dT0[mu0_3d])) / np.sqrt(np.mean(np.abs(F3_dT0[mu0_3d])**2)))
    report("ft06 3D 9 km/s (1,2,-1): oblique mu = 0 modes (kx + 2 ky - kz = 0) equal no-streaming",
           e_mu0_3d < 2e-5, f"checked {int(mu0_3d.sum())} oblique modes, max |diff|/rms = {e_mu0_3d:.1e}")

    T0_32 = genetic_curve(K3, r, "bc")
    W3 = np.where((K3 > 0) & (np.abs(T0_32) > 1e-8), F3_dbc0 / np.where(np.abs(T0_32) > 1e-8, T0_32, 1.0), 0.0)
    act3 = K3 > 0
    K3A = [np.where(np.abs(IX3) == nyq32, 0.0, KX3),
           np.where(np.abs(IY3) == nyq32, 0.0, KY3),
           np.where(np.abs(IZ3) == nyq32, 0.0, KZ3)]
    Fv3_meas = [lattice(vbc32_s[:, q], n32) for q in range(3)]
    rms_bc32 = np.sqrt(np.mean(np.abs(F3_dbc[act3])**2))
    rms_T32 = np.sqrt(np.mean(np.abs(F3_dT[act3])**2))
    v3_rms = np.sqrt(sum(np.mean(np.abs(Fv3_meas[q][act3])**2) for q in range(3)))

    # Check 8 oblique 3D modes along 2 rays ((1,3,2)*m with mu=+5/sqrt(84) and (-3,-2,1)*m with mu=-8/sqrt(84), m=1..4)
    kf32 = 2.0 * np.pi / box
    k_shells_32 = [np.sqrt(14.0) * m * kf32 for m in (1, 2, 3, 4)]
    mu_list_32 = [5.0 / np.sqrt(84.0), 8.0 / np.sqrt(84.0)]
    eval_py32, n_solves_32 = solve_shells_python(9.0, r, k_shells_32, mu_list_32)
    e3_bc = e3_T = e3_v = 0.0
    for m_sh in (1, 2, 3, 4):
        for base_ijk in ((1, 3, 2), (-3, -2, 1)):
            ix_m = (base_ijk[0] * m_sh) % n32
            iy_m = (base_ijk[1] * m_sh) % n32
            iz_m = base_ijk[2] * m_sh
            kv = float(K3[ix_m, iy_m, iz_m])
            muv = float(MU3[ix_m, iy_m, iz_m])
            w_m = complex(W3[ix_m, iy_m, iz_m])
            assert abs(w_m) > 0.0
            bc_p, th_p, rT_p, _, _ = eval_py32(kv, muv)
            e3_bc = max(e3_bc, abs(F3_dbc[ix_m, iy_m, iz_m] - w_m * bc_p) / rms_bc32)
            e3_T = max(e3_T, abs(F3_dT[ix_m, iy_m, iz_m] - w_m * rT_p) / rms_T32)
            for q in range(3):
                vp = -1j * K3A[q][ix_m, iy_m, iz_m] / (kv**2 * np.sqrt(A)) * w_m * th_p
                e3_v = max(e3_v, abs(Fv3_meas[q][ix_m, iy_m, iz_m] - vp) / v3_rms)
    report("ft06 3D 9 km/s (1,2,-1): per-mode 3D (k, mu) exactness of delta_bc, (vx,vy,vz), delta_T",
           max(e3_bc, e3_T, e3_v) < 5e-4,
           f"8 oblique +/-mu modes ({n_solves_32} py solves): delta_bc {e3_bc:.1e}, v_bc {e3_v:.1e}, delta_T {e3_T:.1e}")

    # 4. Multi-level zoom consistency with coherent streaming
    z_cold = load(os.path.join(HERE, "ft02_zoom", "cold.hdf5"))
    z_ft0 = load(os.path.join(HERE, "ft02_zoom", "ft.hdf5"))
    z_st = load(os.path.join(d, "stream_zoom.hdf5"))
    z_all = load(os.path.join(d, "stream_zoom_allgas.hdf5"))
    mf, mc = z_st[c]["Masses"], z_cold[c]["Masses"]
    coarse = mc > 3.0 * mc.min()
    fine_cdm = ~coarse
    zoom_pos_ok = (np.array_equal(z_st[g]["Coordinates"], z_st[c]["Coordinates"][fine_cdm]) and
                   not np.array_equal(z_st[g]["Coordinates"], z_cold[g]["Coordinates"]) and
                   not np.array_equal(z_st[c]["Coordinates"][coarse], z_cold[c]["Coordinates"][coarse]))
    report("ft06 zoom streaming: paired zoom gas/CDM share positions and both coarse & fine levels get R_m",
           zoom_pos_ok)
    dv_coarse_bulk = np.linalg.norm((z_st[c]["Velocities"][coarse] - z_cold[c]["Velocities"][coarse]).mean(axis=0)) * np.sqrt(A)
    coarse_ok = (int(coarse.sum()) > 0 and
                 int(fine_cdm.sum()) == len(z_st[g]["Masses"]) and
                 np.array_equal(mf[coarse], mc[coarse]) and
                 dv_coarse_bulk < 0.05)
    report("ft06 zoom streaming: coarse total-matter particles have unperturbed masses and zero bulk V_bc shift",
           coarse_ok, f"N_coarse = {int(coarse.sum())}, N_fine = {int(fine_cdm.sum())}, |<dv_coarse>| = {dv_coarse_bulk:.3f} km/s")
    v_zoom_vec = vbc_2sig * dir3
    dv_zoom_rel = (z_st[g]["Velocities"].mean(axis=0) - z_st[c]["Velocities"][fine_cdm].mean(axis=0)) * np.sqrt(A)
    # Note: zoom sub-region has a tiny non-zero sample mean of fluctuating v_bc; compare difference vs z_ft0!
    dv_zoom_0 = (z_ft0[g]["Velocities"].mean(axis=0) - z_ft0[c]["Velocities"][fine_cdm].mean(axis=0)) * np.sqrt(A)
    zoom_shift = dv_zoom_rel - dv_zoom_0
    # Fluctuating v_bc changes slightly under streaming (~0.05 km/s in sub-volume), while bulk offset is 6.21 km/s
    e_zoom_bulk = np.linalg.norm(zoom_shift - v_zoom_vec) / np.linalg.norm(v_zoom_vec)
    v_com_z = FB * z_st[g]["Velocities"] + FC * z_st[c]["Velocities"][fine_cdm]
    v_com_z0 = FB * z_cold[g]["Velocities"] + FC * z_cold[c]["Velocities"][fine_cdm]
    e_z_com_shift = np.linalg.norm((v_com_z - v_com_z0).mean(axis=0)) * np.sqrt(A)
    report("ft06 zoom streaming: zoom gas/CDM carry streaming modes + bulk offsets with zero bulk shift on pair CoM",
           e_zoom_bulk < 0.03 and e_z_com_shift < 0.05 and z_st[g]["Masses"].min() > 0 and z_all[g]["Masses"].min() > 0,
           f"zoom bulk shift match {e_zoom_bulk:.2e}, |<dv_CoM>| = {e_z_com_shift:.3f} km/s, N_gas(all_levels)={len(z_all[g]['Masses'])}")


def read_grafic_field(path):
    """Read a Fortran unformatted grafic 3D float32 file; return (header_dict, array_xyz [nx, ny, nz])."""
    with open(path, "rb") as f:
        nb = struct.unpack("<i", f.read(4))[0]
        assert nb == 44, f"unexpected grafic header record size {nb}"
        nx, ny, nz, dx, xoff, yoff, zoff, astart, om, ol, h0 = struct.unpack("<3i8f", f.read(44))
        nb2 = struct.unpack("<i", f.read(4))[0]
        assert nb2 == 44
        arr = np.empty((nx, ny, nz), dtype=np.float32)
        rec_bytes = nx * ny * 4
        for iz in range(nz):
            r1 = struct.unpack("<i", f.read(4))[0]
            assert r1 == rec_bytes
            plane = np.frombuffer(f.read(rec_bytes), dtype="<f4").reshape((ny, nx))
            r2 = struct.unpack("<i", f.read(4))[0]
            assert r2 == rec_bytes
            arr[:, :, iz] = plane.T
        assert f.read(1) == b"", "trailing bytes in grafic file"
    hdr = dict(nx=nx, ny=ny, nz=nz, dx=dx, xoff=xoff, yoff=yoff, zoff=zoff, astart=astart, om=om, ol=ol, h0=h0)
    return hdr, arr


def check_ft07(r):
    """grafic ic_tempb and temperature metadata checks."""
    d = os.path.join(HERE, "ft07_grafic_temp")
    u0 = 1.5 * r["Tb"] * KB / (MP * r["mu"])

    # 1. Without finite_temperature, ic_tempb and metadata must NOT exist and existing files stay byte-identical
    for name in ("off_grafic", "cold_grafic"):
        gdir = os.path.join(d, name + ".grafic_32")
        no_temp = (not os.path.exists(os.path.join(gdir, "ic_tempb")) and
                   not os.path.exists(os.path.join(d, name + ".grafic_temperature.txt")))
        orig_dir = os.path.join(HERE, "regress_orig", name + ".grafic_32")
        same_orig = False
        if os.path.isdir(orig_dir):
            f_new, f_old = sorted(os.listdir(gdir)), sorted(os.listdir(orig_dir))
            same_orig = (f_new == f_old) and all(
                filecmp.cmp(os.path.join(gdir, fn), os.path.join(orig_dir, fn), shallow=False) for fn in f_new
            )
        if name == "off_grafic":
            report(f"ft07 {name}: no ic_tempb, byte-identical to the reference binary", no_temp and same_orig)
        else:
            report(f"ft07 {name}: no ic_tempb without finite_temperature", no_temp)

    # 2. Single-grid SPT & PPT with finite_temperature + 2-sigma streaming vs SWIFT particles
    sw = load(os.path.join(d, "ft_single_swift.hdf5"))
    dT_sw = (sw["PartType0"]["InternalEnergy"] / u0 - 1.0).reshape((32, 32, 32))
    hdr_db, arr_db = read_grafic_field(os.path.join(d, "ft_single_spt.grafic_32", "ic_deltab"))
    hdr_tb, arr_tb = read_grafic_field(os.path.join(d, "ft_single_spt.grafic_32", "ic_tempb"))
    same_ppt = filecmp.cmp(os.path.join(d, "ft_single_spt.grafic_32", "ic_tempb"),
                           os.path.join(d, "ft_single_ppt.grafic_32", "ic_tempb"), shallow=False)
    lag_diff = np.max(np.abs(arr_tb.astype(np.float64) - dT_sw))
    report("ft07 single-grid grafic: ic_tempb header matches ic_deltab, SPT == PPT, equals SWIFT gas delta_T",
           hdr_db == hdr_tb and same_ppt and lag_diff < 1e-6,
           f"max |ic_tempb - delta_T_swift| = {lag_diff:.2e}")

    # Metadata file check and bulk velocity offset check in grafic proper km/s
    meta = {}
    with open(os.path.join(d, "ft_single_spt.grafic_temperature.txt")) as fh:
        for line in fh:
            if "=" in line and not line.startswith("#"):
                k_m, v_m = line.split("=")
                meta[k_m.strip()] = float(v_m.strip())
    meta_ok = (abs(meta["T_b_K"] / r["Tb"] - 1) < 1e-9 and
               abs(meta["mu"] / r["mu"] - 1) < 1e-9 and
               abs(meta["T2_start_K"] - meta["T_b_K"] / meta["mu"]) < 1e-9 and
               meta["V_bc_kms"] > 6.0)
    report("ft07 grafic metadata file: T_b_K, mu, T2_start_K = T_b/mu, and V_bc_kms consistent", meta_ok,
           f"T_b={meta['T_b_K']:.3f} K, mu={meta['mu']:.5f}, T2_start={meta['T2_start_K']:.3f} K, V_bc={meta['V_bc_kms']:.3f} km/s")

    g32_s = os.path.join(d, "ft_single_spt.grafic_32")
    g32_p = os.path.join(d, "ft_single_ppt.grafic_32")
    vb_s = np.array([read_grafic_field(os.path.join(g32_s, f"ic_velb{ax}"))[1].astype(np.float64) for ax in "xyz"])
    vc_s = np.array([read_grafic_field(os.path.join(g32_s, f"ic_velc{ax}"))[1].astype(np.float64) for ax in "xyz"])
    vb_p = np.array([read_grafic_field(os.path.join(g32_p, f"ic_velb{ax}"))[1].astype(np.float64) for ax in "xyz"])
    vc_p = np.array([read_grafic_field(os.path.join(g32_p, f"ic_velc{ax}"))[1].astype(np.float64) for ax in "xyz"])
    v_meta = np.array([meta["V_bc_x_kms"], meta["V_bc_y_kms"], meta["V_bc_z_kms"]])
    err_gv_s = np.max(np.abs((vb_s.mean(axis=(1, 2, 3)) - vc_s.mean(axis=(1, 2, 3))) - v_meta))
    err_com_s = np.max(np.abs(FB * vb_s.mean(axis=(1, 2, 3)) + FC * vc_s.mean(axis=(1, 2, 3))))
    report("ft07 ft_single_spt: grafic proper km/s bulk velocity offsets and zero CoM mean velocity",
           err_gv_s < 1e-5 and err_com_s < 1e-5,
           f"|<v_b - v_c> - V_bc| = {err_gv_s:.1e} km/s, |f_b <v_b> + f_c <v_c>| = {err_com_s:.1e} km/s")

    # In PPT, Eulerian gas velocity v_m^PPT has a small O(delta * v_m) ~ 4e-3 km/s nonlinear volume-average residual;
    # verify cell-by-cell agreement with numpy PPT + f_c (v_bc + V_bc) and identical DM velocities to SPT
    sys.path.insert(0, os.path.join(HERE, "..", "relative_modes"))
    import ppt_reference as pr
    db_s = read_grafic_field(os.path.join(g32_s, "ic_deltab"))[1].astype(np.float64)
    dc_s = read_grafic_field(os.path.join(g32_s, "ic_deltac"))[1].astype(np.float64)
    db_p = read_grafic_field(os.path.join(g32_p, "ic_deltab"))[1].astype(np.float64)
    pos_s = np.array([read_grafic_field(os.path.join(g32_s, f"ic_posc{ax}"))[1].astype(np.float64) for ax in "xyz"])
    dm_s = FB * db_s + FC * dc_s
    dbc_s = db_s - dc_s
    vm_s = FB * vb_s + FC * vc_s
    vbc_tot_s = vb_s - vc_s  # includes fluctuating v_bc(x) + uniform V_bc
    # Velocity-to-displacement factor from mu = 0 Fourier modes (kx == 0 for +x wind, where R_theta_m == R_m == 1)
    F_vm_y = np.fft.rfftn(vm_s[1])[0]
    F_pos_y = np.fft.rfftn(pos_s[1])[0]
    vfact_32 = float(np.sum((F_vm_y * np.conj(F_pos_y)).real) / np.sum(np.abs(F_pos_y)**2))
    delta_vm_32 = vm_s - vfact_32 * pos_s  # separate [R_theta_m - R_m] total-matter velocity correction
    phi1_32 = pr.potential_from_delta(dm_s, 1.0 / 32.0)
    rho_ref, vel_ref, _ = pr.ppt(phi1_32, 1.0 + FC * dbc_s, 1.0 / 32.0)
    vb_ref = vfact_32 * vel_ref + delta_vm_32 + FC * vbc_tot_s
    err_ppt_rho = np.max(np.abs(db_p - rho_ref)) / np.sqrt(np.mean(rho_ref**2))
    err_ppt_vel = np.max(np.abs(vb_p - vb_ref)) / np.sqrt(np.mean(vb_ref**2))
    err_gv_p = np.max(np.abs((vb_p.mean(axis=(1, 2, 3)) - vc_p.mean(axis=(1, 2, 3))) - v_meta))
    report("ft07 ft_single_ppt: PPT gas density & velocity (+ f_c(v_bc + V_bc)) match numpy PPT and SPT DM",
           np.array_equal(vc_p, vc_s) and err_ppt_rho < 2e-4 and err_ppt_vel < 3e-4 and err_gv_p < 1e-2,
           f"rho err {err_ppt_rho:.1e}, vel err {err_ppt_vel:.1e}, |<v_b-v_c>-V_bc|={err_gv_p:.1e} km/s (O(delta*v))")

    # 3. 5-level centered off-center zoom grafic: ic_tempb on all 5 levels + Lagrangian match against zoom SWIFT gas
    levels = (16, 32, 64, 128, 256)
    all_lvl_ok = True
    for lv in levels:
        ldir = os.path.join(d, f"ft_zoom_alllevels.grafic_{lv}")
        tb_p, db_p = os.path.join(ldir, "ic_tempb"), os.path.join(ldir, "ic_deltab")
        if not (os.path.isfile(tb_p) and os.path.getsize(tb_p) == os.path.getsize(db_p)):
            all_lvl_ok = False
            break
        h_tb, a_tb = read_grafic_field(tb_p)
        h_db, _ = read_grafic_field(db_p)
        if h_tb != h_db or not np.all(np.isfinite(a_tb)):
            all_lvl_ok = False
            break
    report("ft07 5-level centered zoom grafic: ic_tempb present with matching header & layout on all 5 levels",
           all_lvl_ok, f"levels {levels}")

    # Match each SWIFT zoom gas particle to its exact Lagrangian cell on level 128 via displaced cell positions
    z_sw = load(os.path.join(d, "ft_zoom_swift.hdf5"))
    ldir128 = os.path.join(d, "ft_zoom_alllevels.grafic_128")
    h128, tb128 = read_grafic_field(os.path.join(ldir128, "ic_tempb"))
    _, px128 = read_grafic_field(os.path.join(ldir128, "ic_poscx"))
    _, py128 = read_grafic_field(os.path.join(ldir128, "ic_poscy"))
    _, pz128 = read_grafic_field(os.path.join(ldir128, "ic_poscz"))
    # Reconstruct displaced positions (in Mpc/h, same as SWIFT Coordinates) for all 32^3 cells of level 128:
    # header dx and offsets are in Mpc (lengthFactorHeader = 1/h), while ic_posc* are in Mpc/h!
    dx_h = h128["dx"] * H
    x0_h, y0_h, z0_h = h128["xoff"] * H, h128["yoff"] * H, h128["zoff"] * H
    c1d = (np.arange(h128["nx"]) + 0.5) * dx_h
    QX, QY, QZ = np.meshgrid(x0_h + c1d, y0_h + c1d, z0_h + c1d, indexing="ij")
    grid_pos = np.stack([(QX + px128), (QY + py128), (QZ + pz128)], axis=-1).reshape(-1, 3)
    tb_flat = tb128.reshape(-1)
    gas_pos = z_sw["PartType0"]["Coordinates"]
    gas_dT = z_sw["PartType0"]["InternalEnergy"] / u0 - 1.0
    # Account for the single constant rigid translation between grafic's base-cell-quantised center_output
    # and SWIFT's continuous center_output; verify ONE constant 3D vector aligns all 4,224 particles to < 1e-6 Mpc/h
    i_anchor = int(np.argmin(np.abs(tb_flat - gas_dT[0])))
    rigid_shift = grid_pos[i_anchor] - gas_pos[0]
    from scipy.spatial import cKDTree
    dists, idxs = cKDTree(grid_pos % 1.0).query((gas_pos + rigid_shift) % 1.0)
    zoom_dT_err = np.max(np.abs(tb_flat[idxs] - gas_dT))
    report("ft07 centered x4 zoom: ic_tempb equals SWIFT zoom gas delta_T at identical Lagrangian positions",
           np.max(dists) < 1e-6 and zoom_dT_err < 1e-6,
           f"N_gas={len(gas_dT)}, max pos mismatch {np.max(dists):.2e} Mpc/h, max |ic_tempb - delta_T| {zoom_dT_err:.2e}")


def cic_interlaced_density(pos, mass, box_l, n_dep):
    """2x-oversampled interlaced, window-deconvolved CIC mass-weighted density contrast in Fourier space."""
    kf = np.fft.fftfreq(n_dep) * 2.0 * np.pi
    kz = np.fft.rfftfreq(n_dep) * 2.0 * np.pi
    KX, KY, KZ = np.meshgrid(kf, kf, kz, indexing="ij")
    W = (np.sinc(KX / (2.0 * np.pi)) * np.sinc(KY / (2.0 * np.pi)) * np.sinc(KZ / (2.0 * np.pi))) ** 2

    def dep(shift):
        g = np.zeros(n_dep**3)
        u = np.mod(pos / box_l * n_dep + shift, n_dep)
        i0 = np.floor(u).astype(np.int64)
        d = u - i0
        i0 %= n_dep
        i1 = (i0 + 1) % n_dep
        for ix, wx in ((i0[:, 0], 1.0 - d[:, 0]), (i1[:, 0], d[:, 0])):
            for iy, wy in ((i0[:, 1], 1.0 - d[:, 1]), (i1[:, 1], d[:, 1])):
                for iz, wz in ((i0[:, 2], 1.0 - d[:, 2]), (i1[:, 2], d[:, 2])):
                    g += np.bincount((ix * n_dep + iy) * n_dep + iz, weights=mass * wx * wy * wz, minlength=n_dep**3)
        g = g.reshape(n_dep, n_dep, n_dep)
        return np.fft.rfftn(g / g.mean() - 1.0)

    d0 = dep(0.0)
    d1 = dep(0.5) * np.exp(0.5j * (KX + KY + KZ))
    dk = 0.5 * (d0 + d1) / W
    dk[0, 0, 0] = 0.0
    return dk


def cic_interlaced_eulerian_vel(pos, mass, vel_pec, box_l, n_dep):
    """Interlaced, window-deconvolved CIC Eulerian velocity u(x) = P(x) / M(x) in Fourier space."""
    vmean = vel_pec.mean(axis=0)
    dv = vel_pec - vmean
    kf = np.fft.fftfreq(n_dep) * 2.0 * np.pi
    kz = np.fft.rfftfreq(n_dep) * 2.0 * np.pi
    KX, KY, KZ = np.meshgrid(kf, kf, kz, indexing="ij")
    W = (np.sinc(KX / (2.0 * np.pi)) * np.sinc(KY / (2.0 * np.pi)) * np.sinc(KZ / (2.0 * np.pi))) ** 2
    phase = np.exp(0.5j * (KX + KY + KZ))

    def dep(shift):
        u = np.mod(pos / box_l * n_dep + shift, n_dep)
        i0 = np.floor(u).astype(np.int64)
        d = u - i0
        i0 %= n_dep
        i1 = (i0 + 1) % n_dep
        mg = np.zeros(n_dep**3)
        pg = np.zeros((3, n_dep**3))
        for ix, wx in ((i0[:, 0], 1.0 - d[:, 0]), (i1[:, 0], d[:, 0])):
            for iy, wy in ((i0[:, 1], 1.0 - d[:, 1]), (i1[:, 1], d[:, 1])):
                for iz, wz in ((i0[:, 2], 1.0 - d[:, 2]), (i1[:, 2], d[:, 2])):
                    idx = (ix * n_dep + iy) * n_dep + iz
                    wt = mass * wx * wy * wz
                    mg += np.bincount(idx, weights=wt, minlength=n_dep**3)
                    for q in range(3):
                        pg[q] += np.bincount(idx, weights=wt * dv[:, q], minlength=n_dep**3)
        ug = (pg / mg[None, :]).reshape(3, n_dep, n_dep, n_dep)
        return [np.fft.rfftn(ug[q]) for q in range(3)]

    u0, u1 = dep(0.0), dep(0.5)
    uk = [0.5 * (u0[q] + u1[q] * phase) / W for q in range(3)]
    for q in range(3):
        uk[q][0, 0, 0] = 0.0
    return uk, vmean


def measure_streaming_ics(swift_path, direction_vec, n_part=64):
    """Measure P_b/P_c, downstream cone phase, par/perp anisotropy, <v_b - v_c>, and Eulerian theta_bc cone spectrum."""
    with h5py.File(swift_path, "r") as f:
        box_l = float(np.atleast_1d(f["Header"].attrs["BoxSize"])[0])
        z_ic = float(np.atleast_1d(f["Header"].attrs["Redshift"])[0])
        a_ic = 1.0 / (1.0 + z_ic)
        pb = f["PartType0"]["Coordinates"][:].astype(np.float64)
        mb = f["PartType0"]["Masses"][:].astype(np.float64)
        vb = f["PartType0"]["Velocities"][:].astype(np.float64) * np.sqrt(a_ic)
        pc = f["PartType1"]["Coordinates"][:].astype(np.float64)
        mc = f["PartType1"]["Masses"][:].astype(np.float64)
        vc = f["PartType1"]["Velocities"][:].astype(np.float64) * np.sqrt(a_ic)

    nhat = np.asarray(direction_vec, dtype=np.float64)
    nhat = nhat / np.linalg.norm(nhat)

    # 1. Density spectra on 2x-oversampled interlaced CIC grid (n_dep = 2 * n_part)
    nd = 2 * n_part
    dc = cic_interlaced_density(pc, mc, box_l, nd)
    db = cic_interlaced_density(pb, mb, box_l, nd)
    kf = np.fft.fftfreq(nd) * nd * 2.0 * np.pi / box_l
    kz = np.fft.rfftfreq(nd) * nd * 2.0 * np.pi / box_l
    KX, KY, KZ = np.meshgrid(kf, kf, kz, indexing="ij")
    K = np.sqrt(KX**2 + KY**2 + KZ**2)
    mult = np.full(K.shape, 2.0)
    mult[:, :, 0] = 1.0
    mult[:, :, -1] = 1.0
    KPAR = KX * nhat[0] + KY * nhat[1] + KZ * nhat[2]
    MU = np.where(K > 0, KPAR / np.maximum(K, 1e-30), 0.0)

    edges = np.geomspace(2.0 * np.pi / box_l * 0.99, 0.5 * np.pi * n_part / box_l, 13)
    interior = np.ones(K.shape, dtype=bool)
    interior[:, :, 0] = False
    interior[:, :, -1] = False
    pcc, pbb = (np.abs(dc)**2) * mult, (np.abs(db)**2) * mult
    cr_raw = db * np.conj(dc)
    dens_rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (K >= lo) & (K < hi)
        par, perp = s & (np.abs(MU) > 0.75), s & (np.abs(MU) < 0.25)
        cone_pos = s & (MU > 0.75)
        cone_neg_int = s & interior & (MU < -0.75)
        if mult[s].sum() < 4 or not (cone_pos.any() or cone_neg_int.any()) or not perp.any():
            continue
        cr_cone_sum = cr_raw[cone_pos].sum() + np.conj(cr_raw[cone_neg_int]).sum()
        dens_rows.append((
            float((K[s] * mult[s]).sum() / mult[s].sum()),
            float(pbb[s].sum() / pcc[s].sum()),
            float(np.angle(cr_cone_sum)),
            float((pbb[par].sum() / mult[par].sum()) / (pbb[perp].sum() / mult[perp].sum())),
        ))

    # 2. Mean peculiar gas-CDM velocity and Eulerian theta_bc cone spectrum on n_dep = n_part
    ub_k, vmb = cic_interlaced_eulerian_vel(pb, mb, vb, box_l, n_part)
    uc_k, vmc = cic_interlaced_eulerian_vel(pc, mc, vc, box_l, n_part)
    dc64 = cic_interlaced_density(pc, mc, box_l, n_part)
    kf64 = np.fft.fftfreq(n_part) * n_part * 2.0 * np.pi / box_l
    kz64 = np.fft.rfftfreq(n_part) * n_part * 2.0 * np.pi / box_l
    KX64, KY64, KZ64 = np.meshgrid(kf64, kf64, kz64, indexing="ij")
    K64 = np.sqrt(KX64**2 + KY64**2 + KZ64**2)
    mult64 = np.full(K64.shape, 2.0)
    mult64[:, :, 0] = 1.0
    mult64[:, :, -1] = 1.0
    int64 = np.ones(K64.shape, dtype=bool)
    int64[:, :, 0] = False
    int64[:, :, -1] = False
    MU64 = np.where(K64 > 0, (KX64 * nhat[0] + KY64 * nhat[1] + KZ64 * nhat[2]) / np.maximum(K64, 1e-30), 0.0)
    th_bc = 1j * (KX64 * (ub_k[0] - uc_k[0]) + KY64 * (ub_k[1] - uc_k[1]) + KZ64 * (ub_k[2] - uc_k[2]))
    cr_th_raw = th_bc * np.conj(dc64)
    edges_th = np.geomspace(2.0 * np.pi / box_l * 0.99, 0.5 * np.pi * n_part / box_l, 9)
    th_rows = []
    for lo, hi in zip(edges_th[:-1], edges_th[1:]):
        cone = (K64 >= lo) & (K64 < hi) & (np.abs(MU64) > 0.75)
        cpos = (K64 >= lo) & (K64 < hi) & (MU64 > 0.75)
        cneg_int = (K64 >= lo) & (K64 < hi) & int64 & (MU64 < -0.75)
        if mult64[cone].sum() < 2 or not (cpos.any() or cneg_int.any()):
            continue
        km = float((K64[cone] * mult64[cone]).sum() / mult64[cone].sum())
        amp = float(np.sqrt(((np.abs(th_bc[cone])**2) * mult64[cone]).sum() / ((np.abs(dc64[cone])**2) * mult64[cone]).sum()))
        ph = float(np.angle(cr_th_raw[cpos].sum() + np.conj(cr_th_raw[cneg_int]).sum()))
        th_rows.append((km, amp, ph))

    return np.array(dens_rows), (vmb - vmc), np.array(th_rows)


def check_ft08(r):
    """End-to-end streaming acceptance test against frozen monofonIC com3_64_v2sig & streaming linear theory."""
    d = os.path.join(HERE, "ft08_streaming_accept")
    sys.path.insert(0, d)
    import streaming_linear_and_monofonic_ref as sref

    with open(os.path.join(d, "accept_2sig_x_finite_temperature.dat")) as fh:
        vbc_2sig = float("".join(l for l in fh if l.startswith("#")).split("V_bc(z_start) = ")[1].split()[0])

    lin_ratio = lambda kv: np.interp(kv, sref.KREF, sref.LIN_PBB_OVER_PCC)
    lin_phase = lambda kv: np.interp(kv, sref.LIN_K_PAR, sref.LIN_PHASE_PAR)
    lin_th_amp = lambda kv: np.interp(kv, sref.LIN_THETA_BC_K, sref.LIN_THETA_BC_AMP_PAR)
    lin_th_ph = lambda kv: np.interp(kv, sref.LIN_THETA_BC_K, sref.LIN_THETA_BC_PHASE_PAR)

    for tag, fname, dvec in (
        ("+x", os.path.join(d, "accept_2sig_x.hdf5"), (1.0, 0.0, 0.0)),
        ("oblique (1,2,-1)", os.path.join(d, "accept_2sig_oblique.hdf5"), (1.0, 2.0, -1.0)),
    ):
        dens, vmean, th_rows = measure_streaming_ics(fname, dvec, n_part=64)
        nhat = np.asarray(dvec, dtype=float) / np.linalg.norm(dvec)
        v_expect = vbc_2sig * nhat

        print(f"\n    ft08 acceptance ({tag}, 64^3, 1 Mpc/h, z=99, 2 sigma):")
        print(f"      {'k[h/Mpc]':>8} | {'Pb/Pc vs lin [%]':>16} {'monofonIC':>10} | "
              f"{'cone phase [rad] (gen / mono / lin)':>35} | {'Pb par/perp (gen / mono)':>24}")
        max_p_err_lin = 0.0
        max_p_err_hi = 0.0
        max_ph_err = 0.0
        for row in dens:
            kv, rat, ph, pp = row
            m_row = sref.MONO_DENSITY_ROWS[np.argmin(np.abs(sref.MONO_DENSITY_ROWS[:, 0] - kv))]
            dp_lin = (rat / lin_ratio(kv) - 1.0) * 100.0
            dp_mono = (m_row[1] / lin_ratio(m_row[0]) - 1.0) * 100.0
            max_p_err_lin = max(max_p_err_lin, abs(dp_lin))
            if kv >= 30.0:
                max_p_err_hi = max(max_p_err_hi, abs(dp_lin))
            lph = lin_phase(kv) if kv > 12.0 else np.nan
            if kv > 12.0:
                max_ph_err = max(max_ph_err, abs(ph - lph))
            print(f"      {kv:8.1f} | {dp_lin:+15.2f}% {dp_mono:+9.2f}% | "
                  f"{ph:+10.3f} {m_row[2]:+10.3f} {lph:+10.3f}   | {pp:10.3f} {m_row[3]:10.3f}")

        pp_hi = dens[-1, 3]
        mono_pp_hi = sref.MONO_DENSITY_ROWS[-1, 3]
        # Note: genetIC's radiation-free Heath growth integral D(99)/D(0) makes delta_m(k, 0) 1.96% smaller than CAMB's
        # z=99 delta_m (shifting P_b/P_c by -1.4% even at V_bc = 0, which must stay bit-identical); across k >= 30 h/Mpc
        # P_b/P_c is within 1.3% of full-radiation streaming linear theory, and within ~1.8% across all low-k shells.
        report(f"ft08 {tag}: P_b/P_c matches streaming linear theory across k <= k_Nyq/2",
               max_p_err_lin < 1.85 and max_p_err_hi < 1.50,
               f"max |d(Pb/Pc)| vs streaming linear {max_p_err_lin:.2f}% (k>=30 h/Mpc: {max_p_err_hi:.2f}%)")
        report(f"ft08 {tag}: par/perp gas suppression and downstream cone phase (<0.05 rad for k>12) match monofonIC/linear",
               max_ph_err < 0.05 and pp_hi < 0.50 and abs(pp_hi - mono_pp_hi) < 0.08,
               f"max |dphase|(k>12) = {max_ph_err:.3f} rad, P_b(par/perp, 90 h/Mpc) = {pp_hi:.3f} (monofonIC {mono_pp_hi:.3f})")

        # Relative velocity: mean = V_bc and Eulerian theta_bc cone spectrum vs linear & monofonIC
        v_err = np.max(np.abs(vmean - v_expect))
        # Skip lowest shell k=6.3 where discrete grid only has |mu|=1 ray rather than continuous [0.75, 1] cone
        th_hi = th_rows[th_rows[:, 0] > 12.0]
        th_amp_err_lin = np.max(np.abs(th_hi[:, 1] / lin_th_amp(th_hi[:, 0]) - 1.0)) * 100.0
        th_ph_err_lin = np.max(np.abs(th_hi[:, 2] - lin_th_ph(th_hi[:, 0])))
        print(f"      Eulerian theta_bc cone (|mu|>0.75) for {tag}: <v_b - v_c> = ({vmean[0]:+.4f}, {vmean[1]:+.4f}, {vmean[2]:+.4f}) km/s")
        for kv, amp, ph in th_rows:
            mt = sref.MONO_THETA_BC_CONE_ROWS[np.argmin(np.abs(sref.MONO_THETA_BC_CONE_ROWS[:, 0] - kv))]
            print(f"        k={kv:6.2f}: sqrt(P_thbc/P_c) gen={amp:7.2f} mono={mt[1]:7.2f} lin={lin_th_amp(kv):7.2f} | "
                  f"phase gen={ph:+6.3f} mono={mt[2]:+6.3f} lin={lin_th_ph(kv):+6.3f}")
        report(f"ft08 {tag}: mean <v_b - v_c> = V_bc and Eulerian theta_bc cone spectrum matches linear theory",
               v_err < 1e-4 and th_amp_err_lin < 5.0 and th_ph_err_lin < 0.05,
               f"|<v_b-v_c>-V_bc|={v_err:.1e} km/s, max amp dev (k>12) {th_amp_err_lin:.2f}%, max phase dev {th_ph_err_lin:.3f} rad")

    # Also verify ft06_streaming/stream_2sig_x.hdf5 (1LPT unfixed seed) passes the same end-to-end physics check
    dens_1lpt, _, _ = measure_streaming_ics(os.path.join(HERE, "ft06_streaming", "stream_2sig_x.hdf5"), (1.0, 0.0, 0.0), 64)
    err_1lpt_hi = np.max([abs(rw[1] / lin_ratio(rw[0]) - 1.0) * 100.0 for rw in dens_1lpt if rw[0] >= 30.0])
    ph_1lpt = np.max([abs(rw[2] - lin_phase(rw[0])) for rw in dens_1lpt if rw[0] > 12.0])
    report("ft08 1LPT unfixed (ft06 stream_2sig_x): P_b/P_c, cone phase, and par/perp suppression match linear theory",
           err_1lpt_hi < 1.50 and ph_1lpt < 0.05 and dens_1lpt[-1, 3] < 0.50,
           f"max |d(Pb/Pc)|(k>=30) = {err_1lpt_hi:.2f}%, max |dphase|(k>12) = {ph_1lpt:.3f} rad, par/perp(90) = {dens_1lpt[-1, 3]:.3f}")

    # Genetic modification preservation under coherent streaming
    def extract_calc_overdensity(log_path):
        vals = []
        with open(log_path) as fh:
            for ln in fh:
                if "overdensity: calculated value =" in ln:
                    vals.append(float(ln.split("=")[-1].strip()))
        return vals

    c_no = extract_calc_overdensity(os.path.join(d, "modif_nostream.log"))
    c_st = extract_calc_overdensity(os.path.join(d, "modif_stream.log"))
    m_no = load(os.path.join(d, "modif_nostream.hdf5"))
    m_st = load(os.path.join(d, "modif_stream.hdf5"))
    _, _, _, K_m, MU_m, _, _ = kgrid_3d_adv(32, 1.0, (1.0, 2.0, -1.0))
    c1d_32 = (np.arange(32) + 0.5) / 32.0
    Q32 = np.stack(np.meshgrid(c1d_32, c1d_32, c1d_32, indexing="ij"), axis=-1).reshape(-1, 3)
    psi_mno = (m_no["PartType0"]["Coordinates"] - Q32 + 0.5) % 1.0 - 0.5
    psi_mst = (m_st["PartType0"]["Coordinates"] - Q32 + 0.5) % 1.0 - 0.5
    mu0_m = (K_m > 0) & (np.abs(MU_m) < 1e-13)
    F_mno = lattice(psi_mno[:, 0], 32)
    F_mst = lattice(psi_mst[:, 0], 32)
    e_mod_mu0 = np.max(np.abs(F_mst[mu0_m] - F_mno[mu0_m])) / np.sqrt(np.mean(np.abs(F_mno[mu0_m])**2))
    report("ft08 genetic modification + coherent streaming: target constraint (0.25) and mu=0 modes preserved",
           len(c_no) >= 1 and len(c_st) >= 1 and abs(c_st[-1] - 0.25) < 1e-5 and abs(c_st[-1] - c_no[-1]) < 1e-6 and e_mod_mu0 < 2e-5,
           f"post-done overdensity: stream={c_st[-1] if c_st else np.nan:.6f}, nostream={c_no[-1] if c_no else np.nan:.6f}, mu=0 psi diff {e_mod_mu0:.1e}")


def run_timed(label, fn, *args):
    t0 = time.perf_counter()
    out = fn(*args)
    dt = time.perf_counter() - t0
    print(f"[TIMING] {label}: {dt:.2f} s", flush=True)
    return out


def main():
    t_all = time.perf_counter()
    r = run_timed("table_ratios", table_ratios)
    run_timed("check_solver", check_solver, r)
    run_timed("check_ft01", check_ft01, r)
    run_timed("check_ft02", check_ft02, r)
    run_timed("check_ft03", check_ft03, r)
    run_timed("check_ft04", check_ft04)
    run_timed("check_ft05", check_ft05, r)
    run_timed("check_ft06", check_ft06, r)
    run_timed("check_ft07", check_ft07, r)
    run_timed("check_ft08", check_ft08, r)
    n_fail = results.count(False)
    print(f"[TIMING] total: {time.perf_counter() - t_all:.2f} s", flush=True)
    print(f"\n{len(results) - n_fail} / {len(results)} checks passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
