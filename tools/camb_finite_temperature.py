#!/usr/bin/env python
"""Write the CAMB input for genetIC's first-order finite-temperature baryon-CDM modes (finite_temperature command).

genetIC solves the linear gas + CDM equations with gas pressure from the perturbed gas temperature, Compton heating
and cooling by the CMB and perturbed recombination, from the baryon drag epoch to the IC redshift. This script takes
everything that solve needs from CAMB:

  - thermal history: x_e, T_b, Thomson opacity a n_e sigma_T, baryon sound speed cs2b, H(z), z_drag;
  - barotropic baryon-CDM relative velocity dispersion sigma_vbc(z) on the photon time grid (version 2), used to
    anchor the coherent patch streaming velocity V_bc(a) at z_start;
  - for each k: delta_c, delta_b, delta_gamma (synchronous gauge) and the Newtonian velocities u = theta/(aH) of
    CDM and baryons at z_drag and z_start, and the photon delta and Newtonian velocity on a grid between them.

Optionally it also writes the CAMB transfer tables genetIC needs (`camb` at z = 0 and `camb_relative` at z_start)
from the same CAMB run.

Example (Planck 2018, ICs at z = 99):
    source /cosma/apps/durham/dc-jess1/venvs/main/bin/activate
    python camb_finite_temperature.py --h 0.6766 --Om 0.30964 --Ob 0.04897 --ns 0.9665 --As 2.105e-9 \\
        --zstart 99 --out ft_camb_z99.txt --transfer-prefix camb

then in the genetIC parameter file
    camb               camb_z0.dat
    camb_relative      camb_z99.dat 99
    finite_temperature ft_camb_z99.txt

Conventions in the output (genetIC reads these; the signs follow CAMB's transfer functions, delta > 0):
    delta_*  synchronous-gauge density contrasts per unit primordial curvature (only ratios at fixed k are used)
    u_*      Newtonian-gauge theta/(aH), dimensionless, u = -d delta / d ln a for the growing mode
             (CAMB's v_newtonian_* = -u; photon u from CAMB's v_photon = 4/3 v_gamma(synchronous))
"""
import argparse

import camb
import numpy as np

FORMAT = "genetIC finite-temperature CAMB input, version 2"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h", type=float, required=True)
    ap.add_argument("--Om", type=float, required=True, help="Omega_m (CDM + baryons; massless neutrinos only)")
    ap.add_argument("--Ob", type=float, required=True)
    ap.add_argument("--ns", type=float, required=True)
    ap.add_argument("--As", type=float, default=2.1e-9, help="only sets CAMB's normalisation; genetIC uses sigma8")
    ap.add_argument("--TCMB", type=float, default=2.7255)
    ap.add_argument("--YHe", type=float, default=0.2454)
    ap.add_argument("--Neff", type=float, default=3.046)
    ap.add_argument("--zstart", type=float, required=True, help="IC redshift (genetIC's zin)")
    ap.add_argument("--kmax", type=float, default=3000.0, help="largest k in h/Mpc (default 3000)")
    ap.add_argument("--nk-per-decade", type=int, default=40)
    ap.add_argument("--ntimes", type=int, default=512, help="photon samples between z_drag and z_start")
    ap.add_argument("--out", required=True)
    ap.add_argument("--transfer-prefix", default=None,
                    help="also write <prefix>_z0.dat and <prefix>_z<zstart>.dat (13-column CAMB format)")
    a = ap.parse_args()

    h = a.h
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=100 * h, ombh2=a.Ob * h**2, omch2=(a.Om - a.Ob) * h**2, mnu=0.0, omk=0.0, TCMB=a.TCMB,
                       YHe=a.YHe, nnu=a.Neff, num_massive_neutrinos=0)
    pars.InitPower.set_params(ns=a.ns, As=a.As)
    pars.set_matter_power(redshifts=[a.zstart, 0.0], kmax=a.kmax * h, k_per_logint=10)
    res = camb.get_results(pars)
    zdrag = res.get_derived_params()["zdrag"]
    if a.zstart >= zdrag:
        raise SystemExit("zstart must be below z_drag = %.1f" % zdrag)
    c_kms = 299792.458

    # thermal history on a ln a grid covering [ln a_drag - 0.7, ln a_start + 0.3]
    lna_d, lna_s = -np.log1p(zdrag), -np.log1p(a.zstart)
    lna_bg = np.linspace(lna_d - 0.7, min(0.0, lna_s + 0.3), 1024)
    z_bg = np.expm1(-lna_bg)
    bg = res.get_background_redshift_evolution(z_bg, ["x_e", "opacity", "T_b", "cs2b"], format="dict")
    H_Mpc = res.hubble_parameter(z_bg) / c_kms

    # wavenumbers (1/Mpc) and photon time samples
    k = np.logspace(-4, np.log10(a.kmax * h), int(round((np.log10(a.kmax * h) + 4) * a.nk_per_decade)) + 1)
    lna_t = np.linspace(lna_d, lna_s, a.ntimes)
    z_t = np.expm1(-lna_t)
    z_t[0], z_t[-1] = zdrag, a.zstart
    names = ["delta_cdm", "delta_baryon", "delta_photon", "v_newtonian_cdm", "v_newtonian_baryon", "v_photon", "H"]
    ev = res.get_redshift_evolution(k, z_t, names)  # (nk, nt, nvar)
    dc, db, dg, vnc, vnb, vg, calH = (ev[:, :, i] for i in range(len(names)))
    uc, ub = -vnc, -vnb
    ug = -vnc + (k[:, None] / calH) * 0.75 * vg
    if not np.all(np.isfinite(ev)):
        raise SystemExit("CAMB returned non-finite values")

    # Barotropic baryon-CDM relative velocity dispersion sigma_vbc(a) [peculiar km/s] on lna_t:
    # v_bc(k, a) = (u_b - u_c) * (a H / k) * c_kms per unit primordial curvature R,
    # P_R(k) = A_s * (k / k_pivot)^(n_s - 1) with CAMB's default k_pivot = 0.05 Mpc^-1.
    # Only the dimensionless time shape sigma_vbc(a) / sigma_vbc(a_start) enters the coherent-streaming ODE
    # (A_s cancels out; genetIC normalises sigma_vbc(z_start) to its own sigma8).
    PR = a.As * (k / 0.05) ** (a.ns - 1.0)
    vbc_k = (ub - uc) * (calH / k[:, None]) * c_kms
    vbc_rms = np.sqrt(np.trapezoid(PR[:, None] * vbc_k**2, np.log(k), axis=0))

    with open(a.out, "w") as f:
        f.write(f"# {FORMAT}\n# camb {camb.__version__}\n")
        f.write(f"# h = {h:.10g}\n# Omega_b = {a.Ob:.10g}\n# Omega_c = {a.Om - a.Ob:.10g}\n# T_cmb = {a.TCMB:.10g}\n"
                f"# YHe = {a.YHe:.10g}\n# N_eff = {a.Neff:.10g}\n# n_s = {a.ns:.10g}\n# z_drag = {zdrag:.10g}\n"
                f"# z_start = {a.zstart:.10g}\n")
        f.write(f"background {len(lna_bg)}\n# ln_a H[1/Mpc] T_b[K] x_e opacity[1/Mpc] cs2b[c^2]\n")
        for i in range(len(lna_bg)):
            f.write(f"{lna_bg[i]:.12e} {H_Mpc[i]:.12e} {bg['T_b'][i]:.12e} {bg['x_e'][i]:.12e} "
                    f"{bg['opacity'][i]:.12e} {bg['cs2b'][i]:.12e}\n")
        f.write(f"times {len(lna_t)}\n" + " ".join(f"{x:.12e}" for x in lna_t) + "\n")
        f.write(f"vbc_rms {len(vbc_rms)}\n# sigma_vbc[km/s] at the times above (barotropic CAMB shape)\n"
                + " ".join(f"{x:.12e}" for x in vbc_rms) + "\n")
        f.write(f"modes {len(k)}\n# k[1/Mpc] dc_drag uc_drag db_drag ub_drag dg_drag dc_start uc_start db_start "
                "ub_start\n")
        for i in range(len(k)):
            f.write(" ".join(f"{x:.12e}" for x in (k[i], dc[i, 0], uc[i, 0], db[i, 0], ub[i, 0], dg[i, 0],
                                                    dc[i, -1], uc[i, -1], db[i, -1], ub[i, -1])) + "\n")
        f.write("photons\n# per mode: delta_gamma at the times above, then u_gamma\n")
        for i in range(len(k)):
            f.write(" ".join(f"{x:.9e}" for x in dg[i]) + "\n")
            f.write(" ".join(f"{x:.9e}" for x in ug[i]) + "\n")
    print(f"wrote {a.out}: z_drag = {zdrag:.2f}, z_start = {a.zstart}, {len(k)} k from {k[0]:.1e} to {k[-1]:.1f}/Mpc, "
          f"{len(lna_t)} photon samples")

    if a.transfer_prefix:
        data = res.get_matter_transfer_data()
        tz = np.array(res.transfer_redshifts)
        for z in (a.zstart, 0.0):
            iz = int(np.argmin(abs(tz - z)))
            fname = "%s_z%s.dat" % (a.transfer_prefix, ("%g" % z))
            np.savetxt(fname, data.transfer_data[:, :, iz].T, fmt="%14.6e", comments="#",
                       header=("{:>14s}" * 13).format("k/h", "CDM", "baryon", "photon", "nu", "mass_nu", "total",
                                                      "no_nu", "total_de", "Weyl", "v_CDM", "v_b", "v_b-v_c"))
            print("wrote", fname)


if __name__ == "__main__":
    main()
