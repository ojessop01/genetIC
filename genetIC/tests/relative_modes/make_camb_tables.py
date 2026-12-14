#!/usr/bin/env python
"""Generate the CAMB transfer tables and reference spectra used by the baryon-CDM relative-mode tests.

Two cosmologies, each from its own CAMB run so that a run's tables share one normalisation:

  A (camb_rel_z*.dat):  Planck-2018-like, Om=0.3158, Ob=0.0494, h=0.6732, ns=0.966; z = 300, 150, 100, 0
  B (camb_B_z*.dat):    deliberately different, Om=0.28, Ob=0.030, h=0.70, ns=0.97;  z = 200, 50, 0

Tables are in the post-2015 13-column CAMB format
(k/h, CDM, baryon, photon, nu, mass_nu, total, no_nu, total_de, Weyl, v_CDM, v_b, v_b-v_c).

Reference spectra (camb_reference_spectra_z100.dat for A, camb_B_reference_spectra_z{50,200}.dat for B) are linear
power spectra computed from CAMB alone (its own A_s normalisation, no genetIC conventions):
    P_X(k) = (2 pi^2 / k^3) Delta_R^2(k) (k^2 T_X(k))^2,   Delta_R^2 = A_s (k / 0.05 Mpc^-1)^(n_s - 1),
with T_X the CAMB transfer column (CAMB writes X/k^2, k in 1/Mpc). The formula is validated here against CAMB's own
matter power spectrum, and the v_b-v_c column against CAMB's 'v_baryon_cdm' power spectrum.

Everything written here is committed, so the tests do not need CAMB. Re-run only to change a cosmology:
    source /cosma/apps/durham/dc-jess1/venvs/main/bin/activate
    python make_camb_tables.py
"""
import os

import camb
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
C_KMS = 299792.458

COSMOLOGIES = {
    "A": dict(prefix="camb_rel", ref_prefix="camb_reference_spectra", h=0.6732, om=0.3158, ob=0.0494, ns=0.966,
              As=2.1e-9, redshifts=[300.0, 150.0, 100.0, 0.0], reference_z=[100.0]),
    "B": dict(prefix="camb_B", ref_prefix="camb_B_reference_spectra", h=0.70, om=0.28, ob=0.030, ns=0.97,
              As=2.0e-9, redshifts=[200.0, 50.0, 0.0], reference_z=[50.0, 200.0]),
}

HEADER = ("{:>14s}" * 13).format("k/h", "CDM", "baryon", "photon", "nu", "mass_nu", "total", "no_nu",
                                 "total_de", "Weyl", "v_CDM", "v_b", "v_b-v_c")


def run(c):
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=100 * c["h"], ombh2=c["ob"] * c["h"]**2, omch2=(c["om"] - c["ob"]) * c["h"]**2,
                       mnu=0.0, omk=0.0)
    pars.InitPower.set_params(ns=c["ns"], As=c["As"])
    pars.set_matter_power(redshifts=c["redshifts"], kmax=200.0, k_per_logint=10)
    results = camb.get_results(pars)
    data = results.get_matter_transfer_data()
    tz = np.array(results.transfer_redshifts)  # CAMB orders these from high to low redshift
    for z in c["redshifts"]:
        iz = int(np.argmin(abs(tz - z)))
        table = data.transfer_data[:, :, iz].T  # (nk, 13)
        fname = os.path.join(HERE, "%s_z%d.dat" % (c["prefix"], z))
        np.savetxt(fname, table, fmt="%14.6e", header=HEADER, comments="#")
        print("wrote", fname, table.shape, "z =", tz[iz])
    for z in c["reference_z"]:
        write_reference_spectra(c, results, data, tz, z)


def write_reference_spectra(c, results, data, tz, z):
    h, ns, As = c["h"], c["ns"], c["As"]
    iz = int(np.argmin(abs(tz - z)))
    td = data.transfer_data[:, :, iz]
    k_h = td[0]
    k = k_h * h                                               # 1/Mpc
    delta2_r = As * (k / 0.05) ** (ns - 1)

    def power(column):                                        # (Mpc/h)^3, k in h/Mpc
        return 2 * np.pi**2 / k**3 * delta2_r * (k**2 * column) ** 2 * h**3

    p_m, p_c, p_b = power(td[6]), power(td[1]), power(td[2])
    p_bc = power(td[2] - td[1])
    p_vbc = power(td[12]) * C_KMS**2                          # (km/s)^2 (Mpc/h)^3; v_b - v_c column is in units of c

    # validate the formula against CAMB's own spectra
    sel = (k_h > 1e-3) & (k_h < 50)
    for var, mine in [("delta_tot", p_m), ("delta_cdm", p_c), ("delta_baryon", p_b), ("v_baryon_cdm", p_vbc / C_KMS**2)]:
        interp = results.get_matter_power_interpolator(nonlinear=False, var1=var, var2=var, hubble_units=True,
                                                       k_hunit=True)
        camb_p = interp.P(z, k_h[sel])
        err = np.max(np.abs(mine[sel] / camb_p - 1))
        print("formula vs CAMB power spectrum for %-13s at z=%g: max |ratio-1| = %.2e" % (var, z, err))
        assert err < 2e-3, "power-spectrum formula disagrees with CAMB for " + var

    sigma8 = results.get_sigma8_0()
    fname = os.path.join(HERE, "%s_z%d.dat" % (c["ref_prefix"], z))
    header = ("CAMB linear spectra at z=%g, A_s=%g, n_s=%g; CAMB sigma8(z=0)=%.6f. Rescale by (sigma8/%.6f)^2 for "
              "another sigma8.\n" % (z, As, ns, sigma8, sigma8) +
              ("{:>14s}" * 6).format("k [h/Mpc]", "P_m", "P_cdm", "P_b", "P_bc", "P_vbc[km2/s2]"))
    np.savetxt(fname, np.column_stack([k_h, p_m, p_c, p_b, p_bc, p_vbc]), fmt="%14.6e", header=header)
    print("wrote", fname, "sigma8(z=0) =", sigma8)


if __name__ == "__main__":
    for name, cosmology in COSMOLOGIES.items():
        print("== cosmology", name)
        run(cosmology)
