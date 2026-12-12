#!/usr/bin/env python
"""Generate the inputs for the finite-temperature tests with tools/camb_finite_temperature.py (one CAMB run):

    camb_ft_z0.dat, camb_ft_z99.dat   CAMB transfer tables (main table and camb_relative at z_IC)
    ft_camb_z99.txt                   CAMB input for the finite-temperature solve

for the cosmology of the tests (Planck 2018: h = 0.6766, Omega_b = 0.04897, Omega_m = 0.30964, n_s = 0.9665,
A_s = 2.105e-9, T_CMB = 2.7255 K, Y_He = 0.2454, N_eff = 3.046, massless neutrinos), ICs at z = 99.

reference_monofonic_class_z99.txt is NOT used by genetIC. It is the same first-order solve computed independently
with CLASS inputs (monofonIC finite-temperature branch, DoBaryonFiniteTemp = yes, same cosmology, z = 99), kept
only so check_finite_temperature.py can compare the two Boltzmann codes.

Everything here is committed, so the tests need no CAMB. Re-run only to change the inputs:
    source /cosma/apps/durham/dc-jess1/venvs/main/bin/activate
    python make_inputs.py
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.join(HERE, "..", "..", "..", "tools", "camb_finite_temperature.py")
subprocess.run([sys.executable, TOOL, "--h", "0.6766", "--Om", "0.30964", "--Ob", "0.04897", "--ns", "0.9665",
                "--As", "2.105e-9", "--zstart", "99", "--out", "ft_camb_z99.txt", "--transfer-prefix", "camb_ft"],
               cwd=HERE, check=True)
