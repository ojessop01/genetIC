# First-order finite-temperature baryon–CDM modes in genetIC

`finite_temperature <CAMB input>` gives genetIC's baryon–CDM relative modes the gas temperature physics at first order.
For each k, genetIC solves the linear gas + CDM equations from the baryon drag epoch (z ≈ 1060) to the IC redshift.
The solve follows the gas temperature fluctuation δ_T as a variable of its own, instead of tying it to the density by a
fixed sound speed. It includes:

- gas pressure from the perturbed temperature: k²w_b(δ_b + δ_T + w_χ δ_χ);
- Compton heating and cooling by the CMB, with the CMB photon perturbation as a source;
- photon drag;
- perturbed recombination (the free-electron fraction δ_χ).

All inputs come from CAMB. The solver is in `src/cosmology/finitetemperature.hpp`.

## Usage

1. Make the inputs with CAMB (Python `camb` package), for the same cosmology and IC redshift as the genetIC run:

   ```bash
   source /cosma/apps/durham/dc-jess1/venvs/main/bin/activate
   python tools/camb_finite_temperature.py --h 0.6766 --Om 0.30964 --Ob 0.04897 --ns 0.9665 --As 2.105e-9 \
       --zstart 99 --out ft_camb_z99.txt --transfer-prefix camb
   ```

   This takes about 30 s and writes three files:
   - `ft_camb_z99.txt`: the finite-temperature input, about 5 MB;
   - `camb_z0.dat` and `camb_z99.dat`: the usual CAMB transfer tables, from the same run.

   Options: `--TCMB`, `--YHe`, `--Neff`, `--kmax` (h/Mpc, default 3000), `--nk-per-decade` (default 40).

2. In the genetIC parameter file:

   ```
   Om 0.30964
   Ob 0.04897
   hubble 0.6766
   zin 99
   camb               camb_z0.dat
   camb_relative      camb_z99.dat 99
   finite_temperature ft_camb_z99.txt
   ```

`finite_temperature` turns on `isocurvature` and `streaming_velocity`. It must come after the cosmological parameters
and `camb`. genetIC stops with an explanation in these cases:

- the file was not written by `camb_finite_temperature.py`;
- h, Ω_b or Ω_m differ from genetIC's by more than 1e-4 (genetIC only warns about T_CMB);
- there is no `camb_relative` table at `zin`;
- the input is for another redshift;
- `relative_modes_monofonic_legacy` is on.

## What genetIC does with the solution

The solve uses the subtraction that defines the method:

```
X(z_start) = X_CAMB(z_start) + [X_finite-T − X_barotropic]
```

Both bracketed terms start from CAMB's state at z_drag and share every approximation except the gas pressure. The
barotropic one uses CAMB's sound speed c_b², and the finite-temperature one the perturbed temperature. Errors in the
shared parts cancel, so CAMB's relativistic, all-species evolution is kept everywhere, and only the temperature physics
is added.

In the ICs:

- **δ_bc and θ_bc** are CAMB's own (from `camb_relative`), plus the correction × CAMB's δ_c. Below 1 h/Mpc the
  correction is under 2e-4, and genetIC keeps CAMB's k grid there, so BAO scales are CAMB's.
- **Temperatures:** each gas particle gets T = T̄_b (1 + δ_T), with CAMB's mean T̄_b and μ at z_start. They are written
  to swift, gadgethdf and tipsy outputs.
- **Everything else** is genetIC's existing relative-mode scheme (Hahn, Rampf & Uhlemann 2021):
  - both species get the total-matter displacement, at `lpt_order` 1–3;
  - gas mass m̄(1 + f_c δ_bc) and CDM mass m̄(1 − f_b δ_bc);
  - velocities v_m ± C v_bc.
- **Diagnostic output:** the solved table is written next to the ICs as `<outname>_finite_temperature.dat`.

### Checks genetIC logs

- At k = 1–10 h/Mpc, where gas temperature does not matter, the solve must reproduce CAMB's δ_bc and θ_bc to 1% and 2%.
  For consistent inputs both log as 1.0000; genetIC stops otherwise.
- σ(v_bc) at z_IC: 3.10 km/s for Planck 2018 at z = 99.

## Size of the effect (Planck 2018, z = 99)

| k [h/Mpc] | 30 | 100 | 200 | 400 |
|---|---|---|---|---|
| δ_bc, finite-T / CAMB | 0.999 | 0.990 | 0.966 | 0.919 |
| θ_bc, finite-T / CAMB | 0.989 | 0.920 | 0.855 | 0.836 |

δ_T ≈ 0.26 δ_b on small scales; its rms is 1.9% for a 1 Mpc/h box at 64³.

## Not covered

- **Coherent streaming:** a uniform V_bc patch with direction-dependent transfer functions.
- **The total-matter field stays genetIC's usual one,** back-scaled with D(z). Over 1–200 h/Mpc its shape differs
  from the true total matter at z = 99 by under 2%.
- **No temperature output for grafic or gadget2/3 binaries.** grafic has no gas temperature file (genetIC warns;
  RAMSES sets the temperature itself), and gadget2/3 binary output writes no gas energies.
- **Internal energy convention (fixed here):** upstream genetIC (commit e646cf6, 2024) wrote `InternalEnergy` =
  u_phys / a. SWIFT (and Gadget) read it as the physical u (SPHENIX `hydro_convert_quantities`:
  u_comoving = a^(3(γ−1)) u_IC), so the gas started 1/a too hot in SWIFT: about 16,500 K instead of 165 K at
  z = 99. genetIC now writes the physical u, as monofonIC does. This changes `InternalEnergy` in every genetIC
  baryon run by exactly a factor a; nothing else changes (checked in ft01).

## Tests

```bash
source /cosma/apps/durham/dc-jess1/venvs/main/bin/activate
./run_finite_temperature_tests.sh      # 46 checks
python make_inputs.py                  # only to regenerate the CAMB inputs (needs camb)
```

**solver**
- The C++ solve equals an independent Python implementation of the same equations (`prototype_solver.py`, scipy
  Radau) to 1e-7.
- It equals the same solve made with CLASS inputs (`reference_monofonic_class_z99.txt`; validation only, genetIC never
  reads it) to 3e-4 in δ_bc and 5e-4 in θ_bc at 1–600 h/Mpc, and T̄_b to 0.07%.
- The correction is under 2e-4 below 1 h/Mpc.

**ft01: single 64³ grid, 1 Mpc/h**
- One seed for the finite-T, CAMB-only and off runs: positions identical.
- Masses carry ±δ_bc consistently, and total mass is unchanged.
- Per mode, δ_bc, v_bc (sign and units) and δ_T equal what genetIC should build, to 2e-6.
- P_bc and P_T agree with linear theory.
- The CAMB-only and off runs are byte-identical to the binary before this change.
- tipsy, gadget3 and grafic outputs run.

**ft02: zoom.** Only the zoom gas is perturbed.

**ft03: `lpt_order` 2 and 3.** Masses, temperatures and v_bc are unchanged by the LPT order.

**ft04:** seven misuse cases stop with an explanation.

**ft05: 100 Mpc/h.** The ICs equal CAMB-only + correction to 5e-5 of the rms, from BAO scales up.
