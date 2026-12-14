# First-order finite-temperature baryon–CDM modes and coherent streaming in genetIC

`finite_temperature <CAMB input>` gives genetIC's baryon–CDM relative modes the gas temperature physics at first order.
For each k (and direction cosine μ = **k̂** · **n̂** when a coherent patch streaming velocity **V**_bc is set), genetIC
solves the linear gas + CDM + temperature + recombination equations from the baryon drag epoch (z ≈ 1060) to the IC
redshift. The solve follows the gas temperature fluctuation δ_T as a variable of its own, instead of tying it to the
density by a fixed sound speed. It includes:

- gas pressure from the perturbed temperature: k²w_b(δ_b + δ_T + w_χ δ_χ);
- Compton heating and cooling by the CMB, with the CMB photon perturbation as a source;
- photon drag;
- perturbed recombination (the free-electron fraction δ_χ);
- optional coherent patch streaming advection: −i k μ (−f_b V_bc(a)/(c aH)) on CDM and −i k μ (+f_c V_bc(a)/(c aH)) on
  baryons, temperature and free electrons in the centre-of-mass frame.

All inputs come from CAMB. The solver is in `src/cosmology/finitetemperature.hpp`.

## Usage

1. Make the inputs with CAMB (Python `camb` package), for the same cosmology and IC redshift as the genetIC run:

   ```bash
   source /cosma/apps/durham/dc-jess1/venvs/main/bin/activate
   python tools/camb_finite_temperature.py --h 0.6766 --Om 0.30964 --Ob 0.04897 --ns 0.9665 --As 2.105e-9 \
       --zstart 99 --out ft_camb_z99.txt --transfer-prefix camb
   ```

   This takes about 30 s and writes three files:
   - `ft_camb_z99.txt`: version-2 finite-temperature CAMB input (~5 MB, including `vbc_rms` on the photon time grid so
     coherent streaming winds can be anchored at `zstart`; version-1 files without `vbc_rms` remain accepted when
     coherent streaming is off);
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

   # Optional coherent patch baryon-CDM streaming wind at zin (pick sigma OR kms):
   streaming_patch_sigma     2.0
   # streaming_patch_kms     6.205
   streaming_patch_direction 1.0 0.0 0.0
   ```

`finite_temperature` turns on `isocurvature` and `streaming_velocity`. It must come after the cosmological parameters
and `camb`. Coherent streaming commands:

- `streaming_patch_sigma <n>`: patch streaming speed at `zin` in units of the 3D barotropic rms σ(v_bc) (normalised to
  genetIC's `s8`; 1σ ≈ 3.10 km/s at z = 99 for Planck 2018). `0` leaves the output bit-identical to no streaming.
- `streaming_patch_kms <v>`: patch streaming speed |**V**_bc| at `zin` in peculiar km/s. Cannot be combined with
  `streaming_patch_sigma`.
- `streaming_patch_direction <x> <y> <z>`: wind direction vector (normalised internally; defaults to `1 0 0` when a
  speed or sigma is set).

genetIC stops with an explanation in these cases:

- the file was not written by `camb_finite_temperature.py`;
- h, Ω_b or Ω_m differ from genetIC's by more than 1e-4 (genetIC only warns about T_CMB);
- there is no `camb_relative` table at `zin`, or the input is for another redshift;
- `relative_modes_monofonic_legacy` is on, or `streaming_velocity off` follows `finite_temperature`;
- `streaming_patch_*` is used without `finite_temperature`, or with a version-1 CAMB input lacking `vbc_rms` when
  V_bc > 0;
- both `streaming_patch_sigma` and `streaming_patch_kms` are set, either is negative, `streaming_patch_direction` has
  zero norm, or `streaming_patch_direction` is set without a speed/sigma command.

## What genetIC does with the solution

The solve uses the subtraction that defines the method:

```
X(z_start; k, μ) = X_CAMB(z_start; k) + [X_finite-T(k, μ) − X_barotropic(k, V_bc = 0)]
```

Both bracketed terms start from CAMB's state at z_drag and share every approximation except the gas pressure and
coherent streaming advection. Errors in the shared parts cancel, so CAMB's relativistic, all-species evolution is kept
everywhere, and only the temperature and coherent-streaming physics are added.

In the ICs:

- **Total-matter field and velocity under coherent streaming ($V_{bc} > 0$):** after any genetic modifications and
  constraints have acted on the linear white-noise field, each grid level's total-matter overdensity is multiplied in
  Fourier space by the complex anisotropic ratio $R_m(k, \mu) = \delta_m^{\rm FT}(k, \mu) / \delta_m^{\rm FT}(k, 0)$
  (where $\delta_m^{\rm FT} = f_c \delta_c^{\rm FT} + f_b \delta_b^{\rm FT}$), generating streaming-consistent 1LPT/2LPT/3LPT
  displacements and `grafic` overdensities (`ic_deltab`, `ic_deltac`, `ic_posc*`, SPT and PPT) on all levels including zooms.
  Because $R_{\theta_m}(k, \mu) = \theta_m^{\rm FT}(k, \mu) / \theta_m^{\rm FT}(k, 0)$ differs from $R_m(k, \mu)$ by up to
  $4.7\%$ at $k = 100\,h\,\mathrm{Mpc}^{-1}$ ($z = 99$, $2\sigma$), first-order total-matter velocities receive the separate
  curl-free velocity correction generated from $[R_{\theta_m}(k, \mu) - R_m(k, \mu)]\,\delta_m(k, 0)$ across all particle
  formats, zoom levels, and `grafic` SPT/PPT outputs. Modes with $\mu = 0$ and runs with $V_{bc} = 0$ stay bit-identical.
- **δ_bc and θ_bc** are CAMB's own (from `camb_relative`), plus the (complex, μ-dependent when V_bc > 0) correction ×
  CAMB's real V_bc = 0 δ_c. For V_bc > 0, S(k, −μ) = conj(S(k, +μ)) and even-grid Nyquist advection components are zeroed
  to match genetIC's gradient operators, preserving exact Hermitian symmetry so real-space fields are real on single
  grids and multi-level zooms. When V_bc = 0 the real-only solver path runs untouched and outputs are bit-identical.
- **Bulk streaming velocity offsets:** when V_bc > 0, gas receives `+f_c V_bc(z_start)` and gas-paired CDM receives
  `−f_b V_bc(z_start)` (proper peculiar km/s, converted to `v / √a` in internal particle units), leaving coarse
  total-matter zoom particles with zero bulk shift and unperturbed masses while conserving linear momentum to first order.
- **Temperatures (particles and grafic):**
  - `swift`, `gadgethdf`, `tipsy`: each gas particle gets `T = T̄_b (1 + δ_T)`, with CAMB's mean `T̄_b` and `μ` at
    `z_start` (`InternalEnergy` in physical units for `swift`/`gadgethdf`; `T` in Kelvin for `tipsy`).
  - `grafic` (RAMSES): writes `ic_tempb = δ_T` on every grafic level (same Fortran float32 slice layout, header,
    centring/offsets, subsampling/supersampling and zoom handling as `ic_deltab`), plus `<outname>.grafic_temperature.txt`
    recording `z_start`, `a_start`, `T_b_K`, `mu`, `T2_start_K = T_b / mu`, and `V_bc_*_kms` for RAMSES's
    `T2_start_ic` namelist parameter.
  - **Choice of `ic_tempb = δ_T` vs `δ_T + δ_(1/μ)`:** RAMSES initialises `T/μ = (1 + ic_tempb) * T2_start`. At
    z ≈ 99 the residual electron fraction x̄_e ≈ 2.7×10⁻⁴ gives w_χ = x̄_e / (1 + f_He + x̄_e) ≈ 2.5×10⁻⁴, so
    `|δ_(1/μ) / δ_T| ≈ 6×10⁻⁵` (well below float32/interpolation tolerances); moreover RAMSES-RT (`rt_init_xion`)
    recomputes cell-by-cell equilibrium ionisation at startup, and writing `δ_T` matches particle `δ_T` at identical
    Lagrangian positions.
- **Diagnostic output:** `<outname>_finite_temperature.dat` (6 columns when V_bc = 0; 20 columns adding μ = 1 complex
  ratios, corrections, `R_m(k, μ = 1)` and `R_{θ_m}(k, μ = 1)` when V_bc > 0).

### Checks genetIC logs

- At k = 1–10 h/Mpc, where gas temperature does not matter, the solve must reproduce CAMB's δ_bc and θ_bc to 1% and 2%.
  For consistent inputs both log as 1.0000; genetIC stops otherwise.
- σ(v_bc) at z_IC: 3.10 km/s for Planck 2018 at z = 99.

## Size of the effect (Planck 2018, z = 99)

| k [h/Mpc] | 30 | 100 | 200 | 400 |
|---|---|---|---|---|
| δ_bc, finite-T / CAMB (V_bc = 0) | 0.999 | 0.990 | 0.966 | 0.919 |
| θ_bc, finite-T / CAMB (V_bc = 0) | 0.989 | 0.920 | 0.855 | 0.836 |

δ_T ≈ 0.26 δ_b on small scales; its rms is 1.9% for a 1 Mpc/h box at 64³. With a 2σ coherent wind (6.21 km/s at
z = 99), small-scale gas power parallel to **V**_bc is strongly suppressed and phase-shifted downwind while modes
perpendicular to **V**_bc (μ = 0) remain equal to the V_bc = 0 solution.

## Not covered

- **Isotropic total-matter normalisation ($V_{bc} = 0$, $\mu = 0$):** the baseline $\mu = 0$ total-matter amplitude stays
  genetIC's usual $z = 0$ CAMB total-matter column back-scaled with genetIC's radiation-free Heath growth factor $D(z)$
  (within ~2% of CAMB's $z = 99$ total matter), while $V_{bc} > 0$ multiplies it by the exact complex streaming ratio
  $R_m(k, \mu) = \delta_m^{\rm FT}(k, \mu) / \delta_m^{\rm FT}(k, 0)$ (and $R_{\theta_m}$ for first-order velocities).
- **No temperature block in gadget2/3 binary files.** Legacy `gadget2`/`gadget3` binary output in genetIC writes no gas
  internal-energy block (masses and streaming velocities are written); use `swift`, `gadgethdf`, `tipsy` or `grafic`
  when gas temperatures are needed.
- **Internal energy convention (fixed here):** upstream genetIC (commit e646cf6, 2024) wrote `InternalEnergy` =
  u_phys / a. SWIFT (and Gadget) read it as the physical u (SPHENIX `hydro_convert_quantities`:
  u_comoving = a^(3(γ−1)) u_IC), so the gas started 1/a too hot in SWIFT: about 16,500 K instead of 165 K at
  z = 99. genetIC now writes the physical u, as monofonIC does. This changes `InternalEnergy` in every genetIC
  baryon run by exactly a factor a; nothing else changes (checked in ft01).

## Tests

```bash
source /cosma/apps/durham/dc-jess1/venvs/main/bin/activate
timeout 600 ./run_finite_temperature_tests.sh   # 90 checks (~3 min total; checker ~27 s with section timings)
python make_inputs.py                           # only to regenerate the CAMB inputs (needs camb)
```

**solver**
- V_bc = 0: C++ solve equals `prototype_solver.py` (scipy Radau) to < 1e-7 across k = 0.1–1000 h/Mpc, and agrees with
  monofonIC's CLASS-based table (`reference_monofonic_class_z99.txt`) to 2.9e-4 in δ_bc, 5.3e-4 in θ_bc and 3.4e-3 in
  δ_T at 1–600 h/Mpc (mean T̄_b to 0.07%).
- Coherent streaming (2σ): C++ complex solve equals `prototype_solver.solve_streaming` (scipy Radau, k = 0.1–1000 h/Mpc,
  μ = 0, 0.5, 1) to < 7e-7, has μ = 0 columns bit-identical to V_bc = 0, and agrees with monofonIC's frozen 2σ CLASS
  table (`reference_monofonic_class_z99_v2sig.txt`, validation only) to 1.05e-3 in δ_bc, 8.73e-4 in Re[θ_bc] and
  2.02e-3 in δ_T over 1–550 h/Mpc.

**ft01: single 64³ grid, 1 Mpc/h** — positions, masses, momentum, per-mode δ_bc/v_bc/δ_T, P_bc & P_T, byte-identity of
`cold`/`off` to pre-port binary, and `tipsy`/`gadget3`/`grafic` outputs.

**ft02: zoom** — only zoom gas is perturbed; coarse total-matter particles untouched.

**ft03: `lpt_order` 2 and 3** — masses, temperatures and v_bc unchanged by LPT order.

**ft04: errors** — 14 misuse cases (7 base + 7 coherent-streaming / version-1 input checks) fail with clear explanations.

**ft05: 100 Mpc/h** — ICs equal CAMB-only + correction to 5e-5 of the rms from BAO scales up.

**ft06: coherent streaming** — `streaming_patch_sigma 0` and `streaming_patch_kms 0` bit-identical to no streaming;
64³ 2σ (+x) and 32³ 9 km/s 3D `(1, 2, −1)` runs checked for positive masses, real fields, exact CoM bulk velocity
offsets, first-order momentum conservation, μ = 0 equality with no-streaming (axial and oblique planes, including
**Ψ**_m and **v**_m), full 3D Hermitian & S(k, −μ) = conj(S(k, +μ)) symmetry, per-mode (k, μ) exactness of δ_bc,
**v**_bc, δ_T, **Ψ**_m(R_m) and **v**_m(R_{θ_m}) against the C++ table and `prototype_solver`, downwind phase shifts,
and multi-level zoom streaming consistency across coarse and fine levels.

**ft07: grafic `ic_tempb`** — absent without `finite_temperature` (with `off_grafic` and `cold_grafic` byte-identical to
the pre-port binary); present with matching header/layout on single grids (SPT & PPT) and all 5 levels of a centred
subsampled/supersampled zoom; `.grafic_temperature.txt` metadata and proper-km/s bulk streaming velocity offsets
verified; PPT gas density & velocity (including `[R_{θ_m} − R_m]` velocity correction) match numpy PPT; `ic_tempb`
matches SWIFT gas `δ_T` at identical Lagrangian coordinates to 7.3e-8 on both single grids and centred ×4 zooms.

**ft08: end-to-end streaming acceptance vs monofonIC & linear theory** — 64³, 1 Mpc/h, z = 99, 2σ along `+x` and oblique
`(1, 2, −1)` measured from displaced particles with the 2×-oversampled interlaced deconvolved CIC estimator against
frozen `monofonIC` (`com3_64_v2sig`) and streaming linear-theory numbers (`ft08_streaming_accept/streaming_linear_and_monofonic_ref.py`):
`P_b / P_c`, parallel/perpendicular anisotropy `P_b(|μ| > 0.75) / P_b(|μ| < 0.25)`, downstream cone phase
`arg⟨δ_b δ_c*⟩_{μ > 0.75}` (< 0.05 rad of linear theory for k > 12 h/Mpc), mean `<v_b − v_c> = V_bc`, Eulerian `θ_bc`
cone spectrum & phase along the wind, and preservation of genetic modifications (`modify overdensity` + post-`done`
`calculate overdensity`) under coherent streaming.
