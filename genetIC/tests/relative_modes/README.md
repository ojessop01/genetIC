# Baryon–CDM relative modes in genetIC: usage and tests

genetIC can perturb gas and dark matter by the two baryon–CDM relative modes, in the way monofonIC does:

- **relative density** `δ_bc = δ_b − δ_c` (the isocurvature-like constant mode), and
- **relative velocity** `v_bc = v_b − v_c` (streaming velocity, a decaying mode).

Both species keep the total-matter displacement. The relative modes enter only through masses (or grafic densities)
and velocities, with `f_b = Ω_b/Ω_m` and `f_c = 1 − f_b`:

```
m_gas = m̄_gas (1 + f_c δ_bc)        v_gas = v_m + f_c v_bc
m_dm  = m̄_dm  (1 − f_b δ_bc)        v_dm  = v_m − f_b v_bc
```

This conserves mass and momentum cell by cell. Particles that stand for the total matter (coarse zoom levels without
gas) are left untouched. Both relative fields are drawn from the same white noise as the matter field, so genetic
modifications carry over to them automatically.

## Parameter-file commands

| Command | Effect |
|---|---|
| `camb_relative <file> <z_target>` | CAMB table at z_target (monofonIC's `ztarget`) for the relative modes. Must come after `camb`. Optional: without it the main table is used with z_target = 0, monofonIC's default. For hydro runs give a table at the IC redshift. |
| `isocurvature on` | Turn on `δ_bc`, held constant from the table redshift (monofonIC `DoBaryonVrel = no`). |
| `streaming_velocity on` | Turn on `v_bc` too, and add its decaying contribution to `δ_bc` (monofonIC `DoBaryonVrel = yes`). Implies `isocurvature on`. Needs the 13-column CAMB format. |
| `grafic_use_spt on` | grafic gas with relative modes from linear SPT: `ic_deltab = δ_m + f_c δ_bc`, `ic_velb = v_m + f_c v_bc`. Default off: the gas density and velocity come from **PPT**, as in monofonIC's grafic2 output (`grafic_use_SPT = no`). Particle formats are unaffected. |
| `relative_modes_monofonic_legacy on` | Reproduce monofonIC's conventions exactly, for comparisons: `v_bc` with monofonIC's flipped sign (its CLASS interface; `δ_bc` is unaffected); PPT gas amplitude from `δ_bc` without the transport term and no `v_bc` in the gas; SPT gas density `δ_m` only. Default off. |
| `lpt_order <1\|2\|3>` | Total-matter LPT order (default `1`). With relative modes on, both gas and DM follow the same total-matter nLPT displacement (`Ψ₁`, `Ψ₁ + Ψ₂`, or `Ψ₁ + Ψ₂ + Ψ₃`; Hahn, Rampf & Uhlemann 2021, Eq. 12), while `δ_bc` enters only the masses (independent of `lpt_order`) and `v_bc` enters only the velocities at first order (Eq. 31). For `grafic` PPT gas at `lpt_order ≥ 2`, the 2LPT potential `φ₂` (built from the multi-level `Ψ₂`) is added to the K–D–K phase before and after the drift (as in monofonIC; 3LPT terms do not enter PPT), the PPT current uses the exact ODE `f₁`, and uniform velocity offsets (`velocity_offset`, `lpt_fix_velocity`) are added to the PPT gas velocity alongside DM. |
| `finite_temperature <CAMB input>` | First-order finite-temperature modes: genetIC solves the linear gas + CDM equations with gas pressure from the perturbed temperature, Compton coupling to the CMB and perturbed recombination from z_drag to `zin`, using inputs from `tools/camb_finite_temperature.py` (CAMB). δ_bc and v_bc get the finite-temperature correction, every gas particle gets T̄_b(1 + δ_T), and `grafic` output writes `ic_tempb = δ_T` on every level plus `<out>.grafic_temperature.txt`. Turns on `isocurvature` and `streaming_velocity`; needs `camb_relative` at `zin`. See `../finite_temperature/README.md`. |
| `streaming_patch_sigma <n>` / `streaming_patch_kms <v>` | Coherent patch baryon–CDM streaming wind **V**_bc at `zin` (in units of the 3D barotropic σ(v_bc) or peculiar km/s), evolving as V_bc(a) ∝ σ_vbc(a) in the complex (k, μ) finite-temperature solver and adding uniform CoM peculiar velocity offsets `+f_c V_bc` to gas and `−f_b V_bc` to paired CDM (coarse total-matter zoom particles untouched). Requires version-2 `finite_temperature` input (`vbc_rms`). |
| `streaming_patch_direction <x> <y> <z>` | Direction of the coherent patch streaming wind (normalised internally; defaults to `1 0 0` when `streaming_patch_sigma` or `streaming_patch_kms` is set). |
| `baryon_tf_on` | **Refused** when `isocurvature` or `streaming_velocity` is on: the relative modes already carry the baryon–CDM difference, and both species must share the total-matter displacement (Hahn, Rampf & Uhlemann 2021, Eq. 12). |

The first two default to off. With them off (and `lpt_order` unset or `1`), the output is byte-identical to upstream
genetIC (checked file by file, including the 10-file `grafic` layout without `ic_velb*`, `ic_deltac` or `ic_massc`,
against the pristine upstream binary).

Example:

```
camb           planck_z0.dat          # main table, z = 0, as usual
camb_relative  planck_z100.dat 100    # same CAMB run, output at z_IC
zin            100
streaming_velocity on
```

To make the table, add the IC redshift to `transfer_redshift` in the CAMB `.ini` file (or see `make_camb_tables.py`).
The relative table does not need to come from the same CAMB run, but it must have the same cosmology.

Output:

- **grafic** (RAMSES): `ic_deltab = δ_m + f_c δ_bc`, `ic_deltac = δ_m − f_b δ_bc`, `ic_massc = f_c (1 − f_b δ_bc)`,
  `ic_velb* = v_m + f_c v_bc`, `ic_velc* = v_m − f_b v_bc` (plus `ic_tempb = δ_T` and `<out>.grafic_temperature.txt`
  when `finite_temperature` is active, and uniform CoM bulk offsets `±C V_bc` when `streaming_patch_*` is set).
  EDGE2 RAMSES reads `ic_massc`, `ic_velb*` and `ic_tempb` (with optional `T2_start_ic` in `&INIT_PARAMS`).
- **swift / gadgethdf / gadget / tipsy**: per-particle masses, which switches Gadget output to variable-mass format,
  and per-particle velocities, as in the equations above.

### Things worth knowing

- **z_target and z_start, as in monofonIC.** The `camb_relative` redshift is monofonIC's `ztarget`, the redshift
  the relative transfer functions are taken at; `zin` is `zstart`. Without `camb_relative`, genetIC uses the main
  table with z_target = 0, which is monofonIC's default. Choose by simulation type:
  - **z_target = 0 (back-scaled):** ICs such that a gravity-only evolution reproduces linear theory at z = 0, the
    same philosophy as back-scaling `δ_m`. Right for two-fluid N-body runs. The ICs are not the true z_start
    state: at z_start = 100 they differ from it by about 25% in `δ_bc` and over 100% in `v_bc` (rm03), because
    pressure before z_target is folded in as if it were gravity.
  - **z_target = z_start (`camb_relative <table at z_IC> <z_IC>`):** the true linear state at the start. Right for
    hydrodynamical runs such as EDGE or COLIBRE, which evolve the pressure themselves; z_target = 0 would count it
    twice.

  genetIC logs z_target and z_start, and warns when z_target < 30. Its transport is exact for pressureless fluids;
  monofonIC's approximate formula differs from it by about 4% from z_target = 0 and under 1% from z ≥ 150.
- **Transport.** If the table redshift `z_t` differs from z_IC, genetIC evolves the modes for pressureless fluids
  without photon drag: `v_bc ∝ 1/a`, and `δ_bc(a_IC) = δ_bc(a_t) + θ_bc(a_t) a_t ∫ da/(a³H)`. `H` includes
  radiation, from `TCMB`. This is accurate to about 1% for tables from z ≲ 300 down to z_IC (rm03).
- **Normalisation.** The relative table is put on the main table's normalisation exactly (CAMB columns are per unit
  primordial curvature), so `δ_bc` has its physical amplitude. genetIC logs a large-scale sanity check:
  `N T_m,rel / (T_m,main D(z_t)/D(0))` should be close to 1. Expect about 1.01 at z = 100, because genetIC's growth
  factor ignores radiation. A value far from 1 means a mismatched cosmology or a wrong redshift on `camb_relative`.
- **Log lines to look at.** genetIC prints `sigma(delta_bc)`, `sigma(v_bc)` and `delta_bc/delta_m` at a few k. For
  Planck-like parameters at z_IC = 100: σ(v_bc) ≈ 3 km/s (it scales as 1+z, about 30 km/s at z ≈ 1000) and
  δ_bc/δ_m ≈ −0.31 at k ≳ 0.1 h/Mpc.
- **Memory.** Each enabled mode adds one field per level, and `v_bc` also holds three displacement fields per level.
- **Zoom fix (affects more than this feature).** genetIC used to build the level-combination filters from a
  context-wide "levels already combined" flag. Any second field combined after the matter field therefore got null
  filters and lost all long-wavelength information on its zoom levels. This now uses
  `MultiLevelField::getCombinationFilters()`. The matter field is unaffected, being combined first. This was probably
  also behind the disabled `baryon_tf_on` path, but that hasn't been checked.

- **Upstream issue: some Fourier modes are never drawn (found by rm06; not fixed).** genetIC's Fourier-space
  white-noise generator (`drawRandomForSpecifiedGridFourier` in `src/simulation/field/randomfieldgenerator.hpp`,
  unchanged since 2017) leaves out every mode whose largest |component| is shared by two components of the same
  sign, such as (4, 4, −3) or (14, 14, 13). They stay exactly zero in every field. The shell loop only draws modes
  with a component equal to +ks, from `(ks, k1, k2)`, `(k1, ks, k2)` and `(k1, k2, ks)` with `k1, k2 ∈ [−ks, ks)`;
  neither (ks, ks, x) nor its conjugate is reached. For a 64³ grid that is 31% of the modes at |k| < 2 k_f, 9% at
  2–4 k_f and 1.7% near Nyquist. A Python simulation of the loop predicts exactly the zero modes found in the
  output. It affects every genetIC run with `random_seed` (Fourier seeding), with or without the relative modes. The
  relative fields share the white noise, so they are zero on the same modes and the ratio tests cannot see it. rm06
  checks that, then compares power over the modes that were drawn.

- **For EDGE-scale zooms** (rm07 covers the structure):
  - **Use a high-k relative table.** `δ_bc` is dominated by small scales: 56% of its z = 100 variance is above
    k = 50 h/Mpc and at least 19% above 200 h/Mpc. The EDGE2 finest grid reaches about 760 h/Mpc (1300 in the
    corners), so make the `camb_relative` table at z_IC out to k ≳ 1500 h/Mpc. Above the table, `δ_bc` and `v_bc`
    are zero, and genetIC warns about it.
  - **Most of v_bc is outside a small box.** A 33.9 Mpc/h box contains only 17% of the `v_bc` variance (1.3 of
    3.1 km/s at z = 100), and a ~1–4 Mpc/h box almost none. The missing long-wavelength relative velocity is coherent
    across the zoom region: use `finite_temperature` together with `streaming_patch_sigma` (or `streaming_patch_kms`)
    and `streaming_patch_direction` to include both its uniform CoM gas–CDM velocity offset and its first-order
    anisotropic (k, μ) advection effect on δ_bc, v_bc and δ_T.

## Running the tests

```bash
cd /cosma/apps/durham/dc-jess1/genetIC/genetIC
./build_cosma.sh                                    # clean build (the Makefile does not track headers)
source /cosma/apps/durham/dc-jess1/venvs/main/bin/activate
tests/relative_modes/run_relative_mode_tests.sh     # all tests, about 1 minute
tests/relative_modes/run_relative_mode_tests.sh rm03  # just one
```

The last lines are either `ALL RELATIVE-MODE CHECKS PASSED` or `SOME CHECKS FAILED` (non-zero exit status). Every
check prints one line:

```
[PASS] rm03 delta_bc: transported z=300 -> 100 vs CAMB at z=100 (max |ratio-1| over shells): 9.91e-04  (tolerance 2.0e-02)
```

The number is the measured discrepancy and the tolerance is the threshold. `[INFO]` lines are context, not
pass/fail. Each test directory also gets a `diagnostic.png`. genetIC logs go to `<dir>/<paramfile>.log`.

The existing genetIC regression suite is separate: `cd tests && ./run_tests.sh` (needs `pynbody`, which is in the
main venv).

## What each test establishes

Throughout: box 20 Mpc/h, z_IC = 100, Planck 2018-like cosmology, seed 20261111. The tables `camb_rel_z*.dat` come
from one CAMB run (`make_camb_tables.py`).

The theory curves in rm01–rm02 come from `check_relative_modes.py`, an independent Python re-implementation of the
normalisation and transport. The physics (sign conventions, transport) is checked against CAMB itself in rm03.

| Test | Configuration | Checks | Typical result |
|---|---|---|---|
| **rm01** single level | grafic, 64³, `camb_relative` at z_IC | Per k-shell `δ_bc/δ_m` and `θ_bc/δ_m` against theory; `δ_bc` perfectly anti-correlated with `δ_m`; `v_bc` curl-free; the `ic_massc` formula; mean `δ_bc` and mean `v_bc` both zero | agreement to 2e-7 (float precision) |
| **rm02** zoom | grafic, 64³ base + ×4 zoom | On the finest level, ratio to `δ_m` against theory (Hann-windowed); fine vs base correlation of `δ_bc` and `v_bc` equal to that of `δ_m` and `v_c` | `δ`: 1e-5, `θ`: 1.3% (window); correlation 0.687 vs 0.687 |
| **rm03** transport | four tables, same seed | Tables from z = 150 and z = 300 transported to z = 100 against the z = 100 table (CAMB truth); dropping the velocity mode must change `δ_bc` (shows the test is sensitive); no `camb_relative` gives exactly z_target = 0; z = 0 and monofonIC's formula shown for information | ≤ 0.1% (`δ`), ≤ 1.1% (`θ`); the velocity term is 6% (z = 150) and 18% (z = 300) of `δ_bc` |
| **rm04** particles | SWIFT on/off, single level and zoom; grafic, same seed | Positions unchanged; gas and DM masses imply the same `δ_bc`; mass and momentum conserved per pair; SWIFT `δ_bc` and `v_bc` equal grafic's; coarse total-matter particles bit-for-bit untouched | 1e-5 or better |
| **rm05** errors and warnings | bad inputs | Clear error and non-zero exit for: streaming with a 7-column table (relative or main), `camb_relative` before `camb`, Ob = 0, a power-law spectrum, `isocurvature off` while streaming is on. Runs but warns for: grid beyond the table's kmax, a mislabelled table redshift. A correct run raises neither warning | messages found |
| **rm06** absolute P(k) | grafic with `fix_power` (no cosmic variance), 20 Mpc/h 64³ and 400 Mpc/h 128³ | `P_bc(k)` and `P_vbc(k)` against spectra computed from CAMB alone (`camb_reference_spectra_z100.dat`); rms v_bc against CAMB for the same modes; genetIC's logged full-spectrum σ(δ_bc) and σ(v_bc) against CAMB; relative fields zero exactly where `δ_m` is | `P_bc` and `P_vbc` to 2e-4 over k = 0.018–9 h/Mpc; σ to 8e-5 |
| **rm07** EDGE-like zoom | EDGE2 halo 1459 structure at 32³ per level: off-centre target, two nested ×4 zooms, `center_output`, `subsample 2`, `supersample 4`, `pvar`, zero-bulk-velocity modifications, `seedfourier_reverse` | On all 8 grafic levels (subsampled, base, virtual intermediate, zooms, supersampled): `ic_massc` formula and ratios to `δ_m` against theory; every adjacent pair of levels as consistent for `δ_bc` and `v_bc` as for `δ_m` and `v_c` | `δ` ≤ 1.4e-4, `θ` ≤ 4.7%; consistency to 1e-3 |
| **rm08** particle formats | gadget3, gadgethdf, tipsy and swift, each with modes on and off | Every format: masses vary only with the modes on; gas and DM masses imply the same `δ_bc`; mass and momentum conserved per pair; `δ_bc` and `v_bc` identical to swift's (same units except tipsy's) | ≤ 2e-5 |
| **rm09** gas layouts | `baryons_all_levels` with a zoom; `supersample_gas 2` | Gas on every level: each DM mass class pairs with its gas and passes the pair identities. Supersampled gas: 8 gas per DM, total mass conserved, gas `δ_bc` equals the DM field interpolated to the gas lattice (cell order from IDs); no mass-ratio warning | corr 0.994, mass 2e-8 |
| **rm10** constant mode | `isocurvature on` with streaming off, at z_target = z_start and from z = 150 | Baryon and CDM velocities bit-identical; `δ_bc/δ_m` against the no-velocity theory; log names the mode; z = 150 constant mode differs from the true z = 100 state | ≤ 2e-7 |
| **rm11** white-noise operations | `reverse`, a density modification, every seeding command | `reverse` flips `δ_m`, `δ_bc` and `v_bc` exactly; after a modification, and for the change it makes, `δ_bc/δ_m` and `θ_bc/δ_m` still follow theory; `random_seed_real_space`, `random_seed_serial`, `seedfourier_reverse` all follow theory | ≤ 1e-6 |
| **rm12** resolution | same seed and box at 32³ and 64³ | Every shared Fourier mode of `δ_m`, `δ_bc` and `θ_bc` identical at both resolutions | ≤ 1e-4 |
| **rm13** second cosmology | cosmology B (f_b = 0.107, h = 0.70, n_s = 0.97, σ8 = 0.80), z = 50 and 200, 20 and 300 Mpc/h, `fix_power` | `ic_massc` with B's f_b; ratios against theory; `P_bc` and `P_vbc` against CAMB-only B spectra; logged σ(v_bc) against CAMB; transport 200 → 50 against CAMB at 50 (`θ` at k < 2 h/Mpc, where the pressureless transport applies) | spectra ≤ 1%, σ ≤ 1% |
| **rm14** numerics | 16³ in double, with `-f` (single precision) and with one thread | `δ_bc`, `v_bc`, `δ_m` agree across precision (1e-4) and thread count (1e-6); output matches a frozen reference (`reference.npz`), so any change to the relative-mode code shows | ≤ 1e-6 |
| **rm15** PPT gas | grafic, 64³ and a ×4 zoom, each with an SPT twin (same seed) | DM identical to SPT; gas density and velocity against an independent numpy port of monofonIC's PPT (`ppt_reference.py`); PPT = SPT for k < k_Nyq/4; PPT closer than SPT to the Eulerian density of the displaced particles (CIC) in every shell, on every grid; zoom base grid exact | 1.6e-5 (density), 1.5e-6 (velocity); ≤ 0.9% |
| **rm16** monofonIC legacy | z_target = 0 and = z_start, SPT and PPT, default vs legacy | `δ_bc` unchanged; `v_bc` sign flipped; SPT gas = `δ_m`; PPT gas without `v_bc`; at z_target = 0 the PPT amplitude is monofonIC's constant-mode `δ_bc`, rebuilt from genetIC's own transport (`δ_const = δ_bc − a_IC I ∇·v_bc`) | ≤ 3e-6; 4e-6 rms |
| **rm17** higher-order LPT | `lpt_order` 1, 2 and 3 on 32³ single grids and ×4 zooms (`gadgethdf`), plus 32³/64³ `grafic` single grids and a 64³ + ×4 zoom (SPT, PPT, `velocity_offset`, `lpt_fix_velocity`, `relative_modes_monofonic_legacy`, `baryon_tf_on`) | Single grid and zoom at 2LPT and 3LPT: positions identical with/without relative modes, masses equal 1LPT, velocity change equals 1LPT within 2 float32 ULPs, gas and paired DM share the higher-order displacement; grafic 2LPT SPT gas = 1LPT and PPT gas matches numpy monofonIC PPT with the `φ₂` kick (periodic and zoom base); PPT gas receives the exact same uniform shift as DM under `velocity_offset` and `lpt_fix_velocity` (positions, `ic_deltab`, `ic_massc` untouched); `relative_modes_monofonic_legacy on` at 2LPT (`z_target = z_start` and `z_target = 0`) leaves masses unchanged, flips DM `v_bc` sign, sets SPT gas = `δ_m`, omits `v_bc` in PPT gas, and uses constant-mode `δ_bc` + `φ₂` kick at `z_target = 0`; 2LPT zoom PPT = SPT for `k < k_Nyq/4` and PPT closer than SPT to the CIC-deposited 2LPT Eulerian DM density in every shell on every zoom grid; `baryon_tf_on` with relative modes refused | positions & masses exact (`0.00`); `Δv` ≤ 1.5–2.0 ULPs; 2LPT PPT 1.7e-5 (ρ), 4.8e-6 (v); legacy `z_target = 0` PPT 5.8e-6 (ρ), 1.2e-6 (v); zoom `k < k_Nyq/4` 1.0% |
| **rm18** finite-T + coherent streaming two-fluid | 1 Mpc/h, z = 99: 3-level nested multi-zooms with `autopad`, `baryons_all_levels` + `supersample_gas 2`, all 4 particle formats (`swift`, `gadgethdf`, `gadget3`, `tipsy`) with `finite_temperature` + 3D 6 km/s streaming, and `lpt_order` 1/2/3 zoom particles + 2LPT `grafic` SPT/PPT with streaming | 3-level zoom + `autopad`: paired gas & fine DM share streaming positions (`R_m` active on all levels), multiple coarse/intermediate/autopad total-matter DM mass classes keep unperturbed masses & zero bulk **V**_bc shift, deepest-level pair CoM velocity has zero bulk shift; `baryons_all_levels` + `supersample_gas 2`: total mass conserved, positive masses & δ_T across all 3 gas mass classes, volume-weighted mean u matches CAMB T̄_b/μ; `swift`/`gadgethdf`/`gadget3`/`tipsy` cross-format agreement on δ_bc, v_bc + **V**_bc, and δ_T; `lpt_order` 2 & 3 zoom paired positions, masses, temperatures and v_gas − v_cdm match 1LPT; 2LPT `grafic` PPT `ic_tempb` = SPT and PPT gas density/velocity (+ Δ**v**_m + f_c(v_bc + **V**_bc)) match numpy 2LPT PPT | paired positions/masses `0.00`; volume-weighted `<u>` 2.2e-5; formats ≤ 8.6e-6; 2LPT/3LPT zoom 2.1e-7; 2LPT PPT ≤ 2e-4 |

With `lpt_order ≥ 2`, grafic PPT gas includes the 2LPT potential `φ₂` (reconstructed from the multi-level `Ψ₂` on each
output grid) before and after the drift, matching monofonIC (`LPTorder ≥ 2`). PPT on zoom grids works as in MUSIC2:
the potential comes from the grid's own overdensity (and `Ψ₂` at `lpt_order ≥ 2`) by FFT, and the grid-mean density and
displacement are restored. The 32³ intermediate grid that genetIC's grafic writer inserts has no k < k_Nyq/4 shells,
so only the Eulerian comparison applies there. All older tests that read the grafic gas as linear set
`grafic_use_spt on`.

rm06 is the only test independent of genetIC's conventions: its reference is built from CAMB's A_s normalisation
(rescaled to the parameter file's σ8), and `make_camb_tables.py` checks the formula against CAMB's own
`delta_tot`, `delta_cdm`, `delta_baryon` and `v_baryon_cdm` power spectra to 1e-6. rm06 also reports, for
information, that genetIC's matter field `P_m` is 3.6% below CAMB's P_m(z = 100). That comes from genetIC
back-scaling the z = 0 spectrum with its own growth factor, which is existing behaviour and not part of this feature.

The tests were shown to catch real bugs (2026-11-11):

- Reverting the zoom combination-filter fix fails 4 rm02 checks, with fine/base correlation of `δ_bc` dropping from
  0.69 to −0.02.
- Flipping the sign of `θ_bc` fails rm01 and rm03 (the transported `δ_bc` is then off by 12% from z = 150 and 37%
  from z = 300).

## Extending the tests

- New configuration: add a directory `rmNN_<name>/` with one or more `*.txt` parameter files (relative paths such as
  `../camb_rel_z100.dat`), add a `test_rmNN()` function to `check_relative_modes.py` and register it in `TESTS`, then
  add `rmNN` to the default list in `run_relative_mode_tests.sh`.
- Use `check(name, value, tolerance, description)` for numeric checks, `check_true(name, condition, detail)` for
  logical ones and `info(name, text)` for context.
- To change a cosmology, edit `make_camb_tables.py`, the `COSMO_A` / `COSMO_B` constants at the top of
  `check_relative_modes.py` and the parameter files together.
- A parameter file can carry runner directives in comment lines: `# run-args: -f` (extra genetIC arguments) and
  `# omp-threads: 1`.
- rm14 compares against a frozen reference. After an intentional change to the relative-mode output, and once all
  other checks pass, refresh it with `python check_relative_modes.py --write-rm14-reference` and say why in the commit.

### Mutation tests (2026-11-13)

Bugs planted on purpose to confirm the suite catches them:

| Planted bug | Result |
|---|---|
| Revert the zoom combination-filter fix | 4 rm02 checks fail |
| Flip the sign of `θ_bc` | rm01 and rm03 fail |
| Gas coefficient f_b instead of f_c | 35 checks fail (rm04, rm08 in every format, rm09, ...) |
| Gas-paired DM never perturbed | 34 checks fail |
| Radiation left out of the transport's H(a) | initially not caught; rm03's `δ_bc` tolerances were then tightened to the measured accuracy (5e-4, 2.5e-3), which the mutant exceeds (1.0e-3, 4.4e-3) |
