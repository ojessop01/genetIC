"""Frozen streaming linear-theory and monofonIC com3_64_v2sig reference measurements.

Setup: 1.0 Mpc/h box, 64^3 particles per species (gas + CDM), z = 99, Planck 2018 cosmology
(Om = 0.30964, Ob = 0.04897, Ol = 0.69036, h = 0.6766, ns = 0.9665, s8 = 0.8217585),
2-sigma coherent baryon-CDM patch streaming wind (V_bc(z=99) = 6.205 km/s) along +x.

All density statistics use the 2x-oversampled (N_dep = 128) interlaced, window-deconvolved CIC
estimator up to k_Nyq / 2 = 100.53 h/Mpc (12 log-spaced bins from 0.99 * 2*pi/L to k_Nyq/2).
All Eulerian relative-velocity divergence statistics use the interlaced, window-deconvolved CIC
momentum-over-mass estimator u_s(x) = P_s(x) / M_s(x) on N_dep = 64 in the wind cone |mu| > 0.75.
Frozen in the repository so acceptance tests never read external /cosma5 paths at test time.
"""
import numpy as np

# Saved streaming linear-theory angle-averaged P_bb(k) / P_cc(k) at z = 99 (2-sigma streaming)
KREF = np.array([
    6.28318531, 8.88576588, 10.88279619, 12.56637061, 14.72011371, 19.02432266,
    21.74936246, 24.73287344, 28.08154940, 32.47351382, 36.44179062, 41.17421168,
    46.98702497, 53.85082386, 61.49472193, 70.06804464, 79.81374108, 90.95183283,
    103.72726936, 118.15625886, 134.59059907, 153.24618685, 174.60133692, 199.04933144,
    226.84102818, 258.41241888, 294.49113153, 335.53181724, 380.13474823,
])

LIN_PBB_OVER_PCC = np.array([
    0.50744697, 0.50659778, 0.50572977, 0.50490161, 0.50362722, 0.50045429,
    0.49806447, 0.49512525, 0.49133754, 0.48575295, 0.48010473, 0.47277291,
    0.46269845, 0.44986215, 0.43398567, 0.41492866, 0.39274998, 0.36664292,
    0.33696741, 0.30521404, 0.27327489, 0.24194259, 0.21352361, 0.18697786,
    0.16304502, 0.14064587, 0.11928328, 0.10011770, 0.08313677,
])

# Saved streaming linear-theory downstream cone phase arg<delta_b delta_c*>_{mu > 0.75} [rad]
# and parallel/perpendicular gas power ratio P_b(|mu| > 0.75) / P_b(|mu| < 0.25)
LIN_K_PAR = np.array([
    14.72011371, 20.18690385, 24.48002283, 31.60523955, 41.23062036, 52.96413629,
    68.21233879, 87.68811338, 112.71679760, 144.81402774, 186.06441958, 239.08603625,
    307.10897777,
])

LIN_PHASE_PAR = np.array([
    -0.23211705, -0.34799919, -0.38803143, -0.50426535, -0.65243232, -0.82822940,
    -1.06141968, -1.33287415, -1.61273622, -1.81010980, -1.75205910, -1.90054969,
    -2.19418026,
])

LIN_PB_PAR_OVER_PERP = np.array([
    0.87315446, 0.81508906, 1.09163985, 0.92442656, 0.84416435, 0.77840352,
    0.60471897, 0.43151704, 0.25500841, 0.11033503, 0.05729465, 0.05384875,
    0.03027978,
])

# monofonIC com3_64_v2sig (3LPT, DoFixing=yes, bFTCoM) measured with the identical interlaced CIC estimator:
# columns: [k_mean_hMpc, Pb_over_Pc, cone_phase_rad (mu > 0.75), Pb_par_over_perp]
MONO_DENSITY_ROWS = np.array([
    [6.28318531,  0.50937639, -0.11565051, 0.98977742],
    [14.48080892, 0.50456528, -0.22786007, 0.79079493],
    [18.54154902, 0.50098792, -0.34884232, 0.88731099],
    [22.05688919, 0.49675084, -0.34752374, 0.83989928],
    [28.24334853, 0.49078179, -0.46669152, 0.83001198],
    [35.72094213, 0.48190009, -0.56628282, 0.85591643],
    [45.13097249, 0.46598344, -0.69548021, 0.74765402],
    [57.30677006, 0.44470722, -0.88929732, 0.72089495],
    [71.97260920, 0.41115074, -1.10325798, 0.56890930],
    [90.63383885, 0.37163600, -1.33782254, 0.41895197],
])

# monofonIC com3_64_v2sig mean peculiar gas-CDM velocity [km/s] and Eulerian theta_bc cone spectrum:
# columns: [k_cone_hMpc, sqrt(P_theta_bc / P_c)_{|mu| > 0.75} [h km/s/Mpc], arg<theta_bc delta_c*>_{mu > 0.75} [rad]]
MONO_VBC_MEAN_KMS = np.array([6.20599524, 0.0, 0.0])

MONO_THETA_BC_CONE_ROWS = np.array([
    [6.28318531,  36.70996206, 0.87928629],
    [14.48080892, 61.61081656, 1.11155901],
    [21.92265408, 87.42687261, 1.17048248],
    [30.75937270, 121.02018359, 1.12903415],
    [43.75455484, 160.16823735, 1.08480127],
    [61.66855491, 216.74496009, 0.99449436],
    [87.45250453, 271.40757879, 0.83789126],
])

# Streaming linear-theory cone-averaged (0.75 <= |mu| <= 1.0) Eulerian theta_bc / delta_c amplitude & phase
LIN_THETA_BC_K = np.array([
    5.00366239, 6.30071882, 9.99066271, 14.11716355, 22.38471889,
    31.63040799, 44.69489720, 63.15548747, 89.24096145, 106.08178407,
])

LIN_THETA_BC_AMP_PAR = np.array([
    29.141471, 32.993840, 45.454406, 60.569620, 91.728299,
    126.064634, 171.779624, 228.119789, 287.479136, 313.303404,
])

LIN_THETA_BC_PHASE_PAR = np.array([
    0.725058, 0.828842, 1.007676, 1.099670, 1.154753,
    1.143379, 1.084963, 0.977670, 0.827105, 0.744513,
])
