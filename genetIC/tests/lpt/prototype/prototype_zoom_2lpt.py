#!/usr/bin/env python3
"""
Phase 0 prototype: 2LPT on a two-level zoom hierarchy vs a 256^3 periodic reference.

Implements Section 4.2 (Steps A-E) and Section 4.3 alternatives from HIGHER_ORDER_LPT_PLAN.md:
  - Base grid: periodic L = 64 Mpc/h, N0 = 64 (dx0 = 1.0 Mpc/h)
  - Zoom grid: x4 patch L1 = 16 Mpc/h, N1 = 64 (dx1 = 0.25 Mpc/h) at [24, 40)^3 Mpc/h
  - Reference: periodic L = 64 Mpc/h, N_ref = 256 (dx = 0.25 Mpc/h) carrying the exact same
    combined linear modes (Fermi low-passed base modes + Fermi high-passed zoom modes), solved
    spectrally with Orszag 3/2 dealiasing (384^3 padded grid).
  - Exact match to genetIC's Fermi filter family (FRACTIONAL_K_SPLIT=0.3,
    FRACTIONAL_FILTER_TEMPERATURE=0.1, FILTER_ON_COARSE_GRID) and Catmull-Rom tricubic
    interpolation on cell centroids.

Compares:
  (a_lp)  Residual solve with Fermi low-passed parent prolongation:
          R^(1) = S_2^(1) - P[F_LP S_2^(0)],  Psi_2^(1) = P[F_LP Psi_2^(0)] + grad chi^(1)
          (eliminates coarse-Nyquist cubic-interpolation / boxcar-aliasing mismatch noted in Sec. 10)
  (a_raw) Unfiltered residual solve:
          R^(1) = S_2^(1) - P[S_2^(0)],        Psi_2^(1) = P[Psi_2^(0)] + grad chi^(1)
  (b)     Fermi filter split on Psi_2:
          Psi_2^(1) = F_HP Psi_2,patch^(1) + P[F_LP Psi_2^(0)]
  (c)     Naive per-level 2LPT + Fermi filter split (no combined Hessians)
across dealiasing modes (none, truncate 2/3, orszag base + none zoom, orszag all) and both
full ΛCDM CAMB power and pure long-wave (non-periodic patch) regimes.
"""

import json
import os
import numpy as np

FRACTIONAL_K_SPLIT = 0.3
FRACTIONAL_FILTER_TEMPERATURE = 0.1
G2_EDS = -3.0 / 7.0
AX3 = (0, 1, 2)


def irfft3(fk, N):
    return np.fft.irfftn(fk, s=(N, N, N), axes=AX3)


def rfft3(fr):
    return np.fft.rfftn(fr, axes=AX3)


def load_camb_pk(camb_file, ns=0.96, sigma8=0.817, z=99.0, Om=0.279, Ol=0.721):
    """Load CAMB transfer function and normalize P(k) at redshift z as genetIC does."""
    data = []
    with open(camb_file, "r") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = [float(x) for x in s.split()]
            if parts[0] > 0:
                data.append(parts)
    arr = np.array(data)
    k_tab = arr[:, 0]
    col = 6 if arr.shape[1] > 6 else 1
    T_tab = arr[:, col] / arr[0, 1]
    logk = np.log(k_tab)
    logT = np.log(np.abs(T_tab))

    def T_interp(k):
        out = np.zeros_like(k, dtype=np.float64)
        mask = (k > 0) & (k <= k_tab[-1])
        lk = np.log(np.clip(k[mask], k_tab[0], k_tab[-1]))
        out[mask] = np.exp(np.interp(lk, logk, logT))
        return out

    def growth(a):
        Hsq = Om / a**3 + (1.0 - Om - Ol) / a**2 + Ol
        return (
            2.5
            * a
            * (Om / a**3 / Hsq)
            / (
                (Om / Hsq / a**3) ** (4.0 / 7.0)
                - Ol / Hsq
                + (1.0 + 0.5 * Om / a**3 / Hsq) * (1.0 + Ol / Hsq / 70.0)
            )
        )

    a = 1.0 / (1.0 + z)
    d_norm = growth(a) / growth(1.0)

    R = 8.0
    kmax = min(k_tab[-1], 200.0 / R) * 0.999999
    kmin = k_tab[0] * 1.000001
    ks = np.linspace(kmin, kmax, 50000)
    dk = ks[1] - ks[0]
    kr = ks * R
    w = (np.sin(kr) - kr * np.cos(kr)) / (kr**3)
    t = T_interp(ks)
    s8_pre = np.sqrt(np.sum(ks ** (ns + 2.0) * w**2 * t**2) * (9.0 / (2.0 * np.pi**2)) * dk)
    amp = ((sigma8 / s8_pre) * d_norm) ** 2

    def pk_fn(k):
        p = np.zeros_like(k, dtype=np.float64)
        m = k > 0
        t_val = T_interp(k[m])
        p[m] = amp * (k[m] ** ns) * t_val**2
        return p

    return pk_fn


def k_grids_rfft(N, L):
    """Return kx, ky, kz, kx_d, ky_d, kz_d, k2, kmag for rfftn on cubic grid (N, L)."""
    kmin = 2.0 * np.pi / L
    ki = np.fft.fftfreq(N, d=1.0 / N).astype(np.float64)
    kz_i = np.arange(N // 2 + 1, dtype=np.float64)
    kx = ki[:, None, None] * kmin
    ky = ki[None, :, None] * kmin
    kz = kz_i[None, None, :] * kmin
    k2 = kx**2 + ky**2 + kz**2
    kmag = np.sqrt(k2)
    kx_d = kx.copy()
    ky_d = ky.copy()
    kz_d = kz.copy()
    if N % 2 == 0:
        kx_d[N // 2, :, :] = 0.0
        ky_d[:, N // 2, :] = 0.0
        kz_d[:, :, N // 2] = 0.0
    return kx, ky, kz, kx_d, ky_d, kz_d, k2, kmag


def fermi_lowpass(kmag, k_cut):
    temp = k_cut * FRACTIONAL_FILTER_TEMPERATURE
    arg = np.clip((kmag - k_cut) / temp, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(arg))


def fermi_highpass(kmag, k_cut):
    lp = fermi_lowpass(kmag, k_cut)
    return np.sqrt(np.maximum(0.0, 1.0 - lp * lp))


def catmull_rom_weights(t):
    """Exact 1D Catmull-Rom weights matching genetIC's tricubic.hpp."""
    t2 = t * t
    t3 = t2 * t
    w0 = -0.5 * t + t2 - 0.5 * t3
    w1 = 1.0 - 2.5 * t2 + 1.5 * t3
    w2 = 0.5 * t + 2.0 * t2 - 1.5 * t3
    w3 = -0.5 * t2 + 0.5 * t3
    return np.stack([w0, w1, w2, w3], axis=-1)


def prolong_tricubic_periodic(coarse_field, i0_xyz, N_fine, zoom_fac):
    """Exact Catmull-Rom tricubic interpolation matching genetIC Field::evaluateInterpolated."""
    N0 = coarse_field.shape[0]
    j = np.arange(N_fine, dtype=np.float64)

    def interp_1d_axis(arr, axis, i0):
        u = i0 + (j + 0.5) / zoom_fac - 0.5
        ip = np.floor(u).astype(np.int64)
        t = u - ip
        w = catmull_rom_weights(t)
        idx = np.stack([(ip + s) % N0 for s in (-1, 0, 1, 2)], axis=-1)
        taken = np.take(arr, idx, axis=axis)
        w_shape = [1] * taken.ndim
        w_shape[axis] = N_fine
        w_shape[axis + 1] = 4
        return np.sum(taken * w.reshape(w_shape), axis=axis + 1)

    tmp = interp_1d_axis(coarse_field, 0, i0_xyz[0])
    tmp = interp_1d_axis(tmp, 1, i0_xyz[1])
    return interp_1d_axis(tmp, 2, i0_xyz[2])


def restrict_fine_to_coarse(coarse_field, fine_field, i0_xyz, zoom_fac):
    """Replace coarse cells covered by fine_field with the exact cell average of fine_field."""
    out = coarse_field.copy()
    n_c = fine_field.shape[0] // zoom_fac
    r = zoom_fac
    avg = fine_field.reshape(n_c, r, n_c, r, n_c, r).mean(axis=(1, 3, 5))
    x0, y0, z0 = i0_xyz
    out[x0 : x0 + n_c, y0 : y0 + n_c, z0 : z0 + n_c] = avg
    return out


def rfft_pad_to_orszag(fk, N):
    """Pad rfftn array of shape (N, N, N//2+1) to M = 3*N//2 preserving real-space amplitude."""
    M = (3 * N) // 2
    fp = np.zeros((M, M, M // 2 + 1), dtype=np.complex128)
    nh = N // 2
    scale = (M / N) ** 3
    fk_c = fk.copy()
    fk_c[nh, :, :] = 0.0
    fk_c[:, nh, :] = 0.0
    fk_c[:, :, nh] = 0.0

    ix_pos = slice(0, nh)
    ix_neg_src = slice(nh + 1, N)
    ix_neg_dst = slice(M - (nh - 1), M)

    fp[ix_pos, ix_pos, :nh] = fk_c[ix_pos, ix_pos, :nh] * scale
    fp[ix_pos, ix_neg_dst, :nh] = fk_c[ix_pos, ix_neg_src, :nh] * scale
    fp[ix_neg_dst, ix_pos, :nh] = fk_c[ix_neg_src, ix_pos, :nh] * scale
    fp[ix_neg_dst, ix_neg_dst, :nh] = fk_c[ix_neg_src, ix_neg_src, :nh] * scale
    return fp, M


def rfft_unpad_from_orszag(fp, N):
    """Unpad rfftn array from M = 3*N//2 back to N, zeroing Nyquist modes."""
    M = fp.shape[0]
    nh = N // 2
    fk = np.zeros((N, N, nh + 1), dtype=np.complex128)
    scale = (N / M) ** 3

    ix_pos = slice(0, nh)
    ix_neg_src = slice(M - (nh - 1), M)
    ix_neg_dst = slice(nh + 1, N)

    fk[ix_pos, ix_pos, :nh] = fp[ix_pos, ix_pos, :nh] * scale
    fk[ix_pos, ix_neg_dst, :nh] = fp[ix_pos, ix_neg_src, :nh] * scale
    fk[ix_neg_dst, ix_pos, :nh] = fp[ix_neg_src, ix_pos, :nh] * scale
    fk[ix_neg_dst, ix_neg_dst, :nh] = fp[ix_neg_src, ix_neg_src, :nh] * scale
    return fk


def dealiased_square_real(field_r, dealias_mode):
    """Compute (field_r)^2 with 'none'/'truncate' (direct product) or 'orszag' (3/2 padding)."""
    N = field_r.shape[0]
    if dealias_mode == "orszag":
        fk = rfft3(field_r)
        fp, M = rfft_pad_to_orszag(fk, N)
        rp = irfft3(fp, M)
        sp = rfft3(rp * rp)
        sk = rfft_unpad_from_orszag(sp, N)
        return irfft3(sk, N)
    return field_r * field_r


def hessian_from_delta_k(delta_k, i, j, k_info, dealias_mode="none"):
    """Compute H_ij(k) = -k_i * k_j / k^2 * delta(k) (with Nyquist derivative zeroed)."""
    kx, ky, kz, kx_d, ky_d, kz_d, k2, _ = k_info
    kd = (kx_d, ky_d, kz_d)
    N = delta_k.shape[0]
    k_nyq = (N // 2) * float(kx[1, 0, 0])

    dk = delta_k
    if dealias_mode == "truncate":
        kc = (2.0 / 3.0) * k_nyq
        mask_23 = (np.abs(kx) <= kc) & (np.abs(ky) <= kc) & (np.abs(kz) <= kc)
        dk = np.where(mask_23, delta_k, 0.0)

    inv_k2 = np.zeros_like(k2)
    nz = k2 > 0
    inv_k2[nz] = 1.0 / k2[nz]
    return -kd[i] * kd[j] * inv_k2 * dk


def poisson_grad_from_source(source_r, g_factor, k_info):
    """Solve nabla^2 phi = g_factor * source_r and return Psi = nabla phi in real space."""
    N = source_r.shape[0]
    _, _, _, kx_d, ky_d, kz_d, k2, _ = k_info
    kd = (kx_d, ky_d, kz_d)
    sk = rfft3(source_r)
    inv_k2 = np.zeros_like(k2)
    nz = k2 > 0
    inv_k2[nz] = 1.0 / k2[nz]
    phi_k = -g_factor * sk * inv_k2
    return np.stack([irfft3(1j * kd[m] * phi_k, N) for m in range(3)], axis=0)


def compute_s2_single_grid(delta_k, k_info, dealias_mode):
    """Streamed trace-identity 2LPT source on a single periodic grid."""
    N = delta_k.shape[0]
    acc = np.zeros((N, N, N), dtype=np.float64)
    trH = np.zeros((N, N, N), dtype=np.float64)
    for i, j in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]:
        hk = hessian_from_delta_k(delta_k, i, j, k_info, dealias_mode)
        hr = irfft3(hk, N)
        w = 1.0 if i == j else 2.0
        if i == j:
            trH += hr
        acc -= w * dealiased_square_real(hr, dealias_mode)
        if i == 2 and j == 2:
            acc += dealiased_square_real(trH, dealias_mode)
    return 0.5 * acc


def draw_gaussian_real_field(rng, N, L, pk_fn):
    """Draw a real-space zero-mean Gaussian field with power spectrum pk_fn(k)."""
    wn = rng.standard_normal((N, N, N))
    k_info = k_grids_rfft(N, L)
    pk = pk_fn(k_info[7])
    delta_k = rfft3(wn) * np.sqrt(pk / (L**3))
    delta_k[0, 0, 0] = 0.0
    delta_r = irfft3(delta_k, N)
    return delta_r, rfft3(delta_r), k_info


def build_exact_reference_256(delta0_raw_k, delta1_raw_k, L0, N0, N1, zoom_fac, i0_xyz, k_cut):
    """Construct exact 256^3 periodic overdensity field matching the two-level modes."""
    N_ref = N0 * zoom_fac
    dx0 = L0 / N0
    dx1 = L0 / N_ref
    k_info_0 = k_grids_rfft(N0, L0)
    k_info_1 = k_grids_rfft(N1, L0 / zoom_fac)
    k_info_ref = k_grids_rfft(N_ref, L0)

    lp0 = fermi_lowpass(k_info_0[7], k_cut)
    d0_lp_k = delta0_raw_k * lp0
    nh0 = N0 // 2
    d0_lp_k[nh0, :, :] = 0.0
    d0_lp_k[:, nh0, :] = 0.0
    d0_lp_k[:, :, nh0] = 0.0

    shift = 0.5 * (dx1 - dx0)
    kx0, ky0, kz0 = k_info_0[0], k_info_0[1], k_info_0[2]
    d0_shifted = d0_lp_k * np.exp(1j * (kx0 + ky0 + kz0) * shift)

    d_ref_k = np.zeros((N_ref, N_ref, N_ref // 2 + 1), dtype=np.complex128)
    scale_ref = (N_ref / N0) ** 3
    ix_pos = slice(0, nh0)
    ix_neg_src = slice(nh0 + 1, N0)
    ix_neg_dst = slice(N_ref - (nh0 - 1), N_ref)

    d_ref_k[ix_pos, ix_pos, :nh0] = d0_shifted[ix_pos, ix_pos, :nh0] * scale_ref
    d_ref_k[ix_pos, ix_neg_dst, :nh0] = d0_shifted[ix_pos, ix_neg_src, :nh0] * scale_ref
    d_ref_k[ix_neg_dst, ix_pos, :nh0] = d0_shifted[ix_neg_src, ix_pos, :nh0] * scale_ref
    d_ref_k[ix_neg_dst, ix_neg_dst, :nh0] = d0_shifted[ix_neg_src, ix_neg_src, :nh0] * scale_ref
    d_ref_lp_r = irfft3(d_ref_k, N_ref)

    hp1 = fermi_highpass(k_info_1[7], k_cut)
    d1_hp_r = irfft3(delta1_raw_k * hp1, N1)
    tiled = np.tile(d1_hp_r, (zoom_fac, zoom_fac, zoom_fac))
    p0 = [c * zoom_fac for c in i0_xyz]
    tiled = np.roll(tiled, shift=(p0[0], p0[1], p0[2]), axis=AX3)

    d_ref_total_r = d_ref_lp_r + tiled
    return d_ref_total_r, rfft3(d_ref_total_r), k_info_ref


def run_two_level_2lpt(
    delta0_raw_k,
    delta1_raw_k,
    L0,
    N0,
    N1,
    zoom_fac,
    i0_xyz,
    k_cut,
    scheme="residual_lp",
    dealias_base="orszag",
    dealias_zoom="orszag",
):
    """
    Run 2LPT on the two-level (base + zoom) hierarchy.
    scheme:
      - 'residual_lp':  Plan 4.2 Steps A-E with Fermi low-passed parent source & displacement
      - 'residual_raw': Plan 4.2 Steps A-E without low-pass filter on parent source/displacement
      - 'filter_split': Plan 4.3(b) Fermi filter split on Psi_2
      - 'naive_per_level': Uncombined per-level 2LPT + Fermi filter split
    """
    L1 = L0 / zoom_fac
    k_info_0 = k_grids_rfft(N0, L0)
    k_info_1 = k_grids_rfft(N1, L1)
    lp0 = fermi_lowpass(k_info_0[7], k_cut)
    hp1 = fermi_highpass(k_info_1[7], k_cut)

    if scheme == "naive_per_level":
        s2_0 = compute_s2_single_grid(delta0_raw_k, k_info_0, dealias_base)
        s2_1 = compute_s2_single_grid(delta1_raw_k, k_info_1, dealias_zoom)
        psi2_0 = poisson_grad_from_source(s2_0, G2_EDS, k_info_0)
        psi2_1_raw = poisson_grad_from_source(s2_1, G2_EDS, k_info_1)
        psi2_1 = np.zeros_like(psi2_1_raw)
        for m in range(3):
            p0_lp = irfft3(rfft3(psi2_0[m]) * lp0, N0)
            p1_hp = irfft3(rfft3(psi2_1_raw[m]) * hp1, N1)
            psi2_1[m] = p1_hp + prolong_tricubic_periodic(p0_lp, i0_xyz, N1, zoom_fac)
        return psi2_0, psi2_1

    # Step A & B: Streamed combined Hessians -> S2 on both levels
    acc0 = np.zeros((N0, N0, N0), dtype=np.float64)
    trH0 = np.zeros((N0, N0, N0), dtype=np.float64)
    acc1 = np.zeros((N1, N1, N1), dtype=np.float64)
    trH1 = np.zeros((N1, N1, N1), dtype=np.float64)

    for i, j in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]:
        h0_k = hessian_from_delta_k(delta0_raw_k, i, j, k_info_0, "none")
        h1_k = hessian_from_delta_k(delta1_raw_k, i, j, k_info_1, "none")

        h0_lp_r = irfft3(h0_k * lp0, N0)
        h1_hp_r = irfft3(h1_k * hp1, N1)
        h1_comb_r = h1_hp_r + prolong_tricubic_periodic(h0_lp_r, i0_xyz, N1, zoom_fac)
        h0_comb_r = irfft3(h0_k, N0)

        if dealias_base == "truncate":
            kc0 = (2.0 / 3.0) * (N0 // 2) * (2.0 * np.pi / L0)
            m0 = (np.abs(k_info_0[0]) <= kc0) & (np.abs(k_info_0[1]) <= kc0) & (np.abs(k_info_0[2]) <= kc0)
            h0_comb_r = irfft3(np.where(m0, rfft3(h0_comb_r), 0.0), N0)
        if dealias_zoom == "truncate":
            kc1 = (2.0 / 3.0) * (N1 // 2) * (2.0 * np.pi / L1)
            m1 = (np.abs(k_info_1[0]) <= kc1) & (np.abs(k_info_1[1]) <= kc1) & (np.abs(k_info_1[2]) <= kc1)
            h1_comb_r = irfft3(np.where(m1, rfft3(h1_comb_r), 0.0), N1)

        w = 1.0 if i == j else 2.0
        if i == j:
            trH0 += h0_comb_r
            trH1 += h1_comb_r

        acc0 -= w * dealiased_square_real(h0_comb_r, dealias_base)
        acc1 -= w * dealiased_square_real(h1_comb_r, dealias_zoom)

        if i == 2 and j == 2:
            acc0 += dealiased_square_real(trH0, dealias_base)
            acc1 += dealiased_square_real(trH1, dealias_zoom)

    s2_0 = 0.5 * acc0
    s2_1 = 0.5 * acc1

    # Step C: Restrict fine source onto coarse grid in the overlap
    s2_0_cons = restrict_fine_to_coarse(s2_0, s2_1, i0_xyz, zoom_fac)
    psi2_0 = poisson_grad_from_source(s2_0_cons, G2_EDS, k_info_0)

    if scheme == "filter_split":
        psi2_1_raw = poisson_grad_from_source(s2_1, G2_EDS, k_info_1)
        psi2_1 = np.zeros_like(psi2_1_raw)
        for m in range(3):
            p0_lp = irfft3(rfft3(psi2_0[m]) * lp0, N0)
            p1_hp = irfft3(rfft3(psi2_1_raw[m]) * hp1, N1)
            psi2_1[m] = p1_hp + prolong_tricubic_periodic(p0_lp, i0_xyz, N1, zoom_fac)
        return psi2_0, psi2_1

    # Step D & E: Solve residual on fine patch
    if scheme == "residual_lp":
        s2_0_parent = irfft3(rfft3(s2_0_cons) * lp0, N0)
    elif scheme == "residual_raw":
        s2_0_parent = s2_0_cons
    else:
        raise ValueError(f"Unknown scheme: {scheme}")

    residual_1 = s2_1 - prolong_tricubic_periodic(s2_0_parent, i0_xyz, N1, zoom_fac)
    grad_chi_1 = poisson_grad_from_source(residual_1, G2_EDS, k_info_1)
    psi2_1 = np.zeros_like(grad_chi_1)
    for m in range(3):
        if scheme == "residual_lp":
            p0_m = irfft3(rfft3(psi2_0[m]) * lp0, N0)
        else:
            p0_m = psi2_0[m]
        psi2_1[m] = prolong_tricubic_periodic(p0_m, i0_xyz, N1, zoom_fac) + grad_chi_1[m]

    return psi2_0, psi2_1


def error_profile_by_edge_distance(psi_patch, psi_ref_patch, zoom_fac):
    """Compute RMS and max vector error |Psi_zoom - Psi_ref| / RMS(|Psi_ref|) vs edge distance."""
    N1 = psi_patch.shape[1]
    ref_rms = np.sqrt(np.mean(np.sum(psi_ref_patch**2, axis=0)))
    diff_mag = np.sqrt(np.sum((psi_patch - psi_ref_patch) ** 2, axis=0)) / ref_rms

    idx = np.arange(N1, dtype=np.float64)
    d1d = np.minimum(idx + 0.5, N1 - 0.5 - idx) / zoom_fac
    d3d = np.minimum(np.minimum(d1d[:, None, None], d1d[None, :, None]), d1d[None, None, :])

    n_shells = N1 // (2 * zoom_fac)
    profile = []
    for s in range(n_shells):
        mask = (d3d >= s) & (d3d < s + 1)
        vals = diff_mag[mask]
        profile.append(
            {
                "coarse_cells_from_edge": f"[{s}, {s+1})",
                "rms_rel_err": float(np.sqrt(np.mean(vals**2))),
                "max_rel_err": float(np.max(vals)),
            }
        )

    interior_mask = d3d >= 3.0
    deep_mask = d3d >= 4.0
    return {
        "ref_rms_mpc_h": float(ref_rms),
        "all_patch_rms_rel": float(np.sqrt(np.mean(diff_mag**2))),
        "interior_ge3c_rms_rel": float(np.sqrt(np.mean(diff_mag[interior_mask] ** 2))),
        "interior_ge3c_max_rel": float(np.max(diff_mag[interior_mask])),
        "interior_ge4c_rms_rel": float(np.sqrt(np.mean(diff_mag[deep_mask] ** 2))),
        "interior_ge4c_max_rel": float(np.max(diff_mag[deep_mask])),
        "shells": profile,
    }


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    camb_file = os.path.abspath(os.path.join(here, "..", "..", "camb_transfer_kmax40_z0.dat"))
    pk_fn = load_camb_pk(camb_file)

    L0, N0, N1, zoom_fac = 64.0, 64, 64, 4
    i0_xyz = (24, 24, 24)
    p0 = [c * zoom_fac for c in i0_xyz]
    sl = (slice(None), slice(p0[0], p0[0] + N1), slice(p0[1], p0[1] + N1), slice(p0[2], p0[2] + N1))
    sl_s = (slice(p0[0], p0[0] + N1), slice(p0[1], p0[1] + N1), slice(p0[2], p0[2] + N1))
    k_cut = FRACTIONAL_K_SPLIT * N0 * (2.0 * np.pi / L0)

    rng = np.random.default_rng(20261118)
    _, delta0_raw_k, k_info_0 = draw_gaussian_real_field(rng, N0, L0, pk_fn)
    _, delta1_raw_k, k_info_1 = draw_gaussian_real_field(rng, N1, L0 / zoom_fac, pk_fn)

    print("1. Building 256^3 exact periodic reference and solving spectral Orszag 2LPT (384^3 padded)...")
    d_ref_r, d_ref_k, k_info_ref = build_exact_reference_256(
        delta0_raw_k, delta1_raw_k, L0, N0, N1, zoom_fac, i0_xyz, k_cut
    )

    # Check 1LPT baseline
    lp0 = fermi_lowpass(k_info_0[7], k_cut)
    hp1 = fermi_highpass(k_info_1[7], k_cut)
    psi1_ref_patch = poisson_grad_from_source(d_ref_r, -1.0, k_info_ref)[sl]
    psi1_0 = poisson_grad_from_source(irfft3(delta0_raw_k, N0), -1.0, k_info_0)
    psi1_1_raw = poisson_grad_from_source(irfft3(delta1_raw_k, N1), -1.0, k_info_1)
    psi1_1_zoom = np.stack(
        [
            irfft3(rfft3(psi1_1_raw[m]) * hp1, N1)
            + prolong_tricubic_periodic(irfft3(rfft3(psi1_0[m]) * lp0, N0), i0_xyz, N1, zoom_fac)
            for m in range(3)
        ],
        axis=0,
    )
    err_1lpt = error_profile_by_edge_distance(psi1_1_zoom, psi1_ref_patch, zoom_fac)
    print(
        f"   1LPT baseline (tricubic vs spectral): interior (d>=3c) RMS = {err_1lpt['interior_ge3c_rms_rel']:.4e}, "
        f"Max = {err_1lpt['interior_ge3c_max_rel']:.4e}"
    )

    # Full 256^3 periodic reference and isolated zoom-solver reference (base outside patch, exact fine inside patch)
    s2_ref = compute_s2_single_grid(d_ref_k, k_info_ref, "orszag")
    psi2_ref_patch = poisson_grad_from_source(s2_ref, G2_EDS, k_info_ref)[sl]

    s2_hybrid = prolong_tricubic_periodic(compute_s2_single_grid(delta0_raw_k, k_info_0, "orszag"), (0, 0, 0), 256, 4)
    s2_hybrid[sl_s] = s2_ref[sl_s]
    psi2_hybrid_patch = poisson_grad_from_source(s2_hybrid, G2_EDS, k_info_ref)[sl]

    configs = [
        ("residual_lp_orszag_all", "residual_lp", "orszag", "orszag"),
        ("residual_lp_orszag_base_none_zoom", "residual_lp", "orszag", "none"),
        ("residual_lp_orszag_base_trunc_zoom", "residual_lp", "orszag", "truncate"),
        ("residual_lp_none_all", "residual_lp", "none", "none"),
        ("residual_lp_trunc_all", "residual_lp", "truncate", "truncate"),
        ("residual_raw_orszag_all", "residual_raw", "orszag", "orszag"),
        ("residual_raw_none_all", "residual_raw", "none", "none"),
        ("filter_split_orszag_all", "filter_split", "orszag", "orszag"),
        ("filter_split_none_all", "filter_split", "none", "none"),
        ("naive_per_level_orszag", "naive_per_level", "orszag", "orszag"),
    ]

    results = {"1lpt_baseline": err_1lpt, "full_power_vs_periodic256": {}, "full_power_vs_hybrid256": {}, "long_wave_only": {}}

    print("\n=== A. Full ΛCDM Power Spectrum (z=99) vs 256^3 Periodic Reference (and Solver-Only Hybrid Reference) ===")
    hdr = f"{'Configuration':35s} | {'All RMS':>9s} | {'d>=3c RMS':>9s} | {'d>=3c Max':>9s} | {'d>=4c RMS':>9s} | {'Solver d>=3c':>12s}"
    print(hdr)
    print("-" * len(hdr))
    for name, scheme, db, dz in configs:
        _, psi2_1 = run_two_level_2lpt(
            delta0_raw_k, delta1_raw_k, L0, N0, N1, zoom_fac, i0_xyz, k_cut,
            scheme=scheme, dealias_base=db, dealias_zoom=dz,
        )
        p_ref = error_profile_by_edge_distance(psi2_1, psi2_ref_patch, zoom_fac)
        p_hyb = error_profile_by_edge_distance(psi2_1, psi2_hybrid_patch, zoom_fac)
        results["full_power_vs_periodic256"][name] = p_ref
        results["full_power_vs_hybrid256"][name] = p_hyb
        print(
            f"{name:35s} | {p_ref['all_patch_rms_rel']:9.4e} | {p_ref['interior_ge3c_rms_rel']:9.4e} | "
            f"{p_ref['interior_ge3c_max_rel']:9.4e} | {p_ref['interior_ge4c_rms_rel']:9.4e} | {p_hyb['interior_ge3c_rms_rel']:12.4e}"
        )

    print("\n=== B. Shell-by-Shell RMS Relative Error of Psi_2 vs Distance from Patch Edge (Coarse Cells) ===")
    cols = [
        "residual_lp_orszag_all",
        "residual_lp_orszag_base_none_zoom",
        "residual_lp_none_all",
        "residual_raw_orszag_all",
        "filter_split_orszag_all",
        "filter_split_none_all",
        "naive_per_level_orszag",
    ]
    short_lbl = {
        "residual_lp_orszag_all": "res_lp(orsz_all)",
        "residual_lp_orszag_base_none_zoom": "res_lp(orsz0,none1)",
        "residual_lp_none_all": "res_lp(none_all)",
        "residual_raw_orszag_all": "res_raw(orsz_all)",
        "filter_split_orszag_all": "fsplit(orsz_all)",
        "filter_split_none_all": "fsplit(none_all)",
        "naive_per_level_orszag": "naive(orsz_all)",
    }
    print(f"{'Edge dist (coarse)':18s} | " + " | ".join(f"{short_lbl[c]:>19s}" for c in cols))
    print("-" * (21 + 22 * len(cols)))
    for s in range(len(results["full_power_vs_periodic256"]["residual_lp_orszag_all"]["shells"])):
        dl = results["full_power_vs_periodic256"]["residual_lp_orszag_all"]["shells"][s]["coarse_cells_from_edge"]
        vals = [f"{results['full_power_vs_periodic256'][c]['shells'][s]['rms_rel_err']:19.4e}" for c in cols]
        print(f"{dl:18s} | " + " | ".join(vals))

    # C. Pure long-wave test (strongly non-periodic across patch, exact mode match everywhere in box)
    d0_bl_k = np.where(k_info_0[7] < 0.5 * k_cut, delta0_raw_k, 0.0)
    zero_d1_k = np.zeros_like(delta1_raw_k)
    _, d_ref_bl_k, _ = build_exact_reference_256(d0_bl_k, zero_d1_k, L0, N0, N1, zoom_fac, i0_xyz, k_cut)
    psi2_ref_bl_patch = poisson_grad_from_source(
        compute_s2_single_grid(d_ref_bl_k, k_info_ref, "orszag"), G2_EDS, k_info_ref
    )[sl]

    print("\n=== C. Pure Long-Wave Test (k < 0.5 k_cut, exact modes everywhere in box) ===")
    for name, scheme, db, dz in [
        ("residual_lp_orszag_all", "residual_lp", "orszag", "orszag"),
        ("residual_lp_none_all", "residual_lp", "none", "none"),
        ("filter_split_orszag_all", "filter_split", "orszag", "orszag"),
        ("naive_per_level_orszag", "naive_per_level", "orszag", "orszag"),
    ]:
        _, psi2_1 = run_two_level_2lpt(
            d0_bl_k, zero_d1_k, L0, N0, N1, zoom_fac, i0_xyz, k_cut,
            scheme=scheme, dealias_base=db, dealias_zoom=dz,
        )
        p_bl = error_profile_by_edge_distance(psi2_1, psi2_ref_bl_patch, zoom_fac)
        results["long_wave_only"][name] = p_bl
        print(
            f"{name:35s} | All={p_bl['all_patch_rms_rel']:9.4e} | d>=3c RMS={p_bl['interior_ge3c_rms_rel']:9.4e} "
            f"(Max={p_bl['interior_ge3c_max_rel']:9.4e}) | d>=4c RMS={p_bl['interior_ge4c_rms_rel']:9.4e}"
        )

    out_json = os.path.join(here, "phase0_results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Phase 0 results to {out_json}")


if __name__ == "__main__":
    main()
