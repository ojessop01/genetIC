#!/usr/bin/env python3
"""
Comprehensive verification and benchmark suite for 2LPT and 3LPT in genetIC.

Prints '[PASS]/[FAIL] <name>: <value> (<tolerance>)' for every required check and exits non-zero
on any failure. All temporary runs and large scratch files are placed under --scratch-dir
(default: /cosma/apps/durham/dc-jess1/.tmp/agy_lpt/suite_work) and removed immediately after each test.
"""

import argparse
import filecmp
import glob
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import numpy as np
from scipy.integrate import solve_ivp

AX3 = (0, 1, 2)
FRACTIONAL_K_SPLIT = 0.3
FRACTIONAL_FILTER_TEMPERATURE = 0.1


# =============================================================================
# Test Harness State
# =============================================================================
class TestRecorder:
    def __init__(self):
        self.records = []
        self.n_fail = 0
        self.metrics = {}

    def check(self, name, passed, value_str, tol_str):
        tag = "PASS" if passed else "FAIL"
        line = f"[{tag}] {name}: {value_str} ({tol_str})"
        print(line, flush=True)
        self.records.append({"name": name, "passed": bool(passed), "value": value_str, "tolerance": tol_str})
        if not passed:
            self.n_fail += 1


# =============================================================================
# Independent Spectral Numpy LPT & Growth Reference
# =============================================================================
def solve_growth_scipy(Om, Ol, z):
    """Independent scipy RK45 integration of monofonIC's 1st-, 2nd-, and 3rd-order growth ODEs."""
    Ok = 1.0 - Om - Ol
    a_target = 1.0 / (1.0 + z)
    a0 = min(1e-7, 1e-4 * a_target)

    def E_fn(a):
        return np.sqrt(Om / (a**3) + Ok / (a**2) + Ol)

    def rhs(x, y):
        a = np.exp(x)
        Eh = E_fn(a)
        aE = a * Eh
        src = 1.5 * Om / (a * a * Eh)
        D, Dp, E2, E2p, Fa, Fap, Fb, Fbp, Fc = y
        return [
            Dp / aE,
            -Dp + src * D,
            E2p / aE,
            -E2p + src * (E2 - D * D),
            Fap / aE,
            -Fap + src * (Fa - 2.0 * D**3),
            Fbp / aE,
            -Fbp + src * (Fb + 2.0 * D**3 - 2.0 * E2 * D),
            (D * E2p - E2 * Dp) / aE,
        ]

    E0 = E_fn(a0)
    y0 = [
        a0,
        (a0**2) * E0,
        (-3.0 / 7.0) * a0**2,
        (-6.0 / 7.0) * (a0**3) * E0,
        (-1.0 / 3.0) * a0**3,
        (-1.0) * (a0**4) * E0,
        (10.0 / 21.0) * a0**3,
        (10.0 / 7.0) * (a0**4) * E0,
        (-1.0 / 7.0) * a0**3,
    ]
    sol_a = solve_ivp(rhs, (np.log(a0), np.log(a_target)), y0, method="DOP853", rtol=1e-12, atol=0.0)
    sol_1 = solve_ivp(rhs, (np.log(a0), 0.0), y0, method="DOP853", rtol=1e-12, atol=0.0)

    Dnow = sol_1.y[0, -1]
    D, Dp, E2, E2p, Fa, Fap, Fb, Fbp, Fc = sol_a.y[:, -1]
    Fcp = D * E2p - E2 * Dp
    Eh = E_fn(a_target)
    aE = a_target * Eh

    f1 = Dp / (aE * D)
    f2 = E2p / (aE * E2)
    f3a = Fap / (aE * Fa)
    f3b = Fbp / (aE * Fb)
    f3c = Fcp / (aE * Fc)

    vbase_gadget = 100.0 * Eh * np.sqrt(a_target)
    vbase_pec = 100.0 * Eh * a_target
    return {
        "D1": D / Dnow,
        "D2": E2 / Dnow**2,
        "g2": E2 / D**2,
        "g3a": Fa / D**3,
        "g3b": Fb / D**3,
        "g3c": Fc / D**3,
        "f1": f1,
        "f2": f2,
        "f3a": f3a,
        "f3b": f3b,
        "f3c": f3c,
        "vfac1_gadget": f1 * vbase_gadget,
        "vfac2_gadget": f2 * vbase_gadget,
        "vfac3a_gadget": f3a * vbase_gadget,
        "vfac3b_gadget": f3b * vbase_gadget,
        "vfac3c_gadget": f3c * vbase_gadget,
        "vfac1_pec": f1 * vbase_pec,
        "vfac2_pec": f2 * vbase_pec,
        "vfac3a_pec": f3a * vbase_pec,
        "vfac3b_pec": f3b * vbase_pec,
        "vfac3c_pec": f3c * vbase_pec,
    }


def k_grids_rfft(N, L):
    kmin = 2.0 * np.pi / L
    ki = np.fft.fftfreq(N, d=1.0 / N).astype(np.float64)
    kz_i = np.arange(N // 2 + 1, dtype=np.float64)
    kx = ki[:, None, None] * kmin
    ky = ki[None, :, None] * kmin
    kz = kz_i[None, None, :] * kmin
    k2 = kx**2 + ky**2 + kz**2
    kmag = np.sqrt(k2)
    kx_d, ky_d, kz_d = kx.copy(), ky.copy(), kz.copy()
    if N % 2 == 0:
        kx_d[N // 2, :, :] = 0.0
        ky_d[:, N // 2, :] = 0.0
        kz_d[:, :, N // 2] = 0.0
    return kx, ky, kz, kx_d, ky_d, kz_d, k2, kmag


def rfft3(fr):
    return np.fft.rfftn(fr, axes=AX3)


def irfft3(fk, N):
    return np.fft.irfftn(fk, s=(N, N, N), axes=AX3)


def pad_rfft_orszag(fk, N):
    M = 2 * ((3 * N + 2) // 4)
    nh = (N + 1) // 2
    fp = np.zeros((M, M, M // 2 + 1), dtype=np.complex128)
    scale = (M / N) ** 3
    fk_c = fk.copy()
    if N % 2 == 0:
        fk_c[N // 2, :, :] = 0.0
        fk_c[:, N // 2, :] = 0.0
        fk_c[:, :, N // 2] = 0.0
    pos = slice(0, nh)
    neg_src = slice(N - (nh - 1), N)
    neg_dst = slice(M - (nh - 1), M)
    fp[pos, pos, :nh] = fk_c[pos, pos, :nh] * scale
    fp[pos, neg_dst, :nh] = fk_c[pos, neg_src, :nh] * scale
    fp[neg_dst, pos, :nh] = fk_c[neg_src, pos, :nh] * scale
    fp[neg_dst, neg_dst, :nh] = fk_c[neg_src, neg_src, :nh] * scale
    return fp, M


def unpad_rfft_orszag(fp, N):
    M = fp.shape[0]
    nh = (N + 1) // 2
    fk = np.zeros((N, N, N // 2 + 1), dtype=np.complex128)
    inv_scale = (N / M) ** 3
    pos = slice(0, nh)
    neg_src = slice(M - (nh - 1), M)
    neg_dst = slice(N - (nh - 1), N)
    fk[pos, pos, :nh] = fp[pos, pos, :nh] * inv_scale
    fk[pos, neg_dst, :nh] = fp[pos, neg_src, :nh] * inv_scale
    fk[neg_dst, pos, :nh] = fp[neg_src, pos, :nh] * inv_scale
    fk[neg_dst, neg_dst, :nh] = fp[neg_src, neg_src, :nh] * inv_scale
    return fk


def mul_dealiased(a_r, b_r, mode="orszag"):
    N = a_r.shape[0]
    if mode == "none":
        return a_r * b_r
    if mode == "truncate":
        ki = np.abs(np.fft.fftfreq(N, d=1.0 / N))
        kz_i = np.arange(N // 2 + 1)
        kcut = N // 3
        mask = (ki[:, None, None] <= kcut) & (ki[None, :, None] <= kcut) & (kz_i[None, None, :] <= kcut)
        at = irfft3(np.where(mask, rfft3(a_r), 0.0), N)
        bt = irfft3(np.where(mask, rfft3(b_r), 0.0), N)
        return at * bt
    if mode == "orszag":
        pa, M = pad_rfft_orszag(rfft3(a_r), N)
        pb, _ = pad_rfft_orszag(rfft3(b_r), N)
        prod_p = irfft3(pa, M) * irfft3(pb, M)
        return irfft3(unpad_rfft_orszag(rfft3(prod_p), N), N)
    raise ValueError(mode)


def mul3_dealiased(a_r, b_r, c_r, mode="orszag"):
    return mul_dealiased(mul_dealiased(a_r, b_r, mode), c_r, mode)


def spectral_numpy_lpt(delta_r, L, growth, dealias="orszag"):
    """Independent spectral 1LPT, 2LPT, and 3LPT (3a, 3b, 3c) directly from delta(x)."""
    N = delta_r.shape[0]
    kx, ky, kz, kxd, kyd, kzd, k2, kmag = k_grids_rfft(N, L)
    kd = (kxd, kyd, kzd)
    inv_k2 = np.zeros_like(k2)
    nz = k2 > 0
    inv_k2[nz] = 1.0 / k2[nz]

    dk = rfft3(delta_r)
    dk[0, 0, 0] = 0.0

    # 1LPT: phi1(k) = +delta(k)/k^2, Psi1 = i kd phi1
    phi1_k = dk * inv_k2
    psi1 = np.stack([irfft3(1j * kd[m] * phi1_k, N) for m in range(3)], axis=0)

    # H^(1)_ij = -kd_i kd_j delta(k)/k^2
    H1 = {}
    for i in range(3):
        for j in range(i, 3):
            hr = irfft3(-kd[i] * kd[j] * phi1_k, N)
            H1[(i, j)] = hr
            H1[(j, i)] = hr

    # 2LPT explicit sum over i < j (independent of streamed trace form)
    s2_r = (
        mul_dealiased(H1[(0, 0)], H1[(1, 1)], dealias)
        + mul_dealiased(H1[(0, 0)], H1[(2, 2)], dealias)
        + mul_dealiased(H1[(1, 1)], H1[(2, 2)], dealias)
        - mul_dealiased(H1[(0, 1)], H1[(0, 1)], dealias)
        - mul_dealiased(H1[(0, 2)], H1[(0, 2)], dealias)
        - mul_dealiased(H1[(1, 2)], H1[(1, 2)], dealias)
    )
    s2_k = rfft3(s2_r)
    phi2_unit_k = -s2_k * inv_k2
    phi2_k = growth["g2"] * phi2_unit_k
    psi2 = np.stack([irfft3(1j * kd[m] * phi2_k, N) for m in range(3)], axis=0)

    # Unscaled H_tilde^(2)_ij = +kd_i kd_j S_2(k)/k^2 = -kd_i kd_j phi2_unit_k
    H2 = {}
    for i in range(3):
        for j in range(i, 3):
            hr = irfft3(-kd[i] * kd[j] * phi2_unit_k, N)
            H2[(i, j)] = hr
            H2[(j, i)] = hr

    # 3a: explicit determinant expansion (5 triple products, as monofonIC lines 558-562)
    s3a_r = (
        mul3_dealiased(H1[(0, 0)], H1[(1, 1)], H1[(2, 2)], dealias)
        + 2.0 * mul3_dealiased(H1[(0, 1)], H1[(0, 2)], H1[(1, 2)], dealias)
        - mul3_dealiased(H1[(1, 2)], H1[(1, 2)], H1[(0, 0)], dealias)
        - mul3_dealiased(H1[(0, 2)], H1[(0, 2)], H1[(1, 1)], dealias)
        - mul3_dealiased(H1[(0, 1)], H1[(0, 1)], H1[(2, 2)], dealias)
    )
    phi3a_k = -growth["g3a"] * rfft3(s3a_r) * inv_k2
    psi3a = np.stack([irfft3(1j * kd[m] * phi3a_k, N) for m in range(3)], axis=0)

    # 3b: explicit monofonIC lines 572-577
    s3b_r = (
        0.5 * mul_dealiased(H1[(0, 0)], H2[(1, 1)] + H2[(2, 2)], dealias)
        + 0.5 * mul_dealiased(H1[(1, 1)], H2[(2, 2)] + H2[(0, 0)], dealias)
        + 0.5 * mul_dealiased(H1[(2, 2)], H2[(0, 0)] + H2[(1, 1)], dealias)
        - mul_dealiased(H1[(0, 1)], H2[(0, 1)], dealias)
        - mul_dealiased(H1[(0, 2)], H2[(0, 2)], dealias)
        - mul_dealiased(H1[(1, 2)], H2[(1, 2)], dealias)
    )
    phi3b_k = -growth["g3b"] * rfft3(s3b_r) * inv_k2
    psi3b = np.stack([irfft3(1j * kd[m] * phi3b_k, N) for m in range(3)], axis=0)

    # 3c: explicit monofonIC lines 584-595 + curl (line 910)
    A3_k = []
    for i in range(3):
        j = (i + 1) % 3
        k = (i + 2) % 3
        s3c_i = (
            mul_dealiased(H2[(i, j)], H1[(i, k)], dealias)
            - mul_dealiased(H2[(i, k)], H1[(i, j)], dealias)
            + mul_dealiased(H1[(j, k)], H2[(j, j)] - H2[(k, k)], dealias)
            - mul_dealiased(H2[(j, k)], H1[(j, j)] - H1[(k, k)], dealias)
        )
        A3_k.append(-growth["g3c"] * rfft3(s3c_i) * inv_k2)

    psi3c = np.zeros((3, N, N, N), dtype=np.float64)
    for i in range(3):
        j = (i + 1) % 3
        k = (i + 2) % 3
        psi3c[i] = irfft3(1j * kd[j] * A3_k[k] - 1j * kd[k] * A3_k[j], N)

    return {
        "psi1": psi1,
        "psi2": psi2,
        "psi3a": psi3a,
        "psi3b": psi3b,
        "psi3c": psi3c,
        "psi3": psi3a + psi3b + psi3c,
    }


# =============================================================================
# I/O & Execution Helpers
# =============================================================================
def run_genetic(binary, param_path, cwd, env_threads=32, measure_rss=False):
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(env_threads)
    cmd = [binary, param_path]
    if measure_rss:
        cmd = ["/usr/bin/time", "-v"] + cmd
    proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    combined = proc.stdout + "\n" + proc.stderr
    if proc.returncode != 0:
        raise RuntimeError(f"genetIC failed ({proc.returncode}) in {cwd}:\n{combined}")
    rss_kb = None
    if measure_rss:
        m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", combined)
        if m:
            rss_kb = int(m.group(1))
    return combined, rss_kb


def read_grafic_scalar(filepath):
    with open(filepath, "rb") as f:
        rec0 = struct.unpack("<i", f.read(4))[0]
        assert rec0 == 44, f"Unexpected grafic header length {rec0}"
        nx, ny, nz = struct.unpack("<iii", f.read(12))
        dx, x0, y0, z0, a, Om, Ol, h0 = struct.unpack("<ffffffff", f.read(32))
        rec1 = struct.unpack("<i", f.read(4))[0]
        assert rec1 == 44
        slices = []
        expected = 4 * nx * ny
        for _ in range(nz):
            r0 = struct.unpack("<i", f.read(4))[0]
            assert r0 == expected
            plane = np.frombuffer(f.read(expected), dtype=np.float32).reshape(ny, nx)
            r1 = struct.unpack("<i", f.read(4))[0]
            assert r1 == expected
            slices.append(plane)
    # slices is (nz, ny, nx) -> transpose to (nx, ny, nz)
    arr = np.stack(slices, axis=0).transpose(2, 1, 0).astype(np.float64)
    hdr = {"nx": nx, "ny": ny, "nz": nz, "dx": dx, "x0": x0, "y0": y0, "z0": z0, "a": a, "Om": Om, "Ol": Ol, "h0": h0}
    return hdr, arr


def read_grafic_box(gdir):
    hdr, px = read_grafic_scalar(os.path.join(gdir, "ic_poscx"))
    _, py = read_grafic_scalar(os.path.join(gdir, "ic_poscy"))
    _, pz = read_grafic_scalar(os.path.join(gdir, "ic_poscz"))
    _, vx = read_grafic_scalar(os.path.join(gdir, "ic_velcx"))
    _, vy = read_grafic_scalar(os.path.join(gdir, "ic_velcy"))
    _, vz = read_grafic_scalar(os.path.join(gdir, "ic_velcz"))
    _, deltab = read_grafic_scalar(os.path.join(gdir, "ic_deltab"))
    return hdr, np.stack([px, py, pz], axis=0), np.stack([vx, vy, vz], axis=0), deltab


def divergence_spectral(vec_r, L):
    N = vec_r.shape[1]
    _, _, _, kxd, kyd, kzd, _, _ = k_grids_rfft(N, L)
    div_k = 1j * (kxd * rfft3(vec_r[0]) + kyd * rfft3(vec_r[1]) + kzd * rfft3(vec_r[2]))
    return div_k, irfft3(div_k, N)


def curl_spectral(vec_r, L):
    N = vec_r.shape[1]
    _, _, _, kxd, kyd, kzd, _, _ = k_grids_rfft(N, L)
    kd = (kxd, kyd, kzd)
    vk = [rfft3(vec_r[m]) for m in range(3)]
    ck = [1j * kd[(i + 1) % 3] * vk[(i + 2) % 3] - 1j * kd[(i + 2) % 3] * vk[(i + 1) % 3] for i in range(3)]
    cr = np.stack([irfft3(ck[i], N) for i in range(3)], axis=0)
    return ck, cr


def shell_ratio_stats(fk_test, fk_ref, L, kmax_frac=0.95):
    """Compute per-k-shell transfer ratio Re<test * conj(ref)> / <|ref|^2> across shells."""
    N = fk_test.shape[0]
    kmin = 2.0 * np.pi / L
    _, _, _, _, _, _, _, kmag = k_grids_rfft(N, L)
    kz_idx = np.arange(N // 2 + 1)[None, None, :]
    weight = np.broadcast_to(
        np.where((kz_idx == 0) | ((N % 2 == 0) & (kz_idx == N // 2)), 1.0, 2.0), kmag.shape
    )

    k_nyq = (N // 2) * kmin
    k_upper = kmax_frac * k_nyq
    n_bins = max(4, int((N // 2) * kmax_frac) - 1)
    edges = np.linspace(kmin * 0.999, k_upper, n_bins + 1)

    ratios = []
    for b in range(n_bins):
        m = (kmag >= edges[b]) & (kmag < edges[b + 1])
        if not np.any(m):
            continue
        num = np.sum(weight[m] * np.real(fk_test[m] * np.conj(fk_ref[m])))
        den = np.sum(weight[m] * (np.abs(fk_ref[m]) ** 2))
        if den > 0:
            ratios.append(float(num / den))
    ratios = np.array(ratios)
    return float(np.max(np.abs(ratios - 1.0))), float(np.mean(ratios)), ratios.tolist()


def vector_corr(a, b):
    num = float(np.sum(a * b))
    den = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
    return num / den if den > 0 else 0.0


def dirs_byte_identical(dir_a, dir_b, ignore_names=("IC_output.txt", "IC_output.params")):
    """Recursively verify every output file in dir_a and dir_b is byte-for-byte identical."""
    rel_a = []
    for root, _, files in os.walk(dir_a):
        for fn in sorted(files):
            if fn in ignore_names or fn == "paramfile.txt":
                continue
            rel_a.append(os.path.relpath(os.path.join(root, fn), dir_a))
    rel_b = []
    for root, _, files in os.walk(dir_b):
        for fn in sorted(files):
            if fn in ignore_names or fn == "paramfile.txt":
                continue
            rel_b.append(os.path.relpath(os.path.join(root, fn), dir_b))
    rel_a.sort()
    rel_b.sort()
    if rel_a != rel_b or len(rel_a) == 0:
        return False, f"file list mismatch ({rel_a} vs {rel_b})"
    for rel in rel_a:
        fa = os.path.join(dir_a, rel)
        fb = os.path.join(dir_b, rel)
        if rel.endswith(".tipsy"):
            # Upstream tipsy.hpp leaves 4 C++ struct-alignment padding bytes [28:32] uninitialised on stack (ASLR);
            # compare all 28 header-field bytes [0:28] and all particle bytes [32:] bit-for-bit.
            ba = open(fa, "rb").read()
            bb = open(fb, "rb").read()
            if len(ba) != len(bb) or ba[:28] != bb[:28] or ba[32:] != bb[32:]:
                return False, f"byte mismatch in {rel}"
        elif not filecmp.cmp(fa, fb, shallow=False):
            return False, f"byte mismatch in {rel}"
    return True, f"{len(rel_a)} files byte-identical"


def read_gadget_flag_ic_info(gadget_path):
    with open(gadget_path, "rb") as f:
        blk = struct.unpack("<i", f.read(4))[0]
        assert blk == 256
        hdr = f.read(256)
        # Offset 200..204 in io_header_3 is flag_ic_info
        flag_ic_info = struct.unpack("<i", hdr[200:204])[0]
    return flag_ic_info


def read_gadget3_by_type(gadget_path):
    """Read single-file Gadget-3 binary positions, velocities, and IDs split by particle type 0..5."""
    with open(gadget_path, "rb") as f:
        blk = struct.unpack("<i", f.read(4))[0]
        assert blk == 256
        hdr = f.read(256)
        assert struct.unpack("<i", f.read(4))[0] == 256
        npart = struct.unpack("<6i", hdr[0:24])
        boxsize = struct.unpack("<d", hdr[128:136])[0]
        n_tot = sum(npart)

        b_pos = struct.unpack("<i", f.read(4))[0]
        assert b_pos == 12 * n_tot
        pos = np.frombuffer(f.read(b_pos), dtype=np.float32).reshape(n_tot, 3).astype(np.float64)
        assert struct.unpack("<i", f.read(4))[0] == b_pos

        b_vel = struct.unpack("<i", f.read(4))[0]
        assert b_vel == 12 * n_tot
        vel = np.frombuffer(f.read(b_vel), dtype=np.float32).reshape(n_tot, 3).astype(np.float64)
        assert struct.unpack("<i", f.read(4))[0] == b_vel

        b_id = struct.unpack("<i", f.read(4))[0]
        id_dtype = np.uint64 if b_id == 8 * n_tot else np.uint32
        ids = np.frombuffer(f.read(b_id), dtype=id_dtype).copy()
        assert struct.unpack("<i", f.read(4))[0] == b_id

    by_type = {}
    off = 0
    for pt in range(6):
        cnt = npart[pt]
        by_type[pt] = {
            "pos": pos[off : off + cnt],
            "vel": vel[off : off + cnt],
            "ids": ids[off : off + cnt],
        }
        off += cnt
    return {"npart": npart, "boxsize": boxsize, "by_type": by_type}


def wrap_periodic_diff(a, b, boxsize):
    d = a - b
    d -= boxsize * np.round(d / boxsize)
    return d


# =============================================================================
# Test 0: Growth Factors (EdS Limit & LCDM ODE Accuracy)
# =============================================================================
def run_test0_growth(rec, genetic_bin, camb_file, scratch):
    wdir = os.path.join(scratch, "t0_growth")
    os.makedirs(wdir, exist_ok=True)
    try:
        pfile = os.path.join(wdir, "eds.param")
        with open(pfile, "w") as f:
            f.write(
                f"Om 1.0\nOl 0.0\ns8 0.8\nzin 99\nrandom_seed 42\ncamb {camb_file}\n"
                f"lpt_order 3\noutdir ./\noutname eds\noutformat gadget3\nbasegrid 32.0 8\ndone\n"
            )
        log_eds, _ = run_genetic(genetic_bin, pfile, wdir)

        m2 = re.search(r"D2/D1\^2 = ([-+0-9.eE]+), f2 = ([-+0-9.eE]+)", log_eds)
        m1 = re.search(r"D1 = ([-+0-9.eE]+), f1 = ([-+0-9.eE]+)", log_eds)
        m3 = re.search(
            r"D3a/D1\^3 = ([-+0-9.eE]+) \(f3a = ([-+0-9.eE]+)\), "
            r"D3b/D1\^3 = ([-+0-9.eE]+) \(f3b = ([-+0-9.eE]+)\), "
            r"D3c/D1\^3 = ([-+0-9.eE]+) \(f3c = ([-+0-9.eE]+)\)",
            log_eds,
        )
        assert m1 and m2 and m3, f"Could not parse growth log:\n{log_eds}"
        g2, f2 = float(m2.group(1)), float(m2.group(2))
        f1 = float(m1.group(2))
        g3a, f3a = float(m3.group(1)), float(m3.group(2))
        g3b, f3b = float(m3.group(3)), float(m3.group(4))
        g3c, f3c = float(m3.group(5)), float(m3.group(6))

        rec.check("0a_eds_g2", abs(g2 - (-3.0 / 7.0)) < 1e-5, f"D2/D1^2={g2:.8f} (err={abs(g2+3/7):.2e})", "tol 1e-5 vs -3/7")
        rec.check("0b_eds_f1_f2", max(abs(f1 - 1.0), abs(f2 - 2.0)) < 1e-5, f"f1={f1:.8f}, f2={f2:.8f}", "tol 1e-5 vs 1, 2")
        err3 = max(abs(g3a - (-1.0 / 3.0)), abs(g3b - (10.0 / 21.0)), abs(g3c - (-1.0 / 7.0)))
        err_f3 = max(abs(f3a - 3.0), abs(f3b - 3.0), abs(f3c - 3.0))
        rec.check(
            "0c_eds_3lpt_factors",
            err3 < 1e-5 and err_f3 < 1e-5,
            f"g3a={g3a:.7f}, g3b={g3b:.7f}, g3c={g3c:.7f}, f3=({f3a:.6f},{f3b:.6f},{f3c:.6f})",
            "tol 1e-5 vs (-1/3, +10/21, -1/7; f3=3)",
        )

        # Low-z LCDM check (z=1, Om=0.3, Ol=0.7) vs independent scipy DOP853
        pfile_lcdm = os.path.join(wdir, "lcdm_z1.param")
        with open(pfile_lcdm, "w") as f:
            f.write(
                f"Om 0.3\nOl 0.7\ns8 0.8\nzin 1.0\nrandom_seed 42\ncamb {camb_file}\n"
                f"lpt_order 3\noutdir ./\noutname lcdm\noutformat gadget3\nbasegrid 32.0 8\ndone\n"
            )
        log_lcdm, _ = run_genetic(genetic_bin, pfile_lcdm, wdir)
        ref = solve_growth_scipy(0.3, 0.7, 1.0)
        ml1 = re.search(r"D1 = ([-+0-9.eE]+), f1 = ([-+0-9.eE]+)", log_lcdm)
        ml2 = re.search(r"D2/D1\^2 = ([-+0-9.eE]+), f2 = ([-+0-9.eE]+)", log_lcdm)
        ml3 = re.search(
            r"D3a/D1\^3 = ([-+0-9.eE]+) \(f3a = ([-+0-9.eE]+)\), "
            r"D3b/D1\^3 = ([-+0-9.eE]+) \(f3b = ([-+0-9.eE]+)\), "
            r"D3c/D1\^3 = ([-+0-9.eE]+) \(f3c = ([-+0-9.eE]+)\)",
            log_lcdm,
        )
        max_rel_lcdm = max(
            abs(float(ml1.group(1)) - ref["D1"]) / abs(ref["D1"]),
            abs(float(ml1.group(2)) - ref["f1"]) / abs(ref["f1"]),
            abs(float(ml2.group(1)) - ref["g2"]) / abs(ref["g2"]),
            abs(float(ml2.group(2)) - ref["f2"]) / abs(ref["f2"]),
            abs(float(ml3.group(1)) - ref["g3a"]) / abs(ref["g3a"]),
            abs(float(ml3.group(3)) - ref["g3b"]) / abs(ref["g3b"]),
            abs(float(ml3.group(5)) - ref["g3c"]) / abs(ref["g3c"]),
        )
        rec.check("0d_lcdm_z1_growth_vs_scipy", max_rel_lcdm < 1e-5, f"max_rel_err={max_rel_lcdm:.2e} (f1={float(ml1.group(2)):.6f}, f2={float(ml2.group(2)):.6f})", "tol 1e-5")

        rec.metrics["growth"] = {
            "eds": {"g2": g2, "f1": f1, "f2": f2, "g3a": g3a, "g3b": g3b, "g3c": g3c, "f3a": f3a, "f3b": f3b, "f3c": f3c},
            "lcdm_z1_max_rel_err": max_rel_lcdm,
            "lcdm_z1_ref": ref,
        }
    finally:
        shutil.rmtree(wdir, ignore_errors=True)


# =============================================================================
# Test 1: Byte-Identical Regression vs Baseline Binary
# =============================================================================
def run_test1_regression(rec, baseline_bin, genetic_bin, camb_file, scratch):
    wdir = os.path.join(scratch, "t1_regression")
    os.makedirs(wdir, exist_ok=True)
    try:
        cases = [
            (
                "1a_single_grid_gadget",
                f"Om 0.279\nOl 0.721\ns8 0.817\nzin 99\nrandom_seed 42\ncamb {camb_file}\n"
                f"outdir ./\noutname reg1\noutformat gadget3\nbasegrid 50.0 16\ndone\n",
            ),
            (
                "1b_zoom_modified_gadget_and_tipsy",
                f"Om 0.279\nOl 0.721\ns8 0.817\nzin 99\nrandom_seed 101\ncamb {camb_file}\n"
                f"outdir ./\noutname reg2\noutformat gadget3\nbasegrid 50.0 16\n"
                f"centre 25 25 25\nselect_sphere 6\nzoomgrid 2 16\n"
                f"centre 25 25 25\nselect_sphere 3\nmodify overdensity relative 1.5\nmodify vx absolute 50.0\ndone\n",
            ),
            (
                "1c_grafic_zoom_sub_supersample",
                f"Om 0.279\nOl 0.721\nOb 0.045\ns8 0.817\nzin 99\nrandom_seed 777\ncamb {camb_file}\n"
                f"outdir ./\noutname reg3\noutformat grafic\nsubsample 2\nsupersample 2\n"
                f"basegrid 50.0 8\ncentre 25 25 25\nselect_sphere 8\nzoomgrid 4 8\ndone\n",
            ),
        ]

        for label, body in cases:
            d_base = os.path.join(wdir, label + "_base")
            d_def = os.path.join(wdir, label + "_default")
            d_ord1 = os.path.join(wdir, label + "_order1")
            n_thr = 1 if "supersample" in body else 32
            for d, extra in [(d_base, ""), (d_def, ""), (d_ord1, "lpt_order 1\n")]:
                os.makedirs(d, exist_ok=True)
                pf = os.path.join(d, "paramfile.txt")
                with open(pf, "w") as f:
                    f.write(extra + body)
                run_genetic(baseline_bin if d == d_base else genetic_bin, pf, d, env_threads=n_thr)

            ok_def, msg_def = dirs_byte_identical(d_base, d_def)
            ok_ord1, msg_ord1 = dirs_byte_identical(d_base, d_ord1)
            rec.check(
                f"1_reg_{label}",
                ok_def and ok_ord1,
                f"default: {msg_def}; lpt_order 1: {msg_ord1}",
                "exact byte identity",
            )
            if label == "1a_single_grid_gadget":
                flag1 = read_gadget_flag_ic_info(os.path.join(d_ord1, "reg1.gadget3"))
                d_ord2 = os.path.join(wdir, label + "_order2")
                os.makedirs(d_ord2, exist_ok=True)
                pf2 = os.path.join(d_ord2, "paramfile.txt")
                with open(pf2, "w") as f:
                    f.write("lpt_order 2\n" + body)
                run_genetic(genetic_bin, pf2, d_ord2)
                flag2 = read_gadget_flag_ic_info(os.path.join(d_ord2, "reg1.gadget3"))
                rec.check(
                    "1d_gadget_header_flag_ic_info",
                    flag1 == 1 and flag2 == 5,
                    f"order1={flag1}, order2={flag2}",
                    "expected 1 (Zeldovich) and 5 (2LPT)",
                )
    finally:
        shutil.rmtree(wdir, ignore_errors=True)


def run_test1_grafic_pristine_regression(rec, pristine_bin, genetic_bin, camb_file, scratch):
    """Verify default grafic output (without relative modes or lpt_order, and with lpt_order 1) is
    byte-for-byte identical, file list included, to pristine upstream genetIC."""
    wdir = os.path.join(scratch, "t1_grafic_pristine")
    os.makedirs(wdir, exist_ok=True)
    expected_per_level = sorted(
        [
            "ic_deltab",
            "ic_particle_ids",
            "ic_poscx",
            "ic_poscy",
            "ic_poscz",
            "ic_pvar_00001",
            "ic_refmap",
            "ic_velcx",
            "ic_velcy",
            "ic_velcz",
        ]
    )
    try:
        cases = [
            (
                "1e_grafic_pristine_single_grid",
                32,
                f"Om 0.315\nOl 0.685\nOb 0.048\nhubble 0.673\ns8 0.81\nzin 99\nrandom_seed 31415\n"
                f"camb {camb_file}\npvar 0.001\noutdir ./\noutname greg_single\noutformat grafic\n"
                f"base_grid 25.0 16\ndone\n",
            ),
            (
                "1f_grafic_pristine_zoom_subsample",
                32,
                f"Om 0.315\nOl 0.685\nOb 0.048\nhubble 0.673\ns8 0.81\nzin 99\nrandom_seed 16180\n"
                f"camb {camb_file}\npvar 0.002\nsubsample 2\noutdir ./\noutname greg_zoom\noutformat grafic\n"
                f"base_grid 40.0 16\ncentre 20 20 20\nselect_sphere 5.0\nzoom_grid 4 16\ndone\n",
            ),
            (
                "1g_grafic_pristine_zoom_supersample_1thread",
                1,
                f"Om 0.315\nOl 0.685\nOb 0.048\nhubble 0.673\ns8 0.81\nzin 99\nrandom_seed 16180\n"
                f"camb {camb_file}\npvar 0.002\nsubsample 2\nsupersample 2\n"
                f"outdir ./\noutname greg_zoom_ss\noutformat grafic\n"
                f"base_grid 40.0 16\ncentre 20 20 20\nselect_sphere 5.0\nzoom_grid 4 16\ndone\n",
            ),
            (
                "1h_grafic_pristine_center_veloffset",
                32,
                f"Om 0.315\nOl 0.685\nOb 0.048\nhubble 0.673\ns8 0.81\nzin 99\nrandom_seed 27182\n"
                f"camb {camb_file}\nvelocity_offset 125.0 -70.0 35.0\npvar 0.0005\ncenter_output\n"
                f"outdir ./\noutname greg_center\noutformat grafic\n"
                f"base_grid 40.0 16\ncentre 11.5 27.0 16.5\nselect_sphere 4.5\nzoom_grid 2 16\ndone\n",
            ),
        ]

        grafic_reg_metrics = {}
        for label, n_thr, body in cases:
            d_pristine = os.path.join(wdir, label + "_pristine")
            d_def = os.path.join(wdir, label + "_default")
            d_ord1 = os.path.join(wdir, label + "_order1")
            for d, extra in [(d_pristine, ""), (d_def, ""), (d_ord1, "lpt_order 1\n")]:
                os.makedirs(d, exist_ok=True)
                pf = os.path.join(d, "paramfile.txt")
                with open(pf, "w") as f:
                    f.write(extra + body)
                run_genetic(pristine_bin if d == d_pristine else genetic_bin, pf, d, env_threads=n_thr)

            gdirs = sorted(glob.glob(os.path.join(d_def, "*.grafic_*")))
            filelist_ok = len(gdirs) > 0 and all(sorted(os.listdir(gd)) == expected_per_level for gd in gdirs)
            ok_def, msg_def = dirs_byte_identical(d_pristine, d_def)
            ok_ord1, msg_ord1 = dirs_byte_identical(d_pristine, d_ord1)
            rec.check(
                f"1_reg_{label}",
                filelist_ok and ok_def and ok_ord1,
                f"levels={len(gdirs)} (10 files/level={filelist_ok}); default: {msg_def}; lpt_order 1: {msg_ord1}",
                "exact byte & file-list identity vs pristine upstream",
            )
            grafic_reg_metrics[label] = {
                "threads": n_thr,
                "n_levels": len(gdirs),
                "filelist_10_per_level": filelist_ok,
                "default_msg": msg_def,
                "order1_msg": msg_ord1,
            }
        rec.metrics["grafic_pristine_regression"] = grafic_reg_metrics
    finally:
        shutil.rmtree(wdir, ignore_errors=True)


# =============================================================================
# Test 2: Single Plane Wave (1D Exactness of Zeldovich -> Psi_2 = 0, Psi_3 = 0)
# =============================================================================
def run_test2_plane_wave(rec, genetic_bin, camb_file, scratch):
    wdir = os.path.join(scratch, "t2_planewave")
    os.makedirs(wdir, exist_ok=True)
    try:
        L, N = 32.0, 16
        dx = L / N
        coords = (np.arange(N) + 0.5) * dx
        X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")

        waves = [
            ("2a_planewave_1d_axis", 0.15 * np.cos(2.0 * np.pi * 2.0 * X / L + 0.4)),
            ("2b_planewave_3d_oblique", 0.15 * np.cos(2.0 * np.pi * (X + 2.0 * Y + Z) / L - 0.7)),
        ]
        pw_metrics = {}
        for label, delta_in in waves:
            npy_path = os.path.join(wdir, f"{label}.npy")
            np.save(npy_path, delta_in.astype(np.float64))
            pos_by_order = {}
            for order in (1, 2, 3):
                odir = os.path.join(wdir, f"{label}_o{order}")
                os.makedirs(odir, exist_ok=True)
                pf = os.path.join(odir, "paramfile.txt")
                with open(pf, "w") as f:
                    f.write(
                        f"Om 0.3\nOl 0.7\nhubble 0.7\ns8 0.8\nzin 19\nrandom_seed 1\ncamb {camb_file}\n"
                        f"lpt_order {order}\noutdir ./\noutname pw\noutformat grafic\n"
                        f"basegrid {L} {N}\nimport_level 0 {npy_path}\ndone\n"
                    )
                run_genetic(genetic_bin, pf, odir)
                _, pos, _, _ = read_grafic_box(os.path.join(odir, f"pw.grafic_{N}"))
                pos_by_order[order] = pos

            psi1 = pos_by_order[1]
            psi2 = pos_by_order[2] - pos_by_order[1]
            psi3 = pos_by_order[3] - pos_by_order[2]
            rms1 = float(np.sqrt(np.mean(np.sum(psi1**2, axis=0))))
            rel2 = float(np.max(np.abs(psi2)) / rms1)
            rel3 = float(np.max(np.abs(psi3)) / rms1)
            pw_metrics[label] = {"psi1_rms": rms1, "psi2_max_over_psi1_rms": rel2, "psi3_max_over_psi1_rms": rel3}
            rec.check(
                f"{label}_psi2_zero",
                rel2 < 5e-7,
                f"max|Psi2|/rms|Psi1|={rel2:.3e}",
                "tol <= 5e-7 (float32 rounding)",
            )
            rec.check(
                f"{label}_psi3_zero",
                rel3 < 5e-7,
                f"max|Psi3|/rms|Psi1|={rel3:.3e}",
                "tol <= 5e-7 (float32 rounding)",
            )
        rec.metrics["plane_wave"] = pw_metrics
    finally:
        shutil.rmtree(wdir, ignore_errors=True)


# =============================================================================
# Test 3 & Test 4: Single Grid 2LPT & 3LPT vs Independent Spectral Numpy
# =============================================================================
def run_test3_4_single_grid(rec, genetic_bin, camb_file, scratch):
    wdir = os.path.join(scratch, "t34_single_grid")
    os.makedirs(wdir, exist_ok=True)
    try:
        L, N = 64.0, 32
        Om, Ol, h0, s8, z = 0.30, 0.70, 0.70, 0.82, 9.0
        growth = solve_growth_scipy(Om, Ol, z)

        def run_case(tag, order, dealias="orszag", term="all"):
            cdir = os.path.join(wdir, tag)
            os.makedirs(cdir, exist_ok=True)
            pf = os.path.join(cdir, "paramfile.txt")
            with open(pf, "w") as f:
                f.write(
                    f"Om {Om}\nOl {Ol}\nhubble {h0}\ns8 {s8}\nzin {z}\nrandom_seed 202611\ncamb {camb_file}\n"
                    f"lpt_order {order}\nlpt_dealias {dealias}\nlpt_3lpt_term {term}\n"
                    f"outdir ./\noutname sg\noutformat grafic\nbasegrid {L} {N}\ndone\ndump_grid 0\n"
                )
            run_genetic(genetic_bin, pf, cdir)
            _, pos, vel_pec, deltab = read_grafic_box(os.path.join(cdir, f"sg.grafic_{N}"))
            delta_f64 = np.load(os.path.join(cdir, "grid-0.npy"))
            shutil.rmtree(cdir, ignore_errors=True)
            return pos, vel_pec, deltab, delta_f64

        pos1, vel1, deltab1, delta_f64 = run_case("o1", 1)
        pos2, vel2, _, _ = run_case("o2_orszag", 2, "orszag")

        # Verify grafic deltab orientation matches grid-0.npy to float32 precision
        deltab_err = float(np.max(np.abs(deltab1 - delta_f64.astype(np.float32))))
        rec.check("3_grafic_orientation_sanity", deltab_err == 0.0, f"max_diff={deltab_err:.2e}", "exact 0.0")

        np_orszag = spectral_numpy_lpt(delta_f64, L, growth, "orszag")
        psi1_gen = pos1
        psi2_gen = pos2 - pos1

        # 2LPT vs numpy (Orszag)
        div2_gen_k, _ = divergence_spectral(psi2_gen, L)
        div2_np_k, _ = divergence_spectral(np_orszag["psi2"], L)
        max_dev_2, mean_rat_2, _ = shell_ratio_stats(div2_gen_k, div2_np_k, L)
        corr_2 = vector_corr(psi2_gen, np_orszag["psi2"])
        rec.check(
            "3a_single_2lpt_div_shell_ratio",
            max_dev_2 <= 1e-3,
            f"max|ratio-1|={max_dev_2:.3e} (mean={mean_rat_2:.7f})",
            "tol <= 1e-3",
        )
        rec.check(
            "3b_single_2lpt_correlation",
            corr_2 >= 0.9999,
            f"r={corr_2:.8f}",
            "tol >= 0.9999",
        )

        # Check 1LPT f1 velocity shift at order 2 AND 2LPT velocity = r2 * Psi2
        vel1_expected_pec = growth["vfac1_pec"] * psi1_gen
        vel2_term_gen_pec = vel2 - vel1_expected_pec
        vel2_term_expected_pec = growth["vfac2_pec"] * psi2_gen
        vel2_rel_err = float(
            np.sqrt(np.mean((vel2_term_gen_pec - vel2_term_expected_pec) ** 2))
            / np.sqrt(np.mean(vel2_term_expected_pec**2))
        )
        # Also verify order 1 used f=1 while order 2 used f1 != 1
        a_scale = 1.0 / (1.0 + z)
        vfac_f1_eq_1_pec = 100.0 * np.sqrt(Om / a_scale**3 + Ol) * a_scale
        vel1_o1_rel_err = float(
            np.sqrt(np.mean((vel1 - vfac_f1_eq_1_pec * psi1_gen) ** 2)) / np.sqrt(np.mean(vel1**2))
        )
        rec.check(
            "3c_single_2lpt_velocity_ratio",
            vel2_rel_err <= 1e-5 and vel1_o1_rel_err <= 1e-6,
            f"v2_rel_err={vel2_rel_err:.3e}, o1_f1_preserved_err={vel1_o1_rel_err:.3e} (f1={growth['f1']:.6f})",
            "tol <= 1e-5",
        )

        # Also test dealias='none' and dealias='truncate' match numpy
        for dmode, kfrac in [("none", 0.95), ("truncate", 0.60)]:
            pos2_m, _, _, _ = run_case(f"o2_{dmode}", 2, dmode)
            np_m = spectral_numpy_lpt(delta_f64, L, growth, dmode)
            d_gen_k, _ = divergence_spectral(pos2_m - pos1, L)
            d_np_k, _ = divergence_spectral(np_m["psi2"], L)
            mdev, _, _ = shell_ratio_stats(d_gen_k, d_np_k, L, kmax_frac=kfrac)
            cm = vector_corr(pos2_m - pos1, np_m["psi2"])
            rec.check(
                f"3d_single_2lpt_dealias_{dmode}",
                mdev <= 1e-3 and cm >= 0.9999,
                f"max|ratio-1|={mdev:.3e}, r={cm:.8f}",
                "tol <= 1e-3, r >= 0.9999",
            )

        # Test 4: Single grid 3LPT (each term 3a, 3b, 3c separately, plus combined all)
        pos3_a, vel3_a, _, _ = run_case("o3_a", 3, "orszag", "a")
        pos3_b, vel3_b, _, _ = run_case("o3_b", 3, "orszag", "b")
        pos3_c, vel3_c, _, _ = run_case("o3_c", 3, "orszag", "c")
        pos3_all, vel3_all, _, _ = run_case("o3_all", 3, "orszag", "all")

        psi3a_gen = pos3_a - pos2
        psi3b_gen = pos3_b - pos2
        psi3c_gen = pos3_c - pos2
        psi3all_gen = pos3_all - pos2

        t4_metrics = {}
        for tname, p_gen, p_np, v_tot, vfac_pec in [
            ("3a", psi3a_gen, np_orszag["psi3a"], vel3_a, growth["vfac3a_pec"]),
            ("3b", psi3b_gen, np_orszag["psi3b"], vel3_b, growth["vfac3b_pec"]),
        ]:
            dg_k, _ = divergence_spectral(p_gen, L)
            dn_k, _ = divergence_spectral(p_np, L)
            mdev, mrat, _ = shell_ratio_stats(dg_k, dn_k, L)
            corr = vector_corr(p_gen, p_np)
            v_term = v_tot - vel2
            v_exp = vfac_pec * p_gen
            v_err = float(np.sqrt(np.mean((v_term - v_exp) ** 2)) / np.sqrt(np.mean(v_exp**2)))
            t4_metrics[tname] = {"max_shell_dev": mdev, "mean_shell_ratio": mrat, "corr": corr, "vel_rel_err": v_err}
            rec.check(
                f"4_{tname}_div_shell_ratio_and_corr",
                mdev <= 1e-3 and corr >= 0.9999 and v_err <= 2e-4,
                f"max|ratio-1|={mdev:.3e}, r={corr:.8f}, vel_err={v_err:.3e}",
                "ratio <= 1e-3, r >= 0.9999",
            )

        # 3c is transverse (div Psi_3c = 0): check transversality AND curl shell ratio + vector correlation
        _, div3c_r = divergence_spectral(psi3c_gen, L)
        ck_gen, curl3c_r = curl_spectral(psi3c_gen, L)
        ck_np, _ = curl_spectral(np_orszag["psi3c"], L)
        transverse_ratio = float(
            np.sqrt(np.mean(div3c_r**2)) / np.sqrt(np.mean(np.sum(curl3c_r**2, axis=0)))
        )
        # Sum of curl components shell ratio
        c_devs = [shell_ratio_stats(ck_gen[m], ck_np[m], L)[0] for m in range(3)]
        mdev_3c = float(max(c_devs))
        corr_3c = vector_corr(psi3c_gen, np_orszag["psi3c"])
        v3c_err = float(
            np.sqrt(np.mean(((vel3_c - vel2) - growth["vfac3c_pec"] * psi3c_gen) ** 2))
            / np.sqrt(np.mean((growth["vfac3c_pec"] * psi3c_gen) ** 2))
        )
        t4_metrics["3c"] = {
            "max_curl_shell_dev": mdev_3c,
            "corr": corr_3c,
            "div_over_curl_rms": transverse_ratio,
            "vel_rel_err": v3c_err,
        }
        # Note: grafic ic_posc* files store float32 (~1.2e-7 ulp); psi3c = pos3_c - pos2 is ~100x smaller
        # than pos2, so float32 subtraction introduces ~5e-5 numerical divergence noise while curl matches to ~5e-6.
        rec.check(
            "4_3c_transverse_curl_ratio_and_corr",
            mdev_3c <= 1e-3 and corr_3c >= 0.9999 and transverse_ratio <= 2e-4 and v3c_err <= 2e-4,
            f"max|curl_ratio-1|={mdev_3c:.3e}, r={corr_3c:.8f}, div/curl={transverse_ratio:.2e}, vel_err={v3c_err:.3e}",
            "ratio <= 1e-3, r >= 0.9999, div/curl <= 2e-4 (float32)",
        )

        # Combined 3LPT check
        corr_3all = vector_corr(psi3all_gen, np_orszag["psi3"])
        add_err = float(
            np.sqrt(np.mean((psi3all_gen - (psi3a_gen + psi3b_gen + psi3c_gen)) ** 2))
            / np.sqrt(np.mean(psi3all_gen**2))
        )
        t4_metrics["all"] = {"corr": corr_3all, "additivity_rel_err": add_err}
        rec.check(
            "4_3all_combined_vs_numpy",
            corr_3all >= 0.9999 and add_err <= 2e-4,
            f"r={corr_3all:.8f}, additivity_err={add_err:.3e}",
            "r >= 0.9999, add_err <= 2e-4",
        )

        rec.metrics["single_grid_2lpt"] = {
            "max_shell_dev": max_dev_2,
            "mean_shell_ratio": mean_rat_2,
            "corr": corr_2,
            "vel2_rel_err": vel2_rel_err,
        }
        rec.metrics["single_grid_3lpt"] = t4_metrics
    finally:
        shutil.rmtree(wdir, ignore_errors=True)


# =============================================================================
# Test 5 & Test 6: Zoom vs Full Resolution Single Grid & Cross-Level Consistency
# =============================================================================
def build_matched_full_grid_from_raw(d0_raw_r, d1_raw_r, L0, zoom_fac, i0_xyz):
    """Construct exact periodic (N0 * zoom_fac)^3 overdensity matching genetIC's combined linear modes."""
    N0 = d0_raw_r.shape[0]
    N1 = d1_raw_r.shape[0]
    N_ref = N0 * zoom_fac
    dx0 = L0 / N0
    dx1 = L0 / N_ref
    k_cut = FRACTIONAL_K_SPLIT * N0 * (2.0 * np.pi / L0)

    k0 = k_grids_rfft(N0, L0)
    k1 = k_grids_rfft(N1, L0 / zoom_fac)

    lp0 = 1.0 / (1.0 + np.exp(np.clip((k0[7] - k_cut) / (FRACTIONAL_FILTER_TEMPERATURE * k_cut), -500.0, 500.0)))
    lp1_on_1 = 1.0 / (1.0 + np.exp(np.clip((k1[7] - k_cut) / (FRACTIONAL_FILTER_TEMPERATURE * k_cut), -500.0, 500.0)))
    hp1 = np.sqrt(np.maximum(0.0, 1.0 - lp1_on_1**2))

    d0_lp_k = rfft3(d0_raw_r) * lp0
    nh0 = N0 // 2
    d0_lp_k[nh0, :, :] = 0.0
    d0_lp_k[:, nh0, :] = 0.0
    d0_lp_k[:, :, nh0] = 0.0

    shift = 0.5 * (dx1 - dx0)
    d0_shifted = d0_lp_k * np.exp(1j * (k0[0] + k0[1] + k0[2]) * shift)

    d_ref_k = np.zeros((N_ref, N_ref, N_ref // 2 + 1), dtype=np.complex128)
    scale = (N_ref / N0) ** 3
    pos = slice(0, nh0)
    neg_src = slice(nh0 + 1, N0)
    neg_dst = slice(N_ref - (nh0 - 1), N_ref)
    d_ref_k[pos, pos, :nh0] = d0_shifted[pos, pos, :nh0] * scale
    d_ref_k[pos, neg_dst, :nh0] = d0_shifted[pos, neg_src, :nh0] * scale
    d_ref_k[neg_dst, pos, :nh0] = d0_shifted[neg_src, pos, :nh0] * scale
    d_ref_k[neg_dst, neg_dst, :nh0] = d0_shifted[neg_src, neg_src, :nh0] * scale

    d1_hp_r = irfft3(rfft3(d1_raw_r) * hp1, N1)
    tiled = np.tile(d1_hp_r, (zoom_fac, zoom_fac, zoom_fac))
    p0 = [c * zoom_fac for c in i0_xyz]
    tiled = np.roll(tiled, shift=(p0[0], p0[1], p0[2]), axis=AX3)
    return irfft3(d_ref_k, N_ref) + tiled


def shell_profile_patch(psi_zoom, psi_ref, zoom_fac):
    N1 = psi_zoom.shape[1]
    ref_rms = float(np.sqrt(np.mean(np.sum(psi_ref**2, axis=0))))
    rel_err = np.sqrt(np.sum((psi_zoom - psi_ref) ** 2, axis=0)) / ref_rms
    idx = np.arange(N1, dtype=np.float64)
    d1d = np.minimum(idx + 0.5, N1 - 0.5 - idx) / zoom_fac
    d3d = np.minimum(np.minimum(d1d[:, None, None], d1d[None, :, None]), d1d[None, None, :])
    shells = []
    for s in range(N1 // (2 * zoom_fac)):
        m = (d3d >= s) & (d3d < s + 1)
        shells.append(
            {
                "shell_coarse_cells": f"[{s},{s+1})",
                "rms_rel": float(np.sqrt(np.mean(rel_err[m] ** 2))),
                "max_rel": float(np.max(rel_err[m])),
            }
        )
    m_ge3 = d3d >= 3.0
    return {
        "ref_rms": ref_rms,
        "all_rms_rel": float(np.sqrt(np.mean(rel_err**2))),
        "interior_ge3c_rms_rel": float(np.sqrt(np.mean(rel_err[m_ge3] ** 2))),
        "interior_ge3c_max_rel": float(np.max(rel_err[m_ge3])),
        "shells": shells,
    }


def run_test5_6_zoom(rec, genetic_bin, camb_file, scratch):
    wdir = os.path.join(scratch, "t56_zoom")
    os.makedirs(wdir, exist_ok=True)
    try:
        # In genetIC, `zoomgrid <window_shrink> <N1>` sets L1 = L0 / window_shrink with N1^3 cells,
        # so cell-size refinement ratio is cell_ratio = (N1 * window_shrink) // N0.
        # Choose L0 = 64 Mpc/h, N0 = 32 (dx0 = 2.0), window_shrink = 2, N1 = 64 -> L1 = 32 Mpc/h (16 coarse cells across,
        # 8 coarse-cell shells [0..8) from patch boundary to center), cell_ratio = 4 (dx1 = 0.5), N_ref = 128^3.
        L0, N0, window_shrink, N1 = 64.0, 32, 2, 64
        cell_ratio = (N1 * window_shrink) // N0  # 4
        N_ref = N0 * cell_ratio  # 128

        raw_dir = os.path.join(wdir, "raw_draws")
        os.makedirs(raw_dir, exist_ok=True)
        pf_raw = os.path.join(raw_dir, "paramfile.txt")
        with open(pf_raw, "w") as f:
            f.write(
                f"Om 0.279\nOl 0.721\nhubble 0.7\ns8 0.817\nzin 19\nrandom_seed 314159\ncamb {camb_file}\n"
                f"outdir ./\noutname zraw\noutformat tipsy\n"
                f"basegrid {L0} {N0}\ncentre 32 32 32\nselect_sphere 6\nzoomgrid {window_shrink} {N1}\n"
                f"done\ndump_grid 0\ndump_grid 1\n"
            )
        run_genetic(genetic_bin, pf_raw, raw_dir)
        d0_raw = np.load(os.path.join(raw_dir, "grid-0.npy"))
        d1_comb_zoom = np.load(os.path.join(raw_dir, "grid-1.npy"))
        with open(os.path.join(raw_dir, "grid-info-1.txt")) as f:
            x_off, y_off, z_off, l1_box = [float(v) for v in f.readline().split()]
        shutil.rmtree(raw_dir, ignore_errors=True)

        hp_dir = os.path.join(wdir, "hp_draw")
        os.makedirs(hp_dir, exist_ok=True)
        pf_hp = os.path.join(hp_dir, "paramfile.txt")
        with open(pf_hp, "w") as f:
            f.write(
                f"Om 0.279\nOl 0.721\nhubble 0.7\ns8 0.817\nzin 19\nrandom_seed 314159\ncamb {camb_file}\n"
                f"outdir ./\noutname zhp\noutformat tipsy\n"
                f"basegrid {L0} {N0}\ncentre 32 32 32\nselect_sphere 6\nzoomgrid {window_shrink} {N1}\n"
                f"zero_level 0\ndone\ndump_grid 1\n"
            )
        run_genetic(genetic_bin, pf_hp, hp_dir)
        d1_hp_only = np.load(os.path.join(hp_dir, "grid-1.npy"))
        shutil.rmtree(hp_dir, ignore_errors=True)

        dx0 = L0 / N0
        dx1 = L0 / N_ref
        i0_xyz = (int(round(x_off / dx0)), int(round(y_off / dx0)), int(round(z_off / dx0)))
        p0 = [c * cell_ratio for c in i0_xyz]
        n_tile = N_ref // N1  # 128 // 64 = 2

        k_cut = FRACTIONAL_K_SPLIT * N0 * (2.0 * np.pi / L0)
        k0 = k_grids_rfft(N0, L0)
        lp0 = 1.0 / (1.0 + np.exp(np.clip((k0[7] - k_cut) / (FRACTIONAL_FILTER_TEMPERATURE * k_cut), -500.0, 500.0)))
        d0_lp_k = rfft3(d0_raw) * lp0
        nh0 = N0 // 2
        d0_lp_k[nh0, :, :] = 0.0
        d0_lp_k[:, nh0, :] = 0.0
        d0_lp_k[:, :, nh0] = 0.0
        shift = 0.5 * (dx1 - dx0)
        d0_shifted = d0_lp_k * np.exp(1j * (k0[0] + k0[1] + k0[2]) * shift)

        d_ref_k = np.zeros((N_ref, N_ref, N_ref // 2 + 1), dtype=np.complex128)
        scale = (N_ref / N0) ** 3
        pos = slice(0, nh0)
        neg_src = slice(nh0 + 1, N0)
        neg_dst = slice(N_ref - (nh0 - 1), N_ref)
        d_ref_k[pos, pos, :nh0] = d0_shifted[pos, pos, :nh0] * scale
        d_ref_k[pos, neg_dst, :nh0] = d0_shifted[pos, neg_src, :nh0] * scale
        d_ref_k[neg_dst, pos, :nh0] = d0_shifted[neg_src, pos, :nh0] * scale
        d_ref_k[neg_dst, neg_dst, :nh0] = d0_shifted[neg_src, neg_src, :nh0] * scale

        tiled_hp = np.roll(np.tile(d1_hp_only, (n_tile, n_tile, n_tile)), shift=(p0[0], p0[1], p0[2]), axis=AX3)
        delta_full_128 = irfft3(d_ref_k, N_ref) + tiled_hp
        full_npy = os.path.join(wdir, "delta_full_128.npy")
        np.save(full_npy, delta_full_128)

        sl_patch = (slice(None), slice(p0[0], p0[0] + N1), slice(p0[1], p0[1] + N1), slice(p0[2], p0[2] + N1))

        # Run genetIC on zoom (orders 1, 2, 3) AND full 128^3 single grid (orders 1, 2, 3)
        zoom_pos_coarse = {}
        zoom_pos_fine = {}
        full_pos_patch = {}
        for order in (1, 2, 3):
            zdir = os.path.join(wdir, f"zoom_o{order}")
            os.makedirs(zdir, exist_ok=True)
            pfz = os.path.join(zdir, "paramfile.txt")
            with open(pfz, "w") as f:
                f.write(
                    f"Om 0.279\nOl 0.721\nhubble 0.7\ns8 0.817\nzin 19\nrandom_seed 314159\ncamb {camb_file}\n"
                    f"lpt_order {order}\noutdir ./\noutname zm\noutformat grafic\n"
                    f"basegrid {L0} {N0}\ncentre 32 32 32\nselect_sphere 6\nzoomgrid {window_shrink} {N1}\ndone\n"
                )
            run_genetic(genetic_bin, pfz, zdir)
            _, pos_c, _, _ = read_grafic_box(os.path.join(zdir, f"zm.grafic_{N0}"))
            _, pos_f, _, _ = read_grafic_box(os.path.join(zdir, f"zm.grafic_{N_ref}"))
            zoom_pos_coarse[order] = pos_c
            zoom_pos_fine[order] = pos_f
            shutil.rmtree(zdir, ignore_errors=True)

            fdir = os.path.join(wdir, f"full_o{order}")
            os.makedirs(fdir, exist_ok=True)
            pff = os.path.join(fdir, "paramfile.txt")
            with open(pff, "w") as f:
                f.write(
                    f"Om 0.279\nOl 0.721\nhubble 0.7\ns8 0.817\nzin 19\nrandom_seed 1\ncamb {camb_file}\n"
                    f"lpt_order {order}\noutdir ./\noutname fl\noutformat grafic\n"
                    f"basegrid {L0} {N_ref}\nimport_level 0 {full_npy}\ndone\n" + ("dump_grid 0\n" if order == 1 else "")
                )
            run_genetic(genetic_bin, pff, fdir)
            _, pos_fl, _, _ = read_grafic_box(os.path.join(fdir, f"fl.grafic_{N_ref}"))
            if order == 1:
                d_fl = np.load(os.path.join(fdir, "grid-0.npy"))
                patch_d_diff = float(
                    np.sqrt(np.mean((d_fl[p0[0]:p0[0]+N1, p0[1]:p0[1]+N1, p0[2]:p0[2]+N1] - d1_comb_zoom) ** 2))
                    / np.sqrt(np.mean(d1_comb_zoom**2))
                )
                rec.check("5_mode_match_overdensity_patch", patch_d_diff <= 0.02, f"rms_rel_diff={patch_d_diff:.4e} (tricubic vs spectral)", "tol <= 0.02")
            full_pos_patch[order] = pos_fl[sl_patch]
            shutil.rmtree(fdir, ignore_errors=True)

        psi2_zoom_f = zoom_pos_fine[2] - zoom_pos_fine[1]
        psi2_full_f = full_pos_patch[2] - full_pos_patch[1]
        prof2 = shell_profile_patch(psi2_zoom_f, psi2_full_f, cell_ratio)

        psi3_zoom_f = zoom_pos_fine[3] - zoom_pos_fine[2]
        psi3_full_f = full_pos_patch[3] - full_pos_patch[2]
        prof3 = shell_profile_patch(psi3_zoom_f, psi3_full_f, cell_ratio)

        # Phase 0 measured interior (d >= 3 coarse cells) RMS ~ 2.9% and Max ~ 9.0% for x4 zoom vs full periodic
        # (including long-wave differences from shortxshort outside the patch + tricubic prolongation).
        # Justified tolerances: interior RMS <= 0.06, interior Max <= 0.20, and edge shell > interior shell (clear decay).
        decay2_ok = prof2["shells"][0]["rms_rel"] > 2.0 * prof2["interior_ge3c_rms_rel"]
        rec.check(
            "5a_zoom_vs_full_psi2_interior",
            prof2["interior_ge3c_rms_rel"] <= 0.06 and prof2["interior_ge3c_max_rel"] <= 0.20 and decay2_ok,
            f"d>=3c RMS={prof2['interior_ge3c_rms_rel']:.4f}, Max={prof2['interior_ge3c_max_rel']:.4f} (edge [0,1) RMS={prof2['shells'][0]['rms_rel']:.4f} -> center [7,8) RMS={prof2['shells'][-1]['rms_rel']:.4f})",
            "RMS <= 0.06, Max <= 0.20 (from Phase 0)",
        )

        decay3_ok = prof3["shells"][0]["rms_rel"] > 1.5 * prof3["interior_ge3c_rms_rel"]
        rec.check(
            "5b_zoom_vs_full_psi3_interior",
            prof3["interior_ge3c_rms_rel"] <= 0.12 and prof3["interior_ge3c_max_rel"] <= 0.40 and decay3_ok,
            f"d>=3c RMS={prof3['interior_ge3c_rms_rel']:.4f}, Max={prof3['interior_ge3c_max_rel']:.4f} (edge [0,1) RMS={prof3['shells'][0]['rms_rel']:.4f} -> center [7,8) RMS={prof3['shells'][-1]['rms_rel']:.4f})",
            "RMS <= 0.12, Max <= 0.40",
        )

        # Test 6: Cross-level consistency on N0 = 64, window_shrink = 2, N1 = 128 (32^3 coarse overlap, x4 cell ratio)
        # Note: in genetIC (including upstream 1LPT Zeldovich), the parent level retains its own independent random
        # draws in [k_split, k_Nyq,0] (k_split = 0.3 * N0 * k_min), so even 1LPT has interior overlap correlation ~0.985.
        L6, N0_6, ws_6, N1_6 = 64.0, 64, 2, 128
        cr_6 = (N1_6 * ws_6) // N0_6  # 4
        Nref_6 = N0_6 * cr_6  # 256
        dx0_6 = L6 / N0_6
        nc_6 = N1_6 // cr_6  # 32 coarse cells
        pos6_c, pos6_f = {}, {}
        c0_6 = 0
        for order in (1, 2, 3):
            z6dir = os.path.join(wdir, f"z6_o{order}")
            os.makedirs(z6dir, exist_ok=True)
            pf6 = os.path.join(z6dir, "paramfile.txt")
            with open(pf6, "w") as f:
                f.write(
                    f"Om 0.279\nOl 0.721\nhubble 0.7\ns8 0.817\nzin 19\nrandom_seed 314159\ncamb {camb_file}\n"
                    f"lpt_order {order}\noutdir ./\noutname zm6\noutformat grafic\n"
                    f"basegrid {L6} {N0_6}\ncentre 32 32 32\nselect_sphere 6\nzoomgrid {ws_6} {N1_6}\ndone\n"
                )
            run_genetic(genetic_bin, pf6, z6dir)
            hc6, pos6_c[order], _, _ = read_grafic_box(os.path.join(z6dir, f"zm6.grafic_{N0_6}"))
            hf6, pos6_f[order], _, _ = read_grafic_box(os.path.join(z6dir, f"zm6.grafic_{Nref_6}"))
            c0_6 = int(round((hf6["x0"] - hc6["x0"]) * 0.7 / dx0_6))
            shutil.rmtree(z6dir, ignore_errors=True)

        psi1_c_ov = pos6_c[1][:, c0_6:c0_6+nc_6, c0_6:c0_6+nc_6, c0_6:c0_6+nc_6]
        psi1_f_blk = pos6_f[1].reshape(3, nc_6, cr_6, nc_6, cr_6, nc_6, cr_6).mean(axis=(2, 4, 6))
        corr1_int = vector_corr(psi1_f_blk[:, 2:-2, 2:-2, 2:-2], psi1_c_ov[:, 2:-2, 2:-2, 2:-2])

        psi2_coarse_ov = (pos6_c[2] - pos6_c[1])[:, c0_6:c0_6+nc_6, c0_6:c0_6+nc_6, c0_6:c0_6+nc_6]
        psi2_fine_blk = (pos6_f[2] - pos6_f[1]).reshape(3, nc_6, cr_6, nc_6, cr_6, nc_6, cr_6).mean(axis=(2, 4, 6))

        corr_ov_all = vector_corr(psi2_fine_blk, psi2_coarse_ov)
        corr_ov_int = vector_corr(psi2_fine_blk[:, 2:-2, 2:-2, 2:-2], psi2_coarse_ov[:, 2:-2, 2:-2, 2:-2])
        amp_ratio_2 = float(
            np.sqrt(np.mean(psi2_fine_blk[:, 2:-2, 2:-2, 2:-2] ** 2))
            / np.sqrt(np.mean(psi2_coarse_ov[:, 2:-2, 2:-2, 2:-2] ** 2))
        )
        # Per-k-shell ratio on the 32^3 coarse overlap sub-box in the flat Fermi passband (k <= 0.60 * k_split,
        # where F_LP(k) >= 0.982), using an identical 3D Hann window on both fields to suppress non-periodic cube-edge leakage.
        L_ov = nc_6 * dx0_6
        kx_ov, ky_ov, kz_ov, _, _, _, _, kmag_ov = k_grids_rfft(nc_6, L_ov)
        kmin_ov = 2.0 * np.pi / L_ov
        ksplit_6 = FRACTIONAL_K_SPLIT * N0_6 * (2.0 * np.pi / L6)

        hann_1d = np.sin(np.pi * (np.arange(nc_6) + 0.5) / nc_6) ** 2
        hann_3d = hann_1d[:, None, None] * hann_1d[None, :, None] * hann_1d[None, None, :]

        def _boxcar_1d(k_arr):
            out = np.ones_like(k_arr)
            nz = np.abs(k_arr) > 1e-12
            dx1_6 = dx0_6 / cr_6
            out[nz] = np.sin(0.5 * k_arr[nz] * dx0_6) / (cr_6 * np.sin(0.5 * k_arr[nz] * dx1_6))
            return out

        W_blk = _boxcar_1d(kx_ov) * _boxcar_1d(ky_ov) * _boxcar_1d(kz_ov)
        fk_blk = [rfft3(psi2_fine_blk[m] * hann_3d) / W_blk for m in range(3)]
        fk_crs = [rfft3(psi2_coarse_ov[m] * hann_3d) for m in range(3)]
        shell_rats_ov = []
        lowk_rats = []
        for s_idx in range(1, nc_6 // 2 - 1):
            ms = (kmag_ov >= (s_idx - 0.5) * kmin_ov) & (kmag_ov < (s_idx + 0.5) * kmin_ov)
            if np.any(ms):
                db = sum(np.sum(np.abs(fk_blk[m][ms]) ** 2) for m in range(3))
                dc = sum(np.sum(np.abs(fk_crs[m][ms]) ** 2) for m in range(3))
                rat = float(np.sqrt(db / dc))
                shell_rats_ov.append(rat)
                if s_idx * kmin_ov <= 0.60 * ksplit_6:
                    lowk_rats.append(rat)
        max_lowk_dev = float(max(abs(r - 1.0) for r in lowk_rats))

        rec.check(
            "6a_cross_level_psi2_overlap",
            corr_ov_int >= 0.96 and abs(amp_ratio_2 - 1.0) <= 0.03 and max_lowk_dev <= 0.05,
            f"interior_corr={corr_ov_int:.5f} (1LPT_ref={corr1_int:.5f}, all={corr_ov_all:.5f}), rms_ratio={amp_ratio_2:.4f}, max_lowk_|ratio-1|={max_lowk_dev:.4f}",
            "interior_corr >= 0.96, |rms_ratio-1| <= 0.03, lowk |ratio-1| <= 0.05",
        )

        psi3_coarse_ov = (pos6_c[3] - pos6_c[2])[:, c0_6:c0_6+nc_6, c0_6:c0_6+nc_6, c0_6:c0_6+nc_6]
        psi3_fine_blk = (pos6_f[3] - pos6_f[2]).reshape(3, nc_6, cr_6, nc_6, cr_6, nc_6, cr_6).mean(axis=(2, 4, 6))
        corr3_int = vector_corr(psi3_fine_blk[:, 2:-2, 2:-2, 2:-2], psi3_coarse_ov[:, 2:-2, 2:-2, 2:-2])
        amp_ratio_3 = float(
            np.sqrt(np.mean(psi3_fine_blk[:, 2:-2, 2:-2, 2:-2] ** 2))
            / np.sqrt(np.mean(psi3_coarse_ov[:, 2:-2, 2:-2, 2:-2] ** 2))
        )
        rec.check(
            "6b_cross_level_psi3_overlap",
            corr3_int >= 0.90 and abs(amp_ratio_3 - 1.0) <= 0.05,
            f"interior_corr={corr3_int:.5f}, rms_ratio={amp_ratio_3:.4f}",
            "interior_corr >= 0.90, |rms_ratio-1| <= 0.05",
        )

        rec.metrics["zoom_vs_full"] = {
            "psi2_profile": prof2,
            "psi3_profile": prof3,
            "cross_level": {
                "psi1_corr_interior_ref": corr1_int,
                "psi2_corr_interior": corr_ov_int,
                "psi2_corr_all_overlap": corr_ov_all,
                "psi2_rms_ratio": amp_ratio_2,
                "psi2_lowk_shell_ratios": lowk_rats,
                "psi2_shell_ratios": shell_rats_ov,
                "psi3_corr_interior": corr3_int,
                "psi3_rms_ratio": amp_ratio_3,
            },
        }
    finally:
        shutil.rmtree(wdir, ignore_errors=True)


# =============================================================================
# Test 7: Genetic Modifications, Reporting, Velocity Correction, and Reversal
# =============================================================================
def run_test7_modifications(rec, baseline_bin, genetic_bin, camb_file, scratch):
    wdir = os.path.join(scratch, "t7_modifications")
    os.makedirs(wdir, exist_ok=True)
    try:
        # 7a. Linear constraint invariance + reporting on zoom with overdensity + vx + ly calculate
        lin_vals = {}
        logs = {}
        for order in (1, 2, 3):
            mdir = os.path.join(wdir, f"mod_o{order}")
            os.makedirs(mdir, exist_ok=True)
            pf = os.path.join(mdir, "paramfile.txt")
            with open(pf, "w") as f:
                f.write(
                    f"Om 0.279\nOl 0.721\nhubble 0.7\ns8 0.817\nzin 19\nrandom_seed 555\ncamb {camb_file}\n"
                    f"lpt_order {order}\noutdir ./\noutname mod\noutformat grafic\n"
                    f"basegrid 64.0 16\ncentre 32 32 32\nselect_sphere 8\nzoomgrid 2 16\n"
                    f"centre 32 32 32\nselect_sphere 4\n"
                    f"modify overdensity absolute 0.25\nmodify vx absolute 120.0\n"
                    f"apply_modifications\ncalculate overdensity\ncalculate vx\ncalculate ly\ndone\n"
                )
            out_log, _ = run_genetic(genetic_bin, pf, mdir)
            logs[order] = out_log
            mo = re.search(r"overdensity: calculated value = ([-+0-9.eE]+)", out_log)
            mv = re.search(r"vx: calculated value = ([-+0-9.eE]+)", out_log)
            ml = re.search(r"ly: calculated value = ([-+0-9.eE]+)", out_log)
            lin_vals[order] = (float(mo.group(1)), float(mv.group(1)), float(ml.group(1)))
            shutil.rmtree(mdir, ignore_errors=True)

        diff_ov = max(abs(lin_vals[2][0] - lin_vals[1][0]), abs(lin_vals[3][0] - lin_vals[1][0]))
        diff_vx = max(abs(lin_vals[2][1] - lin_vals[1][1]), abs(lin_vals[3][1] - lin_vals[1][1]))
        diff_ly = max(abs(lin_vals[2][2] - lin_vals[1][2]), abs(lin_vals[3][2] - lin_vals[1][2]))
        has_ho_report = (
            ("vx: particle mean over flagged cells (2LPT, distinct from covector) =" in logs[2])
            and ("ly: particle mean over flagged cells (2LPT, distinct from covector) =" in logs[2])
            and ("vx: particle mean over flagged cells (3LPT, distinct from covector) =" in logs[3])
        )
        rec.check(
            "7a_modifications_linear_invariance_and_reporting",
            diff_ov <= 1e-12 and diff_vx <= 1e-12 and diff_ly <= 1e-12 and abs(lin_vals[1][0] - 0.25) <= 1e-3 and abs(lin_vals[1][1] - 120.0) <= 2e-2 and has_ho_report,
            f"delta_lin={lin_vals[2][0]:.6f} (shift={diff_ov:.1e}), vx_lin={lin_vals[2][1]:.4f} (shift={diff_vx:.1e}), ho_report={has_ho_report}",
            "linear targets invariant <= 1e-12 & higher-order reported",
        )

        # 7b. Optional Plan 6.3 Option 2: lpt_fix_velocity brings full 2LPT particle bulk vx to exact target (0.0)
        # and explicitly states in its log line that it uses the particle-mean definition over the flagged cells.
        fdir = os.path.join(wdir, "fix_vel")
        os.makedirs(fdir, exist_ok=True)
        pf_fix = os.path.join(fdir, "paramfile.txt")
        with open(pf_fix, "w") as f:
            f.write(
                f"Om 0.279\nOl 0.721\nhubble 0.7\ns8 0.817\nzin 9\nrandom_seed 555\ncamb {camb_file}\n"
                f"lpt_order 2\nlpt_fix_velocity\noutdir ./\noutname fv\noutformat gadget3\n"
                f"basegrid 64.0 16\ncentre 32 32 32\nselect_sphere 10\n"
                f"modify vx absolute 0.0\ndone\ncalculate vx\n"
            )
        log_fix, _ = run_genetic(genetic_bin, pf_fix, fdir)
        m_fvx = re.search(
            r"vx: particle mean over flagged cells \(2LPT, distinct from covector\) = ([-+0-9.eE]+)",
            log_fix,
        )
        m_fcov = re.search(r"vx: calculated value = ([-+0-9.eE]+)", log_fix)
        fixed_vx = float(m_fvx.group(1))
        fixed_cov_vx = float(m_fcov.group(1))
        has_pmean_log = "using particle-mean velocity over flagged cells" in log_fix
        shutil.rmtree(fdir, ignore_errors=True)
        rec.check(
            "7b_lpt_fix_velocity_option2",
            abs(fixed_vx) <= 1e-6 and abs(fixed_cov_vx) <= 1e-6 and has_pmean_log,
            f"post-correction 2LPT <vx>_region={fixed_vx:.3e}, covector={fixed_cov_vx:.3e}, particle_mean_logged={has_pmean_log}",
            "tol <= 1e-6 & particle-mean log note",
        )

        # 7c. Reverse parity: delta -> -delta gives Psi_1 -> -Psi_1, Psi_2 -> +Psi_2, Psi_3 -> -Psi_3
        pos_fwd = {}
        pos_rev = {}
        for order in (1, 2, 3):
            for is_rev, store in [(False, pos_fwd), (True, pos_rev)]:
                rdir = os.path.join(wdir, f"rev_o{order}_{int(is_rev)}")
                os.makedirs(rdir, exist_ok=True)
                pfr = os.path.join(rdir, "paramfile.txt")
                rev_cmd = "reverse\n" if is_rev else ""
                with open(pfr, "w") as f:
                    f.write(
                        f"Om 0.279\nOl 0.721\nhubble 0.7\ns8 0.817\nzin 9\nrandom_seed 98765\ncamb {camb_file}\n"
                        f"lpt_order {order}\noutdir ./\noutname rv\noutformat grafic\n"
                        f"basegrid 64.0 16\ncentre 32 32 32\nselect_sphere 8\nzoomgrid 2 16\n{rev_cmd}done\n"
                    )
                run_genetic(genetic_bin, pfr, rdir)
                _, pos_f, _, _ = read_grafic_box(os.path.join(rdir, "rv.grafic_32"))
                store[order] = pos_f
                shutil.rmtree(rdir, ignore_errors=True)

        psi1_f, psi1_r = pos_fwd[1], pos_rev[1]
        psi2_f, psi2_r = pos_fwd[2] - pos_fwd[1], pos_rev[2] - pos_rev[1]
        psi3_f, psi3_r = pos_fwd[3] - pos_fwd[2], pos_rev[3] - pos_rev[2]

        err_p1 = float(np.max(np.abs(psi1_r + psi1_f)) / np.sqrt(np.mean(psi1_f**2)))
        err_p2 = float(np.max(np.abs(psi2_r - psi2_f)) / np.sqrt(np.mean(psi2_f**2)))
        err_p3 = float(np.max(np.abs(psi3_r + psi3_f)) / np.sqrt(np.mean(psi3_f**2)))
        rec.check(
            "7c_reverse_parity_psi1_psi2_psi3",
            err_p1 <= 1e-5 and err_p2 <= 1e-4 and err_p3 <= 1e-3,
            f"Psi1(-)=-Psi1 err={err_p1:.2e}, Psi2(-)=+Psi2 err={err_p2:.2e}, Psi3(-)=-Psi3 err={err_p3:.2e}",
            "odd/even/odd parity holds",
        )

        # 7d, 7e, 7f (Round 1 Fix 1):
        # Two-level zoom with zero-velocity modifications (`modify vx/vy/vz absolute 0.0`) and `calculate vx/vy/vz`
        # AFTER `done`:
        #   - 7d: reported `calculated value` must be the exact covector value (|value| <= 1e-6 km/s), plus
        #         unregistered `calculate lx` after `done` matches pre-`done` covector;
        #   - 7e: reported `higher-order shift` must equal (mean full particle velocity - mean first-order particle
        #         velocity) recomputed in Python from the output particles over the flagged cells to <= 1e-4 relative;
        #   - 7f: at `lpt_order 1`, `calculate vx` after `done` preserves upstream's error.
        Om_z, Ol_z, h0_z, s8_z, z_z = 0.279, 0.721, 0.7, 0.817, 19.0
        growth_z = solve_growth_scipy(Om_z, Ol_z, z_z)
        common_zoom_zero_v = (
            f"Om {Om_z}\nOl {Ol_z}\nhubble {h0_z}\ns8 {s8_z}\nzin {z_z}\nrandom_seed 424242\ncamb {camb_file}\n"
            f"outdir ./\noutname zv\noutformat gadget3\n"
            f"basegrid 64.0 32\ncentre 32 32 32\nselect_sphere 8\nzoomgrid 2 64\n"
            f"centre 32 32 32\nselect_sphere 4\ngadget_flagged_particle_type 2\n"
            f"modify vx absolute 0.0\nmodify vy absolute 0.0\nmodify vz absolute 0.0\n"
        )

        z2_dir = os.path.join(wdir, "zoom_zerov_o2")
        os.makedirs(z2_dir, exist_ok=True)
        pf_z2 = os.path.join(z2_dir, "paramfile.txt")
        with open(pf_z2, "w") as f:
            f.write(
                "lpt_order 2\n"
                + common_zoom_zero_v
                + "apply_modifications\ncalculate lx\ndone\ncalculate vx\ncalculate vy\ncalculate vz\ncalculate lx\n"
            )
        log_z2, _ = run_genetic(genetic_bin, pf_z2, z2_dir)
        g_o2 = read_gadget3_by_type(os.path.join(z2_dir, "zv.gadget3"))
        shutil.rmtree(z2_dir, ignore_errors=True)

        # Run lpt_order 1 without post-done calculate to read exact 1st-order displacements/velocities of flagged particles
        z1_dir = os.path.join(wdir, "zoom_zerov_o1")
        os.makedirs(z1_dir, exist_ok=True)
        pf_z1 = os.path.join(z1_dir, "paramfile.txt")
        with open(pf_z1, "w") as f:
            f.write("lpt_order 1\n" + common_zoom_zero_v + "done\n")
        run_genetic(genetic_bin, pf_z1, z1_dir)
        g_o1 = read_gadget3_by_type(os.path.join(z1_dir, "zv.gadget3"))
        shutil.rmtree(z1_dir, ignore_errors=True)

        cov_vals = {}
        rep_full = {}
        rep_first = {}
        rep_shift = {}
        for ax_i, ax_name in enumerate(("vx", "vy", "vz")):
            m_cov = re.search(rf"{ax_name}: calculated value = ([-+0-9.eE]+)", log_z2)
            m_pm = re.search(
                rf"{ax_name}: particle mean over flagged cells \(2LPT, distinct from covector\) = ([-+0-9.eE]+) "
                rf"\(first-order = ([-+0-9.eE]+), higher-order shift = ([-+0-9.eE]+)\)",
                log_z2,
            )
            assert m_cov and m_pm, f"Missing post-done {ax_name} report in:\n{log_z2}"
            cov_vals[ax_name] = float(m_cov.group(1))
            rep_full[ax_i] = float(m_pm.group(1))
            rep_first[ax_i] = float(m_pm.group(2))
            rep_shift[ax_i] = float(m_pm.group(3))

        lx_matches = [float(x) for x in re.findall(r"lx: calculated value = ([-+0-9.eE]+)", log_z2)]
        assert len(lx_matches) == 2, f"Expected pre-done and post-done lx values:\n{log_z2}"
        lx_pre_post_diff = abs(lx_matches[1] - lx_matches[0])
        max_abs_cov = max(abs(cov_vals["vx"]), abs(cov_vals["vy"]), abs(cov_vals["vz"]))
        rec.check(
            "7d_post_done_calculate_covector_zero",
            max_abs_cov <= 1e-6 and lx_pre_post_diff <= 1e-12,
            f"post-done |vx,vy,vz|_max={max_abs_cov:.3e} (vx={cov_vals['vx']:.3e}), unregistered lx pre/post diff={lx_pre_post_diff:.2e}",
            "|value| <= 1e-6 km/s",
        )

        # Recompute particle means over flagged cells (Gadget type 2) in Python from Gadget3 outputs:
        # At lpt_order 1, genetIC uses f = 1 (zeldovichVelocityToOffsetRatio); at lpt_order 2, first-order velocity uses f1.
        vel_full_py = g_o2["by_type"][2]["vel"]
        vel_first_py = g_o1["by_type"][2]["vel"] * growth_z["f1"]
        mean_full_py = np.mean(vel_full_py, axis=0)
        mean_first_py = np.mean(vel_first_py, axis=0)
        shift_py = mean_full_py - mean_first_py
        rel_errs_shift = [
            abs(rep_shift[m] - float(shift_py[m])) / max(abs(float(shift_py[m])), 1e-30)
            for m in range(3)
        ]
        max_shift_rel_err = max(rel_errs_shift)
        rec.check(
            "7e_post_done_higher_order_shift_vs_python",
            max_shift_rel_err <= 1e-4,
            f"vx shift reported={rep_shift[0]:.6f} vs py={shift_py[0]:.6f} (rel_err_vx={rel_errs_shift[0]:.2e}, max_xyz_rel_err={max_shift_rel_err:.2e})",
            "rel_err <= 1e-4",
        )

        # 7f: Verify lpt_order 1 (and default) still errors when calculate vx is used after done on zoom
        z1_err_ok = True
        for tag_e, prefix_e in [("default", ""), ("order1", "lpt_order 1\n")]:
            edir = os.path.join(wdir, f"zoom_err_{tag_e}")
            os.makedirs(edir, exist_ok=True)
            pfe = os.path.join(edir, "paramfile.txt")
            with open(pfe, "w") as f:
                f.write(prefix_e + common_zoom_zero_v + "done\ncalculate vx\n")
            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = "4"
            proc_e = subprocess.run([genetic_bin, pfe], cwd=edir, env=env, capture_output=True, text=True)
            comb_e = proc_e.stdout + "\n" + proc_e.stderr
            shutil.rmtree(edir, ignore_errors=True)
            if proc_e.returncode == 0 or "Cannot create velocity covector for recombined fields" not in comb_e:
                z1_err_ok = False
        rec.check(
            "7f_order1_post_done_calculate_errors",
            z1_err_ok,
            f"order1_and_default_rejected_post_done_calculate={z1_err_ok}",
            "upstream error preserved at lpt_order 1",
        )

        # 7g (Round 2): Three-level EDGE2-like zoom (`repro_round2/edge2_like_3level.txt`: base 64^3 in 20 Mpc/h,
        # two nested x4 zooms at off-grid-center (13.1, 8.7, 6.9), center_output, subsample 2, supersample 4,
        # seedfourier_reverse, modify vx/vy/vz absolute 0.0, lpt_order 2, post-done calculate vx/vy/vz).
        # Because upstream MultiLevelField::applyMetric(false) (`convertToVector()`) uses Catmull-Rom tricubic
        # prolongation (coarse->fine) vs 1-cell boxcar averaging (`SubSampleEvaluator`, fine->coarse), it is
        # non-self-adjoint at O(7e-7), so one-sided Gram-Schmidt in upstream ModificationManager leaves an intrinsic
        # ~1.494e-4 km/s residual on coupled vx/vy/vz modifications (`vx=-1.49356e-4`, `vy=-4.48109e-5`, `vz=+4.6971e-8`),
        # while a single velocity modification on the same 3-level hierarchy hits ~8e-13 km/s.
        repro_src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "repro_round2", "edge2_like_3level.txt")
        with open(repro_src) as f:
            repro_text = f.read()
        m_repro_camb = re.search(r"^camb\s+(\S+)", repro_text, flags=re.MULTILINE)
        if m_repro_camb and not os.path.exists(m_repro_camb.group(1)):
            repro_text = re.sub(r"^camb\s+\S+", f"camb    {camb_file}", repro_text, flags=re.MULTILINE)

        r2_o2_dir = os.path.join(wdir, "repro_round2_o2")
        os.makedirs(r2_o2_dir, exist_ok=True)
        pf_r2_o2 = os.path.join(r2_o2_dir, "edge2_like_3level.txt")
        with open(pf_r2_o2, "w") as f:
            f.write(repro_text)
        log_r2_o2, _ = run_genetic(genetic_bin, pf_r2_o2, r2_o2_dir)
        shutil.rmtree(r2_o2_dir, ignore_errors=True)

        # Build corresponding pristine-upstream check (`apply_modifications` + `calculate vx/vy/vz` before `done`,
        # without `supersample 4` only if baseline_bin is unavailable; with baseline_bin run exact same setup)
        repro_up_lines = []
        for ln in repro_text.splitlines():
            tok = ln.strip().split()[0].lower() if ln.strip() else ""
            if tok in ("lpt_order", "calculate"):
                continue
            if tok == "done":
                repro_up_lines.extend(["apply_modifications", "calculate vx", "calculate vy", "calculate vz", "clear_modifications", "done"])
            else:
                repro_up_lines.append(ln)
        r2_up_dir = os.path.join(wdir, "repro_round2_upstream")
        os.makedirs(r2_up_dir, exist_ok=True)
        pf_r2_up = os.path.join(r2_up_dir, "edge2_like_3level_upstream.txt")
        with open(pf_r2_up, "w") as f:
            f.write("\n".join(repro_up_lines) + "\n")
        up_bin_to_use = baseline_bin if (baseline_bin and os.path.exists(baseline_bin)) else genetic_bin
        log_r2_up, _ = run_genetic(up_bin_to_use, pf_r2_up, r2_up_dir)
        shutil.rmtree(r2_up_dir, ignore_errors=True)

        # Also verify single-covector modification (`modify vx absolute 0.0` alone) on the exact same 3-level hierarchy
        repro_1m_lines = [
            ln
            for ln in repro_text.splitlines()
            if not (ln.strip().startswith("modify vy") or ln.strip().startswith("modify vz")
                    or ln.strip().startswith("calculate vy") or ln.strip().startswith("calculate vz")
                    or ln.strip().startswith("supersample"))
        ]
        r2_1m_dir = os.path.join(wdir, "repro_round2_1mod")
        os.makedirs(r2_1m_dir, exist_ok=True)
        pf_r2_1m = os.path.join(r2_1m_dir, "edge2_1mod.txt")
        with open(pf_r2_1m, "w") as f:
            f.write("\n".join(repro_1m_lines) + "\n")
        log_r2_1m, _ = run_genetic(genetic_bin, pf_r2_1m, r2_1m_dir)
        shutil.rmtree(r2_1m_dir, ignore_errors=True)

        r2_cov_o2 = {}
        r2_cov_up = {}
        r2_pm_present = True
        for ax_name in ("vx", "vy", "vz"):
            mc_o2 = re.search(rf"{ax_name}: calculated value = ([-+0-9.eE]+)", log_r2_o2)
            mp_o2 = re.search(
                rf"{ax_name}: particle mean over flagged cells \(2LPT, distinct from covector\) = ([-+0-9.eE]+)",
                log_r2_o2,
            )
            mc_up = re.search(rf"{ax_name}: calculated value = ([-+0-9.eE]+)", log_r2_up)
            assert mc_o2 and mc_up, f"Missing {ax_name} calculated value in Round 2 repro logs"
            r2_cov_o2[ax_name] = float(mc_o2.group(1))
            r2_cov_up[ax_name] = float(mc_up.group(1))
            if not mp_o2:
                r2_pm_present = False
        mc_1m = re.search(r"vx: calculated value = ([-+0-9.eE]+)", log_r2_1m)
        assert mc_1m, f"Missing single-mod vx calculated value in:\n{log_r2_1m}"
        vx_single_3lvl = float(mc_1m.group(1))

        max_diff_vs_up = max(abs(r2_cov_o2[k] - r2_cov_up[k]) for k in ("vx", "vy", "vz"))
        max_abs_r2 = max(abs(r2_cov_o2[k]) for k in ("vx", "vy", "vz"))
        rec.check(
            "7g_post_done_3level_edge2_repro",
            max_diff_vs_up <= 1e-9 and max_abs_r2 <= 2e-4 and abs(vx_single_3lvl) <= 1e-10 and r2_pm_present,
            f"cached=({r2_cov_o2['vx']:.6g},{r2_cov_o2['vy']:.6g},{r2_cov_o2['vz']:.6g}), max|cached-upstream|={max_diff_vs_up:.2e}, 1-mod |vx|={abs(vx_single_3lvl):.2e}",
            "matches upstream residual (~1.49e-4 km/s, <= 2e-4) to <= 1e-9; single-mod |vx| <= 1e-10",
        )

        rec.metrics["modifications"] = {
            "linear_values_by_order": lin_vals,
            "fixed_vx_after_correction": fixed_vx,
            "post_done_zero_v_covector": cov_vals,
            "post_done_3level_edge2_covector": r2_cov_o2,
            "post_done_3level_edge2_upstream": r2_cov_up,
            "post_done_3level_edge2_single_vx": vx_single_3lvl,
            "post_done_higher_order_shift_reported": rep_shift,
            "post_done_higher_order_shift_python": {m: float(shift_py[m]) for m in range(3)},
            "post_done_shift_max_rel_err": max_shift_rel_err,
            "reverse_parity_rel_err": {"psi1": err_p1, "psi2": err_p2, "psi3": err_p3},
        }
    finally:
        shutil.rmtree(wdir, ignore_errors=True)


# =============================================================================
# Test 9 (Round 1 Fix 2): baryon_tf_on Total-Matter Higher-Order LPT
# =============================================================================
def run_test9_baryon_tf(rec, genetic_bin, round0_bin, camb_file, scratch):
    wdir = os.path.join(scratch, "t9_baryon_tf")
    os.makedirs(wdir, exist_ok=True)
    try:
        L = 64.0
        Om, Ol, Ob, h0, s8, z = 0.30, 0.70, 0.048, 0.70, 0.82, 19.0

        # 9a: Without baryon_tf_on, output at lpt_order 2 and 3 is byte-identical to Round 0 build (if present)
        if round0_bin and os.path.exists(round0_bin):
            byte_ok = True
            msgs = []
            for order in (2, 3):
                body_nb = (
                    f"Om {Om}\nOl {Ol}\nOb {Ob}\nhubble {h0}\ns8 {s8}\nzin {z}\nrandom_seed 71717\ncamb {camb_file}\n"
                    f"lpt_order {order}\noutdir ./\noutname nb\noutformat gadget3\n"
                    f"basegrid {L} 16\ncentre 32 32 32\nselect_sphere 8\nzoomgrid 2 32\ndone\n"
                )
                d_r0 = os.path.join(wdir, f"r0_o{order}")
                d_new = os.path.join(wdir, f"new_o{order}")
                for d, bpath in [(d_r0, round0_bin), (d_new, genetic_bin)]:
                    os.makedirs(d, exist_ok=True)
                    pf = os.path.join(d, "paramfile.txt")
                    with open(pf, "w") as f:
                        f.write(body_nb)
                    run_genetic(bpath, pf, d)
                ok_i, msg_i = dirs_byte_identical(d_r0, d_new)
                byte_ok = byte_ok and ok_i
                msgs.append(f"o{order}:{msg_i}")
                shutil.rmtree(d_r0, ignore_errors=True)
                shutil.rmtree(d_new, ignore_errors=True)
            rec.check(
                "9a_without_baryon_tf_byte_identical",
                byte_ok,
                "; ".join(msgs),
                "exact byte identity without baryon_tf_on",
            )

        # 9b & 9c: Test BOTH single-grid (N=32) AND two-level zoom (N0=16, zoomgrid 2 32) with baryon_tf_on
        # at lpt_order 1, 2, 3 vs without baryon_tf_on (total-matter species::all).
        # Build a CAMB table from camb_transfer_kmax40_z500.dat with column 6 set to the exact mass-weighted
        # total matter (1 - Ob/Om)*T_dm + (Ob/Om)*T_b so T_dm, T_b, and T_all are all strongly distinct!
        camb_z500 = os.path.join(os.path.dirname(os.path.abspath(camb_file)), "camb_transfer_kmax40_z500.dat")
        camb_tbl = np.loadtxt(camb_z500 if os.path.exists(camb_z500) else camb_file).copy()
        L_btf = 32.0
        Om_b, Ol_b, Ob_b, h0_b, s8_b, z_b = 0.3156, 0.6844, 0.0486, 0.6727, 0.831, 4.0
        fb_b = Ob_b / Om_b
        camb_tbl[:, 6] = (1.0 - fb_b) * camb_tbl[:, 1] + fb_b * camb_tbl[:, 2]
        camb_btf_path = os.path.join(wdir, "camb_distinct_total.dat")
        np.savetxt(camb_btf_path, camb_tbl, fmt="%.8e")
        gr_btf = solve_growth_scipy(Om_b, Ol_b, z_b)

        metrics_btf = {}
        for geom, grid_cmds in [
            ("single", f"basegrid {L_btf} 32\n"),
            ("zoom", f"basegrid {L_btf} 16\ncentre 16 16 16\nselect_sphere 4\nzoomgrid 2 32\n"),
        ]:
            btf_out = {}
            all_out = {}
            btf_logs = {}
            for order in (1, 2, 3):
                for use_btf, store in [(True, btf_out), (False, all_out)]:
                    rdir = os.path.join(wdir, f"{geom}_btf{int(use_btf)}_o{order}")
                    os.makedirs(rdir, exist_ok=True)
                    pf = os.path.join(rdir, "paramfile.txt")
                    btf_line = "baryon_tf_on\n" if use_btf else ""
                    with open(pf, "w") as f:
                        f.write(
                            f"Om {Om_b}\nOl {Ol_b}\nOb {Ob_b}\nhubble {h0_b}\ns8 {s8_b}\nzin {z_b}\n"
                            f"random_seed 24680\ncamb {camb_btf_path}\n"
                            f"{btf_line}lpt_order {order}\noutdir ./\noutname btf\noutformat gadget3\n"
                            f"{grid_cmds}done\n"
                        )
                    lg, _ = run_genetic(genetic_bin, pf, rdir)
                    if use_btf:
                        btf_logs[order] = lg
                    store[order] = read_gadget3_by_type(os.path.join(rdir, "btf.gadget3"))
                    shutil.rmtree(rdir, ignore_errors=True)

            # Gas particles (type 0) sit on the finest grid (all 32^3 cells for single grid; zoomed sphere cells for zoom),
            # and match the trailing n_gas finest-level DM particles of type 1 at the exact same Lagrangian centroids.
            n_gas = btf_out[1]["npart"][0]
            assert n_gas > 0

            def _dm_finest_pos(gdata):
                return gdata["by_type"][1]["pos"][-n_gas:]

            def _gas_finest_pos(gdata):
                return gdata["by_type"][0]["pos"]

            def _dm_finest_vel(gdata):
                return gdata["by_type"][1]["vel"][-n_gas:]

            def _gas_finest_vel(gdata):
                return gdata["by_type"][0]["vel"]

            # Confirm 1st-order displacements of DM, gas, and total-matter are all genuinely distinct
            d_psi1_dm_gas = wrap_periodic_diff(_dm_finest_pos(btf_out[1]), _gas_finest_pos(btf_out[1]), L_btf)
            d_psi1_dm_all = wrap_periodic_diff(_dm_finest_pos(btf_out[1]), _dm_finest_pos(all_out[1]), L_btf)
            rms_dpsi1_dm_gas = float(np.sqrt(np.mean(np.sum(d_psi1_dm_gas**2, axis=1))))
            rms_dpsi1_dm_all = float(np.sqrt(np.mean(np.sum(d_psi1_dm_all**2, axis=1))))

            # Extract Psi_2 = wrap(pos(2) - pos(1)) and velocity-derived Psi_2 = (v(2) - f1*v(1)) / vfac2
            psi2_dm = wrap_periodic_diff(_dm_finest_pos(btf_out[2]), _dm_finest_pos(btf_out[1]), L_btf)
            psi2_gas = wrap_periodic_diff(_gas_finest_pos(btf_out[2]), _gas_finest_pos(btf_out[1]), L_btf)
            psi2_all = wrap_periodic_diff(_dm_finest_pos(all_out[2]), _dm_finest_pos(all_out[1]), L_btf)

            vpsi2_dm = (_dm_finest_vel(btf_out[2]) - gr_btf["f1"] * _dm_finest_vel(btf_out[1])) / gr_btf["vfac2_gadget"]
            vpsi2_gas = (_gas_finest_vel(btf_out[2]) - gr_btf["f1"] * _gas_finest_vel(btf_out[1])) / gr_btf["vfac2_gadget"]
            vpsi2_all = (_dm_finest_vel(all_out[2]) - gr_btf["f1"] * _dm_finest_vel(all_out[1])) / gr_btf["vfac2_gadget"]

            rms_psi2 = float(np.sqrt(np.mean(np.sum(psi2_all**2, axis=1))))
            rel_dm_gas_2 = float(np.sqrt(np.mean(np.sum((psi2_dm - psi2_gas) ** 2, axis=1))) / rms_psi2)
            rel_dm_all_2 = float(np.sqrt(np.mean(np.sum((psi2_dm - psi2_all) ** 2, axis=1))) / rms_psi2)
            rel_gas_all_2 = float(np.sqrt(np.mean(np.sum((psi2_gas - psi2_all) ** 2, axis=1))) / rms_psi2)
            vrel_2 = float(
                max(
                    np.sqrt(np.mean(np.sum((vpsi2_dm - vpsi2_gas) ** 2, axis=1))),
                    np.sqrt(np.mean(np.sum((vpsi2_dm - vpsi2_all) ** 2, axis=1))),
                    np.sqrt(np.mean(np.sum((vpsi2_gas - vpsi2_all) ** 2, axis=1))),
                )
                / rms_psi2
            )
            computed_once_2 = btf_logs[2].count("Calculating shared 2LPT higher-order fields from total-matter overdensity") == 1

            psi3_dm = wrap_periodic_diff(_dm_finest_pos(btf_out[3]), _dm_finest_pos(btf_out[2]), L_btf)
            psi3_gas = wrap_periodic_diff(_gas_finest_pos(btf_out[3]), _gas_finest_pos(btf_out[2]), L_btf)
            psi3_all = wrap_periodic_diff(_dm_finest_pos(all_out[3]), _dm_finest_pos(all_out[2]), L_btf)

            dv3_dm = _dm_finest_vel(btf_out[3]) - _dm_finest_vel(btf_out[2])
            dv3_gas = _gas_finest_vel(btf_out[3]) - _gas_finest_vel(btf_out[2])
            dv3_all = _dm_finest_vel(all_out[3]) - _dm_finest_vel(all_out[2])

            rms_psi3 = float(np.sqrt(np.mean(np.sum(psi3_all**2, axis=1))))
            rms_dv3 = float(np.sqrt(np.mean(np.sum(dv3_all**2, axis=1))))
            rel_dm_gas_3 = float(np.sqrt(np.mean(np.sum((psi3_dm - psi3_gas) ** 2, axis=1))) / rms_psi3)
            rel_dm_all_3 = float(np.sqrt(np.mean(np.sum((psi3_dm - psi3_all) ** 2, axis=1))) / rms_psi3)
            rel_gas_all_3 = float(np.sqrt(np.mean(np.sum((psi3_gas - psi3_all) ** 2, axis=1))) / rms_psi3)
            vrel_3 = float(
                max(
                    np.sqrt(np.mean(np.sum((dv3_dm - dv3_gas) ** 2, axis=1))),
                    np.sqrt(np.mean(np.sum((dv3_dm - dv3_all) ** 2, axis=1))),
                    np.sqrt(np.mean(np.sum((dv3_gas - dv3_all) ** 2, axis=1))),
                )
                / rms_dv3
            )
            computed_once_3 = btf_logs[3].count("Calculating shared 3LPT higher-order fields from total-matter overdensity") == 1

            # Note: Gadget3 positions store float32(q + Psi) in [0, 32), where 1 float32 ULP is ~1.9e-6 Mpc/h (~2e-5 of Psi2, ~5e-5 of Psi3),
            # while velocity-derived Psi2 / dv3 has no box-coordinate q offset and matches to ~3e-7!
            rec.check(
                f"9b_baryon_tf_2lpt_{geom}_dm_gas_and_vs_all",
                rms_dpsi1_dm_gas > 0.1 and rms_dpsi1_dm_all > 0.05 and max(rel_dm_gas_2, rel_dm_all_2, rel_gas_all_2) <= 1e-4 and vrel_2 <= 5e-6 and computed_once_2,
                f"pos_rel=(dm-gas:{rel_dm_gas_2:.2e}, dm-all:{rel_dm_all_2:.2e}, gas-all:{rel_gas_all_2:.2e}), vel_rel={vrel_2:.2e}, dPsi1_dm_all={rms_dpsi1_dm_all:.2f}, once={computed_once_2}",
                "pos <= 1e-4 (1 float32 ULP of q), vel <= 5e-6, computed once",
            )
            rec.check(
                f"9c_baryon_tf_3lpt_{geom}_dm_gas_and_vs_all",
                max(rel_dm_gas_3, rel_dm_all_3, rel_gas_all_3) <= 2e-4 and vrel_3 <= 5e-6 and computed_once_3,
                f"pos_rel=(dm-gas:{rel_dm_gas_3:.2e}, dm-all:{rel_dm_all_3:.2e}, gas-all:{rel_gas_all_3:.2e}), vel_rel={vrel_3:.2e}, once={computed_once_3}",
                "pos <= 2e-4 (1 float32 ULP of q), vel <= 5e-6, computed once",
            )
            metrics_btf[geom] = {
                "n_gas": n_gas,
                "psi1_dm_minus_gas_rms": rms_dpsi1_dm_gas,
                "psi1_dm_minus_all_rms": rms_dpsi1_dm_all,
                "psi2_rel_dm_gas": rel_dm_gas_2,
                "psi2_rel_dm_all": rel_dm_all_2,
                "psi2_rel_gas_all": rel_gas_all_2,
                "psi2_vel_max_rel": vrel_2,
                "psi3_rel_dm_gas": rel_dm_gas_3,
                "psi3_rel_dm_all": rel_dm_all_3,
                "psi3_rel_gas_all": rel_gas_all_3,
                "psi3_vel_max_rel": vrel_3,
            }
        rec.metrics["baryon_tf_total_matter"] = metrics_btf
    finally:
        shutil.rmtree(wdir, ignore_errors=True)


# =============================================================================
# Test 10 (Round 1 Fix 3): Higher-Order LPT 4-Coarse-Cell Zoom Edge Warning
# =============================================================================
def run_test10_edge_warning(rec, genetic_bin, camb_file, scratch):
    wdir = os.path.join(scratch, "t10_edge_warn")
    os.makedirs(wdir, exist_ok=True)
    try:
        # Base grid L=64, N0=32 (dx0 = 2.0 Mpc/h); zoomgrid 2 32 -> 16 coarse cells [7..22] (exclusive upper 23).
        # - select_cube 14.5 around (32,32,32) flags coarse cells [12..19] -> min distance to [7,23) is 22-19 = 3 coarse cells:
        #     * lpt_order 1 (borderSafety=3, [10,20)): NO warning
        #     * lpt_order 2 & 3 (borderSafety=4, [11,19), whether lpt_order precedes or follows zoomgrid): WARNS
        # - select_cube 10.5 around (32,32,32) flags coarse cells [13..18] -> min distance to [7,23) is 22-18 = 4 coarse cells:
        #     * lpt_order 2: NO warning
        def _run_edge_case(tag, prefix, cube_size, suffix=""):
            cdir = os.path.join(wdir, tag)
            os.makedirs(cdir, exist_ok=True)
            pf = os.path.join(cdir, "paramfile.txt")
            with open(pf, "w") as f:
                f.write(
                    f"Om 0.279\nOl 0.721\nhubble 0.7\ns8 0.817\nzin 49\nrandom_seed 42\ncamb {camb_file}\n"
                    f"{prefix}outdir ./\noutname ew\noutformat gadget3\n"
                    f"basegrid 64.0 32\ncentre 32 32 32\nselect_cube {cube_size}\nzoomgrid 2 32\n"
                    f"{suffix}done\n"
                )
            lg, _ = run_genetic(genetic_bin, pf, cdir)
            shutil.rmtree(cdir, ignore_errors=True)
            return lg

        log_o1_3c = _run_edge_case("o1_3c", "lpt_order 1\n", 14.5)
        log_o2_pre_3c = _run_edge_case("o2_pre_3c", "lpt_order 2\n", 14.5)
        log_o2_post_3c = _run_edge_case("o2_post_3c", "", 14.5, suffix="lpt_order 2\n")
        log_o3_pre_3c = _run_edge_case("o3_pre_3c", "lpt_order 3\n", 14.5)
        log_o2_4c = _run_edge_case("o2_4c", "lpt_order 2\n", 10.5)

        o1_unchanged = "within 3 pixels of the edge" not in log_o1_3c and "higher-order LPT edge zone" not in log_o1_3c
        o2_pre_warns = (
            "within 4 coarse cells of the zoom edge" in log_o2_pre_3c
            and "higher-order LPT edge zone" in log_o2_pre_3c
            and "20-30%" in log_o2_pre_3c
        )
        o2_post_warns = "within 4 coarse cells of the zoom edge" in log_o2_post_3c and "higher-order LPT edge zone" in log_o2_post_3c
        o3_warns = "within 4 coarse cells of the zoom edge" in log_o3_pre_3c and "higher-order LPT edge zone" in log_o3_pre_3c
        o2_safe_quiet = "higher-order LPT edge zone" not in log_o2_4c

        rec.check(
            "10_zoom_edge_warning_4_coarse_cells",
            o1_unchanged and o2_pre_warns and o2_post_warns and o3_warns and o2_safe_quiet,
            f"o1_at_3c_quiet={o1_unchanged}, o2_at_3c_warns={o2_pre_warns} (post_zoom_cmd={o2_post_warns}), o3_warns={o3_warns}, o2_at_4c_quiet={o2_safe_quiet}",
            "warns at <4 coarse cells for lpt_order>=2; lpt_order 1 unchanged",
        )
    finally:
        shutil.rmtree(wdir, ignore_errors=True)


# =============================================================================
# Test 8: Memory Benchmark (256^3 Base + Two x4 Zoom Levels at 256^3)
# =============================================================================
def run_test8_memory(rec, genetic_bin, camb_file, scratch):
    wdir = os.path.join(scratch, "t8_memory_256")
    os.makedirs(wdir, exist_ok=True)
    try:
        rss_by_order = {}
        for order in (1, 2, 3):
            mdir = os.path.join(wdir, f"m_o{order}")
            os.makedirs(mdir, exist_ok=True)
            pf = os.path.join(mdir, "paramfile.txt")
            # Subsample coarse DM output by 4 only at output-mapper stage so output file is ~20 MB instead of 650 MB,
            # while all three 256^3 field levels are allocated, FFT'd, prolonged, restricted, and solved at full 256^3!
            with open(pf, "w") as f:
                f.write(
                    f"Om 0.279\nOl 0.721\nhubble 0.7\ns8 0.817\nzin 99\nrandom_seed 42\ncamb {camb_file}\n"
                    f"lpt_order {order}\noutdir ./\noutname mem\noutformat gadget3\nsubsample 4\n"
                    f"basegrid 64.0 256\n"
                    f"centre 32 32 32\nselect_sphere 2.0\nzoomgrid 4 256\n"
                    f"centre 32 32 32\nselect_sphere 0.5\nzoomgrid 4 256\n"
                    f"done\n"
                )
            _, rss_kb = run_genetic(genetic_bin, pf, mdir, env_threads=32, measure_rss=True)
            rss_by_order[order] = rss_kb
            shutil.rmtree(mdir, ignore_errors=True)

        r1_mb = rss_by_order[1] / 1024.0
        r2_mb = rss_by_order[2] / 1024.0
        r3_mb = rss_by_order[3] / 1024.0
        rat2 = r2_mb / r1_mb
        rat3 = r3_mb / r1_mb

        rec.check(
            "8_memory_256cubed_3levels",
            rat2 <= 2.6 and rat3 <= 4.5,
            f"RSS: 1LPT={r1_mb:.1f} MiB, 2LPT={r2_mb:.1f} MiB ({rat2:.2f}x), 3LPT={r3_mb:.1f} MiB ({rat3:.2f}x)",
            "plan target: 2LPT ~2x (<=2.6x), 3LPT ~3.5x (<=4.5x)",
        )
        rec.metrics["memory_256_3levels"] = {
            "rss_kb": rss_by_order,
            "rss_mib": {1: r1_mb, 2: r2_mb, 3: r3_mb},
            "ratio_2_over_1": rat2,
            "ratio_3_over_1": rat3,
        }
    finally:
        shutil.rmtree(wdir, ignore_errors=True)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    default_genetic = os.path.abspath(os.path.join(here, "..", "..", "genetIC"))
    default_camb = os.path.abspath(os.path.join(here, "..", "camb_transfer_kmax40_z0.dat"))

    parser = argparse.ArgumentParser(description="Run genetIC 2LPT/3LPT validation suite")
    parser.add_argument("--genetic", default=default_genetic, help="Path to genetIC binary")
    parser.add_argument(
        "--baseline",
        default="/cosma/apps/durham/dc-jess1/.tmp/genetIC_lpt_baseline",
        help="Path to baseline unmodified genetIC binary",
    )
    parser.add_argument(
        "--pristine",
        default="/cosma/apps/durham/dc-jess1/.tmp/lpt_verify_184352/base/genetIC/genetIC",
        help="Path to pristine upstream genetIC binary for grafic byte-identity regression",
    )
    parser.add_argument(
        "--round0",
        default="/cosma/apps/durham/dc-jess1/.tmp/agy_lpt/genetIC_round0",
        help="Optional path to Round 0 LPT genetIC binary for byte-identity check without baryon_tf_on",
    )
    parser.add_argument("--camb", default=default_camb, help="Path to CAMB transfer function file")
    parser.add_argument(
        "--scratch-dir",
        default="/cosma/apps/durham/dc-jess1/.tmp/agy_lpt/suite_work",
        help="Scratch directory for temporary test outputs",
    )
    parser.add_argument(
        "--summary-json",
        default="/cosma/apps/durham/dc-jess1/.tmp/agy_lpt/lpt_test_summary.json",
        help="Output path for JSON summary of measured values",
    )
    parser.add_argument("--skip-memory", action="store_true", help="Skip 256^3 memory test")
    args = parser.parse_args()

    os.makedirs(args.scratch_dir, exist_ok=True)
    rec = TestRecorder()

    try:
        pristine_bin = args.pristine if os.path.exists(args.pristine) else args.baseline
        run_test0_growth(rec, args.genetic, args.camb, args.scratch_dir)
        run_test1_regression(rec, args.baseline, args.genetic, args.camb, args.scratch_dir)
        run_test1_grafic_pristine_regression(rec, pristine_bin, args.genetic, args.camb, args.scratch_dir)
        run_test2_plane_wave(rec, args.genetic, args.camb, args.scratch_dir)
        run_test3_4_single_grid(rec, args.genetic, args.camb, args.scratch_dir)
        run_test5_6_zoom(rec, args.genetic, args.camb, args.scratch_dir)
        run_test7_modifications(rec, args.baseline, args.genetic, args.camb, args.scratch_dir)
        run_test9_baryon_tf(rec, args.genetic, args.round0, args.camb, args.scratch_dir)
        run_test10_edge_warning(rec, args.genetic, args.camb, args.scratch_dir)
        if not args.skip_memory:
            run_test8_memory(rec, args.genetic, args.camb, args.scratch_dir)
    finally:
        shutil.rmtree(args.scratch_dir, ignore_errors=True)

    if args.summary_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.summary_json)), exist_ok=True)
        with open(args.summary_json, "w") as f:
            json.dump({"records": rec.records, "metrics": rec.metrics, "n_fail": rec.n_fail}, f, indent=2)

    total = len(rec.records)
    passed = total - rec.n_fail
    print(f"\nSummary: {passed}/{total} LPT checks passed.")
    sys.exit(0 if rec.n_fail == 0 else 1)


if __name__ == "__main__":
    main()
