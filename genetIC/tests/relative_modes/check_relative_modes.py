#!/usr/bin/env python
"""Checks for genetIC's baryon-CDM relative modes (``isocurvature`` / ``streaming_velocity``).

Run ``./run_relative_mode_tests.sh`` (it runs genetIC in every rm* directory, then this script). Or, after genetIC
has run, ``python check_relative_modes.py [rm01 rm02 ...]``.

Every check prints one line,

    [PASS] rm01 delta_bc/delta_m vs theory (max |meas/theory-1| over shells): 3.1e-06  (tolerance 2.0e-03)

and [INFO] lines give context that is not pass/fail. Each test directory also gets a ``diagnostic.png``.
The script exits non-zero if any check fails. See README.md for what each test establishes.

Notation: delta_bc = delta_b - delta_c, v_bc = v_b - v_c, theta = div v, f_b = Ob/Om, f_c = 1 - f_b.
"""
import glob
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import h5py
import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
C_KMS = 299792.458
# Must match the parameter files and make_camb_tables.py
OM, OL, OB, H, NS = 0.3158, 0.6842, 0.0494, 0.6732, 0.966
FB = OB / OM
FC = 1 - FB
TCMB = 2.725   # genetIC default
OR = 4.183e-5 * (TCMB / 2.7255) ** 4 / H**2  # photons + 3.046 massless neutrinos, as in genetIC's transport
# Cosmologies of the parameter files (A: most tests; B: rm13), as dicts for the cosmology-aware helpers
COSMO_A = dict(om=OM, ol=OL, ob=OB, h=H, sigma8=0.8102)
COSMO_B = dict(om=0.28, ol=0.72, ob=0.030, h=0.70, sigma8=0.80)


def fb_of(c):
    return c["ob"] / c["om"]


def omega_r(c):
    return 4.183e-5 * (TCMB / 2.7255) ** 4 / c["h"] ** 2


BOX = 20.0     # Mpc/h, all tests
Z_IC = 100.0

RESULTS = []


# ----------------------------------------------------------------------------------------------------------------
# reporting
# ----------------------------------------------------------------------------------------------------------------
def check(name, value, tol, what=""):
    """PASS if |value| <= tol."""
    ok = bool(np.isfinite(value) and abs(value) <= tol)
    RESULTS.append((name, ok))
    print("[%s] %s%s: %.2e  (tolerance %.1e)" % ("PASS" if ok else "FAIL", name, (" (" + what + ")") if what else "",
                                                 value, tol))
    return ok


def check_true(name, condition, detail=""):
    ok = bool(condition)
    RESULTS.append((name, ok))
    print("[%s] %s%s" % ("PASS" if ok else "FAIL", name, (": " + detail) if detail else ""))
    return ok


def info(name, text):
    print("[INFO] %s: %s" % (name, text))


# ----------------------------------------------------------------------------------------------------------------
# reading genetIC output
# ----------------------------------------------------------------------------------------------------------------
def read_grafic_file(fname, dtype=np.float32):
    """Read one grafic file. Returns (array indexed [x, y, z], header dict). Header lengths are in Mpc (not Mpc/h)."""
    raw = open(fname, "rb").read()
    hlen = int(np.frombuffer(raw[:4], np.int32)[0])
    nx, ny, nz = np.frombuffer(raw[4:16], np.int32)
    dx, x0, y0, z0, a, om, ol, h0 = np.frombuffer(raw[16:4 + hlen], np.float32)
    itemsize = np.dtype(dtype).itemsize
    plane = int(nx) * int(ny) * itemsize
    out = np.empty((nz, ny, nx), dtype)
    off = 4 + hlen + 4
    for iz in range(nz):
        marker = int(np.frombuffer(raw[off:off + 4], np.int32)[0])
        assert marker == plane, "corrupt grafic record in %s" % fname
        out[iz] = np.frombuffer(raw[off + 4:off + 4 + plane], dtype).reshape(ny, nx)
        off += plane + 8
    hdr = dict(n=int(nx), dx=float(dx), offset=np.array([x0, y0, z0]), a=float(a), h=float(h0) / 100)
    return out.transpose(2, 1, 0).copy(), hdr  # file planes are z, rows y, columns x


def read_grafic_level(dirname, cosmo=None):
    """All fields of one grafic level. Velocities in peculiar km/s, box length in Mpc/h."""
    f = {}
    for name in ["ic_deltab", "ic_deltac", "ic_massc"]:
        f[name[3:]], hdr = read_grafic_file(os.path.join(dirname, name))
    f["velb"] = np.array([read_grafic_file(os.path.join(dirname, "ic_velb" + c))[0] for c in "xyz"])
    f["velc"] = np.array([read_grafic_file(os.path.join(dirname, "ic_velc" + c))[0] for c in "xyz"])
    f["deltabc"] = f["deltab"] - f["deltac"]
    fb = FB if cosmo is None else fb_of(cosmo)
    f["deltam"] = fb * f["deltab"] + (1 - fb) * f["deltac"]
    f["vbc"] = f["velb"] - f["velc"]
    f["hdr"] = hdr
    f["L"] = hdr["n"] * hdr["dx"] * hdr["h"]           # level side length, Mpc/h
    f["offset"] = hdr["offset"] * hdr["h"]             # lower corner, Mpc/h
    return f


def grafic_levels(test_dir, outname, cosmo=None):
    """{effective resolution: level dict}, coarsest first"""
    levels = {}
    for d in glob.glob(os.path.join(test_dir, outname + ".grafic_*")):
        levels[int(d.rsplit("_", 1)[1])] = read_grafic_level(d, cosmo)
    return dict(sorted(levels.items()))


def read_swift(fname):
    out = {}
    with h5py.File(fname, "r") as f:
        a = float(f["Header"].attrs["ExpansionFactor"])
        for pt in ["PartType0", "PartType1", "PartType2", "PartType3"]:
            if pt in f:
                g = f[pt]
                out[pt] = dict(pos=g["Coordinates"][:].astype(np.float64), vel=g["Velocities"][:].astype(np.float64),
                               mass=g["Masses"][:].astype(np.float64), ids=g["ParticleIDs"][:])
    out["a"] = a
    return out


# ----------------------------------------------------------------------------------------------------------------
# theory: an independent re-implementation of genetIC's relative-mode transfer functions
# ----------------------------------------------------------------------------------------------------------------
def read_camb(fname):
    d = np.loadtxt(fname)
    c0 = d[0, 1]  # genetIC divides every column by the first CDM entry
    d = d[d[:, 0] > 0]
    return dict(k=d[:, 0], cdm=d[:, 1] / c0, b=d[:, 2] / c0, tot=d[:, 6] / c0, vbc=d[:, 12] / c0, c0=c0)


def growth(a, c=COSMO_A):
    """genetIC's growthFactor (Carroll, Press & Turner fit)."""
    om, ol = c["om"], c["ol"]
    hsq = om / a**3 + (1 - om - ol) / a**2 + ol
    return 2.5 * a * om / a**3 / hsq / ((om / hsq / a**3) ** (4 / 7) - ol / hsq +
                                         (1 + 0.5 * om / a**3 / hsq) * (1 + ol / hsq / 70))


def hubble(a, c=COSMO_A):
    om, ol = c["om"], c["ol"]
    return 100 * np.sqrt(omega_r(c) / a**4 + om / a**3 + (1 - om - ol) / a**2 + ol)  # h km/s/Mpc


class Theory:
    """delta_bc and theta_bc at z_IC per unit of genetIC's matter field delta_m(k, z_IC)."""

    def __init__(self, main_file, rel_file, z_table, with_velocity, z_ic=Z_IC, cosmo=COSMO_A):
        main, rel = read_camb(main_file), read_camb(rel_file)
        self.main_log_spline = CubicSpline(np.log(main["k"]), np.log(main["tot"]), bc_type="natural")
        self.lnk_range = (np.log(rel["k"][0]), np.log(rel["k"][-1]))
        self.main_lnk_range = (np.log(main["k"][0]), np.log(main["k"][-1]))
        a_t, a_ic = 1 / (1 + z_table), 1 / (1 + z_ic)
        norm = rel["c0"] / main["c0"]
        integral = quad(lambda a: 1 / (a**3 * hubble(a, cosmo)), a_ic, a_t, limit=200)[0] if a_t != a_ic else 0.0
        # with the table at z_IC, genetIC puts the table's delta_bc and theta_bc on the normalisation of its own
        # (back-scaled) delta_m: factor F = T_m,main D(z_IC)/D(0) / (table delta_c + f_b delta_bc). Tables at other
        # redshifts are transported unchanged (F = 1).
        lnk_rel = np.clip(np.log(rel["k"]), *self.main_lnk_range)
        dm_table = norm * (rel["cdm"] + fb_of(cosmo) * (rel["b"] - rel["cdm"]))
        if abs(z_table - z_ic) <= 1e-3 * (1 + z_ic):
            factor = np.exp(self.main_log_spline(lnk_rel)) * growth(a_t, cosmo) / growth(1.0, cosmo) / dm_table
        else:
            factor = np.ones_like(dm_table)
        self.factor_spline = CubicSpline(np.log(rel["k"]), factor, bc_type="natural")
        theta_t = factor * norm * rel["k"] * C_KMS * rel["vbc"]            # h km/s/Mpc
        delta_ic = factor * norm * (rel["b"] - rel["cdm"]) + (theta_t * a_t * integral if with_velocity else 0)
        theta_ic = theta_t * a_t / a_ic if with_velocity else 0 * theta_t
        self.delta_spline = CubicSpline(np.log(rel["k"]), delta_ic, bc_type="natural")
        self.theta_spline = CubicSpline(np.log(rel["k"]), theta_ic, bc_type="natural")
        self.growth_ic = growth(a_ic, cosmo) / growth(1.0, cosmo)
        self.velocity_term_fraction = np.abs(theta_t * a_t * integral) / np.maximum(np.abs(delta_ic), 1e-30)
        self.rel_k = rel["k"]

    def matter(self, k):
        lnk = np.log(k)
        ok = (lnk >= self.main_lnk_range[0]) & (lnk <= self.main_lnk_range[1])
        return np.where(ok, np.exp(self.main_log_spline(lnk)), 0) * self.growth_ic

    def factor(self, k):
        """genetIC's normalisation factor F(k) for the relative modes (1 unless the table is at z_IC)."""
        return self.factor_spline(np.clip(np.log(k), *self.lnk_range))

    def delta_ratio(self, k):
        return self.delta_spline(np.log(k)) / self.matter(k)

    def theta_ratio(self, k):
        return self.theta_spline(np.log(k)) / self.matter(k)


# ----------------------------------------------------------------------------------------------------------------
# Fourier helpers
# ----------------------------------------------------------------------------------------------------------------
def kvectors(n, L):
    k1 = 2 * np.pi * np.fft.fftfreq(n, d=L / n)
    kx, ky, kz = np.meshgrid(k1, k1, k1, indexing="ij")
    return kx, ky, kz


def valid_modes(n, L):
    """Modes with 0 < |k| and every component strictly below Nyquist (genetIC zeroes Nyquist gradients)."""
    kx, ky, kz = kvectors(n, L)
    knyq = np.pi * n / L
    kmag = np.sqrt(kx**2 + ky**2 + kz**2)
    sel = (kmag > 0) & (np.abs(kx) < knyq * 0.999) & (np.abs(ky) < knyq * 0.999) & (np.abs(kz) < knyq * 0.999)
    sel &= kmag < knyq
    return kmag, sel


def divergence_k(v, L):
    """theta(k) = i k . v(k) for v indexed [component, x, y, z]"""
    kx, ky, kz = kvectors(v.shape[1], L)
    return 1j * (kx * np.fft.fftn(v[0]) + ky * np.fft.fftn(v[1]) + kz * np.fft.fftn(v[2]))


def shell_ratios(num_k, den_k, kmag, sel, theory_fn, nbins=16):
    """Per k-shell: measured Re<num den*>/<|den|^2>, the same |den|^2-weighted average of theory(k), and the
    correlation coefficient of num with den. Returns arrays (kcentre, measured, theory, correlation)."""
    kmin, kmax = kmag[sel].min(), kmag[sel].max()
    edges = np.geomspace(kmin * 0.999, kmax * 1.001, nbins + 1)
    w = np.abs(den_k) ** 2
    cross = (num_k * np.conj(den_k)).real
    np.seterr(invalid="ignore", divide="ignore")  # a field that is identically zero gives 0/0 correlations
    kc, meas, theo, corr = [], [], [], []
    th = np.zeros_like(kmag)
    th[sel] = theory_fn(kmag[sel])
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = sel & (kmag >= lo) & (kmag < hi)
        if s.sum() < 4:
            continue
        kc.append(np.sqrt(lo * hi))
        meas.append(cross[s].sum() / w[s].sum())
        theo.append((th[s] * w[s]).sum() / w[s].sum())
        corr.append(cross[s].sum() / np.sqrt((np.abs(num_k[s]) ** 2).sum() * w[s].sum()))
    return np.array(kc), np.array(meas), np.array(theo), np.array(corr)


def _ratio_panel(ax, kc, meas, theo, label, ylabel):
    ax.semilogx(kc, theo, "k-", lw=1, label="theory (independent Python)")
    ax.semilogx(kc, meas, "o", ms=4, label=label)
    ax.set_xlabel("k [h/Mpc]")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=7)


# ----------------------------------------------------------------------------------------------------------------
# rm01: single periodic grid
# ----------------------------------------------------------------------------------------------------------------
def test_rm01():
    d = os.path.join(HERE, "rm01_grafic_single_level")
    lev = list(grafic_levels(d, "rm01").values())[-1]
    th = Theory(os.path.join(HERE, "camb_rel_z0.dat"), os.path.join(HERE, "camb_rel_z100.dat"), 100, True)
    n, L = lev["hdr"]["n"], lev["L"]
    check("rm01 grid side length", L - BOX, 1e-4, "Mpc/h, read from grafic header")

    # 1. the per-cell grafic algebra
    check("rm01 ic_massc = f_c (1 - f_b delta_bc)", np.abs(lev["massc"] - FC * (1 - FB * lev["deltabc"])).max(), 1e-6,
          "max abs difference")
    check("rm01 mean relative density (mass conservation)", np.mean(lev["deltabc"], dtype=np.float64), 1e-6)
    check("rm01 mean v_bc (momentum conservation)", np.abs(lev["vbc"].mean(axis=(1, 2, 3), dtype=np.float64)).max(),
          1e-5, "km/s")

    # 2. delta_bc / delta_m per k-shell, against theory
    kmag, sel = valid_modes(n, L)
    dm_k = np.fft.fftn(lev["deltam"])
    kc, meas, theo, corr = shell_ratios(np.fft.fftn(lev["deltabc"]), dm_k, kmag, sel, th.delta_ratio)
    check("rm01 delta_bc/delta_m vs theory", np.max(np.abs(meas / theo - 1)), 2e-3, "max |meas/theory-1| over shells")
    check("rm01 delta_bc anti-correlated with delta_m", np.max(1 + corr), 1e-3, "max (1 + r) over shells; r=-1 ideal")
    info("rm01", "delta_bc/delta_m ranges from %.3f to %.3f over k = %.2f-%.2f h/Mpc"
         % (meas.min(), meas.max(), kc[0], kc[-1]))

    # 3. theta_bc / delta_m per k-shell
    tk = divergence_k(lev["vbc"], L)
    kc2, meas2, theo2, corr2 = shell_ratios(tk, dm_k, kmag, sel, th.theta_ratio)
    check("rm01 theta_bc/delta_m vs theory", np.max(np.abs(meas2 / theo2 - 1)), 2e-3,
          "max |meas/theory-1| over shells; checks sign, amplitude and units of v_bc")
    # v_bc must be curl-free (a gradient flow)
    kx, ky, kz = kvectors(n, L)
    vk = [np.fft.fftn(c) for c in lev["vbc"]]
    curl2 = (np.abs(ky * vk[2] - kz * vk[1]) ** 2 + np.abs(kz * vk[0] - kx * vk[2]) ** 2 +
             np.abs(kx * vk[1] - ky * vk[0]) ** 2)[sel].sum()
    check("rm01 v_bc is curl-free", np.sqrt(curl2 / (np.abs(tk[sel]) ** 2).sum()), 1e-4, "|curl v| / |div v|")
    info("rm01", "rms |v_bc| in box = %.3f km/s (box modes only; genetIC log gives the full-spectrum value)"
         % np.sqrt((lev["vbc"] ** 2).sum(axis=0).mean()))

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    _ratio_panel(ax[0], kc, meas, theo, "genetIC grafic output", r"$\delta_{bc}/\delta_m$")
    _ratio_panel(ax[1], kc2, meas2, theo2, "genetIC grafic output", r"$\theta_{bc}/\delta_m$ [h km/s/Mpc]")
    fig.suptitle("rm01: single level, z=100, relative table at z=100")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "diagnostic.png"), dpi=110)


# ----------------------------------------------------------------------------------------------------------------
# rm02: zoom
# ----------------------------------------------------------------------------------------------------------------
def _block_average(a, f):
    n = a.shape[0] // f
    return a.reshape(n, f, n, f, n, f).mean(axis=(1, 3, 5))


def test_rm02():
    d = os.path.join(HERE, "rm02_grafic_zoom")
    levels = grafic_levels(d, "rm02")
    th = Theory(os.path.join(HERE, "camb_rel_z0.dat"), os.path.join(HERE, "camb_rel_z100.dat"), 100, True)
    res = list(levels.keys())
    info("rm02", "grafic levels (effective resolution): %s" % res)
    base, fine = levels[res[0]], levels[res[-1]]
    check_true("rm02 relative density present on the finest level", np.std(fine["deltabc"]) > 0,
               "rms delta_bc = %.3e" % np.std(fine["deltabc"]))

    # 1. on the finest level, the ratio to delta_m follows theory (Hann-windowed FFT of the non-periodic patch)
    n, L = fine["hdr"]["n"], fine["L"]
    w1 = np.hanning(n)
    win = w1[:, None, None] * w1[None, :, None] * w1[None, None, :]
    kmag, sel = valid_modes(n, L)
    sel &= kmag > 4 * 2 * np.pi / L  # window leakage dominates the first few shells
    dm_k = np.fft.fftn(win * fine["deltam"])
    kc, meas, theo, corr = shell_ratios(np.fft.fftn(win * fine["deltabc"]), dm_k, kmag, sel, th.delta_ratio, nbins=10)
    check("rm02 finest level delta_bc/delta_m vs theory", np.max(np.abs(meas / theo - 1)), 0.03,
          "max |meas/theory-1| over shells")
    tk = divergence_k(np.array([win * c for c in fine["vbc"]]), L)
    kc2, meas2, theo2, _ = shell_ratios(tk, dm_k, kmag, sel, th.theta_ratio, nbins=10)
    check("rm02 finest level theta_bc/delta_m vs theory", np.max(np.abs(meas2 / theo2 - 1)), 0.05,
          "max |meas/theory-1| over shells")

    # 2. the fine level carries the same long-wavelength information as the base level, exactly as well as delta_m
    #    does. (With null combination filters, the old failure mode, the fine relative field would lose it.)
    f = int(round(res[-1] / res[0]))
    corner = np.round((fine["offset"] - base["offset"]) / (base["L"] / base["hdr"]["n"])).astype(int)
    nb = fine["hdr"]["n"] // f
    sl = tuple(slice(c, c + nb) for c in corner)

    def corr_of(name, comp=None):
        fa = fine[name] if comp is None else fine[name][comp]
        ba = base[name] if comp is None else base[name][comp]
        x, y = _block_average(fa, f).ravel(), ba[sl].ravel()
        return np.corrcoef(x, y)[0, 1]

    c_m, c_bc, c_v = corr_of("deltam"), corr_of("deltabc"), corr_of("vbc", 0)
    c_vm = corr_of("velc", 0)
    info("rm02", "fine-vs-base correlation: delta_m %.4f, delta_bc %.4f, v_bc,x %.4f, v_c,x %.4f" % (c_m, c_bc, c_v, c_vm))
    check("rm02 fine/base agreement of delta_bc matches that of delta_m", c_m - c_bc, 0.05,
          "corr(delta_m) - corr(delta_bc)")
    check("rm02 fine/base agreement of v_bc matches that of v_c", abs(c_vm - c_v), 0.05,
          "|corr(v_c) - corr(v_bc)|")

    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    _ratio_panel(ax[0], kc, meas, theo, "finest level", r"$\delta_{bc}/\delta_m$")
    _ratio_panel(ax[1], kc2, meas2, theo2, "finest level", r"$\theta_{bc}/\delta_m$ [h km/s/Mpc]")
    ax[2].plot(base["deltabc"][sl][:, :, nb // 2].ravel(), _block_average(fine["deltabc"], f)[:, :, nb // 2].ravel(),
               ".", ms=3)
    ax[2].set_xlabel(r"base level $\delta_{bc}$")
    ax[2].set_ylabel(r"fine level $\delta_{bc}$, block-averaged")
    ax[2].set_title("same slice, zoom region")
    fig.suptitle("rm02: base 64^3 + zoom x4")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "diagnostic.png"), dpi=110)


# ----------------------------------------------------------------------------------------------------------------
# rm03: transport in time
# ----------------------------------------------------------------------------------------------------------------
def test_rm03():
    d = os.path.join(HERE, "rm03_transport")
    runs = {name: list(grafic_levels(d, name).values())[-1] for name in ["direct", "from_z150", "from_z300",
                                                                          "from_z0", "const_from_z150"]}
    ref = runs["direct"]
    n, L = ref["hdr"]["n"], ref["L"]
    kmag, sel = valid_modes(n, L)
    dm_k = np.fft.fftn(ref["deltam"])
    check("rm03 runs share the same matter field", np.abs(runs["from_z150"]["deltam"] - ref["deltam"]).max(), 1e-6)

    def ratios(run):
        kc, md, _, _ = shell_ratios(np.fft.fftn(run["deltabc"]), dm_k, kmag, sel, lambda k: 1 + 0 * k)
        _, mt, _, _ = shell_ratios(divergence_k(run["vbc"], L), dm_k, kmag, sel, lambda k: 1 + 0 * k)
        return kc, md, mt

    kc, d_direct, t_direct = ratios(ref)
    # the direct run (table at z_IC) is put on genetIC's delta_m normalisation, the transported ones are not
    f_direct = Theory(os.path.join(HERE, "camb_rel_z0.dat"), os.path.join(HERE, "camb_rel_z100.dat"), 100, True).factor(kc)
    d_direct, t_direct = d_direct / f_direct, t_direct / f_direct
    _, d_150, t_150 = ratios(runs["from_z150"])
    _, d_300, t_300 = ratios(runs["from_z300"])
    _, d_0, t_0 = ratios(runs["from_z0"])
    _, d_const, _ = ratios(runs["const_from_z150"])

    for zt in (150, 300):
        th = Theory(os.path.join(HERE, "camb_rel_z0.dat"), os.path.join(HERE, "camb_rel_z%d.dat" % zt), zt, True)
        sel_k = (th.rel_k > kc[0]) & (th.rel_k < kc[-1])
        info("rm03", "velocity term in delta_bc(z=100) when transported from z=%d: %.0f-%.0f%% of delta_bc"
             % (zt, 100 * th.velocity_term_fraction[sel_k].min(), 100 * th.velocity_term_fraction[sel_k].max()))

    # delta_bc tolerances are set by the measured accuracy (1e-4 and 1e-3): leaving radiation out of H(a) in the
    # transport raises these to 1.0e-3 and 4.4e-3 and must fail
    check("rm03 delta_bc: transported z=150 -> 100 vs CAMB at z=100", np.max(np.abs(d_150 / d_direct - 1)), 5e-4,
          "max |ratio-1| over shells")
    check("rm03 theta_bc: transported z=150 -> 100 vs CAMB at z=100", np.max(np.abs(t_150 / t_direct - 1)), 0.02,
          "max |ratio-1| over shells")
    check("rm03 delta_bc: transported z=300 -> 100 vs CAMB at z=100", np.max(np.abs(d_300 / d_direct - 1)), 2.5e-3,
          "max |ratio-1| over shells")
    check("rm03 theta_bc: transported z=300 -> 100 vs CAMB at z=100", np.max(np.abs(t_300 / t_direct - 1)), 0.02,
          "max |ratio-1| over shells")
    check_true("rm03 without the velocity mode, delta_bc misses the decaying contribution",
               np.max(np.abs(d_const / d_direct - 1)) > 0.05,
               "max |ratio-1| = %.3f (expected large; shows the test is sensitive to the transport term)"
               % np.max(np.abs(d_const / d_direct - 1)))
    info("rm03", "z_target = 0 (monofonIC default, back-scaled): delta_bc differs from the true z=100 state by up to "
         "%.1f%%, theta_bc by up to %.1f%% (pressure before z_target folded into the ICs; use z_target = z_start "
         "for hydro runs)"
         % (100 * np.max(np.abs(d_0 / d_direct - 1)), 100 * np.max(np.abs(t_0 / t_direct - 1))))

    # genetIC's exact pressureless transport against monofonIC's formula delta_bc + 2 theta~ (sqrt(D_t/D_s) - 1),
    # theta~ = theta / (a H f) at z_target (cosmology_calculator.hh), for the same tables
    for zt in (0, 150, 300):
        rel = read_camb(os.path.join(HERE, "camb_rel_z%d.dat" % zt))
        main = read_camb(os.path.join(HERE, "camb_rel_z0.dat"))
        a_t, a_s = 1 / (1 + zt), 1 / (1 + Z_IC)
        n = rel["c0"] / main["c0"]
        theta = n * rel["k"] * C_KMS * rel["vbc"]
        om_t = OM / a_t**3 / (hubble(a_t) / 100) ** 2
        f_t = om_t ** 0.55
        mono = n * (rel["b"] - rel["cdm"]) + 2 * theta / (a_t * hubble(a_t) * f_t) * (np.sqrt(growth(a_t) / growth(a_s)) - 1)
        ours = Theory(os.path.join(HERE, "camb_rel_z0.dat"), os.path.join(HERE, "camb_rel_z%d.dat" % zt), zt, True)
        sk = (rel["k"] > kc[0]) & (rel["k"] < kc[-1])
        diff = np.abs(mono[sk] / ours.delta_spline(np.log(rel["k"][sk])) - 1)
        info("rm03", "z_target = %d: monofonIC's transport formula differs from genetIC's exact one by %.1f-%.1f%% in "
             "delta_bc at z_start = 100" % (zt, 100 * diff.min(), 100 * diff.max()))

    # monofonIC's default convention: without camb_relative, z_target = 0 with the main table
    default = list(grafic_levels(d, "default_ztarget0").values())[-1]
    same = all(np.array_equal(default[f], runs["from_z0"][f]) for f in ("deltab", "deltac", "massc", "velb", "velc"))
    check_true("rm03 default (no camb_relative) is z_target = 0 with the main table, identical to from_z0", same)
    log = open(os.path.join(d, "default_ztarget0.log")).read()
    check_true("rm03 default run logs z_target = 0 and explains the back-scaled convention",
               "z_target = 0" in log and "back-scaled" in log)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for lab, dd, tt in [("CAMB at z=100 (direct)", d_direct, t_direct), ("from z=150", d_150, t_150),
                        ("from z=300", d_300, t_300), ("from z=0 (main table)", d_0, t_0)]:
        ax[0].semilogx(kc, dd, "o-", ms=3, label=lab)
        ax[1].semilogx(kc, tt, "o-", ms=3, label=lab)
    ax[0].semilogx(kc, d_const, "x--", ms=4, label="from z=150, no velocity mode")
    ax[0].set_ylabel(r"$\delta_{bc}/\delta_m$ at z=100")
    ax[1].set_ylabel(r"$\theta_{bc}/\delta_m$ at z=100 [h km/s/Mpc]")
    for a in ax:
        a.set_xlabel("k [h/Mpc]")
        a.legend(fontsize=7)
    fig.suptitle("rm03: transport of relative modes to z_IC = 100")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "diagnostic.png"), dpi=110)


# ----------------------------------------------------------------------------------------------------------------
# rm04: particle output
# ----------------------------------------------------------------------------------------------------------------
def _subset(p, sel):
    return {k: v[sel] for k, v in p.items()}


def _pair_checks(tag, g_on, g_off, d_on, d_off):
    """Gas and DM particle sets that pair up cell by cell, with relative modes on and off (same seed)."""
    check(tag + " positions unchanged by the relative modes",
          max(np.abs(g_on["pos"] - g_off["pos"]).max(), np.abs(d_on["pos"] - d_off["pos"]).max()), 1e-6, "Mpc/h")
    check_true(tag + " gas and DM pair up cell by cell", np.allclose(g_off["pos"], d_off["pos"], atol=1e-5) and
               len(g_on["mass"]) == len(d_on["mass"]), "%d pairs" % len(g_on["mass"]))
    mg, md = g_off["mass"][0], d_off["mass"][0]
    check(tag + " unperturbed gas/DM mass ratio = f_b/f_c", mg / md / (FB / FC) - 1, 1e-5)
    dbc_gas = (g_on["mass"] / mg - 1) / FC
    dbc_dm = -(d_on["mass"] / md - 1) / FB
    check(tag + " gas and DM masses imply the same delta_bc", np.abs(dbc_gas - dbc_dm).max(), 2e-5,
          "max |(m_g/mbar_g - 1)/f_c + (m_dm/mbar_dm - 1)/f_b|")
    check(tag + " gas + DM mass conserved per pair", np.abs((g_on["mass"] + d_on["mass"]) / (mg + md) - 1).max(), 1e-6)
    vbc_gas = (g_on["vel"] - g_off["vel"]) / FC
    vbc_dm = -(d_on["vel"] - d_off["vel"]) / FB
    scale = np.abs(vbc_gas).max()
    check(tag + " gas and DM velocities imply the same v_bc", np.abs(vbc_gas - vbc_dm).max() / scale, 1e-4,
          "relative to max |v_bc|")
    check(tag + " momentum conserved per pair", np.abs(FB * g_on["vel"] + FC * d_on["vel"] - d_off["vel"]).max() / scale,
          1e-4, "|f_b v_g + f_c v_dm - v_m| / max|v_bc|")
    info(tag, "rms delta_bc from masses = %.4f, rms |v_bc| = %.3f (internal units)"
         % (np.std(dbc_gas), np.sqrt((vbc_gas**2).sum(axis=1).mean())))
    return dbc_gas, vbc_gas


def test_rm04():
    d = os.path.join(HERE, "rm04_particles")
    on, off = read_swift(os.path.join(d, "single_on.hdf5")), read_swift(os.path.join(d, "single_off.hdf5"))
    dbc, vbc = _pair_checks("rm04 single level", on["PartType0"], off["PartType0"], on["PartType1"], off["PartType1"])

    # same field as the grafic writer produces for the same seed and parameters
    lev = list(grafic_levels(d, "single_grafic").values())[-1]
    n = lev["hdr"]["n"]
    # recover each pair's lattice cell from the DM IDs of the off run (genetIC orders cells as (x*n + y)*n + z)
    dm_ids = off["PartType1"]["ids"] - off["PartType1"]["ids"].min()
    ix, iy, iz = dm_ids // (n * n), (dm_ids // n) % n, dm_ids % n
    grafic_dbc = lev["deltabc"][ix, iy, iz]
    a = on["a"]
    check("rm04 swift expansion factor", a * (1 + Z_IC) - 1, 1e-6)
    grafic_vbc = lev["vbc"][:, ix, iy, iz].T / np.sqrt(a)  # grafic km/s -> internal km/s/sqrt(a)
    check("rm04 swift delta_bc == grafic delta_bc (same seed)", np.abs(dbc - grafic_dbc).max() / np.std(grafic_dbc),
          1e-3, "max abs difference / rms")
    check("rm04 swift v_bc == grafic v_bc (same seed)", np.abs(vbc - grafic_vbc).max() / np.std(grafic_vbc),
          1e-3, "max abs difference / rms")

    # zoom: gas only on the finest level, so only fine DM is perturbed
    zon, zoff = read_swift(os.path.join(d, "zoom_on.hdf5")), read_swift(os.path.join(d, "zoom_off.hdf5"))
    # PartType1 holds both the zoom DM (paired with gas, mass f_c m_fine) and the coarse DM (total matter).
    # Separate them by their unperturbed (off-run) mass: zoom DM are the lightest.
    m_off = zoff["PartType1"]["mass"]
    fine = np.isclose(m_off, m_off.min(), rtol=1e-5)
    info("rm04 zoom", "%d gas, %d zoom DM, %d coarse DM" % (len(zon["PartType0"]["mass"]), fine.sum(), (~fine).sum()))
    _pair_checks("rm04 zoom (fine level)", zon["PartType0"], zoff["PartType0"],
                 _subset(zon["PartType1"], fine), _subset(zoff["PartType1"], fine))
    c_on, c_off = _subset(zon["PartType1"], ~fine), _subset(zoff["PartType1"], ~fine)
    check_true("rm04 zoom has coarse (total-matter) particles to test", (~fine).sum() > 0)
    check("rm04 zoom coarse DM masses untouched", np.abs(c_on["mass"] - c_off["mass"]).max(), 0, "max abs change")
    check("rm04 zoom coarse DM velocities untouched", np.abs(c_on["vel"] - c_off["vel"]).max(), 0, "max abs change")


# ----------------------------------------------------------------------------------------------------------------
# rm05: error handling
# ----------------------------------------------------------------------------------------------------------------
def test_rm05():
    d = os.path.join(HERE, "rm05_errors")
    expected = {"streaming_needs_velocity_column": "Streaming velocity needs a 13-column",
                "camb_relative_before_camb": "camb_relative must come after the camb command",
                "streaming_default_needs_velocity_column": "Streaming velocity needs a 13-column",
                "ob_zero": "need Ob > 0",
                "powerlaw_spectrum": "need a CAMB transfer function",
                "isocurvature_off_after_streaming": "streaming_velocity is on, which needs isocurvature on"}
    for name, text in expected.items():
        log = open(os.path.join(d, name + ".log")).read()
        status = open(os.path.join(d, name + ".status")).read().strip()
        check_true("rm05 %s fails with a clear message" % name, status != "0" and text in log,
                   "exit status %s, message %s" % (status, "found" if text in log else "MISSING"))
    # mistakes that should not stop the run but must be flagged
    warnings = {"warn_table_kmax_short": "relative-mode CAMB table stops at k",
                "warn_wrong_table_redshift": "does not match the main table on large scales"}
    for name, text in warnings.items():
        log = open(os.path.join(d, name + ".log")).read()
        status = open(os.path.join(d, name + ".status")).read().strip()
        check_true("rm05 %s runs and warns" % name, status == "0" and text in log,
                   "exit status %s, warning %s" % (status, "found" if text in log else "MISSING"))
    # and a correct run must not raise either warning
    good = open(os.path.join(HERE, "rm01_grafic_single_level", "paramfile.log")).read()
    check_true("rm05 a correct configuration (rm01) raises neither warning",
               not any(t in good for t in warnings.values()))


# ----------------------------------------------------------------------------------------------------------------
# rm06: absolute power spectra against CAMB alone
# ----------------------------------------------------------------------------------------------------------------
SIGMA8 = 0.8102  # parameter files


def read_camb_reference(fname, sigma8=None):
    """CAMB-only reference spectra (see make_camb_tables.py), rescaled from CAMB's sigma8 to SIGMA8."""
    import re
    with open(fname) as f:
        sigma8_camb = float(re.search(r"sigma8\(z=0\)=([0-9.]+)", f.readline()).group(1).rstrip("."))
    d = np.loadtxt(fname)
    scale = ((SIGMA8 if sigma8 is None else sigma8) / sigma8_camb) ** 2
    spl = {}
    for i, name in [(1, "m"), (2, "cdm"), (3, "b"), (4, "bc"), (5, "vbc")]:
        pos = d[:, i] > 0  # at the lowest k, baryons and CDM are identical, so P_bc = 0 there
        spl[name] = CubicSpline(np.log(d[pos, 0]), np.log(d[pos, i] * scale), bc_type="natural")
    return dict(k=d[:, 0], P=lambda name, k: np.exp(spl[name](np.log(k))), sigma8_camb=sigma8_camb, scale=scale,
                raw=d)


def binned_power(field_k_sq, kmag, sel, L, n, reference, nbins=14):
    """Bin |X(k)|^2 (already summed over components) into a power spectrum and compare with reference(k) averaged
    over exactly the same modes. Returns kcentre, measured, reference."""
    norm = L**3 / float(n) ** 6
    edges = np.geomspace(kmag[sel].min() * 0.999, kmag[sel].max() * 1.001, nbins + 1)
    ref = np.zeros_like(kmag)
    ref[sel] = reference(kmag[sel])
    kc, pm, pr = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = sel & (kmag >= lo) & (kmag < hi)
        if s.sum() < 4:
            continue
        kc.append(np.sqrt(lo * hi))
        pm.append(field_k_sq[s].mean() * norm)
        pr.append(ref[s].mean())
    return np.array(kc), np.array(pm), np.array(pr)


def _log_value(logfile, key):
    for line in open(logfile):
        if key in line:
            return float(line.split("=")[-1].split()[0])
    return np.nan


def test_rm06():
    d = os.path.join(HERE, "rm06_power_spectra")
    ref = read_camb_reference(os.path.join(HERE, "camb_reference_spectra_z100.dat"))
    info("rm06", "reference = CAMB linear spectra at z=100 from A_s, rescaled by (sigma8 %.4f / CAMB sigma8 %.4f)^2"
         % (SIGMA8, ref["sigma8_camb"]))
    # genetIC puts the relative modes on its own delta_m normalisation (factor F(k), ~1/1.018): the expected spectra
    # are CAMB's times F^2
    th = Theory(os.path.join(HERE, "camb_rel_z0.dat"), os.path.join(HERE, "camb_rel_z100.dat"), 100, True)
    f2 = lambda k: th.factor(k) ** 2
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    for name, colour in [("small", "C0"), ("large", "C1")]:
        lev = list(grafic_levels(d, name).values())[-1]
        n, L = lev["hdr"]["n"], lev["L"]
        kmag, sel = valid_modes(n, L)
        tag = "rm06 %s box (%g Mpc/h, %d^3)" % (name, round(L), n)

        dbc2 = np.abs(np.fft.fftn(lev["deltabc"])) ** 2
        v2 = sum(np.abs(np.fft.fftn(c)) ** 2 for c in lev["vbc"])
        dm2 = np.abs(np.fft.fftn(lev["deltam"])) ** 2

        # genetIC's Fourier white-noise generator never draws modes whose largest |component| is shared by two
        # components of the same sign, e.g. (4, 4, -3) (an upstream issue, see README). Those modes are zero in every
        # field. The relative fields must be zero on exactly the same modes (they share the white noise); power is
        # then compared over the modes that were drawn.
        # classify each mode by its power relative to the CAMB expectation at that k: ~1 if drawn (fix_power),
        # ~1e-10 (float32 rounding) if not
        norm = L**3 / float(n) ** 6

        def undrawn(power, ref_name):
            expected = np.ones_like(kmag)
            expected[sel] = ref["P"](ref_name, kmag[sel])
            return power * norm < 1e-4 * expected

        zero_m, zero_bc, zero_v = undrawn(dm2, "m"), undrawn(dbc2, "bc"), undrawn(v2, "vbc")
        check_true(tag + " relative fields are zero exactly where delta_m is (shared white noise)",
                   np.array_equal(zero_m & sel, zero_bc & sel) and np.array_equal(zero_m & sel, zero_v & sel),
                   "%d of %d modes never drawn by genetIC's white-noise generator (%.1f%%)"
                   % ((zero_m & sel).sum(), sel.sum(), 100 * (zero_m & sel).mean() / sel.mean()))
        sel = sel & ~zero_m
        kc, p_bc, r_bc = binned_power(dbc2, kmag, sel, L, n, lambda k: ref["P"]("bc", k) * f2(k))
        _, p_v, r_v = binned_power(v2, kmag, sel, L, n, lambda k: ref["P"]("vbc", k) * f2(k))
        _, p_m, r_m = binned_power(dm2, kmag, sel, L, n, lambda k: ref["P"]("m", k))

        check(tag + " P_bc(k) vs CAMB", np.max(np.abs(p_bc / r_bc - 1)), 0.01, "max |P_genetIC/P_CAMB - 1| over bins")
        check(tag + " P_vbc(k) vs CAMB", np.max(np.abs(p_v / r_v - 1)), 0.01, "max |P_genetIC/P_CAMB - 1| over bins")
        # rms over the modes in the box: with fix_power this is deterministic
        V = L**3
        rms_meas = np.sqrt((lev["vbc"] ** 2).sum(axis=0).mean())
        pv_modes = np.zeros_like(kmag)
        pv_modes[sel] = ref["P"]("vbc", kmag[sel]) * f2(kmag[sel])
        rms_ref = np.sqrt(pv_modes[sel].sum() / V)
        check(tag + " rms |v_bc| vs CAMB for the same modes", rms_meas / rms_ref - 1, 0.01,
              "%.4f vs %.4f km/s" % (rms_meas, rms_ref))
        info(tag, "P_m(k) genetIC/CAMB(z=100) = %.4f to %.4f (genetIC back-scales the z=0 matter spectrum with its "
             "own growth factor; this is genetIC's existing convention, not part of the relative modes)"
             % ((p_m / r_m).min(), (p_m / r_m).max()))

        ax[0, 0].loglog(kc, p_bc, "o", color=colour, ms=4, label=name + " box, genetIC")
        ax[0, 0].loglog(kc, r_bc, "-", color=colour, lw=1, label=name + " box, CAMB")
        ax[0, 1].loglog(kc, p_v, "o", color=colour, ms=4, label=name + " box, genetIC")
        ax[0, 1].loglog(kc, r_v, "-", color=colour, lw=1, label=name + " box, CAMB")
        ax[0, 2].loglog(kc, p_m, "o", color=colour, ms=4, label=name + " box, genetIC")
        ax[0, 2].loglog(kc, r_m, "-", color=colour, lw=1, label=name + " box, CAMB")
        for j, (pp, rr) in enumerate([(p_bc, r_bc), (p_v, r_v), (p_m, r_m)]):
            ax[1, j].semilogx(kc, pp / rr, "o-", color=colour, ms=4, label=name + " box")

    # full-spectrum rms printed by genetIC, against the same integral of the CAMB spectra
    lnk = np.log(ref["k"])
    for key, col, label, unit in [("sigma(delta_bc)", 4, "delta_bc", ""), ("sigma(v_bc)", 5, "v_bc", " km/s")]:
        p = ref["raw"][:, col] * ref["scale"] * f2(ref["k"])
        sigma_ref = np.sqrt(np.trapezoid(ref["k"] ** 3 * p, lnk) / (2 * np.pi**2))
        sigma_log = _log_value(os.path.join(d, "large.log"), key)
        check("rm06 genetIC's logged full-spectrum %s vs CAMB" % key, sigma_log / sigma_ref - 1, 0.01,
              "%.4f vs %.4f%s" % (sigma_log, sigma_ref, unit))

    titles = [r"$P_{bc}(k)$ [(Mpc/h)$^3$]", r"$P_{v_{bc}}(k)$ [(km/s)$^2$ (Mpc/h)$^3$]", r"$P_m(k)$ [(Mpc/h)$^3$]"]
    for j in range(3):
        ax[0, j].set_title(titles[j], fontsize=10)
        ax[1, j].axhline(1, color="k", lw=0.5)
        ax[1, j].set_ylabel("genetIC / CAMB")
        for a in ax[:, j]:
            a.set_xlabel("k [h/Mpc]")
            a.legend(fontsize=7)
    ax[1, 0].set_ylim(0.98, 1.02)
    ax[1, 1].set_ylim(0.98, 1.02)
    fig.suptitle("rm06: absolute power spectra at z=100 against CAMB (fix_power, no cosmic variance)")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "diagnostic.png"), dpi=110)


# ----------------------------------------------------------------------------------------------------------------
# rm07: EDGE2-like nested zoom with sub/supersampled grafic levels, centring and a velocity modification
# ----------------------------------------------------------------------------------------------------------------
def test_rm07():
    d = os.path.join(HERE, "rm07_edge_like_zoom")
    levels = grafic_levels(d, "rm07")
    th = Theory(os.path.join(HERE, "camb_rel_z0.dat"), os.path.join(HERE, "camb_rel_z100.dat"), 100, True)
    res = list(levels)
    real = [32, 128, 512]  # effective resolutions of the real grids (base 32^3, two x4 zooms); others are virtual
    info("rm07", "grafic levels (effective resolution): %s; real grids at %s" % (res, real))
    rows = []
    for N, lev in levels.items():
        n, L = lev["hdr"]["n"], lev["L"]
        tag = "rm07 level %d (%d^3, %.3g Mpc/h)" % (N, n, L)
        check(tag + " ic_massc = f_c (1 - f_b delta_bc)", np.abs(lev["massc"] - FC * (1 - FB * lev["deltabc"])).max(),
              1e-6, "max abs difference")
        # ratio to delta_m against theory, below half the Nyquist of this level and of the real grid it comes from
        finest_real_below = max([r for r in real if r <= N] or [real[0]])
        k_cap = 0.5 * np.pi * min(N, finest_real_below) / BOX
        periodic = abs(L - BOX) < 1e-3
        win = 1.0
        if not periodic:
            w1 = np.hanning(n)
            win = w1[:, None, None] * w1[None, :, None] * w1[None, None, :]
        kmag, sel = valid_modes(n, L)
        sel &= (kmag < k_cap) & (kmag > (4 if not periodic else 1) * 2 * np.pi / L)
        if sel.sum() < 50:
            info(tag, "too few modes below the cut for a spectral check")
            continue
        dm_k = np.fft.fftn(win * lev["deltam"])
        kc, meas, theo, _ = shell_ratios(np.fft.fftn(win * lev["deltabc"]), dm_k, kmag, sel, th.delta_ratio, nbins=6)
        tk = divergence_k(np.array([win * c for c in lev["vbc"]]), L)
        _, meas2, theo2, _ = shell_ratios(tk, dm_k, kmag, sel, th.theta_ratio, nbins=6)
        check(tag + " delta_bc/delta_m vs theory", np.max(np.abs(meas / theo - 1)), 0.03, "max over shells")
        check(tag + " theta_bc/delta_m vs theory", np.max(np.abs(meas2 / theo2 - 1)), 0.05, "max over shells")
        rows.append((N, kc, meas / theo, meas2 / theo2))

    # every finer level carries the coarser level's information as well for delta_bc and v_bc as for delta_m and v_c
    for coarse_N, fine_N in zip(res[:-1], res[1:]):
        coarse, fine = levels[coarse_N], levels[fine_N]
        f = int(round(fine_N / coarse_N))
        dxc = coarse["L"] / coarse["hdr"]["n"]
        corner = np.round((fine["offset"] - coarse["offset"]) / dxc).astype(int)
        nb = fine["hdr"]["n"] // f
        if np.any(corner < 0) or np.any(corner + nb > coarse["hdr"]["n"]):
            info("rm07", "levels %d/%d: fine level not inside coarse level array; skipped" % (coarse_N, fine_N))
            continue
        sl = tuple(slice(c, c + nb) for c in corner)

        def corr(name, comp=None):
            a = fine[name] if comp is None else fine[name][comp]
            b = coarse[name] if comp is None else coarse[name][comp]
            return np.corrcoef(_block_average(a, f).ravel(), b[sl].ravel())[0, 1]

        cm, cbc, cv, cc = corr("deltam"), corr("deltabc"), corr("vbc", 0), corr("velc", 0)
        check("rm07 levels %d->%d: delta_bc as consistent as delta_m" % (coarse_N, fine_N), cm - cbc, 0.05,
              "corr %.3f vs %.3f" % (cbc, cm))
        check("rm07 levels %d->%d: v_bc as consistent as v_c" % (coarse_N, fine_N), abs(cc - cv), 0.05,
              "corr %.3f vs %.3f" % (cv, cc))

    # The zero-bulk-velocity modification acts on the white noise, so the relative fields inherit it consistently;
    # genetIC's log confirms it was applied.
    applied = any("Modification Delta chi^2" in line for line in open(os.path.join(d, "paramfile.log")))
    check_true("rm07 velocity modifications were applied (relative fields built from the modified noise)", applied)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for N, kc, rd, rt in rows:
        ax[0].semilogx(kc, rd, "o-", ms=3, label="level %d" % N)
        ax[1].semilogx(kc, rt, "o-", ms=3, label="level %d" % N)
    for a, lab in zip(ax, [r"$(\delta_{bc}/\delta_m)$ / theory", r"$(\theta_{bc}/\delta_m)$ / theory"]):
        a.axhline(1, color="k", lw=0.5)
        a.set_xlabel("k [h/Mpc]")
        a.set_ylabel(lab)
        a.legend(fontsize=7)
    fig.suptitle("rm07: EDGE2-like nested zoom, every grafic level")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "diagnostic.png"), dpi=110)


# ----------------------------------------------------------------------------------------------------------------
# shared helpers for rm08-rm14
# ----------------------------------------------------------------------------------------------------------------
def read_particles(fname):
    """{'gas': {...}, 'dm': {...}, 'a': ...} with raw file-unit arrays pos, vel, mass, in file order.
    HDF5 (gadgethdf / swift) via h5py, everything else via pynbody."""
    out = {}
    if fname.endswith(".hdf5"):
        with h5py.File(fname, "r") as f:
            hdr = f["Header"].attrs
            mass_table = hdr["MassTable"]
            for fam, pt in [("gas", 0), ("dm", 1)]:
                g = f["PartType%d" % pt]
                n = len(g["ParticleIDs"])
                mass = g["Masses"][:].astype(np.float64) if "Masses" in g else np.full(n, mass_table[pt])
                out[fam] = dict(pos=g["Coordinates"][:].astype(np.float64), vel=g["Velocities"][:].astype(np.float64),
                                mass=mass)
        return out
    import pynbody
    sim = pynbody.load(fname)
    for fam, sub in [("gas", sim.gas), ("dm", sim.dm)]:
        out[fam] = dict(pos=np.asarray(sub["pos"], dtype=np.float64), vel=np.asarray(sub["vel"], dtype=np.float64),
                        mass=np.asarray(sub["mass"], dtype=np.float64))
    return out


def ratio_vs_theory(tag, lev, th, tol_delta=2e-3, tol_theta=2e-3, periodic=True):
    """delta_bc/delta_m and theta_bc/delta_m per k-shell against theory, for one grafic level."""
    n, L = lev["hdr"]["n"], lev["L"]
    kmag, sel = valid_modes(n, L)
    dm_k = np.fft.fftn(lev["deltam"])
    sel &= np.abs(dm_k) > 1e-6 * np.median(np.abs(dm_k[sel]))  # skip modes genetIC never drew
    kc, meas, theo, corr = shell_ratios(np.fft.fftn(lev["deltabc"]), dm_k, kmag, sel, th.delta_ratio)
    check(tag + " delta_bc/delta_m vs theory", np.max(np.abs(meas / theo - 1)), tol_delta, "max over shells")
    if np.any(lev["vbc"] != 0):
        _, meas2, theo2, _ = shell_ratios(divergence_k(lev["vbc"], L), dm_k, kmag, sel, th.theta_ratio)
        check(tag + " theta_bc/delta_m vs theory", np.max(np.abs(meas2 / theo2 - 1)), tol_theta, "max over shells")
    return kc, meas, theo


def rel_diff(a, b):
    """max |a - b| relative to the rms of b"""
    return np.abs(a - b).max() / np.sqrt(np.mean(b.astype(np.float64) ** 2))


# ----------------------------------------------------------------------------------------------------------------
# rm08: every particle format
# ----------------------------------------------------------------------------------------------------------------
def test_rm08():
    d = os.path.join(HERE, "rm08_particle_formats")
    files = {"gadget3": "gadget3_%s.gadget3", "gadgethdf": "gadgethdf_%s.hdf5", "tipsy": "tipsy_%s.tipsy",
             "swift": "swift_%s.hdf5"}
    dbc_by_format, vbc_by_format = {}, {}
    for fmt, pattern in files.items():
        on = read_particles(os.path.join(d, pattern % "on"))
        off = read_particles(os.path.join(d, pattern % "off"))
        tag = "rm08 %s" % fmt
        check_true(tag + " masses vary only with the relative modes on",
                   np.ptp(on["gas"]["mass"]) > 0 and np.ptp(off["gas"]["mass"]) == 0,
                   "gas mass spread on %.3e, off %.3e" % (np.ptp(on["gas"]["mass"]), np.ptp(off["gas"]["mass"])))
        dbc, vbc = _pair_checks(tag, on["gas"], off["gas"], on["dm"], off["dm"])
        dbc_by_format[fmt], vbc_by_format[fmt] = dbc, vbc
    ref_d, ref_v = dbc_by_format["swift"], vbc_by_format["swift"]
    for fmt in ["gadget3", "gadgethdf", "tipsy"]:
        check("rm08 %s delta_bc == swift delta_bc (same seed)" % fmt, rel_diff(dbc_by_format[fmt], ref_d), 1e-4,
              "max difference / rms")
        v = vbc_by_format[fmt]
        scale = np.sqrt((v**2).sum() / (ref_v**2).sum())
        check("rm08 %s v_bc == swift v_bc up to the format's velocity unit" % fmt, rel_diff(v / scale, ref_v), 1e-4,
              "max difference / rms; unit ratio %.6g" % scale)
        if fmt != "tipsy":
            check("rm08 %s uses the same velocity units as swift" % fmt, scale - 1, 1e-6)


# ----------------------------------------------------------------------------------------------------------------
# rm09: gas layouts (gas on every level; supersampled gas)
# ----------------------------------------------------------------------------------------------------------------
def test_rm09():
    d = os.path.join(HERE, "rm09_gas_layouts")
    on, off = read_particles(os.path.join(d, "all_levels_on.hdf5")), read_particles(os.path.join(d, "all_levels_off.hdf5"))
    gm, dmm = off["gas"]["mass"], off["dm"]["mass"]
    classes = np.unique(np.round(dmm / dmm.min(), 3))
    info("rm09 all levels", "%d gas, %d DM particles; DM mass classes (relative) %s" % (len(gm), len(dmm), classes))
    check_true("rm09 all levels: gas exists on both levels", len(np.unique(np.round(gm / gm.min(), 3))) == 2)
    for c in classes:
        sd = np.isclose(dmm / dmm.min(), c, rtol=1e-3)
        sg = np.isclose(gm / gm.min(), c, rtol=1e-3)
        _pair_checks("rm09 all levels, DM class x%g" % c, _subset(on["gas"], sg), _subset(off["gas"], sg),
                     _subset(on["dm"], sd), _subset(off["dm"], sd))
    log = open(os.path.join(d, "all_levels_on.log")).read()
    check_true("rm09 all levels: no unexpected-mass-ratio warning", "unexpected mass ratio" not in log)

    on, off = read_particles(os.path.join(d, "supersample_gas_on.hdf5")), \
        read_particles(os.path.join(d, "supersample_gas_off.hdf5"))
    ng, nd = len(on["gas"]["mass"]), len(on["dm"]["mass"])
    check_true("rm09 supersample_gas: 8 gas particles per DM particle", ng == 8 * nd, "%d gas, %d DM" % (ng, nd))
    total_on = on["gas"]["mass"].sum() + on["dm"]["mass"].sum()
    total_off = off["gas"]["mass"].sum() + off["dm"]["mass"].sum()
    check("rm09 supersample_gas: total mass conserved", total_on / total_off - 1, 1e-4)
    dbc_g = (on["gas"]["mass"] / off["gas"]["mass"] - 1) / FC
    dbc_d = -(on["dm"]["mass"] / off["dm"]["mass"] - 1) / FB
    vbc_g = (on["gas"]["vel"] - off["gas"]["vel"]) / FC
    vbc_d = -(on["dm"]["vel"] - off["dm"]["vel"]) / FB
    check("rm09 supersample_gas: rms v_bc from gas vs from DM", np.std(vbc_g) / np.std(vbc_d) - 1, 0.05)
    # Supersampled gas samples the relative field by interpolating it to the finer gas lattice, like every other gas
    # quantity. Map particles to lattice cells through their IDs (cell order (x n + y) n + z, gas IDs after DM) and
    # compare the gas delta_bc with a cubic interpolation of the DM-derived field.
    from scipy.ndimage import map_coordinates
    with h5py.File(os.path.join(d, "supersample_gas_on.hdf5"), "r") as f:
        ids_d, ids_g = f["PartType1"]["ParticleIDs"][:], f["PartType0"]["ParticleIDs"][:]
    n = round(len(ids_d) ** (1 / 3))
    m = 2 * n
    grid = np.empty(n**3)
    grid[ids_d - ids_d.min()] = dbc_d
    grid = grid.reshape(n, n, n)
    ig = ids_g - ids_g.min()
    coords = np.array([((ig // (m * m)) + 0.5) / 2 - 0.5, (((ig // m) % m) + 0.5) / 2 - 0.5, ((ig % m) + 0.5) / 2 - 0.5])
    interp = map_coordinates(grid, coords, order=3, mode="grid-wrap")
    corr = np.corrcoef(dbc_g, interp)[0, 1]
    check("rm09 supersample_gas: gas delta_bc = DM delta_bc interpolated to the gas lattice", 1 - corr, 0.02,
          "1 - correlation (%.4f)" % corr)
    info("rm09 supersample_gas", "rms delta_bc gas/DM = %.3f: interpolation to the finer gas lattice smooths the "
         "near-grid-scale power (a cubic B-spline gives %.3f, linear %.3f)"
         % (np.std(dbc_g) / np.std(dbc_d), interp.std() / grid.std(),
            map_coordinates(grid, coords, order=1, mode="grid-wrap").std() / grid.std()))
    log = open(os.path.join(d, "supersample_gas_on.log")).read()
    check_true("rm09 supersample_gas: no unexpected-mass-ratio warning", "unexpected mass ratio" not in log)


# ----------------------------------------------------------------------------------------------------------------
# rm10: constant density mode only (isocurvature on, streaming off)
# ----------------------------------------------------------------------------------------------------------------
def test_rm10():
    d = os.path.join(HERE, "rm10_constant_mode")
    for name, zt in [("at_zstart", 100), ("from_z150", 150)]:
        lev = list(grafic_levels(d, name).values())[-1]
        tag = "rm10 %s" % name
        check(tag + " baryon and CDM velocities identical (no v_bc)", np.abs(lev["velb"] - lev["velc"]).max(), 0,
              "max abs difference")
        th = Theory(os.path.join(HERE, "camb_rel_z0.dat"), os.path.join(HERE, "camb_rel_z%d.dat" % zt), zt, False)
        ratio_vs_theory(tag, lev, th)
        log = open(os.path.join(d, name + ".log")).read()
        check_true(tag + " logs the constant-mode setting", "constant density mode only" in log)
    # holding delta_bc constant from z=150 differs from the true z=100 state by the decaying-mode term
    a = list(grafic_levels(d, "at_zstart").values())[-1]
    b = list(grafic_levels(d, "from_z150").values())[-1]
    diff = np.std(b["deltabc"]) / np.std(a["deltabc"]) - 1
    check_true("rm10 constant mode from z=150 differs from z=100 (decaying mode left out)", abs(diff) > 0.02,
               "rms ratio - 1 = %.3f" % diff)


# ----------------------------------------------------------------------------------------------------------------
# rm11: the relative fields follow every operation on the white noise
# ----------------------------------------------------------------------------------------------------------------
def test_rm11():
    d = os.path.join(HERE, "rm11_white_noise_ops")
    th = Theory(os.path.join(HERE, "camb_rel_z0.dat"), os.path.join(HERE, "camb_rel_z100.dat"), 100, True)
    lv = {name: list(grafic_levels(d, name).values())[-1]
          for name in ["base", "reversed", "modified", "seed_random_seed_real_space", "seed_random_seed_serial",
                       "seed_seedfourier_reverse"]}
    base, rev, mod = lv["base"], lv["reversed"], lv["modified"]
    for f in ["deltam", "deltabc"]:
        check("rm11 reverse flips %s exactly" % f, rel_diff(rev[f], -base[f]), 1e-6, "max |rev + base| / rms")
    check("rm11 reverse flips v_bc exactly", rel_diff(rev["vbc"], -base["vbc"]), 1e-6, "max |rev + base| / rms")

    ratio_vs_theory("rm11 modified", mod, th)
    check_true("rm11 the modification changed delta_m and delta_bc",
               rel_diff(mod["deltam"], base["deltam"]) > 1e-3 and rel_diff(mod["deltabc"], base["deltabc"]) > 1e-3)
    # the change made by the modification is itself a relative-mode-consistent field
    change = dict(hdr=mod["hdr"], L=mod["L"], deltam=mod["deltam"] - base["deltam"],
                  deltabc=mod["deltabc"] - base["deltabc"], vbc=mod["vbc"] - base["vbc"])
    ratio_vs_theory("rm11 modification's change", change, th, tol_delta=1e-2, tol_theta=1e-2)
    for s in ["random_seed_real_space", "random_seed_serial", "seedfourier_reverse"]:
        ratio_vs_theory("rm11 %s" % s, lv["seed_" + s], th)


# ----------------------------------------------------------------------------------------------------------------
# rm12: resolution consistency
# ----------------------------------------------------------------------------------------------------------------
def test_rm12():
    d = os.path.join(HERE, "rm12_resolution")
    a = list(grafic_levels(d, "n32").values())[-1]
    b = list(grafic_levels(d, "n64").values())[-1]
    i = np.r_[1:16, -15:0]
    i0 = np.r_[0:16, -15:0]
    for name in ["deltam", "deltabc"]:
        fa = np.fft.fftn(a[name].astype(np.float64))[np.ix_(i0, i0, i0)] / 32**3
        fb = np.fft.fftn(b[name].astype(np.float64))[np.ix_(i0, i0, i0)] / 64**3
        drawn = np.abs(fa) > 1e-6 * np.median(np.abs(fa))
        check("rm12 %s modes identical at 32^3 and 64^3" % name,
              np.max(np.abs(fa[drawn] - fb[drawn])) / np.median(np.abs(fa[drawn])), 1e-4,
              "max |difference| / median amplitude, %d shared modes" % drawn.sum())
    ta = divergence_k(a["vbc"].astype(np.float64), a["L"])[np.ix_(i0, i0, i0)] / 32**3
    tb = divergence_k(b["vbc"].astype(np.float64), b["L"])[np.ix_(i0, i0, i0)] / 64**3
    drawn = np.abs(ta) > 1e-6 * np.median(np.abs(ta))
    check("rm12 theta_bc modes identical at 32^3 and 64^3",
          np.max(np.abs(ta[drawn] - tb[drawn])) / np.median(np.abs(ta[drawn])), 1e-4, "max |difference| / median")
    del i


# ----------------------------------------------------------------------------------------------------------------
# rm13: second cosmology, two redshifts, absolute spectra
# ----------------------------------------------------------------------------------------------------------------
def test_rm13():
    d = os.path.join(HERE, "rm13_cosmology_B")
    fb = fb_of(COSMO_B)
    info("rm13", "cosmology B: Om=0.28, Ob=0.030 (f_b = %.4f vs %.4f in A), h=0.70, ns=0.97, s8=0.80" % (fb, FB))
    sig = {}
    for z in [50, 200]:
        ref = read_camb_reference(os.path.join(HERE, "camb_B_reference_spectra_z%d.dat" % z), sigma8=COSMO_B["sigma8"])
        th = Theory(os.path.join(HERE, "camb_B_z0.dat"), os.path.join(HERE, "camb_B_z%d.dat" % z), z, True, z_ic=z,
                    cosmo=COSMO_B)
        for size in ["small", "large"]:
            lev = list(grafic_levels(d, "z%d_%s" % (z, size), cosmo=COSMO_B).values())[-1]
            tag = "rm13 B z=%d %s box" % (z, size)
            check(tag + " ic_massc = f_c (1 - f_b delta_bc) with this cosmology's f_b",
                  np.abs(lev["massc"] - (1 - fb) * (1 - fb * lev["deltabc"])).max(), 1e-6)
            ratio_vs_theory(tag, lev, th)
            n, L = lev["hdr"]["n"], lev["L"]
            kmag, sel = valid_modes(n, L)
            dm2 = np.abs(np.fft.fftn(lev["deltam"])) ** 2
            norm = L**3 / float(n) ** 6
            expected = np.ones_like(kmag)
            expected[sel] = ref["P"]("m", kmag[sel])
            sel &= dm2 * norm > 1e-4 * expected
            _, p_bc, r_bc = binned_power(np.abs(np.fft.fftn(lev["deltabc"])) ** 2, kmag, sel, L, n,
                                         lambda k: ref["P"]("bc", k) * th.factor(k) ** 2)
            _, p_v, r_v = binned_power(sum(np.abs(np.fft.fftn(c)) ** 2 for c in lev["vbc"]), kmag, sel, L, n,
                                       lambda k: ref["P"]("vbc", k) * th.factor(k) ** 2)
            check(tag + " P_bc(k) vs CAMB", np.max(np.abs(p_bc / r_bc - 1)), 0.01, "max over bins")
            check(tag + " P_vbc(k) vs CAMB", np.max(np.abs(p_v / r_v - 1)), 0.01, "max over bins")
        sig[z] = _log_value(os.path.join(d, "z%d_small.log" % z), "sigma(v_bc)")
        lnk = np.log(ref["k"])
        p = ref["raw"][:, 5] * ref["scale"] * th.factor(ref["k"]) ** 2
        sigma_ref = np.sqrt(np.trapezoid(ref["k"] ** 3 * p, lnk) / (2 * np.pi**2))
        check("rm13 B z=%d logged sigma(v_bc) vs CAMB" % z, sig[z] / sigma_ref - 1, 0.01,
              "%.4f vs %.4f km/s" % (sig[z], sigma_ref))
    info("rm13", "sigma(v_bc) z=50 / z=200 = %.4f (pure 1/a decay would give %.4f)" % (sig[50] / sig[200], 51 / 201))
    # transport within cosmology B: z_target=200 -> z_start=50 against CAMB at z=50
    a = list(grafic_levels(d, "z50_small", cosmo=COSMO_B).values())[-1]
    b = list(grafic_levels(d, "z50_from_z200", cosmo=COSMO_B).values())[-1]
    n, L = a["hdr"]["n"], a["L"]
    kmag, sel = valid_modes(n, L)
    dm_k = np.fft.fftn(a["deltam"])
    sel &= np.abs(dm_k) > 1e-6 * np.median(np.abs(dm_k[sel]))
    _, md_a, _, _ = shell_ratios(np.fft.fftn(a["deltabc"]), dm_k, kmag, sel, lambda k: 1 + 0 * k)
    _, md_b, _, _ = shell_ratios(np.fft.fftn(b["deltabc"]), dm_k, kmag, sel, lambda k: 1 + 0 * k)
    _, mt_a, _, _ = shell_ratios(divergence_k(a["vbc"], L), dm_k, kmag, sel, lambda k: 1 + 0 * k)
    _, mt_b, _, _ = shell_ratios(divergence_k(b["vbc"], L), dm_k, kmag, sel, lambda k: 1 + 0 * k)
    kc, _, _, _ = shell_ratios(np.fft.fftn(a["deltabc"]), dm_k, kmag, sel, lambda k: 1 + 0 * k)
    # the direct z=50 run is on genetIC's delta_m normalisation, the transported one is not
    f50 = Theory(os.path.join(HERE, "camb_B_z0.dat"), os.path.join(HERE, "camb_B_z50.dat"), 50, True, z_ic=50,
                 cosmo=COSMO_B).factor(np.array(kc))
    md_a, mt_a = md_a / f50, mt_a / f50
    check("rm13 B delta_bc transported z=200 -> 50 vs CAMB at z=50", np.max(np.abs(md_b / md_a - 1)), 0.01)
    low = kc < 2.0
    check("rm13 B theta_bc transported z=200 -> 50 vs CAMB at z=50, k < 2 h/Mpc", np.max(np.abs(mt_b[low] / mt_a[low] - 1)),
          0.01, "max over shells")
    info("rm13", "theta_bc transport error grows as ~k^2 to %.1f%% at k = %.1f h/Mpc: baryon pressure between z=200 and "
         "50, which the pressureless transport leaves out (a table at z_start avoids it)"
         % (100 * abs(mt_b[-1] / mt_a[-1] - 1), kc[-1]))


# ----------------------------------------------------------------------------------------------------------------
# rm14: numerics (single-precision internals, one thread) and a frozen reference
# ----------------------------------------------------------------------------------------------------------------
RM14_FIELDS = ["deltab", "deltac", "massc", "velb", "velc"]


def write_rm14_reference():
    d = os.path.join(HERE, "rm14_numerics")
    lev = list(grafic_levels(d, "double").values())[-1]
    np.savez_compressed(os.path.join(d, "reference.npz"), **{f: lev[f] for f in RM14_FIELDS})
    print("wrote", os.path.join(d, "reference.npz"))


def test_rm14():
    d = os.path.join(HERE, "rm14_numerics")
    dbl = list(grafic_levels(d, "double").values())[-1]
    flt = list(grafic_levels(d, "float").values())[-1]
    one = list(grafic_levels(d, "one_thread").values())[-1]
    for f in ["deltabc", "vbc", "deltam"]:
        check("rm14 single-precision run: %s" % f, rel_diff(flt[f], dbl[f]), 1e-4, "max difference / rms")
        check("rm14 one thread vs 32 threads: %s" % f, rel_diff(one[f], dbl[f]), 1e-6, "max difference / rms")
    ref_file = os.path.join(d, "reference.npz")
    if not os.path.exists(ref_file):
        check_true("rm14 frozen reference exists", False,
                   "missing; create it from a verified run with: python check_relative_modes.py --write-rm14-reference")
        return
    ref = np.load(ref_file)
    worst = max(rel_diff(dbl[f], ref[f]) for f in RM14_FIELDS)
    check("rm14 output matches the frozen reference (any change to the relative-mode code shows here)", worst, 1e-6,
          "max over ic_deltab, ic_deltac, ic_massc, ic_velb*, ic_velc*")


# ----------------------------------------------------------------------------------------------------------------
# rm15/rm16 helpers: PPT gas (monofonIC's default for grafic) and monofonIC legacy conventions
# ----------------------------------------------------------------------------------------------------------------
def _lin_level(d, name, res=None):
    """one grafic level with delta_bc from ic_massc (valid also for PPT gas), positions and derived fields"""
    levels = {int(x.rsplit("_", 1)[1]): x for x in glob.glob(os.path.join(d, name + ".grafic_*"))}
    res = min(levels) if res is None else res
    g = read_grafic_level(levels[res])
    g["deltabc_m"] = (1 - g["massc"] / FC) / FB
    g["posc"] = np.array([read_grafic_file(os.path.join(levels[res], "ic_posc" + c))[0] for c in "xyz"], dtype=np.float64)
    g["n"] = g["hdr"]["n"]
    g["dx"] = g["L"] / g["n"]
    g["res"] = res
    return g


def _rel(a, b):
    return np.abs(a - b).max() / np.std(b)


def _rms(a, b):
    return np.std(a - b) / np.std(b)


def _vfact(g):
    """velocity / displacement of the matter (Zeldovich) on a periodic SPT level: v_m = f_b v_b + f_c v_c"""
    vm = FB * g["velb"] + FC * g["velc"]
    kmag, sel = valid_modes(g["n"], g["L"])
    num, den = divergence_k(vm, g["L"]), divergence_k(g["posc"], g["L"])
    return float(np.sum((num * np.conj(den)).real[sel]) / np.sum(np.abs(den[sel]) ** 2))


def _drop_nyq(f):
    n = f.shape[-1]
    k = np.fft.fftfreq(n)
    kx, ky, kz = np.meshgrid(k, k, k, indexing="ij")
    F = np.fft.fftn(f)
    F[(np.abs(kx) >= 0.499) | (np.abs(ky) >= 0.499) | (np.abs(kz) >= 0.499)] = 0
    return np.fft.ifftn(F).real


def _shell(num, den, n, L, nbins=8, kmin_cells=0):
    kmag, sel = valid_modes(n, L)
    if kmin_cells:
        sel &= kmag > kmin_cells * 2 * np.pi / L
    edges = np.geomspace(kmag[sel].min() * 0.999, kmag[sel].max() * 1.001, nbins + 1)
    N, D = np.fft.fftn(num), np.fft.fftn(den)
    cross, w = (N * np.conj(D)).real, np.abs(D) ** 2
    kc, r, c = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = sel & (kmag >= lo) & (kmag < hi)
        if s.sum() < 4:
            continue
        kc.append(np.sqrt(lo * hi))
        r.append(cross[s].sum() / w[s].sum())
        c.append(cross[s].sum() / np.sqrt((np.abs(N[s]) ** 2).sum() * w[s].sum()))
    return np.array(kc), np.array(r), np.array(c)


def _cic_eulerian(psi, h, n):
    """overdensity of unit-mass particles at q + psi (q = cell index * h), CIC on the same grid, window deconvolved"""
    q = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij")).astype(float)
    x = (q + psi / h).reshape(3, -1)
    i0 = np.floor(x).astype(int)
    f = x - i0
    rho = np.zeros((n, n, n))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f[0] if dx else 1 - f[0]) * (f[1] if dy else 1 - f[1]) * (f[2] if dz else 1 - f[2])
                np.add.at(rho, ((i0[0] + dx) % n, (i0[1] + dy) % n, (i0[2] + dz) % n), w)
    W = np.sinc(np.fft.fftfreq(n)) ** 2
    return np.fft.ifftn(np.fft.fftn(rho - 1) / (W[:, None, None] * W[None, :, None] * W[None, None, :])).real


def test_rm15():
    import ppt_reference as pr
    d = os.path.join(HERE, "rm15_ppt")
    s, p = _lin_level(d, "spt"), _lin_level(d, "ppt")
    n, h, L = s["n"], s["dx"], s["L"]
    kmag, sel = valid_modes(n, L)
    check_true("rm15 positions in Mpc/h: -div(psi) = delta_m", abs(_shell(-np.fft.ifftn(divergence_k(s["posc"], L)).real,
               s["deltam"], n, L)[1][0] - 1) < 1e-3)
    check("rm15 PPT: dark matter (positions, velocities, ic_massc) identical to SPT",
          max(_rel(p["posc"], s["posc"]), _rel(p["velc"], s["velc"]), _rel(p["massc"], s["massc"])), 0)
    vfact = _vfact(s)
    rho, v, sh = pr.ppt(pr.potential_from_delta(s["deltam"], h), 1 + FC * s["deltabc_m"], h)
    info("rm15", "numpy monofonIC PPT: hbar D+ = %.5g (Mpc/h)^2; genetIC log: %s" % (
        sh, _log_value(os.path.join(d, "ppt.log"), "PPT gas, hbar*D+ =")))
    check("rm15 PPT gas density vs numpy port of monofonIC", _rel(p["deltab"], rho), 1e-4)
    check("rm15 PPT gas velocity vs numpy port (+ f_c v_bc)", _rel(p["velb"], vfact * v + FC * s["vbc"]), 1e-4)
    kc, r, cc = _shell(p["deltab"], s["deltab"], n, L)
    info("rm15", "PPT / SPT gas density per shell %s (k = %s), correlation %s" % (np.round(r, 3), np.round(kc, 2), np.round(cc, 3)))
    check("rm15 PPT gas density = linear SPT on large scales (k < k_Nyq/4)", np.max(np.abs(r[kc < 0.25 * np.pi / h] - 1)), 0.01)
    dE = _cic_eulerian(s["posc"], h, n)
    _, _, c_spt = _shell(s["deltam"], dE, n, L)
    _, _, c_ppt = _shell(p["deltab"] - FC * s["deltabc_m"], dE, n, L)
    info("rm15", "correlation with the deposited Eulerian DM density: SPT %s, PPT %s" % (np.round(c_spt, 3), np.round(c_ppt, 3)))
    check_true("rm15 PPT closer than SPT to the Eulerian density of the displaced particles in every shell",
               bool(np.all(c_ppt >= c_spt - 2e-3)), "min(c_PPT - c_SPT) = %.4f" % np.min(c_ppt - c_spt))
    # zoom
    S = {r_: _lin_level(d, "zoom_spt", r_) for r_ in sorted(int(x.rsplit("_", 1)[1]) for x in glob.glob(os.path.join(d, "zoom_spt.grafic_*")))}
    P = {r_: _lin_level(d, "zoom_ppt", r_) for r_ in S}
    base = min(S)
    g = S[base]
    rho, _, _ = pr.ppt(pr.potential_from_delta(g["deltam"], g["dx"]), 1 + FC * g["deltabc_m"], g["dx"])
    check("rm15 zoom: base-level PPT gas vs numpy port (periodic, exact)", _rel(P[base]["deltab"], rho), 1e-4)
    for r_ in sorted(S)[1:]:
        gs, gp = S[r_], P[r_]
        m = gs["n"] - 16
        sl = (slice(8, 8 + m),) * 3
        w = np.hanning(m)
        w = w[:, None, None] * w[None, :, None] * w[None, None, :]
        Lm = m * gs["dx"]
        kc, r, _ = _shell(w * gp["deltab"][sl], w * gs["deltab"][sl], m, Lm, 6, 4)
        low = kc < 0.25 * np.pi / gs["dx"]   # PPT = SPT only holds on scales well above the grid scale
        if low.any():
            check("rm15 zoom grid %d: PPT = SPT gas density for k < k_Nyq/4" % r_, np.max(np.abs(r[low] - 1)), 0.02)
        else:
            info("rm15", "zoom grid %d (%d^3): no shells below k_Nyq/4 in the windowed patch; PPT/SPT %s" % (
                r_, gs["n"], np.round(r, 3)))
        dE = _cic_eulerian(gs["posc"], gs["dx"], gs["n"])
        _, _, c_spt = _shell(w * gs["deltam"][sl], w * dE[sl], m, Lm, 6, 4)
        _, _, c_ppt = _shell(w * (gp["deltab"] - FC * gs["deltabc_m"])[sl], w * dE[sl], m, Lm, 6, 4)
        info("rm15", "zoom grid %d: correlation with deposited Eulerian DM: SPT %s, PPT %s" % (r_, np.round(c_spt, 3), np.round(c_ppt, 3)))
        check_true("rm15 zoom grid %d: PPT closer than SPT to the Eulerian DM density in every shell" % r_,
                   bool(np.all(c_ppt >= c_spt - 2e-3)), "min(c_PPT - c_SPT) = %.4f" % np.min(c_ppt - c_spt))
        for b in (0, 8):
            sb = (slice(b, gs["n"] - b),) * 3
            info("rm15", "zoom grid %d, %d-cell border excluded: rms(PPT - SPT)/rms(SPT) = %.3f" % (
                r_, b, _rms(gp["deltab"][sb], gs["deltab"][sb])))


def test_rm16():
    import ppt_reference as pr
    d = os.path.join(HERE, "rm16_monofonic_legacy")
    D, Lg = _lin_level(d, "spt_default"), _lin_level(d, "spt_legacy")
    check("rm16 legacy (z_target=0): delta_bc / ic_massc unchanged", _rel(Lg["massc"], D["massc"]), 1e-5)
    check("rm16 legacy: v_bc has the opposite sign (monofonIC's CLASS interface)", _rel(Lg["vbc"], -D["vbc"]), 1e-4)
    vm = FB * D["velb"] + FC * D["velc"]
    check("rm16 legacy: DM velocity = v_m + f_b v_bc(default)", _rel(Lg["velc"], vm + FB * D["vbc"]), 1e-4)
    check("rm16 legacy SPT: gas density = delta_m only (monofonIC writes no delta_bc there)",
          _rel(Lg["deltab"], D["deltam"]), 1e-4)
    pd, pl = _lin_level(d, "ppt_default"), _lin_level(d, "ppt_legacy")
    check("rm16 legacy PPT (z_target = z_start): gas density unchanged", _rel(pl["deltab"], pd["deltab"]), 1e-5)
    vbc = (pl["velc"] - pd["velc"]) / (2 * FB)
    check("rm16 legacy PPT: gas velocity has no v_bc (velb_default - velb_legacy = f_c v_bc)",
          _rel(pd["velb"] - pl["velb"], FC * vbc), 1e-3)
    # z_target = 0: monofonIC's PPT amplitude uses delta_bc without the transport term; rebuild it from the SPT twin
    zl = _lin_level(d, "ppt_legacy_zt0")
    n, h, L = D["n"], D["dx"], D["L"]
    vfact = _vfact(D)
    # genetIC (camb.hpp): theta_IC = div(v_bc) [km/s per Mpc/h] and delta_bc(IC) - delta_bc(t) = theta_IC a_IC I with
    # I = int_{a_IC}^{a_t} da / (a^3 H), H including radiation -> the constant mode is delta_bc - a_IC I div(v_bc)
    a_t, a_s = 1.0, 1 / 101.0
    hub = lambda a: 100 * np.sqrt(OR / a**4 + OM / a**3 + (1 - OM - OL) / a**2 + OL)   # noqa: E731
    I = quad(lambda a: 1 / (a**3 * hub(a)), a_s, a_t, limit=200)[0]
    div_vbc = np.fft.ifftn(divergence_k(D["vbc"], L)).real
    dconst = D["deltabc_m"] - a_s * I * div_vbc
    info("rm16", "transport term rms / delta_bc rms = %.3f" % (np.std(a_s * I * div_vbc) / np.std(D["deltabc_m"])))
    rho, v, _ = pr.ppt(pr.potential_from_delta(D["deltam"], h), 1 + FC * dconst, h)
    check("rm16 legacy PPT (z_target=0) gas density = monofonIC PPT with the constant-mode delta_bc",
          _rms(_drop_nyq(zl["deltab"]), _drop_nyq(rho)), 2e-3, "rms difference / rms, Nyquist planes removed")
    check("rm16 legacy PPT (z_target=0) gas velocity = monofonIC PPT current, no v_bc",
          _rms(np.array([_drop_nyq(x) for x in zl["velb"]]), np.array([_drop_nyq(x) for x in vfact * v])), 2e-3)


# ----------------------------------------------------------------------------------------------------------------
# rm17: relative modes combined with 2LPT/3LPT (Hahn, Rampf & Uhlemann 2021; monofonIC)
#   both species take the total-matter nLPT displacement (Eq. 12); delta_bc enters only the masses (Eq. 15) and v_bc
#   only the velocities at first order (Eq. 31); PPT gas phase includes the 2LPT potential (Eqs. 17-25)
# ----------------------------------------------------------------------------------------------------------------
def test_rm17():
    import ppt_reference as pr
    d = os.path.join(HERE, "rm17_higher_order_lpt")
    P = lambda name: read_particles(os.path.join(d, name + ".hdf5"))       # noqa: E731
    rel = lambda a, b: np.abs(a - b).max() / max(np.std(b), 1e-300)        # noqa: E731

    def ulps(*v):
        """max |(v0 - v1) - (v2 - v3)| in float32 ULPs of the largest |v| involved (velocities are written as float32)"""
        diff = (v[0] - v[1]) - (v[2] - v[3])
        ulp = np.spacing(np.abs(np.stack(v)).max(0).astype(np.float32)).astype(np.float64)
        return float((np.abs(diff) / ulp).max())
    p = {(o, s): P("p_o%d_%s" % (o, s)) for o in (1, 2, 3) for s in ("on", "off")}
    for o in (2, 3):
        for fam in ("dm", "gas"):
            check("rm17 single grid lpt_order %d %s: positions identical with and without relative modes" % (o, fam),
                  np.abs(p[(o, "on")][fam]["pos"] - p[(o, "off")][fam]["pos"]).max(), 0,
                  "relative modes never displace (Eq. 12, 15)")
            check("rm17 single grid lpt_order %d %s: masses equal the 1LPT relative-mode masses" % (o, fam),
                  rel(p[(o, "on")][fam]["mass"], p[(1, "on")][fam]["mass"]), 1e-6, "delta_bc independent of LPT order")
            check("rm17 single grid lpt_order %d %s: velocity change from relative modes = 1LPT change (C v_bc)" % (o, fam),
                  ulps(p[(o, "on")][fam]["vel"], p[(o, "off")][fam]["vel"], p[(1, "on")][fam]["vel"],
                       p[(1, "off")][fam]["vel"]), 2, "first-order v_bc (Eq. 31); float32 ULPs")
        dpsi_dm = p[(o, "off")]["dm"]["pos"] - p[(1, "off")]["dm"]["pos"]
        dpsi_gas = p[(o, "off")]["gas"]["pos"] - p[(1, "off")]["gas"]["pos"]
        check("rm17 single grid lpt_order %d: gas and DM receive the same higher-order displacement" % o,
              rel(dpsi_gas, dpsi_dm), 1e-4, "max diff / rms of (Psi_n>1)")
    z = {(o, s): P("z_o%d_%s" % (o, s)) for o in (1, 2, 3) for s in ("on", "off")}
    m_z1_off = z[(1, "off")]["dm"]["mass"]
    fine_z = np.isclose(m_z1_off, m_z1_off.min(), rtol=1e-5)
    for o in (2, 3):
        for fam in ("dm", "gas"):
            check("rm17 zoom lpt_order %d %s: positions identical with and without relative modes" % (o, fam),
                  np.abs(z[(o, "on")][fam]["pos"] - z[(o, "off")][fam]["pos"]).max(), 0)
            check("rm17 zoom lpt_order %d %s: masses equal the 1LPT relative-mode masses" % (o, fam),
                  rel(z[(o, "on")][fam]["mass"], z[(1, "on")][fam]["mass"]), 1e-6)
            check("rm17 zoom lpt_order %d %s: velocity change from relative modes = 1LPT change" % (o, fam),
                  ulps(z[(o, "on")][fam]["vel"], z[(o, "off")][fam]["vel"], z[(1, "on")][fam]["vel"],
                       z[(1, "off")][fam]["vel"]), 2, "float32 ULPs")
        dpsi_dm_z = z[(o, "off")]["dm"]["pos"][fine_z] - z[(1, "off")]["dm"]["pos"][fine_z]
        dpsi_gas_z = z[(o, "off")]["gas"]["pos"] - z[(1, "off")]["gas"]["pos"]
        check("rm17 zoom lpt_order %d: gas and paired zoom DM receive the same higher-order displacement" % o,
              rel(dpsi_gas_z, dpsi_dm_z), 1e-4)

    # grafic PPT gas at 2LPT against the numpy monofonIC PPT with the phi2 kick
    s1, s2, g2 = _lin_level(d, "g_o1_spt"), _lin_level(d, "g_o2_spt"), _lin_level(d, "g_o2_ppt")
    n, h, L = s2["n"], s2["dx"], s2["L"]
    check("rm17 grafic lpt_order 2: SPT gas density is first order (equal to lpt_order 1)", rel(s2["deltab"], s1["deltab"]), 1e-6)
    check("rm17 grafic lpt_order 2: DM identical between SPT and PPT gas runs",
          max(rel(g2["posc"], s2["posc"]), rel(g2["velc"], s2["velc"]), rel(g2["massc"], s2["massc"])), 0)
    psi1 = s1["posc"]
    vm1 = FB * s1["velb"] + FC * s1["velc"]
    kmag, sel = valid_modes(n, L)
    num, den = divergence_k(vm1, L), divergence_k(psi1, L)
    vfact = float(np.sum((num * np.conj(den)).real[sel]) / np.sum(np.abs(den[sel]) ** 2))
    phi1 = pr.potential_from_delta(s2["deltam"], h)
    phi2 = pr.potential_from_displacement(s2["posc"] - psi1, h)
    rho_2lpt, v_2lpt = None, None
    for lab, ph2 in (("with the phi2 kick", phi2), ("without phi2 (control)", None)):
        rho, v, _ = pr.ppt(phi1, 1 + FC * s2["deltabc_m"], h, ph2)
        dr, dvv = rel(g2["deltab"], rho), rel(g2["velb"], vfact * v + FC * s2["vbc"])
        if ph2 is None:
            info("rm17", "control: PPT gas without phi2 differs by %.2e (density) and %.2e (velocity), so the test is "
                 "sensitive to the 2LPT kick" % (dr, dvv))
        else:
            rho_2lpt, v_2lpt = rho, v
            check("rm17 grafic lpt_order 2 PPT gas density vs numpy monofonIC PPT with the 2LPT kick", dr, 1e-3,
                  "phi2 rebuilt from Psi_2 = posc(o2) - posc(o1); f1 at z=100 differs from 1 by ~1e-6")
            check("rm17 grafic lpt_order 2 PPT gas velocity vs numpy PPT (+ f_c v_bc)", dvv, 1e-3)
    del rho_2lpt

    # PPT velocity offset at lpt_order 2: both explicit velocity_offset and lpt_fix_velocity
    vb0, vbs = _lin_level(d, "voff_base"), _lin_level(d, "voff_set")
    expected_voff = np.array([35.0, -22.5, 14.0])[:, None, None, None]
    check("rm17 PPT velocity_offset (lpt_order 2): positions, gas density and masses unchanged",
          max(rel(vbs["posc"], vb0["posc"]), rel(vbs["deltab"], vb0["deltab"]), rel(vbs["massc"], vb0["massc"])), 0)
    d_velc = vbs["velc"].astype(np.float64) - vb0["velc"].astype(np.float64)
    d_velb = vbs["velb"].astype(np.float64) - vb0["velb"].astype(np.float64)
    check("rm17 PPT velocity_offset (lpt_order 2): DM velocity shifted by exact uniform offset",
          np.abs(d_velc - expected_voff).max(), 1e-4, "km/s")
    check("rm17 PPT velocity_offset (lpt_order 2): PPT gas velocity gets the same uniform offset as DM",
          ulps(vbs["velb"], vb0["velb"], vbs["velc"], vb0["velc"]), 3, "float32 ULPs (each shift rounded once)")
    check("rm17 PPT velocity_offset (lpt_order 2): mean gas and DM velocity offsets match",
          np.abs(d_velb.mean(axis=(1, 2, 3)) - d_velc.mean(axis=(1, 2, 3))).max(), 1e-5, "km/s")

    vf0, vf1 = _lin_level(d, "vfix_off"), _lin_level(d, "vfix_on")
    d_vfc = vf1["velc"].astype(np.float64) - vf0["velc"].astype(np.float64)
    shift_vec = d_vfc.mean(axis=(1, 2, 3))
    info("rm17", "lpt_fix_velocity uniform shift (km/s): (%.5f, %.5f, %.5f)" % tuple(shift_vec))
    check_true("rm17 PPT lpt_fix_velocity (lpt_order 2): non-zero 2LPT bulk-velocity shift applied",
               abs(shift_vec[0]) > 1e-3, "dv_x = %.5f km/s" % shift_vec[0])
    check("rm17 PPT lpt_fix_velocity (lpt_order 2): positions, gas density and masses unchanged",
          max(rel(vf1["posc"], vf0["posc"]), rel(vf1["deltab"], vf0["deltab"]), rel(vf1["massc"], vf0["massc"])), 0)
    check("rm17 PPT lpt_fix_velocity (lpt_order 2): PPT gas velocity gets the same lpt_fix_velocity offset as DM",
          ulps(vf1["velb"], vf0["velb"], vf1["velc"], vf0["velc"]), 2, "float32 ULPs")

    # monofonIC legacy mode with 2LPT (compare with rm16, which covers 1LPT)
    s2_leg, g2_leg = _lin_level(d, "g_o2_spt_leg"), _lin_level(d, "g_o2_ppt_leg")
    vm2 = FB * s2["velb"] + FC * s2["velc"]
    check("rm17 legacy lpt_order 2: masses (ic_massc) unchanged in SPT and PPT",
          max(_rel(s2_leg["massc"], s2["massc"]), _rel(g2_leg["massc"], g2["massc"])), 1e-6)
    check("rm17 legacy lpt_order 2 SPT: v_bc has the opposite sign", _rel(s2_leg["vbc"], -s2["vbc"]), 1e-4)
    check("rm17 legacy lpt_order 2: DM has flipped v_bc sign in SPT and PPT",
          max(_rel(s2_leg["velc"], vm2 + FB * s2["vbc"]), _rel(g2_leg["velc"], vm2 + FB * s2["vbc"])), 1e-4)
    check("rm17 legacy lpt_order 2 SPT: gas density = delta_m", _rel(s2_leg["deltab"], s2["deltam"]), 1e-4)
    check("rm17 legacy lpt_order 2 PPT (z_target = z_start): gas density unchanged",
          _rel(g2_leg["deltab"], g2["deltab"]), 1e-5)
    check("rm17 legacy lpt_order 2 PPT: gas velocity has no v_bc (velb_default - velb_legacy = f_c v_bc)",
          _rel(g2["velb"] - g2_leg["velb"], FC * s2["vbc"]), 1e-3)
    check("rm17 legacy lpt_order 2 PPT: gas velocity matches numpy 2LPT PPT current without v_bc",
          rel(g2_leg["velb"], vfact * v_2lpt), 1e-3)

    # z_target = 0 legacy with 2LPT: constant-mode delta_bc amplitude + 2LPT phi2 kick, no v_bc in PPT gas
    zt0_o1 = _lin_level(d, "leg_zt0_o1_spt")
    zt0_s2 = _lin_level(d, "leg_zt0_o2_spt")
    zt0_s2_leg = _lin_level(d, "leg_zt0_o2_spt_leg")
    zt0_p2_leg = _lin_level(d, "leg_zt0_o2_ppt_leg")
    vm2_zt0 = FB * zt0_s2["velb"] + FC * zt0_s2["velc"]
    check("rm17 legacy lpt_order 2 (z_target=0): masses unchanged",
          max(_rel(zt0_s2_leg["massc"], zt0_s2["massc"]), _rel(zt0_p2_leg["massc"], zt0_s2["massc"])), 1e-5)
    check("rm17 legacy lpt_order 2 (z_target=0): DM has flipped v_bc sign in SPT and PPT",
          max(_rel(zt0_s2_leg["velc"], vm2_zt0 + FB * zt0_s2["vbc"]),
              _rel(zt0_p2_leg["velc"], vm2_zt0 + FB * zt0_s2["vbc"])), 1e-4)
    check("rm17 legacy lpt_order 2 SPT (z_target=0): gas density = delta_m",
          _rel(zt0_s2_leg["deltab"], zt0_s2["deltam"]), 1e-4)
    nz0, hz0, Lz0 = zt0_s2["n"], zt0_s2["dx"], zt0_s2["L"]
    vfact_zt0 = _vfact(zt0_o1)
    a_t, a_s = 1.0, 1 / 101.0
    hub = lambda a: 100 * np.sqrt(OR / a**4 + OM / a**3 + (1 - OM - OL) / a**2 + OL)   # noqa: E731
    I_zt0 = quad(lambda a: 1 / (a**3 * hub(a)), a_s, a_t, limit=200)[0]
    div_vbc_zt0 = np.fft.ifftn(divergence_k(zt0_s2["vbc"], Lz0)).real
    dconst_zt0 = zt0_s2["deltabc_m"] - a_s * I_zt0 * div_vbc_zt0
    phi1_zt0 = pr.potential_from_delta(zt0_s2["deltam"], hz0)
    phi2_zt0 = pr.potential_from_displacement(zt0_s2["posc"] - zt0_o1["posc"], hz0)
    rho_zt0, v_zt0, _ = pr.ppt(phi1_zt0, 1 + FC * dconst_zt0, hz0, phi2_zt0)
    check("rm17 legacy lpt_order 2 PPT (z_target=0) gas density = monofonIC 2LPT PPT with constant-mode delta_bc",
          _rms(_drop_nyq(zt0_p2_leg["deltab"]), _drop_nyq(rho_zt0)), 2e-3,
          "rms difference / rms, Nyquist planes removed")
    check("rm17 legacy lpt_order 2 PPT (z_target=0) gas velocity = monofonIC 2LPT PPT current, no v_bc",
          _rms(np.array([_drop_nyq(x) for x in zt0_p2_leg["velb"]]),
               np.array([_drop_nyq(x) for x in vfact_zt0 * v_zt0])), 2e-3)
    del nz0

    # PPT on a zoom with 2LPT (rm15 zoom checks, Eulerian reference from full 2LPT particle positions)
    S2z = {r_: _lin_level(d, "gz_o2_spt", r_)
           for r_ in sorted(int(x.rsplit("_", 1)[1]) for x in glob.glob(os.path.join(d, "gz_o2_spt.grafic_*")))}
    P2z = {r_: _lin_level(d, "gz_o2_ppt", r_) for r_ in S2z}
    base_r = min(S2z)
    for r_ in sorted(S2z):
        check("rm17 zoom lpt_order 2 grid %d: DM identical between SPT and PPT gas runs" % r_,
              max(rel(P2z[r_]["posc"], S2z[r_]["posc"]), rel(P2z[r_]["velc"], S2z[r_]["velc"]),
                  rel(P2z[r_]["massc"], S2z[r_]["massc"])), 0)
    gb = S2z[base_r]
    phi1_zb = pr.potential_from_delta(gb["deltam"], gb["dx"])
    phi2_zb = pr.potential_from_displacement(gb["posc"] - s1["posc"], gb["dx"])
    rho_zb, _, _ = pr.ppt(phi1_zb, 1 + FC * gb["deltabc_m"], gb["dx"], phi2_zb)
    check("rm17 zoom lpt_order 2: base-level PPT gas vs numpy 2LPT PPT (periodic, exact)",
          rel(P2z[base_r]["deltab"], rho_zb), 1e-3)
    for r_ in sorted(S2z)[1:]:
        gs, gp = S2z[r_], P2z[r_]
        m = gs["n"] - 16
        sl = (slice(8, 8 + m),) * 3
        w = np.hanning(m)
        w = w[:, None, None] * w[None, :, None] * w[None, None, :]
        Lm = m * gs["dx"]
        kc, r, _ = _shell(w * gp["deltab"][sl], w * gs["deltab"][sl], m, Lm, 6, 4)
        low = kc < 0.25 * np.pi / gs["dx"]
        if low.any():
            check("rm17 zoom lpt_order 2 grid %d: PPT = SPT gas density for k < k_Nyq/4" % r_,
                  np.max(np.abs(r[low] - 1)), 0.02)
        else:
            info("rm17", "zoom lpt_order 2 grid %d (%d^3): no shells below k_Nyq/4 in windowed patch; PPT/SPT %s"
                 % (r_, gs["n"], np.round(r, 3)))
        # gs['posc'] is the full 2LPT displacement (Psi_1 + Psi_2) on this grid
        dE = _cic_eulerian(gs["posc"], gs["dx"], gs["n"])
        _, _, c_spt = _shell(w * gs["deltam"][sl], w * dE[sl], m, Lm, 6, 4)
        _, _, c_ppt = _shell(w * (gp["deltab"] - FC * gs["deltabc_m"])[sl], w * dE[sl], m, Lm, 6, 4)
        info("rm17", "zoom lpt_order 2 grid %d: correlation with 2LPT Eulerian DM: SPT %s, PPT %s"
             % (r_, np.round(c_spt, 3), np.round(c_ppt, 3)))
        check_true("rm17 zoom lpt_order 2 grid %d: PPT closer than SPT to 2LPT Eulerian DM density in every shell" % r_,
                   bool(np.all(c_ppt >= c_spt - 2e-3)), "min(c_PPT - c_SPT) = %.4f" % np.min(c_ppt - c_spt))

    log = open(os.path.join(d, "error_baryon_tf.log")).read()
    st = open(os.path.join(d, "error_baryon_tf.status")).read().strip()
    check_true("rm17 baryon_tf_on with relative modes is refused", st != "0" and "baryon_tf_on" in log,
               "exit %s" % st)


# ----------------------------------------------------------------------------------------------------------------
# rm18: finite-temperature + coherent streaming across multi-zoom gas layouts, particle formats, and 2LPT/3LPT
# ----------------------------------------------------------------------------------------------------------------
def test_rm18():
    d = os.path.join(HERE, "rm18_finite_temp_twofluid")
    fb18 = 0.04897 / 0.30964
    fc18 = 1.0 - fb18
    a18 = 0.01
    kb_g, mp_g = 1.380649e-29, 1.6726219e-27

    def load_hdf_sorted(fname):
        res = {}
        with h5py.File(os.path.join(d, fname), "r") as f:
            for fam, pt in (("gas", "PartType0"), ("dm", "PartType1")):
                if pt not in f or len(f[pt]["ParticleIDs"]) == 0:
                    continue
                g = f[pt]
                s = np.argsort(g["ParticleIDs"][:])
                res[fam] = {k: g[k][:][s].astype(np.float64) for k in g}
        return res

    # Read mean T_b and mu from one of rm18's finite-temperature tables
    with open(os.path.join(d, "fmt_swift_finite_temperature.dat")) as fh:
        hdr_ft = "".join(l for l in fh if l.startswith("#"))
    Tb18 = float(hdr_ft.split("mean T_b = ")[1].split()[0])
    mu18 = float(hdr_ft.split("mu = ")[1].split()[0])
    u0_18 = 1.5 * Tb18 * kb_g / (mp_g * mu18)

    # 1. 3-level nested multi-zoom + autopad (gas on finest level only)
    mz_on = load_hdf_sorted("mz_finest_gas.hdf5")
    mz_off = load_hdf_sorted("mz_finest_off.hdf5")
    m_dm_off = mz_off["dm"]["Masses"]
    finest_dm = np.isclose(m_dm_off, m_dm_off.min(), rtol=1e-4)
    total_matter_dm = ~finest_dm
    check("rm18 3-level nested zoom + autopad: finest gas and paired DM share streaming positions",
          np.abs(mz_on["gas"]["Coordinates"] - mz_on["dm"]["Coordinates"][finest_dm]).max(), 0)
    check_true("rm18 3-level nested zoom + autopad: streaming displaces both finest and coarse/autopad levels",
               np.abs(mz_on["gas"]["Coordinates"] - mz_off["gas"]["Coordinates"]).max() > 1e-5 and
               np.abs(mz_on["dm"]["Coordinates"][total_matter_dm] - mz_off["dm"]["Coordinates"][total_matter_dm]).max() > 1e-5)
    # Verify multiple distinct total-matter DM mass classes (coarse, intermediate zoom, autopad) have unperturbed masses & zero bulk V_bc shift
    n_classes = len(np.unique(np.round(np.log2(m_dm_off[total_matter_dm] / m_dm_off.min()), 2)))
    m_tm0 = m_dm_off[total_matter_dm]
    dv_tm_bulk = np.linalg.norm(((m_tm0[:, None] * (mz_on["dm"]["Velocities"][total_matter_dm] - mz_off["dm"]["Velocities"][total_matter_dm])).sum(axis=0) / m_tm0.sum())) * np.sqrt(a18)
    check_true("rm18 3-level nested zoom + autopad: non-finest total-matter DM classes have unperturbed masses & zero bulk V_bc shift",
               n_classes >= 2 and
               np.array_equal(mz_on["dm"]["Masses"][total_matter_dm], mz_off["dm"]["Masses"][total_matter_dm]) and
               dv_tm_bulk < 5e-3,
               "%d coarse/intermediate/autopad mass classes, N=%d, |<dv_tm>_mass|*sqrt(a)=%.5f km/s" %
               (n_classes, int(total_matter_dm.sum()), dv_tm_bulk))
    m_g0 = mz_off["gas"]["Masses"]
    p_box_on = (m_tm0[:, None] * mz_on["dm"]["Velocities"][total_matter_dm]).sum(axis=0) + \
               (m_g0[:, None] * mz_on["gas"]["Velocities"] + m_dm_off[finest_dm, None] * mz_on["dm"]["Velocities"][finest_dm]).sum(axis=0)
    p_box_off = (m_tm0[:, None] * mz_off["dm"]["Velocities"][total_matter_dm]).sum(axis=0) + \
                (m_g0[:, None] * mz_off["gas"]["Velocities"] + m_dm_off[finest_dm, None] * mz_off["dm"]["Velocities"][finest_dm]).sum(axis=0)
    M_box0 = m_dm_off.sum() + m_g0.sum()
    check("rm18 3-level nested zoom: whole-box volume-weighted CoM velocity conserved under streaming",
          np.linalg.norm((p_box_on - p_box_off) / M_box0) * np.sqrt(a18), 2e-3, "km/s")
    v_com_fine = fb18 * mz_on["gas"]["Velocities"] + fc18 * mz_on["dm"]["Velocities"][finest_dm]
    v_com_fine_off = fb18 * mz_off["gas"]["Velocities"] + fc18 * mz_off["dm"]["Velocities"][finest_dm]
    check("rm18 3-level nested zoom: deepest-level pair CoM velocity has no bulk V_bc offset (sub-patch phase shift only)",
          np.linalg.norm((v_com_fine - v_com_fine_off).mean(axis=0)) * np.sqrt(a18), 0.20, "km/s")

    # 2. 3-level nested multi-zoom with baryons_all_levels + supersample_gas 2
    all_on = load_hdf_sorted("mz_alllevels_ssgas.hdf5")
    all_off = load_hdf_sorted("mz_alllevels_ssgas_off.hdf5")
    tot_m_on = all_on["gas"]["Masses"].sum() + all_on["dm"]["Masses"].sum()
    tot_m_off = all_off["gas"]["Masses"].sum() + all_off["dm"]["Masses"].sum()
    check("rm18 3-level baryons_all_levels + supersample_gas 2: total box mass conserved",
          abs(tot_m_on / tot_m_off - 1.0), 1e-6)
    gas_classes = len(np.unique(np.round(np.log2(all_off["gas"]["Masses"] / all_off["gas"]["Masses"].min()), 2)))
    check_true("rm18 3-level baryons_all_levels + supersample_gas 2: gas present on all 3 levels with positive masses & delta_T",
               gas_classes == 3 and all_on["gas"]["Masses"].min() > 0 and all_on["dm"]["Masses"].min() > 0 and
               all_on["gas"]["InternalEnergy"].std() / u0_18 > 1e-3,
               "%d gas mass classes, N_gas=%d, u_std/u0=%.4f" %
               (gas_classes, len(all_on["gas"]["Masses"]), all_on["gas"]["InternalEnergy"].std() / u0_18))
    # Volume-weight by unperturbed Lagrangian cell mass so zoom particles do not over-weight the zoom sphere by 64x
    w_vol = all_off["gas"]["Masses"]
    u_box_mean = float(np.sum(w_vol * all_on["gas"]["InternalEnergy"]) / np.sum(w_vol))
    check("rm18 3-level baryons_all_levels + supersample_gas 2: volume-weighted mean gas InternalEnergy matches T_b and mu",
          abs(u_box_mean / u0_18 - 1.0), 1e-4)

    # 3. All particle formats (swift, gadgethdf, gadget3, tipsy) with finite_temperature + 3D coherent streaming
    sw_fmt = read_particles(os.path.join(d, "fmt_swift.hdf5"))
    off_fmt = read_particles(os.path.join(d, "fmt_off.hdf5"))
    gh_fmt = read_particles(os.path.join(d, "fmt_gadgethdf.hdf5"))
    g3_fmt = read_particles(os.path.join(d, "fmt_gadget3.gadget3"))
    tp_fmt = read_particles(os.path.join(d, "fmt_tipsy.tipsy"))

    dbc_sw = (sw_fmt["gas"]["mass"] / off_fmt["gas"]["mass"] - 1.0) / fc18
    vbc_sw = sw_fmt["gas"]["vel"] - sw_fmt["dm"]["vel"]
    v3_expect = 6.0 * np.array([-1.0, 0.5, 2.0]) / np.linalg.norm([-1.0, 0.5, 2.0])
    check("rm18 swift 3D 6 km/s streaming: mean (v_gas - v_dm)*sqrt(a) equals V_bc",
          np.max(np.abs(vbc_sw.mean(axis=0) * np.sqrt(a18) - v3_expect)), 1e-4, "km/s")

    with h5py.File(os.path.join(d, "fmt_swift.hdf5"), "r") as fs, \
         h5py.File(os.path.join(d, "fmt_gadgethdf.hdf5"), "r") as fg:
        u_sw = fs["PartType0"]["InternalEnergy"][:].astype(np.float64)
        u_gh = fg["PartType0"]["InternalEnergy"][:].astype(np.float64)
    dT_sw = u_sw / u0_18 - 1.0
    check("rm18 gadgethdf == swift (delta_bc, v_bc + V_bc, InternalEnergy)",
          max(rel_diff(gh_fmt["gas"]["mass"], sw_fmt["gas"]["mass"]),
              rel_diff(gh_fmt["gas"]["vel"], sw_fmt["gas"]["vel"]),
              rel_diff(u_gh, u_sw)), 1e-6)

    # Note: gadget2/3 binary output in genetIC does not write a gas internal-energy block; check masses & velocities
    dbc_g3 = (g3_fmt["gas"]["mass"] / off_fmt["gas"]["mass"] - 1.0) / fc18
    vbc_g3 = g3_fmt["gas"]["vel"] - g3_fmt["dm"]["vel"]
    s_g3 = np.sqrt((vbc_g3**2).sum() / (vbc_sw**2).sum())
    check("rm18 gadget3 matches swift (delta_bc, v_bc + V_bc)",
          max(rel_diff(dbc_g3, dbc_sw), rel_diff(vbc_g3 / s_g3, vbc_sw)), 1e-4)

    with open(os.path.join(d, "fmt_tipsy.tipsy"), "rb") as fh:
        fh.seek(8)
        nb = np.fromfile(fh, dtype="<i4", count=6)
        nsph = int(nb[2])
        fh.seek(32)
        gas_tp = np.fromfile(fh, dtype=np.dtype([("v", "<f4", 12)]), count=nsph)["v"]
    T_tp = gas_tp[:, 8].astype(np.float64)
    dbc_tp = (tp_fmt["gas"]["mass"] / tp_fmt["gas"]["mass"].mean() - 1.0) / fc18
    vbc_tp = tp_fmt["gas"]["vel"] - tp_fmt["dm"]["vel"]
    s_tp = np.sqrt((vbc_tp**2).sum() / (vbc_sw**2).sum())
    check("rm18 tipsy mean gas temperature equals CAMB T_b", abs(T_tp.mean() / Tb18 - 1.0), 1e-3)
    check("rm18 tipsy matches swift (delta_bc, v_bc + V_bc, delta_T)",
          max(rel_diff(dbc_tp, dbc_sw - dbc_sw.mean()), rel_diff(vbc_tp / s_tp, vbc_sw),
              rel_diff(T_tp / Tb18 - 1.0, dT_sw)), 2e-4)

    # 4. Higher-order LPT (lpt_order 2 and 3) on zoom particles + 2LPT grafic PPT with finite_temperature & streaming
    z1 = load_hdf_sorted("lpt1_zoom.hdf5")
    z2 = load_hdf_sorted("lpt2_zoom.hdf5")
    z3 = load_hdf_sorted("lpt3_zoom.hdf5")
    z3_off = load_hdf_sorted("lpt3_zoom_off.hdf5")
    fine_z3 = np.isclose(z3_off["dm"]["Masses"], z3_off["dm"]["Masses"].min(), rtol=1e-4)
    check("rm18 lpt_order 3 zoom + streaming: gas and paired fine DM share identical 3LPT streaming positions",
          np.abs(z3["gas"]["Coordinates"] - z3["dm"]["Coordinates"][fine_z3]).max(), 0)
    check_true("rm18 lpt_order 3 zoom + streaming: 3LPT positions differ from non-streaming 3LPT run",
               np.abs(z3["gas"]["Coordinates"] - z3_off["gas"]["Coordinates"]).max() > 1e-5)
    for ord_n, zn in ((2, z2), (3, z3)):
        check("rm18 lpt_order %d zoom + streaming: masses and gas temperatures equal 1LPT" % ord_n,
              max(rel_diff(zn["gas"]["Masses"], z1["gas"]["Masses"]),
                  rel_diff(zn["dm"]["Masses"], z1["dm"]["Masses"]),
                  rel_diff(zn["gas"]["InternalEnergy"], z1["gas"]["InternalEnergy"])), 1e-6)
        fine_z = np.isclose(z3_off["dm"]["Masses"], z3_off["dm"]["Masses"].min(), rtol=1e-4)
        dv_n = zn["gas"]["Velocities"] - zn["dm"]["Velocities"][fine_z]
        dv_1 = z1["gas"]["Velocities"] - z1["dm"]["Velocities"][fine_z]
        check("rm18 lpt_order %d zoom + streaming: v_gas - v_cdm (with 3D bulk wind) equals 1LPT" % ord_n,
              rel_diff(dv_n, dv_1), 1e-5)

    import ppt_reference as pr
    tb_1, _ = read_grafic_file(os.path.join(d, "lpt1_grafic_spt.grafic_32", "ic_tempb"))
    tb_2s, _ = read_grafic_file(os.path.join(d, "lpt2_grafic_spt.grafic_32", "ic_tempb"))
    tb_2p, _ = read_grafic_file(os.path.join(d, "lpt2_grafic_ppt.grafic_32", "ic_tempb"))
    check("rm18 grafic lpt_order 2 PPT + streaming: ic_tempb identical to 1LPT/2LPT SPT",
          max(np.max(np.abs(tb_2p - tb_1)), np.max(np.abs(tb_2s - tb_1))), 0)
    pos1 = np.array([read_grafic_file(os.path.join(d, "lpt1_grafic_spt.grafic_32", "ic_posc" + ax))[0] for ax in "xyz"])
    pos2 = np.array([read_grafic_file(os.path.join(d, "lpt2_grafic_spt.grafic_32", "ic_posc" + ax))[0] for ax in "xyz"])
    g1s = read_grafic_level(os.path.join(d, "lpt1_grafic_spt.grafic_32"), dict(om=0.30964, ob=0.04897))
    g2s = read_grafic_level(os.path.join(d, "lpt2_grafic_spt.grafic_32"), dict(om=0.30964, ob=0.04897))
    g2p = read_grafic_level(os.path.join(d, "lpt2_grafic_ppt.grafic_32"), dict(om=0.30964, ob=0.04897))
    dx_g = 1.0 / 32.0
    vm1_g = fb18 * g1s["velb"] + fc18 * g1s["velc"]
    vm2_g = fb18 * g2s["velb"] + fc18 * g2s["velc"]
    # Extract 1LPT and 2LPT velocity factors from mu = 0 Fourier modes (-kx + 0.5 ky + 2 kz == 0), where delta_vm == 0
    ix_g = np.fft.fftfreq(32, d=1.0 / 32.0)
    IX_g, IY_g, IZ_g = np.meshgrid(ix_g, ix_g, ix_g, indexing="ij")
    nyq_g = 16
    IXA_g = np.where(np.abs(IX_g) == nyq_g, 0.0, IX_g)
    IYA_g = np.where(np.abs(IY_g) == nyq_g, 0.0, IY_g)
    IZA_g = np.where(np.abs(IZ_g) == nyq_g, 0.0, IZ_g)
    mu0_g = ((IX_g**2 + IY_g**2 + IZ_g**2) > 0) & (np.abs(-IXA_g + 0.5 * IYA_g + 2.0 * IZA_g) < 1e-12)
    F_vm1 = divergence_k(vm1_g, 1.0)[mu0_g]
    F_p1 = divergence_k(pos1, 1.0)[mu0_g]
    vfact1_zel = float(np.sum((F_vm1 * np.conj(F_p1)).real) / np.sum(np.abs(F_p1) ** 2))
    delta_vm1_g = vm1_g - vfact1_zel * pos1
    # In 2LPT, velScaleRatio = vfac1_2lpt / R_Zel, so delta_vm2_g = (vfact1_2lpt / vfact1_zel) * delta_vm1_g;
    # solve linear least squares for (vfact1_2lpt, vfact2_2lpt) on mu = 0 modes where delta_vm2_g == 0:
    F_vm2 = divergence_k(vm2_g, 1.0)[mu0_g]
    F_psi2 = divergence_k(pos2 - pos1, 1.0)[mu0_g]
    A_ls = np.column_stack([np.concatenate([F_p1.real, F_p1.imag]), np.concatenate([F_psi2.real, F_psi2.imag])])
    b_ls = np.concatenate([F_vm2.real, F_vm2.imag])
    vfact1_2lpt, _ = np.linalg.lstsq(A_ls, b_ls, rcond=None)[0]
    delta_vm2_g = (vfact1_2lpt / vfact1_zel) * delta_vm1_g
    phi1_g = pr.potential_from_delta(g2s["deltam"], dx_g)
    phi2_g = pr.potential_from_displacement(pos2 - pos1, dx_g)
    rho_g, vel_g, _ = pr.ppt(phi1_g, 1.0 + fc18 * g2s["deltabc"], dx_g, phi2_g)
    check("rm18 grafic lpt_order 2 PPT + streaming: gas density & velocity (+ delta_vm + f_c(v_bc + V_bc)) match numpy 2LPT PPT",
          max(rel_diff(g2p["deltab"], rho_g), rel_diff(g2p["velb"], vfact1_2lpt * vel_g + delta_vm2_g + fc18 * g2s["vbc"])), 1e-3)

    # Diagnostic plot for rm18
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].scatter(dT_sw, T_tp / Tb18 - 1.0, s=4, alpha=0.5, label="tipsy vs swift")
    ax[0].plot([dT_sw.min(), dT_sw.max()], [dT_sw.min(), dT_sw.max()], "k--", lw=0.8)
    ax[0].set_xlabel(r"SWIFT $\delta_T$")
    ax[0].set_ylabel(r"Tipsy $T/\bar{T}_b - 1$")
    ax[0].legend(fontsize=8)
    ax[1].hist(tb_2p.ravel(), bins=40, histtype="step", label="2LPT grafic ic_tempb")
    ax[1].set_xlabel(r"$\delta_T$")
    ax[1].legend(fontsize=8)
    fig.suptitle("rm18: finite-temperature + coherent streaming across formats, zooms & 2LPT/3LPT")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "diagnostic.png"), dpi=110)



TESTS = dict(rm01=test_rm01, rm02=test_rm02, rm03=test_rm03, rm04=test_rm04, rm05=test_rm05, rm06=test_rm06,
             rm07=test_rm07, rm08=test_rm08, rm09=test_rm09, rm10=test_rm10, rm11=test_rm11, rm12=test_rm12,
             rm13=test_rm13, rm14=test_rm14, rm15=test_rm15, rm16=test_rm16, rm17=test_rm17, rm18=test_rm18)

if __name__ == "__main__":
    if sys.argv[1:] == ["--write-rm14-reference"]:
        write_rm14_reference()
        sys.exit(0)
    selected = sys.argv[1:] or list(TESTS)
    t_total = time.perf_counter()
    for name in selected:
        print("\n=== %s ===" % name)
        t_sec = time.perf_counter()
        try:
            TESTS[name]()
        except Exception as e:  # report and carry on with the other tests
            RESULTS.append((name + " (crashed)", False))
            print("[FAIL] %s crashed: %r" % (name, e))
        print("[TIMING] %s: %.2f s" % (name, time.perf_counter() - t_sec), flush=True)
    print("[TIMING] total: %.2f s" % (time.perf_counter() - t_total), flush=True)
    n_fail = sum(1 for _, ok in RESULTS if not ok)
    print("\n%d checks, %d failed" % (len(RESULTS), n_fail))
    print("ALL RELATIVE-MODE CHECKS PASSED" if n_fail == 0 else "SOME CHECKS FAILED")
    sys.exit(1 if n_fail else 0)
