"""Independent numpy port of monofonIC's PPT Eulerian fields (ic_generator.cc, 'field_eulerian'), on a periodic grid.

    s   = 1.01 max|phi1(q+e) - phi1(q)| / pi,  psi = A exp(i (phi1 + phi2)/s),  psi_k *= exp(-i s k^2/2),
    psi *= exp(i phi2/s) (2LPT),  rho = |psi|^2 - 1,  v/vfact = s Im(psi* grad psi)/|psi|^2,
with x = q + grad(phi1 + phi2), phi1 = delta/k^2 and A^2 = 1 + C delta_bc. Lengths in any unit, h = cell size.
"""
import numpy as np


def _k(n, h, nyq_zero=False):
    k = 2 * np.pi * np.fft.fftfreq(n, d=h)
    if nyq_zero and n % 2 == 0:
        k[n // 2] = 0
    return k


def potential_from_delta(delta, h):
    n = delta.shape[0]
    k = _k(n, h)
    kx, ky, kz = np.meshgrid(k, k, k, indexing="ij")
    k2 = kx**2 + ky**2 + kz**2
    F = np.fft.fftn(delta)
    with np.errstate(divide="ignore", invalid="ignore"):
        F = np.where(k2 > 0, F / k2, 0)
    return np.fft.ifftn(F).real


def potential_from_displacement(psi, h):
    """phi with grad(phi) = psi (psi indexed [component, x, y, z]), spectral, DC = 0"""
    n = psi.shape[1]
    k = _k(n, h)
    kx, ky, kz = np.meshgrid(k, k, k, indexing="ij")
    k2 = kx**2 + ky**2 + kz**2
    div = sum(1j * kk * np.fft.fftn(p) for kk, p in zip((kx, ky, kz), psi))
    with np.errstate(divide="ignore", invalid="ignore"):
        F = np.where(k2 > 0, -div / k2, 0)
    return np.fft.ifftn(F).real


def ppt(phi1, amp2, h, phi2=None):
    """(rho, v/vfact [3, ...], s) from monofonIC's PPT"""
    n = phi1.shape[0]
    maxd = max(np.abs(np.roll(phi1, -1, a) - phi1).max() for a in range(3))
    s = maxd / np.pi * 1.01
    ph = phi1 + (phi2 if phi2 is not None else 0)
    psi = np.sqrt(np.maximum(amp2, 0)) * np.exp(1j * ph / s)
    k = _k(n, h)
    kx, ky, kz = np.meshgrid(k, k, k, indexing="ij")
    psi = np.fft.ifftn(np.fft.fftn(psi) * np.exp(-0.5j * s * (kx**2 + ky**2 + kz**2)))
    if phi2 is not None:
        psi = psi * np.exp(1j * phi2 / s)
    rho = np.abs(psi) ** 2 - 1
    kg = _k(n, h, nyq_zero=True)
    gx, gy, gz = np.meshgrid(kg, kg, kg, indexing="ij")
    P = np.fft.fftn(psi)
    v = np.array([s * (np.conj(psi) * np.fft.ifftn(1j * g * P)).imag / np.abs(psi) ** 2 for g in (gx, gy, gz)])
    return rho, v, s
