#ifndef IC_PPT_HPP
#define IC_PPT_HPP

/*!
 * \file ppt.hpp
 * \brief Propagator perturbation theory (PPT; Uhlemann, Rampf, Gosenca & Hahn 2019) for the Eulerian gas fields of
 *        grafic output, ported from monofonIC's 'field_eulerian' output (ic_generator.cc). Same algorithm as
 *        MUSIC2's src/ppt.hh.
 *
 * With displacement potential phi1 (x = q + grad phi1, laplacian phi1 = -delta, i.e. phi1_k = delta_k / k^2):
 *
 *    s    = 1.01 max_{neighbours} |phi1(q') - phi1(q)| / pi           (monofonIC's hbar D_+)
 *    psi  = sqrt(1 + C delta_bc) exp(i phi1 / s),   psi_k *= exp(-i s k^2 / 2)
 *    rho  = |psi|^2 - 1,   v = (velocity / displacement ratio) * s Im(psi* grad psi) / |psi|^2
 *
 * genetIC is 1LPT, so there is no phi2 term. evolve() works on one periodic grid. Zoom grids are treated by the
 * caller: the potential comes from the grid's own overdensity by FFT, so the grid-mean density and the grid-mean
 * displacement (both lost by the FFT) are restored afterwards; see io/grafic.hpp.
 */

#include <array>
#include <cmath>
#include <complex>
#include <vector>
#include <fftw3.h>

namespace particle {
  namespace ppt {
    using cplx = std::complex<double>;

    //! in-place 3D complex FFT of an n^3 row-major array; the backward transform is normalised
    inline void fft(std::vector<cplx> &a, int n, bool forward) {
      auto *p = reinterpret_cast<fftw_complex *>(a.data());
      fftw_plan plan;
#pragma omp critical(genetic_ppt_fftw_plan)
      plan = fftw_plan_dft_3d(n, n, n, p, p, forward ? FFTW_FORWARD : FFTW_BACKWARD, FFTW_ESTIMATE);
      fftw_execute(plan);
#pragma omp critical(genetic_ppt_fftw_plan)
      fftw_destroy_plan(plan);
      if (!forward) {
        const double norm = 1.0 / (double(n) * n * n);
#pragma omp parallel for
        for (size_t i = 0; i < a.size(); ++i) a[i] *= norm;
      }
    }

    //! wavenumber of index m on an n-point axis with spacing h; nyqZero sets the Nyquist mode to zero (gradients)
    inline double kval(int m, int n, double h, bool nyqZero) {
      if (nyqZero && 2 * m == n) return 0;
      const int ms = (m > n / 2) ? m - n : m;
      return 2.0 * M_PI * ms / (n * h);
    }

    inline size_t at(int n, int i, int j, int k) { return (size_t(i) * n + j) * n + k; }

    //! phi with laplacian(phi) = -delta: phi_k = delta_k / k^2, zero mean
    inline std::vector<double> potential(const std::vector<double> &delta, int n, double h) {
      std::vector<cplx> a(delta.begin(), delta.end());
      fft(a, n, true);
#pragma omp parallel for
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
          for (int k = 0; k < n; ++k) {
            const double kx = kval(i, n, h, false), ky = kval(j, n, h, false), kz = kval(k, n, h, false);
            const double k2 = kx * kx + ky * ky + kz * kz;
            a[at(n, i, j, k)] = (k2 > 0) ? a[at(n, i, j, k)] / k2 : cplx(0);
          }
      fft(a, n, false);
      std::vector<double> phi(a.size());
      for (size_t i = 0; i < a.size(); ++i) phi[i] = a[i].real();
      return phi;
    }

    /*! One monofonIC PPT step on a periodic n^3 grid with spacing h.
        delta: first-order overdensity; amp2: squared amplitude 1 + C delta_bc.
        Outputs rho = |psi|^2 - 1 and the velocity in displacement units (multiply by the Zeldovich velocity/offset
        ratio). Returns s (= hbar D_+ in monofonIC, in units of h^2). */
    //! phi with grad(phi) = psi (psi given on the grid as three components): phi_k = -i (k . psi_k) / k^2, zero mean
    inline std::vector<double> potentialFromDisplacement(const std::array<std::vector<double>, 3> &psi, int n, double h) {
      std::vector<cplx> acc(psi[0].size(), cplx(0));
      for (int d = 0; d < 3; ++d) {
        std::vector<cplx> a(psi[d].begin(), psi[d].end());
        fft(a, n, true);
#pragma omp parallel for
        for (int i = 0; i < n; ++i)
          for (int j = 0; j < n; ++j)
            for (int k = 0; k < n; ++k) {
              const double kd = (d == 0) ? kval(i, n, h, true) : (d == 1) ? kval(j, n, h, true) : kval(k, n, h, true);
              acc[at(n, i, j, k)] += kd * a[at(n, i, j, k)];
            }
      }
#pragma omp parallel for
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
          for (int k = 0; k < n; ++k) {
            const double kx = kval(i, n, h, false), ky = kval(j, n, h, false), kz = kval(k, n, h, false);
            const double k2 = kx * kx + ky * ky + kz * kz;
            const size_t idx = at(n, i, j, k);
            acc[idx] = (k2 > 0) ? cplx(0, -1) * acc[idx] / k2 : cplx(0);
          }
      fft(acc, n, false);
      std::vector<double> phi(acc.size());
      for (size_t i = 0; i < acc.size(); ++i) phi[i] = acc[i].real();
      return phi;
    }

    /*! phi2 (optional): the 2LPT displacement potential (x = q + grad phi1 + grad phi2). As monofonIC with LPTorder >= 2
        (and the K-D-K scheme of Hahn, Rampf & Uhlemann 2021, Eqs. 23-25): psi = A exp(i (phi1 + phi2)/s), drift,
        psi *= exp(i phi2/s). hbar (s) is set by phi1 alone. 3LPT terms do not enter PPT (as monofonIC). */
    inline double evolve(int n, double h, const std::vector<double> &delta, const std::vector<double> &amp2,
                         std::vector<double> &rho, std::array<std::vector<double>, 3> &dispVel,
                         const std::vector<double> *phi2 = nullptr) {
      const size_t N = size_t(n) * n * n;
      const std::vector<double> phi = potential(delta, n, h);
      double maxdphi = 0;
#pragma omp parallel for reduction(max : maxdphi)
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
          for (int k = 0; k < n; ++k) {
            const double c = phi[at(n, i, j, k)];
            maxdphi = std::max(maxdphi, std::fabs(phi[at(n, (i + 1) % n, j, k)] - c));
            maxdphi = std::max(maxdphi, std::fabs(phi[at(n, i, (j + 1) % n, k)] - c));
            maxdphi = std::max(maxdphi, std::fabs(phi[at(n, i, j, (k + 1) % n)] - c));
          }
      const double s = std::max(maxdphi, 1e-300) / M_PI * 1.01;

      std::vector<cplx> psi(N);
#pragma omp parallel for
      for (size_t i = 0; i < N; ++i)
        psi[i] = std::sqrt(std::max(amp2[i], 0.0)) * std::exp(cplx(0, (phi[i] + (phi2 ? (*phi2)[i] : 0.0)) / s));
      fft(psi, n, true);
#pragma omp parallel for
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
          for (int k = 0; k < n; ++k) {
            const double kx = kval(i, n, h, false), ky = kval(j, n, h, false), kz = kval(k, n, h, false);
            psi[at(n, i, j, k)] *= std::exp(cplx(0, -0.5 * s * (kx * kx + ky * ky + kz * kz)));
          }
      fft(psi, n, false);
      if (phi2) {
#pragma omp parallel for
        for (size_t i = 0; i < N; ++i) psi[i] *= std::exp(cplx(0, (*phi2)[i] / s));
      }

      rho.assign(N, 0);
#pragma omp parallel for
      for (size_t i = 0; i < N; ++i) rho[i] = std::norm(psi[i]) - 1;

      std::vector<cplx> psik(psi), g(N);
      fft(psik, n, true);
      for (int d = 0; d < 3; ++d) {
#pragma omp parallel for
        for (int i = 0; i < n; ++i)
          for (int j = 0; j < n; ++j)
            for (int k = 0; k < n; ++k) {
              const double kd = (d == 0) ? kval(i, n, h, true) : (d == 1) ? kval(j, n, h, true) : kval(k, n, h, true);
              g[at(n, i, j, k)] = psik[at(n, i, j, k)] * cplx(0, kd);
            }
        fft(g, n, false);
        dispVel[d].assign(N, 0);
#pragma omp parallel for
        for (size_t i = 0; i < N; ++i)
          dispVel[d][i] = s * (std::conj(psi[i]) * g[i]).imag() / std::max(std::norm(psi[i]), 1e-300);
      }
      return s;
    }

    //! field(x) -> field(x - a) on a periodic grid by an exact Fourier phase (the Nyquist planes are not shifted)
    inline void shift(std::vector<double> &f, int n, double h, const std::array<double, 3> &a) {
      if (a[0] == 0 && a[1] == 0 && a[2] == 0) return;
      std::vector<cplx> c(f.begin(), f.end());
      fft(c, n, true);
#pragma omp parallel for
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
          for (int k = 0; k < n; ++k) {
            const double kx = kval(i, n, h, true), ky = kval(j, n, h, true), kz = kval(k, n, h, true);
            c[at(n, i, j, k)] *= std::exp(cplx(0, -(kx * a[0] + ky * a[1] + kz * a[2])));
          }
      fft(c, n, false);
      for (size_t i = 0; i < f.size(); ++i) f[i] = c[i].real();
    }
  }
}

#endif
