#ifndef IC_PPT_HPP
#define IC_PPT_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <vector>
#include "src/tools/numerics/fourier.hpp"

namespace particle {
  /*! \namespace particle::ppt
      \brief Eulerian density and velocity from propagator perturbation theory (Uhlemann et al 2019)

      This is the method used by monofonIC for grid-based baryons (Hahn, Rampf & Uhlemann 2021). The fluid is described
      by a wavefunction psi, with |psi|^2 = 1 + delta, which is evolved to the initial redshift by the free propagator:

        psi = sqrt(1 + delta_0) exp(i phi / hbar),   psi_k -> psi_k exp(-i hbar k^2 / 2),   laplacian(phi) = -delta_m.

      Here delta_0 is the initial (i.e. isocurvature) density perturbation. hbar is set by the grid resolution.
  */
  namespace ppt {
    using complex = std::complex<double>;

    //! In-place Fourier transform on an n^3 grid. The inverse transform is normalised.
    inline void transform(std::vector<complex> &data, int n, int direction) {
      auto pData = reinterpret_cast<fftw_complex *>(data.data());
      auto plan = fftw_plan_dft_3d(n, n, n, pData, pData, direction, FFTW_ESTIMATE);
      fftw_execute(plan);
      fftw_destroy_plan(plan);

      if (direction == FFTW_BACKWARD) {
        const double norm = 1. / data.size();
#pragma omp parallel for
        for (size_t i = 0; i < data.size(); ++i)
          data[i] *= norm;
      }
    }

    //! Multiplies each Fourier mode by function(kx, ky, kz)
    template<typename Function>
    void multiplyInFourierSpace(std::vector<complex> &data, int n, double cellSize, const Function &function) {
      auto wavenumber = [n, cellSize](int i) { return 2 * M_PI * (i > n / 2 ? i - n : i) / (n * cellSize); };
#pragma omp parallel for
      for (int ix = 0; ix < n; ++ix)
        for (int iy = 0; iy < n; ++iy)
          for (int iz = 0; iz < n; ++iz)
            data[(size_t(ix) * n + iy) * n + iz] *= function(wavenumber(ix), wavenumber(iy), wavenumber(iz));
    }

    //! Shift a periodic field by the given displacement (in units of cells) at each point, using cubic interpolation
    inline void advect(std::vector<double> &field, int n, const std::array<std::vector<double>, 3> &displacement) {
      const std::vector<double> original(field);
#pragma omp parallel for
      for (int ix = 0; ix < n; ++ix)
        for (int iy = 0; iy < n; ++iy)
          for (int iz = 0; iz < n; ++iz) {
            const size_t i = (size_t(ix) * n + iy) * n + iz;
            const int cell[3] = {ix, iy, iz};
            int index[3][4];
            double weight[3][4];
            for (int dir = 0; dir < 3; ++dir) {
              const double x = cell[dir] - displacement[dir][i];
              const double t = x - std::floor(x);
              for (int j = 0; j < 4; ++j)
                index[dir][j] = ((int(std::floor(x)) + j - 1) % n + n) % n;
              weight[dir][0] = -t * (t - 1) * (t - 2) / 6;
              weight[dir][1] = (t + 1) * (t - 1) * (t - 2) / 2;
              weight[dir][2] = -(t + 1) * t * (t - 2) / 2;
              weight[dir][3] = (t + 1) * t * (t - 1) / 6;
            }
            double result = 0;
            for (int jx = 0; jx < 4; ++jx)
              for (int jy = 0; jy < 4; ++jy)
                for (int jz = 0; jz < 4; ++jz)
                  result += weight[0][jx] * weight[1][jy] * weight[2][jz] *
                            original[(size_t(index[0][jx]) * n + index[1][jy]) * n + index[2][jz]];
            field[i] = result;
          }
    }

    /*! \brief Calculate the density and velocity of a fluid

        All arrays have n^3 elements, with z varying fastest.

        \param n, cellSize - the grid
        \param deltaM - linear total matter overdensity
        \param delta0 - initial overdensity of the fluid, delta_0 above
        \param displacement - linear displacement, for a grid which is only part of the simulation. The potential above
                              is periodic on the grid, so lacks any contribution from larger scales. The remainder of
                              the displacement is smooth, so is used to advect the result of the PPT calculation. If
                              the arrays are empty, the grid is taken to be periodic.
        \param delta - on output, the overdensity of the fluid
        \param velocity - on output, the velocity, in units for which it equals the displacement at first order

        \returns the value of hbar
    */
    inline double evolve(int n, double cellSize, const std::vector<double> &deltaM, const std::vector<double> &delta0,
                         std::array<std::vector<double>, 3> displacement, std::vector<double> &delta,
                         std::array<std::vector<double>, 3> &velocity) {
      const size_t size = deltaM.size();
      const double kNyquist = M_PI / cellSize;

      // Odd functions of k have to vanish at the Nyquist frequency
      auto odd = [kNyquist](double k) { return k > kNyquist * (1 - 1e-6) ? 0. : k; };

      std::vector<complex> phi(deltaM.begin(), deltaM.end());
      transform(phi, n, FFTW_FORWARD);
      multiplyInFourierSpace(phi, n, cellSize, [](double kx, double ky, double kz) {
        const double k2 = kx * kx + ky * ky + kz * kz;
        return k2 > 0 ? 1. / k2 : 0.;
      });

      // Subtract the displacement given by the potential, leaving only the contribution from larger scales
      const bool isPeriodic = displacement[0].empty();
      std::array<double, 3> meanRemainder{0, 0, 0};
      for (int dir = 0; dir < 3 && !isPeriodic; ++dir) {
        std::vector<complex> gradient(phi);
        multiplyInFourierSpace(gradient, n, cellSize, [&](double kx, double ky, double kz) {
          return complex(0, odd(dir == 0 ? kx : (dir == 1 ? ky : kz)));
        });
        transform(gradient, n, FFTW_BACKWARD);

        double mean = 0;
#pragma omp parallel for reduction(+ : mean)
        for (size_t i = 0; i < size; ++i) {
          displacement[dir][i] -= gradient[i].real();
          mean += displacement[dir][i] / size;
        }
        meanRemainder[dir] = mean;
      }

      transform(phi, n, FFTW_BACKWARD);

      // The smallest hbar for which the phase changes by less than pi between neighbouring cells
      double maxDifference = 0;
#pragma omp parallel for reduction(max : maxDifference)
      for (int ix = 0; ix < n; ++ix)
        for (int iy = 0; iy < n; ++iy)
          for (int iz = 0; iz < n; ++iz) {
            auto value = [&](int jx, int jy, int jz) {
              return phi[(size_t(jx % n) * n + jy % n) * n + jz % n].real();
            };
            const double here = value(ix, iy, iz);
            maxDifference = std::max({maxDifference, std::abs(value(ix + 1, iy, iz) - here),
                                      std::abs(value(ix, iy + 1, iz) - here), std::abs(value(ix, iy, iz + 1) - here)});
          }
      const double hbar = std::max(1.01 * maxDifference / M_PI, std::numeric_limits<double>::min());

      std::vector<complex> &psi = phi; // the potential is not needed again, so re-use the memory
#pragma omp parallel for
      for (size_t i = 0; i < size; ++i)
        psi[i] = std::polar(std::sqrt(1 + delta0[i]), phi[i].real() / hbar);

      transform(psi, n, FFTW_FORWARD);
      multiplyInFourierSpace(psi, n, cellSize, [&](double kx, double ky, double kz) {
        return std::polar(1., -0.5 * hbar * (kx * kx + ky * ky + kz * kz)
                              - odd(kx) * meanRemainder[0] - odd(ky) * meanRemainder[1] - odd(kz) * meanRemainder[2]);
      });
      const std::vector<complex> psiFourier(psi);
      transform(psi, n, FFTW_BACKWARD);

      delta.resize(size);
#pragma omp parallel for
      for (size_t i = 0; i < size; ++i)
        delta[i] = std::norm(psi[i]) - 1;

      for (int dir = 0; dir < 3; ++dir) {
        std::vector<complex> gradient(psiFourier);
        multiplyInFourierSpace(gradient, n, cellSize, [&](double kx, double ky, double kz) {
          return complex(0, odd(dir == 0 ? kx : (dir == 1 ? ky : kz)));
        });
        transform(gradient, n, FFTW_BACKWARD);

        velocity[dir].resize(size);
#pragma omp parallel for
        for (size_t i = 0; i < size; ++i)
          velocity[dir][i] = hbar * (std::conj(psi[i]) * gradient[i]).imag() / std::norm(psi[i]);
      }

      if (!isPeriodic) {
        // The mean was already included, exactly, in the propagator above
        std::array<std::vector<double>, 3> shift(displacement);
        for (int dir = 0; dir < 3; ++dir)
          for (auto &value : shift[dir])
            value = (value - meanRemainder[dir]) / cellSize;

        advect(delta, n, shift);
        for (int dir = 0; dir < 3; ++dir) {
          advect(velocity[dir], n, shift);
          for (size_t i = 0; i < size; ++i)
            velocity[dir][i] += displacement[dir][i];
        }
      }

      return hbar;
    }
  }
}

#endif
