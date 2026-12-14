#ifndef IC_SIMULATION_FIELD_CONVOLUTION_HPP
#define IC_SIMULATION_FIELD_CONVOLUTION_HPP

#include <array>
#include <cmath>
#include <complex>
#include <memory>
#include <vector>

#include "src/cosmology/growth.hpp"
#include "src/simulation/field/field.hpp"
#include "src/simulation/grid/grid.hpp"

namespace fields {
  namespace lpt {

    //! Map symmetric 3x3 tensor indices (i, j) in {0, 1, 2} to compact index in {0..5}:
    //! 0:(0,0), 1:(1,1), 2:(2,2), 3:(0,1), 4:(0,2), 5:(1,2)
    inline constexpr int symTensorIndex(int i, int j) {
      if (i > j) {
        int tmp = i;
        i = j;
        j = tmp;
      }
      if (i == j) return i;
      if (i == 0 && j == 1) return 3;
      if (i == 0 && j == 2) return 4;
      return 5; // (1, 2)
    }

    inline constexpr std::array<std::pair<int, int>, 6> symTensorPairs = {{
      {0, 0}, {1, 1}, {2, 2}, {0, 1}, {0, 2}, {1, 2}
    }};

    /*! \brief Compute Hessian component d_i d_j phi in Fourier space from source S where nabla^2 phi = potentialSign * S.
     *
     * Since nabla^2 phi = -k^2 phi(k) = potentialSign * S(k), we have phi(k) = -potentialSign * S(k) / k^2,
     * and (i k_a^d)(i k_b^d) phi(k) = +potentialSign * (k_a^d * k_b^d / k^2) * S(k),
     * with k_m^d = 0 on the Nyquist plane (matching ZeldovichParticleGenerator and monofonIC).
     *
     * For phi_1 (nabla^2 phi_1 = -delta): potentialSign = -1 -> H^(1)_ab(k) = -k_a^d k_b^d delta(k) / k^2.
     * For unscaled phi_2 (nabla^2 phi_2_unit = +S_2): potentialSign = +1 -> H_tilde^(2)_ab(k) = +k_a^d k_b^d S_2(k) / k^2.
     *
     * Returns a newly allocated Field in Fourier space.
     */
    template<typename GridDataType, typename T = tools::datatypes::strip_complex<GridDataType>>
    std::shared_ptr<Field<GridDataType, T>> computeHessianFourier(
      const Field<GridDataType, T> &fourierSource,
      int dirA,
      int dirB,
      T potentialSign) {

      assert(fourierSource.isFourier());
      const grids::Grid<T> &grid = fourierSource.getGrid();
      auto out = std::make_shared<Field<GridDataType, T>>(grid, true);

      const int nyquistInt = tools::numerics::fourier::getNyquistModeThatMustBeReal(grid);
      const T kMin = grid.getFourierKmin();

      fourierSource.forEachFourierCellInt(
        [&out, dirA, dirB, potentialSign, nyquistInt, kMin](std::complex<T> srcVal, int ikx, int iky, int ikz) {
          if (ikx == 0 && iky == 0 && ikz == 0) {
            out->setFourierCoefficient(0, 0, 0, std::complex<T>(0, 0));
            return;
          }
          const T kx = static_cast<T>(ikx) * kMin;
          const T ky = static_cast<T>(iky) * kMin;
          const T kz = static_cast<T>(ikz) * kMin;
          const T k2 = kx * kx + ky * ky + kz * kz;

          const T kxd = (ikx == nyquistInt) ? T(0) : kx;
          const T kyd = (iky == nyquistInt) ? T(0) : ky;
          const T kzd = (ikz == nyquistInt) ? T(0) : kz;
          const T kd[3] = {kxd, kyd, kzd};

          const T coeff = potentialSign * (kd[dirA] * kd[dirB]) / k2;
          out->setFourierCoefficient(ikx, iky, ikz, srcVal * coeff);
        });

      return out;
    }

    /*! \brief Restrict a real-space fine field onto a real-space coarse field by exact cell averaging
     *         over all coarse cells completely covered by the fine grid.
     *
     * Supports arbitrary integer refinement ratios (r >= 1), periodic boundary wrapping,
     * fine grids whose size is not a multiple of r, and multi-level nested zoom patches.
     */
    template<typename GridDataType, typename T = tools::datatypes::strip_complex<GridDataType>>
    void restrictFineToCoarse(Field<GridDataType, T> &coarseField, const Field<GridDataType, T> &fineField) {
      assert(!coarseField.isFourier());
      assert(!fineField.isFourier());

      const grids::Grid<T> &coarseGrid = coarseField.getGrid();
      const grids::Grid<T> &fineGrid = fineField.getGrid();

      const size_t ratio = tools::getRatioAndAssertPositiveInteger(coarseGrid.cellSize, fineGrid.cellSize);
      const size_t nCoarseCovered = fineGrid.size / ratio;
      if (nCoarseCovered == 0) {
        return;
      }

      const T invR3 = T(1) / static_cast<T>(ratio * ratio * ratio);
      auto &coarseData = coarseField.getDataVector();
      const auto &fineData = fineField.getDataVector();

#pragma omp parallel for collapse(3) schedule(static)
      for (size_t icx = 0; icx < nCoarseCovered; ++icx) {
        for (size_t icy = 0; icy < nCoarseCovered; ++icy) {
          for (size_t icz = 0; icz < nCoarseCovered; ++icz) {
            Coordinate<T> blockCentre =
              fineGrid.offsetLower +
              Coordinate<T>(static_cast<T>(icx) + T(0.5),
                            static_cast<T>(icy) + T(0.5),
                            static_cast<T>(icz) + T(0.5)) * coarseGrid.cellSize;
            blockCentre = coarseGrid.wrapPoint(blockCentre);

            if (!coarseGrid.containsPoint(blockCentre)) {
              continue;
            }

            const size_t coarseIdx = coarseGrid.getIndexFromPoint(blockCentre);
            GridDataType sumVal(0);
            const size_t fx0 = icx * ratio;
            const size_t fy0 = icy * ratio;
            const size_t fz0 = icz * ratio;

            for (size_t dx = 0; dx < ratio; ++dx) {
              for (size_t dy = 0; dy < ratio; ++dy) {
                const size_t rowBase = ((fx0 + dx) * fineGrid.size + (fy0 + dy)) * fineGrid.size + fz0;
                for (size_t dz = 0; dz < ratio; ++dz) {
                  sumVal += fineData[rowBase + dz];
                }
              }
            }

            coarseData[coarseIdx] = sumVal * invR3;
          }
        }
      }
    }

    /*! \brief Per-grid convolver supporting none, 2/3 truncation, and Orszag 3/2 dealiasing.
     *
     * Allocates padded buffers lazily so unary squaring (2LPT) uses only a single padded buffer,
     * and binary products (3LPT) allocate the second padded buffer only when needed.
     */
    template<typename GridDataType, typename T = tools::datatypes::strip_complex<GridDataType>>
    class FieldConvolver {
    public:
      using TField = Field<GridDataType, T>;

    private:
      const grids::Grid<T> &grid;
      cosmology::DealiasMode mode;
      size_t N;
      size_t M;
      std::shared_ptr<grids::Grid<T>> pPaddedGrid;
      std::shared_ptr<TField> pPadA;
      std::shared_ptr<TField> pPadB;
      std::shared_ptr<TField> pWorkA;
      std::shared_ptr<TField> pWorkB;

      void ensurePadA() {
        if (!pPaddedGrid) {
          pPaddedGrid = std::make_shared<grids::Grid<T>>(static_cast<T>(M), M, static_cast<T>(1));
        }
        if (!pPadA) {
          pPadA = std::make_shared<TField>(*pPaddedGrid, true);
        }
      }

      void ensurePadB() {
        ensurePadA();
        if (!pPadB) {
          pPadB = std::make_shared<TField>(*pPaddedGrid, true);
        }
      }

      void ensureWorkA() {
        if (!pWorkA) {
          pWorkA = std::make_shared<TField>(grid, false);
        }
      }

      void ensureWorkB() {
        if (!pWorkB) {
          pWorkB = std::make_shared<TField>(grid, false);
        }
      }

      static void applyTwoThirdsTruncationInPlace(TField &field) {
        field.toFourier();
        const int nSize = static_cast<int>(field.getGrid().size);
        const int kCutInt = nSize / 3;
        field.forEachFourierCellInt([kCutInt](std::complex<T> val, int kx, int ky, int kz) {
          if (std::abs(kx) > kCutInt || std::abs(ky) > kCutInt || std::abs(kz) > kCutInt) {
            return std::complex<T>(0, 0);
          }
          return val;
        });
        field.toReal();
      }

      void padFourierToOrszag(const TField &srcFourier, TField &dstPadded) const {
        assert(srcFourier.isFourier());
        srcFourier.ensureFourierModesAreMirrored();

        auto &dstVec = dstPadded.getDataVector();
        std::fill(dstVec.begin(), dstVec.end(), GridDataType(0));
        dstPadded.setFourier(true);

        const int nh = static_cast<int>((N + 1) / 2); // strictly below Nyquist for even N; all modes for odd N
        const T scale = static_cast<T>(std::pow(static_cast<double>(M) / static_cast<double>(N), 1.5));

        // 1. kz > 0 modes (no Hermitian overlap within kz > 0)
#pragma omp parallel for collapse(2) schedule(static)
        for (int kx = -nh + 1; kx < nh; ++kx) {
          for (int ky = -nh + 1; ky < nh; ++ky) {
            for (int kz = 1; kz < nh; ++kz) {
              std::complex<T> v = srcFourier.getFourierCoefficient(kx, ky, kz) * scale;
              dstPadded.setFourierCoefficient(kx, ky, kz, v);
            }
          }
        }

        // 2. kz == 0 plane (set conjugate pairs cleanly without write races)
        dstPadded.setFourierCoefficient(0, 0, 0, srcFourier.getFourierCoefficient(0, 0, 0) * scale);
        for (int ky = 1; ky < nh; ++ky) {
          std::complex<T> v = srcFourier.getFourierCoefficient(0, ky, 0) * scale;
          dstPadded.setFourierCoefficient(0, ky, 0, v);
          dstPadded.setFourierCoefficient(0, -ky, 0, std::conj(v));
        }
#pragma omp parallel for collapse(2) schedule(static)
        for (int kx = 1; kx < nh; ++kx) {
          for (int ky = -nh + 1; ky < nh; ++ky) {
            std::complex<T> v = srcFourier.getFourierCoefficient(kx, ky, 0) * scale;
            dstPadded.setFourierCoefficient(kx, ky, 0, v);
            dstPadded.setFourierCoefficient(-kx, -ky, 0, std::conj(v));
          }
        }
      }

      void unpadOrszagToFourier(const TField &srcPaddedFourier, TField &dstFourier) const {
        assert(srcPaddedFourier.isFourier());
        srcPaddedFourier.ensureFourierModesAreMirrored();

        auto &dstVec = dstFourier.getDataVector();
        std::fill(dstVec.begin(), dstVec.end(), GridDataType(0));
        dstFourier.setFourier(true);

        const int nh = static_cast<int>((N + 1) / 2);
        const T invScale = static_cast<T>(std::pow(static_cast<double>(N) / static_cast<double>(M), 1.5));

#pragma omp parallel for collapse(2) schedule(static)
        for (int kx = -nh + 1; kx < nh; ++kx) {
          for (int ky = -nh + 1; ky < nh; ++ky) {
            for (int kz = 1; kz < nh; ++kz) {
              std::complex<T> v = srcPaddedFourier.getFourierCoefficient(kx, ky, kz) * invScale;
              dstFourier.setFourierCoefficient(kx, ky, kz, v);
            }
          }
        }

        dstFourier.setFourierCoefficient(0, 0, 0, srcPaddedFourier.getFourierCoefficient(0, 0, 0) * invScale);
        for (int ky = 1; ky < nh; ++ky) {
          std::complex<T> v = srcPaddedFourier.getFourierCoefficient(0, ky, 0) * invScale;
          dstFourier.setFourierCoefficient(0, ky, 0, v);
          dstFourier.setFourierCoefficient(0, -ky, 0, std::conj(v));
        }
#pragma omp parallel for collapse(2) schedule(static)
        for (int kx = 1; kx < nh; ++kx) {
          for (int ky = -nh + 1; ky < nh; ++ky) {
            std::complex<T> v = srcPaddedFourier.getFourierCoefficient(kx, ky, 0) * invScale;
            dstFourier.setFourierCoefficient(kx, ky, 0, v);
            dstFourier.setFourierCoefficient(-kx, -ky, 0, std::conj(v));
          }
        }
      }

    public:
      FieldConvolver(const grids::Grid<T> &grid_, cosmology::DealiasMode mode_)
        : grid(grid_), mode(mode_), N(grid_.size), M(2 * ((3 * grid_.size + 2) / 4)) {}

      //! Compute out = weight * (a^2) + (accumulate ? out : 0) in real space, with selected dealiasing
      void addWeightedSquareReal(const TField &aReal, TField &outReal, T weight = T(1), bool accumulate = true) {
        assert(!aReal.isFourier());
        assert(!outReal.isFourier());
        const size_t n3 = grid.size3;

        if (mode == cosmology::DealiasMode::None) {
          const auto &aVec = aReal.getDataVector();
          auto &oVec = outReal.getDataVector();
          if (accumulate) {
#pragma omp parallel for schedule(static)
            for (size_t idx = 0; idx < n3; ++idx) {
              oVec[idx] += weight * (aVec[idx] * aVec[idx]);
            }
          } else {
#pragma omp parallel for schedule(static)
            for (size_t idx = 0; idx < n3; ++idx) {
              oVec[idx] = weight * (aVec[idx] * aVec[idx]);
            }
          }
          return;
        }

        if (mode == cosmology::DealiasMode::Truncate) {
          ensureWorkA();
          pWorkA->setFourier(false);
          std::copy(aReal.getDataVector().begin(), aReal.getDataVector().end(), pWorkA->getDataVector().begin());
          applyTwoThirdsTruncationInPlace(*pWorkA);
          const auto &aVec = pWorkA->getDataVector();
          auto &oVec = outReal.getDataVector();
          if (accumulate) {
#pragma omp parallel for schedule(static)
            for (size_t idx = 0; idx < n3; ++idx) {
              oVec[idx] += weight * (aVec[idx] * aVec[idx]);
            }
          } else {
#pragma omp parallel for schedule(static)
            for (size_t idx = 0; idx < n3; ++idx) {
              oVec[idx] = weight * (aVec[idx] * aVec[idx]);
            }
          }
          return;
        }

        // Orszag 3/2 padding
        ensurePadA();
        ensureWorkA();
        pWorkA->setFourier(false);
        std::copy(aReal.getDataVector().begin(), aReal.getDataVector().end(), pWorkA->getDataVector().begin());
        pWorkA->toFourier();

        padFourierToOrszag(*pWorkA, *pPadA);
        pPadA->toReal();

        auto &padVec = pPadA->getDataVector();
        const size_t m3 = pPaddedGrid->size3;
#pragma omp parallel for schedule(static)
        for (size_t idx = 0; idx < m3; ++idx) {
          padVec[idx] *= padVec[idx];
        }

        pPadA->toFourier();
        unpadOrszagToFourier(*pPadA, *pWorkA);
        pWorkA->toReal();

        const auto &resVec = pWorkA->getDataVector();
        auto &oVec = outReal.getDataVector();
        if (accumulate) {
#pragma omp parallel for schedule(static)
          for (size_t idx = 0; idx < n3; ++idx) {
            oVec[idx] += weight * resVec[idx];
          }
        } else {
#pragma omp parallel for schedule(static)
          for (size_t idx = 0; idx < n3; ++idx) {
            oVec[idx] = weight * resVec[idx];
          }
        }
      }

      //! Compute out = weight * (a * b) + (accumulate ? out : 0) in real space, with selected dealiasing
      void addWeightedProductReal(const TField &aReal, const TField &bReal, TField &outReal,
                                  T weight = T(1), bool accumulate = true) {
        assert(!aReal.isFourier());
        assert(!bReal.isFourier());
        assert(!outReal.isFourier());
        const size_t n3 = grid.size3;

        if (mode == cosmology::DealiasMode::None) {
          const auto &aVec = aReal.getDataVector();
          const auto &bVec = bReal.getDataVector();
          auto &oVec = outReal.getDataVector();
          if (accumulate) {
#pragma omp parallel for schedule(static)
            for (size_t idx = 0; idx < n3; ++idx) {
              oVec[idx] += weight * (aVec[idx] * bVec[idx]);
            }
          } else {
#pragma omp parallel for schedule(static)
            for (size_t idx = 0; idx < n3; ++idx) {
              oVec[idx] = weight * (aVec[idx] * bVec[idx]);
            }
          }
          return;
        }

        if (mode == cosmology::DealiasMode::Truncate) {
          ensureWorkA();
          ensureWorkB();
          pWorkA->setFourier(false);
          pWorkB->setFourier(false);
          std::copy(aReal.getDataVector().begin(), aReal.getDataVector().end(), pWorkA->getDataVector().begin());
          std::copy(bReal.getDataVector().begin(), bReal.getDataVector().end(), pWorkB->getDataVector().begin());
          applyTwoThirdsTruncationInPlace(*pWorkA);
          applyTwoThirdsTruncationInPlace(*pWorkB);
          const auto &aVec = pWorkA->getDataVector();
          const auto &bVec = pWorkB->getDataVector();
          auto &oVec = outReal.getDataVector();
          if (accumulate) {
#pragma omp parallel for schedule(static)
            for (size_t idx = 0; idx < n3; ++idx) {
              oVec[idx] += weight * (aVec[idx] * bVec[idx]);
            }
          } else {
#pragma omp parallel for schedule(static)
            for (size_t idx = 0; idx < n3; ++idx) {
              oVec[idx] = weight * (aVec[idx] * bVec[idx]);
            }
          }
          return;
        }

        // Orszag 3/2 padding
        ensurePadB();
        ensureWorkA();
        ensureWorkB();

        pWorkA->setFourier(false);
        std::copy(aReal.getDataVector().begin(), aReal.getDataVector().end(), pWorkA->getDataVector().begin());
        pWorkA->toFourier();
        padFourierToOrszag(*pWorkA, *pPadA);
        pPadA->toReal();

        pWorkB->setFourier(false);
        std::copy(bReal.getDataVector().begin(), bReal.getDataVector().end(), pWorkB->getDataVector().begin());
        pWorkB->toFourier();
        padFourierToOrszag(*pWorkB, *pPadB);
        pPadB->toReal();

        const auto &paVec = pPadA->getDataVector();
        auto &pbVec = pPadB->getDataVector();
        const size_t m3 = pPaddedGrid->size3;
#pragma omp parallel for schedule(static)
        for (size_t idx = 0; idx < m3; ++idx) {
          pbVec[idx] *= paVec[idx];
        }

        pPadB->toFourier();
        unpadOrszagToFourier(*pPadB, *pWorkA);
        pWorkA->toReal();

        const auto &resVec = pWorkA->getDataVector();
        auto &oVec = outReal.getDataVector();
        if (accumulate) {
#pragma omp parallel for schedule(static)
          for (size_t idx = 0; idx < n3; ++idx) {
            oVec[idx] += weight * resVec[idx];
          }
        } else {
#pragma omp parallel for schedule(static)
          for (size_t idx = 0; idx < n3; ++idx) {
            oVec[idx] = weight * resVec[idx];
          }
        }
      }

      /*! \brief Compute S_3a = det(H) from the 6 real-space symmetric Hessian components
       *         H = {H_xx, H_yy, H_zz, H_xy, H_xz, H_yz} using monofonIC's exact two-stage
       *         cubic convolution grouping (ic_generator.cc:558-562):
       *           (H_xx * H_yy) * H_zz + 2 * ((H_xy * H_xz) * H_yz)
       *           - (H_yz^2) * H_xx - (H_xz^2) * H_yy - (H_xy^2) * H_zz
       */
      void computeDeterminant3x3Real(const std::array<std::shared_ptr<TField>, 6> &H, TField &outReal) {
        assert(!outReal.isFourier());
        TField pairBuf(grid, false);

        // + (H_xx * H_yy) * H_zz
        addWeightedProductReal(*H[0], *H[1], pairBuf, T(1), false);
        addWeightedProductReal(pairBuf, *H[2], outReal, T(1), false);

        // + 2 * (H_xy * H_xz) * H_yz
        addWeightedProductReal(*H[3], *H[4], pairBuf, T(1), false);
        addWeightedProductReal(pairBuf, *H[5], outReal, T(2), true);

        // - (H_yz^2) * H_xx
        addWeightedSquareReal(*H[5], pairBuf, T(1), false);
        addWeightedProductReal(pairBuf, *H[0], outReal, T(-1), true);

        // - (H_xz^2) * H_yy
        addWeightedSquareReal(*H[4], pairBuf, T(1), false);
        addWeightedProductReal(pairBuf, *H[1], outReal, T(-1), true);

        // - (H_xy^2) * H_zz
        addWeightedSquareReal(*H[3], pairBuf, T(1), false);
        addWeightedProductReal(pairBuf, *H[2], outReal, T(-1), true);
      }
    };

    /*! \brief Solve nabla^2 chi = gFactor * R(k) on a grid and return Psi_res = nabla chi in Fourier space.
     *
     * Since nabla^2 chi = -k^2 chi(k) = gFactor * R(k), chi(k) = -gFactor * R(k) / k^2,
     * and nabla_m chi(k) = +i * k_m^d * (-gFactor * R(k) / k^2).
     */
    template<typename GridDataType, typename T = tools::datatypes::strip_complex<GridDataType>>
    std::array<std::shared_ptr<Field<GridDataType, T>>, 3> solvePoissonGradientFourier(
      const Field<GridDataType, T> &residualFourier,
      T gFactor) {

      assert(residualFourier.isFourier());
      const grids::Grid<T> &grid = residualFourier.getGrid();
      const T nyquist = tools::numerics::fourier::getNyquistModeThatMustBeReal(grid) * grid.getFourierKmin();

      auto tup = const_cast<Field<GridDataType, T> &>(residualFourier).generateNewFourierFields(
        [nyquist, gFactor](std::complex<T> rVal, T kx, T ky, T kz)
          -> std::tuple<std::complex<T>, std::complex<T>, std::complex<T>> {
          const T k2 = kx * kx + ky * ky + kz * kz;
          if (k2 == T(0)) {
            return std::make_tuple(std::complex<T>(0, 0), std::complex<T>(0, 0), std::complex<T>(0, 0));
          }
          // phi_k = -gFactor * rVal / k2;  grad_m = i * k_m * phi_k
          const std::complex<T> phiK = (-gFactor / k2) * rVal;
          const std::complex<T> iPhiK(-phiK.imag(), phiK.real());

          std::complex<T> gx = (kx == nyquist) ? std::complex<T>(0, 0) : (iPhiK * kx);
          std::complex<T> gy = (ky == nyquist) ? std::complex<T>(0, 0) : (iPhiK * ky);
          std::complex<T> gz = (kz == nyquist) ? std::complex<T>(0, 0) : (iPhiK * kz);
          return std::make_tuple(gx, gy, gz);
        });

      return {std::get<0>(tup), std::get<1>(tup), std::get<2>(tup)};
    }

    /*! \brief Combine 3LPT residual sources R_3a(k), R_3b(k), and R_3c[0..2](k) in Fourier space
     *         into residual displacement dPsi_3(k) and residual velocity dVel_3(k) on a single grid.
     */
    template<typename GridDataType, typename T = tools::datatypes::strip_complex<GridDataType>>
    void solve3LPTCombinedFourier(
      const grids::Grid<T> &grid,
      const Field<GridDataType, T> *pR3a,
      const Field<GridDataType, T> *pR3b,
      const std::array<std::shared_ptr<Field<GridDataType, T>>, 3> &pR3c,
      const cosmology::LPTGrowthFactors<T> &growth,
      int termMask,
      std::array<std::shared_ptr<Field<GridDataType, T>>, 3> &outPsi3Fourier,
      std::array<std::shared_ptr<Field<GridDataType, T>>, 3> &outVel3Fourier) {

      for (int m = 0; m < 3; ++m) {
        outPsi3Fourier[m] = std::make_shared<Field<GridDataType, T>>(grid, true);
        outVel3Fourier[m] = std::make_shared<Field<GridDataType, T>>(grid, true);
      }

      const int nyquistInt = tools::numerics::fourier::getNyquistModeThatMustBeReal(grid);
      const T kMin = grid.getFourierKmin();
      const bool use3a = ((termMask & 1) != 0) && (pR3a != nullptr);
      const bool use3b = ((termMask & 2) != 0) && (pR3b != nullptr);
      const bool use3c = ((termMask & 4) != 0) && (pR3c[0] != nullptr);

      // Use outPsi3Fourier[0] to drive the parallel iteration over independent Fourier modes
      outPsi3Fourier[0]->forEachFourierCellInt(
        [&](std::complex<T> /*unused*/, int ikx, int iky, int ikz) -> std::complex<T> {
          if (ikx == 0 && iky == 0 && ikz == 0) {
            outPsi3Fourier[1]->setFourierCoefficient(0, 0, 0, std::complex<T>(0, 0));
            outPsi3Fourier[2]->setFourierCoefficient(0, 0, 0, std::complex<T>(0, 0));
            for (int m = 0; m < 3; ++m) {
              outVel3Fourier[m]->setFourierCoefficient(0, 0, 0, std::complex<T>(0, 0));
            }
            return std::complex<T>(0, 0);
          }

          const T kx = static_cast<T>(ikx) * kMin;
          const T ky = static_cast<T>(iky) * kMin;
          const T kz = static_cast<T>(ikz) * kMin;
          const T k2 = kx * kx + ky * ky + kz * kz;
          const T invK2 = T(1) / k2;

          const T kd[3] = {
            (ikx == nyquistInt) ? T(0) : kx,
            (iky == nyquistInt) ? T(0) : ky,
            (ikz == nyquistInt) ? T(0) : kz
          };

          std::complex<T> phiScalPos(0, 0);
          std::complex<T> phiScalVel(0, 0);

          if (use3a) {
            const std::complex<T> chi3a = (-growth.g3a * invK2) * pR3a->getFourierCoefficient(ikx, iky, ikz);
            phiScalPos += chi3a;
            phiScalVel += growth.vfac3a * chi3a;
          }
          if (use3b) {
            const std::complex<T> chi3b = (-growth.g3b * invK2) * pR3b->getFourierCoefficient(ikx, iky, ikz);
            phiScalPos += chi3b;
            phiScalVel += growth.vfac3b * chi3b;
          }

          std::complex<T> chiA[3] = {{0, 0}, {0, 0}, {0, 0}};
          if (use3c) {
            for (int m = 0; m < 3; ++m) {
              chiA[m] = (-growth.g3c * invK2) * pR3c[m]->getFourierCoefficient(ikx, iky, ikz);
            }
          }

          std::complex<T> dPsi[3];
          std::complex<T> dVel[3];
          const std::complex<T> iUnit(0, 1);

          for (int i = 0; i < 3; ++i) {
            const int j = (i + 1) % 3;
            const int k = (i + 2) % 3;
            const std::complex<T> gradPos = (iUnit * kd[i]) * phiScalPos;
            const std::complex<T> gradVel = (iUnit * kd[i]) * phiScalVel;
            const std::complex<T> curlA = (iUnit * kd[j]) * chiA[k] - (iUnit * kd[k]) * chiA[j];

            dPsi[i] = gradPos + curlA;
            dVel[i] = gradVel + growth.vfac3c * curlA;
          }

          outPsi3Fourier[1]->setFourierCoefficient(ikx, iky, ikz, dPsi[1]);
          outPsi3Fourier[2]->setFourierCoefficient(ikx, iky, ikz, dPsi[2]);
          for (int m = 0; m < 3; ++m) {
            outVel3Fourier[m]->setFourierCoefficient(ikx, iky, ikz, dVel[m]);
          }
          return dPsi[0];
        });
    }

  } // namespace lpt
} // namespace fields

#endif // IC_SIMULATION_FIELD_CONVOLUTION_HPP
