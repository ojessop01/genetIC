#ifndef IC_FINITETEMPERATURE_HPP
#define IC_FINITETEMPERATURE_HPP

/*!
 * \file finitetemperature.hpp
 * \brief First-order finite-temperature baryon-CDM linear solve, from CAMB inputs.
 *
 * The gas temperature is evolved as a perturbation of its own instead of being tied to the gas density by a sound
 * speed. From the baryon drag epoch (z_drag ~ 1060) to the IC redshift, for each k, the linear system in x = ln a
 *
 *    d delta_c/dx = -u_c
 *    d u_c/dx     = -(2 + dlnH/dx) u_c - om (f_c delta_c + f_b delta_b)
 *    d delta_b/dx = -u_b
 *    d u_b/dx     = -(2 + dlnH/dx + drag) u_b - om (f_c delta_c + f_b delta_b)
 *                   + (k/aH)^2 w_b (delta_b + delta_T + w_chi delta_chi) + drag u_gamma
 *    d delta_T/dx = -(gamma - 1) u_b - (G_C/H)(T_g/T_b) delta_T + m45 delta_chi
 *                   - (G_C/H)[(1 - T_g/T_b) - T_g/(4 T_b)] delta_gamma
 *    d delta_chi/dx = -(rec/H) (delta_b + dln alpha_B/dln T delta_T + delta_chi)
 *
 * is integrated (u = theta/(aH); om = 3/2 Omega_cb H0^2/(a^3 H^2); drag = 4 rho_g/(3 rho_b) a n_e sigma_T/(aH);
 * w_b = k_B T_b/(mu m_H c^2); G_C the Compton heating rate; delta_chi the free-electron fraction perturbation with
 * recombination rate rec = alpha_B x_e n_H). This includes gas pressure from the perturbed temperature, Compton
 * heating and cooling by the CMB (with the CMB photon perturbation as a source), photon drag and perturbed
 * recombination.
 *
 * The same system with a barotropic pressure (k/aH)^2 c_b^2 delta_b and no temperature equation is integrated from
 * the same initial state. The result at the IC redshift is
 *
 *    X(z_start) = X_CAMB(z_start) + [X_finite-T - X_barotropic]
 *
 * so CAMB's own (relativistic, all-species) evolution is kept wherever gas temperature does not matter, and only the
 * temperature physics is added. The equations, initial state and this subtraction are the first-order part of the
 * finite-temperature solver written for monofonIC; here every input comes from CAMB
 * (tools/camb_finite_temperature.py), and no other code is needed.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "src/tools/logging.hpp"

namespace cosmology {

  /*! \struct FiniteTemperatureTable
   * \brief Result of the finite-temperature solve at the IC redshift, relative to CAMB's CDM density at each k.
   *
   *    ratioBc    = (delta_b - delta_c) / delta_c                (full finite-temperature value; dimensionless)
   *    ratioTheta = theta_bc / delta_c                           (full value; h km/s/Mpc, k in h/Mpc, theta = div v)
   *    corrBc     = [finite-T - barotropic] change of delta_bc, / delta_c
   *    corrTheta  = [finite-T - barotropic] change of theta_bc, / delta_c   (h km/s/Mpc)
   *    ratioT     = delta_T / delta_c                            (dimensionless)
   *
   * genetIC applies corrBc and corrTheta to CAMB's own delta_bc and theta_bc, so the large scales are CAMB's exactly.
   */
  struct FiniteTemperatureTable {
    std::string filename;
    std::vector<double> k, ratioBc, ratioTheta, corrBc, corrTheta, ratioT; //!< k in h/Mpc (isotropic / mu = 0 slice)
    double aStart = 0;              //!< scale factor of the result
    double meanTemperature = 0;     //!< mean gas temperature at aStart, K
    double meanMolecularWeight = 0; //!< mean molecular weight at aStart (units of m_H)

    // Coherent baryon-CDM patch streaming (V_bc != 0): tables indexed [ik * mu.size() + imu] for mu in [0, 1].
    // Values for mu < 0 follow by Hermitian symmetry Y(k, -mu) = conj(Y(k, +mu)).
    bool hasStreaming = false;
    double vbcStartKms = 0.0;                       //!< coherent patch |V_bc(z_start)|, peculiar km/s
    double vbcDragKms = 0.0;                        //!< coherent patch |V_bc(z_drag)|, peculiar km/s
    std::array<double, 3> direction{1.0, 0.0, 0.0}; //!< unit streaming direction \hat{n}
    std::vector<double> mu;                         //!< direction cosines in [0, 1]
    std::vector<std::complex<double>> corrBcComplex;     //!< [FT(k,mu) - baro(k,0)] delta_bc / dc_CAMB(k,0)
    std::vector<std::complex<double>> corrThetaComplex;  //!< [FT(k,mu) - baro(k,0)] theta_bc / dc_CAMB(k,0) [h km/s/Mpc]
    std::vector<std::complex<double>> ratioTComplex;     //!< delta_T(k,mu) / dc_FT(k, mu=0)
    std::vector<std::complex<double>> ratioBcComplex;    //!< full (delta_b - delta_c)(k,mu) / dc_FT(k, mu=0)
    std::vector<std::complex<double>> ratioThetaComplex; //!< full theta_bc(k,mu) / dc_FT(k, mu=0) [h km/s/Mpc]
    std::vector<std::complex<double>> ratioMatterComplex;      //!< R_m(k,mu) = delta_m^FT(k,mu) / delta_m^FT(k,0)
    std::vector<std::complex<double>> ratioThetaMatterComplex; //!< R_theta_m(k,mu) = theta_m^FT(k,mu) / theta_m^FT(k,0)
  };

  namespace finitetemperature {

    constexpr double C_KMS = 299792.458;
    constexpr double C_MS = 299792458.0;
    constexpr double MPC_M = 3.085677581282e22;
    constexpr double KB_SI = 1.380649e-23;
    constexpr double SIGMA_T_SI = 6.6524587321e-29;
    constexpr double ARAD_SI = 4.0 * 5.670374419e-8 / C_MS;
    constexpr double ME_SI = 9.1093837015e-31;
    constexpr double MH_SI = 1.6735575e-27;
    constexpr double G_SI = 6.67430e-11;
    constexpr double NOT4 = 3.9715; //!< m_He / m_H

    //! Natural cubic spline on increasing x, with first derivative (O(1) lookup when grid is uniform)
    class Spline {
      std::vector<double> x_, y_, y2_;
      bool uniform_ = false;
      double invDx_ = 0.0;
    public:
      Spline() = default;

      Spline(const std::vector<double> &x, const std::vector<double> &y) : x_(x), y_(y), y2_(x.size(), 0.0) {
        const size_t n = x.size();
        if (n < 3 || y.size() != n)
          throw std::runtime_error("finite_temperature: spline needs at least 3 matching points");
        const double dx0 = (x.back() - x.front()) / double(n - 1);
        if (dx0 > 0.0) {
          uniform_ = true;
          for (size_t i = 1; i < n; ++i)
            if (std::abs((x[i] - x[i - 1]) - dx0) > 1e-12 * dx0) { uniform_ = false; break; }
          if (uniform_) invDx_ = 1.0 / dx0;
        }
        std::vector<double> u(n, 0.0);
        for (size_t i = 1; i + 1 < n; ++i) {
          const double sig = (x[i] - x[i - 1]) / (x[i + 1] - x[i - 1]);
          const double p = sig * y2_[i - 1] + 2.0;
          y2_[i] = (sig - 1.0) / p;
          const double d = (y[i + 1] - y[i]) / (x[i + 1] - x[i]) - (y[i] - y[i - 1]) / (x[i] - x[i - 1]);
          u[i] = (6.0 * d / (x[i + 1] - x[i - 1]) - sig * u[i - 1]) / p;
        }
        for (size_t i = n - 1; i-- > 0;)
          y2_[i] = y2_[i] * y2_[i + 1] + u[i];
      }

      double eval(double x, double *derivative = nullptr) const {
        size_t lo = 0, hi = x_.size() - 1;
        if (x <= x_.front()) hi = 1;
        else if (x >= x_.back()) lo = x_.size() - 2;
        else if (uniform_) {
          lo = std::min<size_t>(size_t((x - x_.front()) * invDx_), x_.size() - 2);
          while (lo + 1 < x_.size() - 1 && x_[lo + 1] <= x) ++lo;
          while (lo > 0 && x_[lo] > x) --lo;
          hi = lo + 1;
        } else
          while (hi - lo > 1) {
            const size_t mid = (lo + hi) / 2;
            (x_[mid] > x ? hi : lo) = mid;
          }
        if (hi != lo + 1) hi = lo + 1;
        const double h = x_[hi] - x_[lo];
        const double a = (x_[hi] - x) / h, b = (x - x_[lo]) / h;
        if (derivative)
          *derivative = (y_[hi] - y_[lo]) / h - (3 * a * a - 1) / 6.0 * h * y2_[lo] + (3 * b * b - 1) / 6.0 * h * y2_[hi];
        return a * y_[lo] + b * y_[hi] + ((a * a * a - a) * y2_[lo] + (b * b * b - b) * y2_[hi]) * h * h / 6.0;
      }
    };

    //! Gaussian elimination with partial pivoting for a small dense system A z = b (A and b overwritten)
    template<size_t N, typename Scalar = double>
    void solveLinear(std::array<std::array<Scalar, N>, N> &A, std::array<Scalar, N> &b) {
      for (size_t c = 0; c < N; ++c) {
        size_t p = c;
        for (size_t r = c + 1; r < N; ++r)
          if (std::abs(A[r][c]) > std::abs(A[p][c])) p = r;
        std::swap(A[c], A[p]);
        std::swap(b[c], b[p]);
        for (size_t r = c + 1; r < N; ++r) {
          const Scalar f = A[r][c] / A[c][c];
          if (f == Scalar(0.0)) continue;
          for (size_t j = c; j < N; ++j) A[r][j] -= f * A[c][j];
          b[r] -= f * b[c];
        }
      }
      for (size_t i = N; i-- > 0;) {
        Scalar s = b[i];
        for (size_t j = i + 1; j < N; ++j) s -= A[i][j] * b[j];
        b[i] = s / A[i][i];
      }
    }

    /*! \brief Adaptive, stiffly accurate, L-stable 5-stage SDIRK4(3) (Hairer & Wanner II, Eq. 6.18) for the linear
     *  non-autonomous system dY/dx = A(x) Y + F(x). The Compton coupling makes the temperature equation stiff just
     *  after the drag epoch (G_C/H ~ 10^3).
     */
    template<size_t N, typename Scalar = double, typename MatrixFunc, typename ForcingFunc>
    void integrateSDIRK(double x0, double x1, std::array<Scalar, N> &Y, MatrixFunc &&evalA, ForcingFunc &&evalF,
                        double rtol = 1e-8, double atol = 1e-11) {
      if (x1 <= x0) return;
      constexpr double g = 0.25;
      constexpr double c[5] = {0.25, 0.75, 11.0 / 20.0, 0.5, 1.0};
      constexpr double at[5][5] = {{0.25, 0, 0, 0, 0},
                                   {0.5, 0.25, 0, 0, 0},
                                   {17.0 / 50.0, -1.0 / 25.0, 0.25, 0, 0},
                                   {371.0 / 1360.0, -137.0 / 2720.0, 15.0 / 544.0, 0.25, 0},
                                   {25.0 / 24.0, -49.0 / 48.0, 125.0 / 16.0, -85.0 / 12.0, 0.25}};
      constexpr double bErr[5] = {25.0 / 24.0 - 59.0 / 48.0, -49.0 / 48.0 + 17.0 / 96.0, 125.0 / 16.0 - 225.0 / 32.0,
                                  0.0, 0.25};
      double x = x0;
      double h = std::min(5e-4, 0.05 * (x1 - x0));
      const double hMin = 1e-12 * (x1 - x0);
      std::array<std::array<Scalar, N>, 5> K{};
      std::array<Scalar, N> Ynew{};
      size_t nSteps = 0;
      while (x < x1 - 1e-15) {
        if (++nSteps > 1000000)
          throw std::runtime_error("finite_temperature: ODE integration did not converge");
        if (x + h > x1) h = x1 - x;
        for (int s = 0; s < 5; ++s) {
          const double xs = x + c[s] * h;
          const auto A = evalA(xs);
          const auto F = evalF(xs);
          std::array<Scalar, N> rhsY = Y;
          for (int j = 0; j < s; ++j)
            for (size_t r = 0; r < N; ++r) rhsY[r] += (h * at[s][j]) * K[j][r];
          // (I - h g A) K_s = A rhsY + F
          std::array<Scalar, N> b = F;
          std::array<std::array<Scalar, N>, N> M{};
          for (size_t r = 0; r < N; ++r) {
            for (size_t q = 0; q < N; ++q) {
              b[r] += A[r][q] * rhsY[q];
              M[r][q] = (-h * g) * A[r][q];
            }
            M[r][r] += 1.0;
          }
          solveLinear<N, Scalar>(M, b);
          K[s] = b;
          if (s == 4)
            for (size_t r = 0; r < N; ++r) Ynew[r] = rhsY[r] + (h * g) * K[4][r];
        }
        double errSq = 0.0;
        for (size_t r = 0; r < N; ++r) {
          Scalar e = Scalar(0.0);
          for (int s = 0; s < 5; ++s) e += (h * bErr[s]) * K[s][r];
          const double sc = atol + rtol * std::max(std::abs(Y[r]), std::abs(Ynew[r]));
          const double er = std::abs(e) / sc;
          errSq += er * er;
        }
        const double err = std::sqrt(errSq / double(N));
        if (err <= 1.0 || h <= hMin) {
          x += h;
          Y = Ynew;
          h *= (err > 1e-16) ? std::min(4.0, std::max(0.2, 0.9 * std::pow(err, -0.25))) : 4.0;
        } else {
          h = std::max(hMin, h * std::max(0.1, 0.85 * std::pow(err, -0.25)));
        }
      }
    }

    //! Contents of the file written by tools/camb_finite_temperature.py (versions 1 and 2)
    struct CambInput {
      std::string filename;
      int version = 1;
      double h = 0, OmegaB = 0, OmegaC = 0, TCMB = 0, YHe = 0, zDrag = 0, zStart = 0;
      std::vector<double> lnaBg, H, Tb, xe, opacity, cs2b; //!< H and opacity in 1/Mpc, Tb in K, cs2b in c^2
      std::vector<double> lnaT;                           //!< photon sample times
      std::vector<double> vbcRms;                         //!< barotropic sigma_vbc[km/s] on lnaT (version >= 2)
      std::vector<std::array<double, 10>> modes;          //!< k[1/Mpc], dc,uc,db,ub,dg at z_drag, dc,uc,db,ub at z_start
      std::vector<std::vector<double>> dg, ug;            //!< photon delta and u, [mode][time]

      static CambInput read(const std::string &filename) {
        std::ifstream in(filename);
        if (!in)
          throw std::runtime_error("Could not open finite-temperature input " + filename);
        CambInput d;
        d.filename = filename;
        std::string line;
        if (!std::getline(in, line))
          throw std::runtime_error(filename + " is not a genetIC finite-temperature CAMB input (make it with "
                                   "tools/camb_finite_temperature.py)");
        if (line.find("genetIC finite-temperature CAMB input, version 1") != std::string::npos)
          d.version = 1;
        else if (line.find("genetIC finite-temperature CAMB input, version 2") != std::string::npos)
          d.version = 2;
        else
          throw std::runtime_error(filename + " is not a genetIC finite-temperature CAMB input (make it with "
                                   "tools/camb_finite_temperature.py)");
        auto nextData = [&](std::string &out) {
          while (std::getline(in, out))
            if (!out.empty() && out[0] != '#') return true;
          return false;
        };
        auto header = [&](const std::string &l, const std::string &key, double &value) {
          const std::string tag = "# " + key + " = ";
          if (l.rfind(tag, 0) == 0) value = std::stod(l.substr(tag.size()));
        };
        std::streampos pos = in.tellg();
        while (std::getline(in, line) && !line.empty() && line[0] == '#') {
          header(line, "h", d.h);
          header(line, "Omega_b", d.OmegaB);
          header(line, "Omega_c", d.OmegaC);
          header(line, "T_cmb", d.TCMB);
          header(line, "YHe", d.YHe);
          header(line, "z_drag", d.zDrag);
          header(line, "z_start", d.zStart);
          pos = in.tellg();
        }
        in.seekg(pos);
        if (!(d.h > 0 && d.OmegaB > 0 && d.OmegaC > 0 && d.TCMB > 0 && d.zDrag > d.zStart && d.zStart >= 0))
          throw std::runtime_error(filename + ": incomplete or inconsistent header");

        std::string tag;
        size_t n = 0;
        if (!nextData(line) || !(std::istringstream(line) >> tag >> n) || tag != "background")
          throw std::runtime_error(filename + ": background section missing");
        for (size_t i = 0; i < n; ++i) {
          if (!nextData(line)) throw std::runtime_error(filename + ": background section truncated");
          std::istringstream r(line);
          double v[6];
          for (double &x : v)
            if (!(r >> x)) throw std::runtime_error(filename + ": bad background row");
          d.lnaBg.push_back(v[0]); d.H.push_back(v[1]); d.Tb.push_back(v[2]);
          d.xe.push_back(v[3]); d.opacity.push_back(v[4]); d.cs2b.push_back(v[5]);
        }
        if (!nextData(line) || !(std::istringstream(line) >> tag >> n) || tag != "times")
          throw std::runtime_error(filename + ": times section missing");
        if (!nextData(line)) throw std::runtime_error(filename + ": times truncated");
        {
          std::istringstream r(line);
          double v;
          while (r >> v) d.lnaT.push_back(v);
          if (d.lnaT.size() != n) throw std::runtime_error(filename + ": wrong number of times");
        }
        if (d.version >= 2) {
          if (!nextData(line) || !(std::istringstream(line) >> tag >> n) || tag != "vbc_rms" || n != d.lnaT.size())
            throw std::runtime_error(filename + ": vbc_rms section missing or wrong length");
          if (!nextData(line)) throw std::runtime_error(filename + ": vbc_rms truncated");
          std::istringstream r(line);
          double v;
          while (r >> v) d.vbcRms.push_back(v);
          if (d.vbcRms.size() != d.lnaT.size()) throw std::runtime_error(filename + ": wrong number of vbc_rms values");
        }
        if (!nextData(line) || !(std::istringstream(line) >> tag >> n) || tag != "modes")
          throw std::runtime_error(filename + ": modes section missing");
        for (size_t i = 0; i < n; ++i) {
          if (!nextData(line)) throw std::runtime_error(filename + ": modes truncated");
          std::istringstream r(line);
          std::array<double, 10> v{};
          for (double &x : v)
            if (!(r >> x)) throw std::runtime_error(filename + ": bad mode row");
          d.modes.push_back(v);
        }
        if (!nextData(line) || line.rfind("photons", 0) != 0)
          throw std::runtime_error(filename + ": photons section missing");
        for (size_t i = 0; i < n; ++i) {
          for (auto *dest : {&d.dg, &d.ug}) {
            if (!nextData(line)) throw std::runtime_error(filename + ": photons truncated");
            std::istringstream r(line);
            std::vector<double> row;
            double v;
            while (r >> v) row.push_back(v);
            if (row.size() != d.lnaT.size()) throw std::runtime_error(filename + ": bad photon row");
            dest->push_back(row);
          }
        }
        return d;
      }
    };

    /*! \brief Solve the first-order finite-temperature system for every k of a CAMB input.
     *  \param gamma adiabatic index of the gas
     */
    inline FiniteTemperatureTable solve(const CambInput &in, double gamma = 5.0 / 3.0) {
      const double h = in.h, Ob = in.OmegaB, Oc = in.OmegaC, Ocb = Ob + Oc;
      const double fb = Ob / Ocb, fc = Oc / Ocb;
      const double fHe = in.YHe / (4.0 * (1.0 - in.YHe));
      const double H0 = 100.0 * h / C_KMS; // 1/Mpc
      const double rhoCrit = 3.0 * std::pow(100e3 * h / MPC_M, 2) / (8.0 * M_PI * G_SI);
      const double nH0 = (1.0 - in.YHe) * Ob * rhoCrit / MH_SI;
      const double OmegaGamma = 2.4728e-5 * std::pow(in.TCMB / 2.7255, 4) / (h * h);
      const double gm1 = gamma - 1.0;
      const double lnaD = -std::log1p(in.zDrag), lnaS = -std::log1p(in.zStart);

      const Spline sH(in.lnaBg, in.H), sTb(in.lnaBg, in.Tb), sXe(in.lnaBg, in.xe), sOp(in.lnaBg, in.opacity),
        sCb(in.lnaBg, in.cs2b);

      // background coefficients, tabulated finely on [lnaD, lnaS] so the ODE stages only interpolate
      enum { iCH, iOM, iDAMP, iDRAG, iWB, iCB2, iGCT, iFDG, iM45, iREC, iRECA, iWCHI, nQ };
      auto coefficients = [&](double x) {
        std::array<double, nQ> q{};
        const double a = std::exp(x);
        double dH;
        const double H = sH.eval(x, &dH);
        const double Tb = sTb.eval(x), xe = sXe.eval(x), Tg = in.TCMB / a;
        const double gCH = (8.0 * SIGMA_T_SI * ARAD_SI * std::pow(Tg, 4) * xe /
                            (3.0 * (1.0 + fHe + xe) * ME_SI * C_MS)) / C_MS * MPC_M / H;
        const double t4 = Tb * 1e-4, t053 = std::pow(t4, 0.53);
        const double alphaB = 1.14 * 4.309e-19 * std::pow(t4, -0.6166) / (1.0 + 0.6703 * t053);
        const double dlnAlpha = (-0.6166 + 0.6703 * t053 * (-0.6166 - 0.53)) / (1.0 + 0.6703 * t053);
        const double recH = (alphaB * xe * nH0 / (a * a * a) / C_MS * MPC_M) / H;
        q[iCH] = 1.0 / (a * H);
        q[iOM] = 1.5 * Ocb * H0 * H0 / (a * a * a * H * H);
        q[iDAMP] = 2.0 + dH / H;
        q[iDRAG] = 4.0 * OmegaGamma / (3.0 * Ob * a) * sOp.eval(x) / (a * H);
        q[iWB] = KB_SI / (MH_SI * C_MS * C_MS) * (1.0 + (1.0 / NOT4 - 1.0) * in.YHe + xe * (1.0 - in.YHe)) * Tb;
        q[iCB2] = sCb.eval(x);
        q[iGCT] = gCH * Tg / Tb;
        q[iFDG] = -gCH * ((1.0 - Tg / Tb) - 0.25 * Tg / Tb);
        q[iM45] = -gCH * (1.0 - Tg / Tb) * (1.0 + fHe) / (1.0 + fHe + xe);
        q[iREC] = recH;
        q[iRECA] = recH * dlnAlpha;
        q[iWCHI] = xe / (1.0 + fHe + xe);
        return q;
      };
      const size_t nTab = 4097;
      const double x0 = lnaD - 0.01, x1 = lnaS + 0.01;
      std::vector<double> xTab(nTab);
      std::array<std::vector<double>, nQ> colTab;
      for (auto &col : colTab) col.resize(nTab);
      for (size_t i = 0; i < nTab; ++i) {
        xTab[i] = x0 + (x1 - x0) * double(i) / double(nTab - 1);
        const auto q = coefficients(xTab[i]);
        for (size_t j = 0; j < nQ; ++j) colTab[j][i] = q[j];
      }
      std::vector<Spline> bg;
      for (size_t j = 0; j < nQ; ++j) bg.emplace_back(xTab, colTab[j]);
      auto background = [&](double x) {
        std::array<double, nQ> q{};
        for (size_t j = 0; j < nQ; ++j) q[j] = bg[j].eval(x);
        return q;
      };

      const double aD = std::exp(lnaD), aS = std::exp(lnaS);
      const double TbD = sTb.eval(lnaD), TgD = in.TCMB / aD;
      const auto qD = coefficients(lnaD);
      const double gCHD = qD[iGCT] * TbD / TgD;
      const double calHS = aS * sH.eval(lnaS); // 1/Mpc

      const size_t nk = in.modes.size();
      FiniteTemperatureTable out;
      out.filename = in.filename;
      out.k.resize(nk);
      out.ratioBc.resize(nk);
      out.ratioTheta.resize(nk);
      out.ratioT.resize(nk);
      out.corrBc.resize(nk);
      out.corrTheta.resize(nk);
      std::string failure;

#pragma omp parallel for schedule(dynamic, 2)
      for (size_t ik = 0; ik < nk; ++ik) {
        try {
          const auto &m = in.modes[ik];
          const double k = m[0], k2 = k * k;
          const double dc0 = m[1], uc0 = m[2], db0 = m[3], ub0 = m[4], dg0 = m[5];
          const Spline sDg(in.lnaT, in.dg[ik]), sUg(in.lnaT, in.ug[ik]);

          // barotropic reference: CAMB-like pressure c_b^2 delta_b, no temperature equation
          std::array<double, 4> Yb{dc0, uc0, db0, ub0};
          integrateSDIRK<4>(lnaD, lnaS, Yb,
                            [&](double x) {
                              const auto q = background(x);
                              const double kk = k2 * q[iCH] * q[iCH];
                              std::array<std::array<double, 4>, 4> A{};
                              A[0][1] = -1.0;
                              A[1][0] = -q[iOM] * fc; A[1][1] = -q[iDAMP]; A[1][2] = -q[iOM] * fb;
                              A[2][3] = -1.0;
                              A[3][0] = -q[iOM] * fc; A[3][2] = -q[iOM] * fb + kk * q[iCB2];
                              A[3][3] = -(q[iDAMP] + q[iDRAG]);
                              return A;
                            },
                            [&](double x) {
                              std::array<double, 4> F{};
                              F[3] = background(x)[iDRAG] * sUg.eval(x);
                              return F;
                            });

          // finite temperature: delta_T starts on the Compton attractor, delta_chi = 0
          const double dT0 = 0.25 * dg0 + (1.0 - TbD / TgD) * dg0 - gm1 * ub0 / (gCHD * (TgD / TbD));
          std::array<double, 6> Y{dc0, uc0, db0, ub0, dT0, 0.0};
          integrateSDIRK<6>(lnaD, lnaS, Y,
                            [&](double x) {
                              const auto q = background(x);
                              const double kk = k2 * q[iCH] * q[iCH];
                              std::array<std::array<double, 6>, 6> A{};
                              A[0][1] = -1.0;
                              A[1][0] = -q[iOM] * fc; A[1][1] = -q[iDAMP]; A[1][2] = -q[iOM] * fb;
                              A[2][3] = -1.0;
                              A[3][0] = -q[iOM] * fc; A[3][2] = -q[iOM] * fb + kk * q[iWB];
                              A[3][3] = -(q[iDAMP] + q[iDRAG]);
                              A[3][4] = kk * q[iWB]; A[3][5] = kk * q[iWB] * q[iWCHI];
                              A[4][3] = -gm1; A[4][4] = -q[iGCT]; A[4][5] = q[iM45];
                              A[5][2] = -q[iREC]; A[5][4] = -q[iRECA]; A[5][5] = -q[iREC];
                              return A;
                            },
                            [&](double x) {
                              const auto q = background(x);
                              std::array<double, 6> F{};
                              F[3] = q[iDRAG] * sUg.eval(x);
                              F[4] = q[iFDG] * sDg.eval(x);
                              return F;
                            });

          // CAMB at z_start plus the temperature correction
          const double dc = m[6] + (Y[0] - Yb[0]);
          const double uc = m[7] + (Y[1] - Yb[1]);
          const double db = m[8] + (Y[2] - Yb[2]);
          const double ub = m[9] + (Y[3] - Yb[3]);
          if (!(std::isfinite(dc) && std::isfinite(Y[4]) && dc != 0.0))
            throw std::runtime_error("non-finite result at k = " + std::to_string(k) + "/Mpc");
          out.k[ik] = k / h;
          out.ratioBc[ik] = (db - dc) / dc;
          out.ratioTheta[ik] = (ub - uc) * calHS * C_KMS / h / dc; // theta = u aH, in h km/s/Mpc
          out.ratioT[ik] = Y[4] / dc;
          out.corrBc[ik] = ((Y[2] - Yb[2]) - (Y[0] - Yb[0])) / m[6];
          out.corrTheta[ik] = ((Y[3] - Yb[3]) - (Y[1] - Yb[1])) * calHS * C_KMS / h / m[6];
        } catch (const std::exception &e) {
#pragma omp critical
          failure = e.what();
        }
      }
      if (!failure.empty())
        throw std::runtime_error("finite_temperature solve failed: " + failure);

      const double xeS = sXe.eval(lnaS);
      out.aStart = aS;
      out.meanTemperature = sTb.eval(lnaS);
      out.meanMolecularWeight = (1.0 + 4.0 * fHe) / (1.0 + fHe + xeS);
      return out;
    }

    /*! \brief Solve the first-order finite-temperature system with a coherent patch baryon-CDM streaming wind V_bc(a).
     *
     *  When vbcStartKms == 0, delegates directly to the real-only solve() so non-streaming results remain fast and
     *  bit-identical. For vbcStartKms > 0, integrates on (k, mu in [0, 1]) in the centre-of-mass frame where
     *  V_c(a) = -f_b V_bc(a) and V_b(a) = +f_c V_bc(a), anchored at z_start with the CAMB barotropic time shape
     *  sigma_vbc(a) / sigma_vbc(a_start). Negative mu follows from Y(k, -mu) = conj(Y(k, +mu)).
     */
    inline FiniteTemperatureTable solveStreaming(const CambInput &in, double vbcStartKms,
                                                 std::array<double, 3> direction, double kMaxGrid_hMpc,
                                                 double gamma = 5.0 / 3.0) {
      if (!(vbcStartKms >= 0.0 && std::isfinite(vbcStartKms)))
        throw std::runtime_error("coherent streaming velocity magnitude at z_start must be finite and non-negative");
      const double dirNorm = std::sqrt(direction[0] * direction[0] + direction[1] * direction[1] +
                                       direction[2] * direction[2]);
      if (!(dirNorm > 0.0 && std::isfinite(dirNorm)))
        throw std::runtime_error("coherent streaming direction vector must be non-zero");
      for (double &c : direction) c /= dirNorm;

      if (vbcStartKms == 0.0) {
        auto out = solve(in, gamma);
        out.direction = direction;
        return out;
      }

      if (in.version < 2 || in.vbcRms.size() != in.lnaT.size() || in.vbcRms.empty() || !(in.vbcRms.back() > 0.0))
        throw std::runtime_error("coherent streaming needs a version-2 finite-temperature CAMB input with vbc_rms "
                                 "(re-run tools/camb_finite_temperature.py)");

      const double h = in.h, Ob = in.OmegaB, Oc = in.OmegaC, Ocb = Ob + Oc;
      const double fb = Ob / Ocb, fc = Oc / Ocb;
      const double fHe = in.YHe / (4.0 * (1.0 - in.YHe));
      const double H0 = 100.0 * h / C_KMS; // 1/Mpc
      const double rhoCrit = 3.0 * std::pow(100e3 * h / MPC_M, 2) / (8.0 * M_PI * G_SI);
      const double nH0 = (1.0 - in.YHe) * Ob * rhoCrit / MH_SI;
      const double OmegaGamma = 2.4728e-5 * std::pow(in.TCMB / 2.7255, 4) / (h * h);
      const double gm1 = gamma - 1.0;
      const double lnaD = -std::log1p(in.zDrag), lnaS = -std::log1p(in.zStart);

      std::vector<double> vShapeVec(in.vbcRms.size());
      for (size_t i = 0; i < in.vbcRms.size(); ++i)
        vShapeVec[i] = in.vbcRms[i] / in.vbcRms.back();
      const Spline sVshape(in.lnaT, vShapeVec);

      const Spline sH(in.lnaBg, in.H), sTb(in.lnaBg, in.Tb), sXe(in.lnaBg, in.xe), sOp(in.lnaBg, in.opacity),
        sCb(in.lnaBg, in.cs2b);

      enum { iCH, iOM, iDAMP, iDRAG, iWB, iCB2, iGCT, iFDG, iM45, iREC, iRECA, iWCHI, iVBC, nQ };
      auto coefficients = [&](double x) {
        std::array<double, nQ> q{};
        const double a = std::exp(x);
        double dH;
        const double H = sH.eval(x, &dH);
        const double Tb = sTb.eval(x), xe = sXe.eval(x), Tg = in.TCMB / a;
        const double gCH = (8.0 * SIGMA_T_SI * ARAD_SI * std::pow(Tg, 4) * xe /
                            (3.0 * (1.0 + fHe + xe) * ME_SI * C_MS)) / C_MS * MPC_M / H;
        const double t4 = Tb * 1e-4, t053 = std::pow(t4, 0.53);
        const double alphaB = 1.14 * 4.309e-19 * std::pow(t4, -0.6166) / (1.0 + 0.6703 * t053);
        const double dlnAlpha = (-0.6166 + 0.6703 * t053 * (-0.6166 - 0.53)) / (1.0 + 0.6703 * t053);
        const double recH = (alphaB * xe * nH0 / (a * a * a) / C_MS * MPC_M) / H;
        const double xClamped = std::clamp(x, in.lnaT.front(), in.lnaT.back());
        const double vbcOverC = (vbcStartKms / C_KMS) * sVshape.eval(xClamped);
        q[iCH] = 1.0 / (a * H);
        q[iOM] = 1.5 * Ocb * H0 * H0 / (a * a * a * H * H);
        q[iDAMP] = 2.0 + dH / H;
        q[iDRAG] = 4.0 * OmegaGamma / (3.0 * Ob * a) * sOp.eval(x) / (a * H);
        q[iWB] = KB_SI / (MH_SI * C_MS * C_MS) * (1.0 + (1.0 / NOT4 - 1.0) * in.YHe + xe * (1.0 - in.YHe)) * Tb;
        q[iCB2] = sCb.eval(x);
        q[iGCT] = gCH * Tg / Tb;
        q[iFDG] = -gCH * ((1.0 - Tg / Tb) - 0.25 * Tg / Tb);
        q[iM45] = -gCH * (1.0 - Tg / Tb) * (1.0 + fHe) / (1.0 + fHe + xe);
        q[iREC] = recH;
        q[iRECA] = recH * dlnAlpha;
        q[iWCHI] = xe / (1.0 + fHe + xe);
        q[iVBC] = vbcOverC / (a * H); // Mpc
        return q;
      };
      const size_t nTab = 4097;
      const double x0 = lnaD - 0.01, x1 = lnaS + 0.01;
      std::vector<double> xTab(nTab);
      std::array<std::vector<double>, nQ> colTab;
      for (auto &col : colTab) col.resize(nTab);
      for (size_t i = 0; i < nTab; ++i) {
        xTab[i] = x0 + (x1 - x0) * double(i) / double(nTab - 1);
        const auto q = coefficients(xTab[i]);
        for (size_t j = 0; j < nQ; ++j) colTab[j][i] = q[j];
      }
      std::vector<Spline> bg;
      for (size_t j = 0; j < nQ; ++j) bg.emplace_back(xTab, colTab[j]);
      auto background = [&](double x) {
        std::array<double, nQ> q{};
        for (size_t j = 0; j < nQ; ++j) q[j] = bg[j].eval(x);
        return q;
      };

      // Integrated comoving streaming displacement Int (V_bc/c)/(aH) d ln a [Mpc], used to choose nMu so the
      // maximum Nyquist streaming phase step across mu in [0, 1] is well resolved (<= 0.10 rad).
      double dxStreamMpc = 0.0;
      {
        const int nQuad = 1024;
        const double hx = (lnaS - lnaD) / nQuad;
        for (int i = 0; i <= nQuad; ++i) {
          const double xx = lnaD + i * hx;
          const double w = (i == 0 || i == nQuad) ? 0.5 : 1.0;
          dxStreamMpc += w * bg[iVBC].eval(xx);
        }
        dxStreamMpc *= hx;
      }
      const double kTableMaxMpc = in.modes.empty() ? 0.0 : in.modes.back()[0];
      const double kActiveMax_hMpc = (kMaxGrid_hMpc > 0.0) ? std::max(1.5 * kMaxGrid_hMpc, 50.0) : (kTableMaxMpc / h);
      const double kRefMpc = std::min(kTableMaxMpc, kActiveMax_hMpc * h);
      const double maxPhase = std::abs(kRefMpc * dxStreamMpc);
      const size_t nMu = std::clamp<size_t>(size_t(std::ceil(maxPhase / 0.10)) + 1, 33, 513);

      const double aD = std::exp(lnaD), aS = std::exp(lnaS);
      const double TbD = sTb.eval(lnaD), TgD = in.TCMB / aD;
      const auto qD = coefficients(lnaD);
      const double gCHD = qD[iGCT] * TbD / TgD;
      const double calHS = aS * sH.eval(lnaS); // 1/Mpc

      const size_t nk = in.modes.size();
      FiniteTemperatureTable out;
      out.filename = in.filename;
      out.hasStreaming = true;
      out.vbcStartKms = vbcStartKms;
      out.vbcDragKms = vbcStartKms * vShapeVec.front();
      out.direction = direction;
      out.mu.resize(nMu);
      for (size_t imu = 0; imu < nMu; ++imu)
        out.mu[imu] = double(imu) / double(nMu - 1);

      out.k.resize(nk);
      out.ratioBc.resize(nk);
      out.ratioTheta.resize(nk);
      out.ratioT.resize(nk);
      out.corrBc.resize(nk);
      out.corrTheta.resize(nk);
      out.corrBcComplex.resize(nk * nMu);
      out.corrThetaComplex.resize(nk * nMu);
      out.ratioTComplex.resize(nk * nMu);
      out.ratioBcComplex.resize(nk * nMu);
      out.ratioThetaComplex.resize(nk * nMu);
      out.ratioMatterComplex.resize(nk * nMu);
      out.ratioThetaMatterComplex.resize(nk * nMu);

      std::vector<std::array<double, 4>> YbAll(nk);
      std::vector<double> dc0All(nk, 0.0), dm0All(nk, 0.0), um0All(nk, 0.0);
      std::vector<Spline> sDgAll(nk), sUgAll(nk);
      std::string failure;

      // Step 1: V_bc = 0 barotropic reference and exact real mu = 0 finite-temperature slice for every k
#pragma omp parallel for schedule(dynamic, 2)
      for (size_t ik = 0; ik < nk; ++ik) {
        try {
          const auto &m = in.modes[ik];
          const double k = m[0], k2 = k * k;
          const double dc0 = m[1], uc0 = m[2], db0 = m[3], ub0 = m[4], dg0 = m[5];
          sDgAll[ik] = Spline(in.lnaT, in.dg[ik]);
          sUgAll[ik] = Spline(in.lnaT, in.ug[ik]);
          const Spline &sDg = sDgAll[ik], &sUg = sUgAll[ik];

          std::array<double, 4> Yb{dc0, uc0, db0, ub0};
          integrateSDIRK<4>(lnaD, lnaS, Yb,
                            [&](double x) {
                              const auto q = background(x);
                              const double kk = k2 * q[iCH] * q[iCH];
                              std::array<std::array<double, 4>, 4> A{};
                              A[0][1] = -1.0;
                              A[1][0] = -q[iOM] * fc; A[1][1] = -q[iDAMP]; A[1][2] = -q[iOM] * fb;
                              A[2][3] = -1.0;
                              A[3][0] = -q[iOM] * fc; A[3][2] = -q[iOM] * fb + kk * q[iCB2];
                              A[3][3] = -(q[iDAMP] + q[iDRAG]);
                              return A;
                            },
                            [&](double x) {
                              std::array<double, 4> F{};
                              F[3] = background(x)[iDRAG] * sUg.eval(x);
                              return F;
                            });
          YbAll[ik] = Yb;

          const double dT0 = 0.25 * dg0 + (1.0 - TbD / TgD) * dg0 - gm1 * ub0 / (gCHD * (TgD / TbD));
          std::array<double, 6> Y{dc0, uc0, db0, ub0, dT0, 0.0};
          integrateSDIRK<6>(lnaD, lnaS, Y,
                            [&](double x) {
                              const auto q = background(x);
                              const double kk = k2 * q[iCH] * q[iCH];
                              std::array<std::array<double, 6>, 6> A{};
                              A[0][1] = -1.0;
                              A[1][0] = -q[iOM] * fc; A[1][1] = -q[iDAMP]; A[1][2] = -q[iOM] * fb;
                              A[2][3] = -1.0;
                              A[3][0] = -q[iOM] * fc; A[3][2] = -q[iOM] * fb + kk * q[iWB];
                              A[3][3] = -(q[iDAMP] + q[iDRAG]);
                              A[3][4] = kk * q[iWB]; A[3][5] = kk * q[iWB] * q[iWCHI];
                              A[4][3] = -gm1; A[4][4] = -q[iGCT]; A[4][5] = q[iM45];
                              A[5][2] = -q[iREC]; A[5][4] = -q[iRECA]; A[5][5] = -q[iREC];
                              return A;
                            },
                            [&](double x) {
                              const auto q = background(x);
                              std::array<double, 6> F{};
                              F[3] = q[iDRAG] * sUg.eval(x);
                              F[4] = q[iFDG] * sDg.eval(x);
                              return F;
                            });

          const double dc = m[6] + (Y[0] - Yb[0]);
          const double uc = m[7] + (Y[1] - Yb[1]);
          const double db = m[8] + (Y[2] - Yb[2]);
          const double ub = m[9] + (Y[3] - Yb[3]);
          const double dm0 = fc * dc + fb * db;
          const double um0 = fc * uc + fb * ub;
          if (!(std::isfinite(dc) && std::isfinite(dm0) && std::isfinite(um0) && std::isfinite(Y[4]) &&
                dc != 0.0 && dm0 != 0.0 && um0 != 0.0))
            throw std::runtime_error("non-finite mu=0 result at k = " + std::to_string(k) + "/Mpc");
          dc0All[ik] = dc;
          dm0All[ik] = dm0;
          um0All[ik] = um0;
          out.k[ik] = k / h;
          out.ratioBc[ik] = (db - dc) / dc;
          out.ratioTheta[ik] = (ub - uc) * calHS * C_KMS / h / dc;
          out.ratioT[ik] = Y[4] / dc;
          out.corrBc[ik] = ((Y[2] - Yb[2]) - (Y[0] - Yb[0])) / m[6];
          out.corrTheta[ik] = ((Y[3] - Yb[3]) - (Y[1] - Yb[1])) * calHS * C_KMS / h / m[6];

          const size_t idx0 = ik * nMu;
          out.corrBcComplex[idx0] = std::complex<double>(out.corrBc[ik], 0.0);
          out.corrThetaComplex[idx0] = std::complex<double>(out.corrTheta[ik], 0.0);
          out.ratioTComplex[idx0] = std::complex<double>(out.ratioT[ik], 0.0);
          out.ratioBcComplex[idx0] = std::complex<double>(out.ratioBc[ik], 0.0);
          out.ratioThetaComplex[idx0] = std::complex<double>(out.ratioTheta[ik], 0.0);
          out.ratioMatterComplex[idx0] = std::complex<double>(1.0, 0.0);
          out.ratioThetaMatterComplex[idx0] = std::complex<double>(1.0, 0.0);
        } catch (const std::exception &e) {
#pragma omp critical
          failure = e.what();
        }
      }
      if (!failure.empty())
        throw std::runtime_error("finite_temperature streaming solve failed: " + failure);

      // Step 2: Complex 6-state integration with advection for mu > 0.
      // Each wavenumber ik chooses an adaptive uniform grid of nMu_k <= nMu cosines on [0, 1] so its streaming phase
      // step is <= 0.10 rad (4-point cubic interpolation onto out.mu then has error < 2e-6). Modes well above the
      // finest simulation grid (k > kActiveMax_hMpc) are never queried at intermediate mu and only solve mu = 1 for
      // the diagnostic output table.
      std::vector<size_t> modeOffset(nk + 1, 0), nMuPerK(nk, 2);
      for (size_t ik = 0; ik < nk; ++ik) {
        const double k = in.modes[ik][0];
        const double kh = k / h;
        if (kh > kActiveMax_hMpc) {
          nMuPerK[ik] = 2; // mu = 0 (already done) and mu = 1
        } else {
          const double phaseK = std::abs(k * dxStreamMpc);
          nMuPerK[ik] = std::clamp<size_t>(size_t(std::ceil(phaseK / 0.10)) + 1, 5, nMu);
        }
        modeOffset[ik + 1] = modeOffset[ik] + (nMuPerK[ik] - 1);
      }
      const size_t totalTasks = modeOffset[nk];
      using C = std::complex<double>;
      std::vector<std::array<C, 7>> taskRes(totalTasks);
      std::vector<std::pair<size_t, size_t>> tasks(totalTasks);
      for (size_t ik = 0; ik < nk; ++ik)
        for (size_t j = 1; j < nMuPerK[ik]; ++j)
          tasks[modeOffset[ik] + (j - 1)] = {ik, j};

#pragma omp parallel for schedule(dynamic, 4)
      for (size_t tIdx = 0; tIdx < totalTasks; ++tIdx) {
        try {
          const size_t ik = tasks[tIdx].first;
          const size_t j = tasks[tIdx].second;
          const auto &m = in.modes[ik];
          const double k = m[0], k2 = k * k;
          const double mu = double(j) / double(nMuPerK[ik] - 1);
          const double dc0 = m[1], uc0 = m[2], db0 = m[3], ub0 = m[4], dg0 = m[5];
          const Spline &sDg = sDgAll[ik], &sUg = sUgAll[ik];
          const auto &Yb = YbAll[ik];
          const double dT0 = 0.25 * dg0 + (1.0 - TbD / TgD) * dg0 - gm1 * ub0 / (gCHD * (TgD / TbD));

          std::array<C, 6> Y{C(dc0, 0.0), C(uc0, 0.0), C(db0, 0.0), C(ub0, 0.0), C(dT0, 0.0), C(0.0, 0.0)};
          integrateSDIRK<6, C>(lnaD, lnaS, Y,
                               [&](double x) {
                                 const auto q = background(x);
                                 const double kk = k2 * q[iCH] * q[iCH];
                                 const double kMuV = k * mu * q[iVBC];
                                 const C ikUc(0.0, -fb * kMuV);
                                 const C ikUb(0.0, +fc * kMuV);
                                 std::array<std::array<C, 6>, 6> A{};
                                 A[0][0] = -ikUc; A[0][1] = -1.0;
                                 A[1][0] = -q[iOM] * fc; A[1][1] = -(q[iDAMP] + ikUc); A[1][2] = -q[iOM] * fb;
                                 A[2][2] = -ikUb; A[2][3] = -1.0;
                                 A[3][0] = -q[iOM] * fc; A[3][2] = -q[iOM] * fb + kk * q[iWB];
                                 A[3][3] = -(q[iDAMP] + q[iDRAG] + ikUb);
                                 A[3][4] = kk * q[iWB]; A[3][5] = kk * q[iWB] * q[iWCHI];
                                 A[4][3] = -gm1; A[4][4] = -(q[iGCT] + ikUb); A[4][5] = q[iM45];
                                 A[5][2] = -q[iREC]; A[5][4] = -q[iRECA]; A[5][5] = -(q[iREC] + ikUb);
                                 return A;
                               },
                               [&](double x) {
                                 const auto q = background(x);
                                 std::array<C, 6> F{};
                                 F[3] = q[iDRAG] * sUg.eval(x);
                                 F[4] = q[iFDG] * sDg.eval(x);
                                 return F;
                               });

          const C dYc = Y[0] - Yb[0], dYuc = Y[1] - Yb[1], dYb = Y[2] - Yb[2], dYub = Y[3] - Yb[3];
          const C dc = m[6] + dYc, uc = m[7] + dYuc, db = m[8] + dYb, ub = m[9] + dYub;
          if (!(std::isfinite(dc.real()) && std::isfinite(dc.imag()) &&
                std::isfinite(Y[4].real()) && std::isfinite(Y[4].imag())))
            throw std::runtime_error("non-finite streaming result at k = " + std::to_string(k) + "/Mpc");

          const double velScale = calHS * C_KMS / h;
          const C dm = fc * dc + fb * db;
          const C um = fc * uc + fb * ub;
          taskRes[tIdx] = {
            (dYb - dYc) / m[6],
            (dYub - dYuc) * (velScale / m[6]),
            Y[4] / dc0All[ik],
            (db - dc) / dc0All[ik],
            (ub - uc) * (velScale / dc0All[ik]),
            dm / dm0All[ik],
            um / um0All[ik]
          };
        } catch (const std::exception &e) {
#pragma omp critical
          failure = e.what();
        }
      }
      if (!failure.empty())
        throw std::runtime_error("finite_temperature streaming solve failed: " + failure);

      // Populate the global uniform mu grid [0, 1] from each mode's adaptive mu nodes
#pragma omp parallel for
      for (size_t ik = 0; ik < nk; ++ik) {
        const size_t nMk = nMuPerK[ik];
        const size_t base = ik * nMu;
        auto valAt = [&](size_t j, size_t q) -> C {
          if (j == 0) {
            if (q == 0) return out.corrBcComplex[base];
            if (q == 1) return out.corrThetaComplex[base];
            if (q == 2) return out.ratioTComplex[base];
            if (q == 3) return out.ratioBcComplex[base];
            if (q == 4) return out.ratioThetaComplex[base];
            if (q == 5) return out.ratioMatterComplex[base];
            return out.ratioThetaMatterComplex[base];
          }
          return taskRes[modeOffset[ik] + (j - 1)][q];
        };
        for (size_t imu = 1; imu < nMu; ++imu) {
          const double mu = out.mu[imu];
          std::array<C, 7> interp{};
          if (imu == nMu - 1) {
            for (size_t q = 0; q < 7; ++q) interp[q] = valAt(nMk - 1, q);
          } else if (nMk == nMu) {
            for (size_t q = 0; q < 7; ++q) interp[q] = valAt(imu, q);
          } else if (nMk == 2) {
            for (size_t q = 0; q < 7; ++q) interp[q] = (1.0 - mu) * valAt(0, q) + mu * valAt(1, q);
          } else {
            const double u = mu * double(nMk - 1);
            const int m0 = std::clamp<int>(int(std::floor(u)) - 1, 0, int(nMk) - 4);
            const double t = u - double(m0);
            const double w[4] = {-(t - 1.0) * (t - 2.0) * (t - 3.0) / 6.0,
                                 +0.5 * t * (t - 2.0) * (t - 3.0),
                                 -0.5 * t * (t - 1.0) * (t - 3.0),
                                 +t * (t - 1.0) * (t - 2.0) / 6.0};
            for (int r = 0; r < 4; ++r)
              for (size_t q = 0; q < 7; ++q)
                interp[q] += w[r] * valAt(size_t(m0 + r), q);
          }
          out.corrBcComplex[base + imu] = interp[0];
          out.corrThetaComplex[base + imu] = interp[1];
          out.ratioTComplex[base + imu] = interp[2];
          out.ratioBcComplex[base + imu] = interp[3];
          out.ratioThetaComplex[base + imu] = interp[4];
          out.ratioMatterComplex[base + imu] = interp[5];
          out.ratioThetaMatterComplex[base + imu] = interp[6];
        }
      }

      const double xeS = sXe.eval(lnaS);
      out.aStart = aS;
      out.meanTemperature = sTb.eval(lnaS);
      out.meanMolecularWeight = (1.0 + 4.0 * fHe) / (1.0 + fHe + xeS);
      return out;
    }
  }
}

#endif
