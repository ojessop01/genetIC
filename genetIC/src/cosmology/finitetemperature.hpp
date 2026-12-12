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

#include <array>
#include <cmath>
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
    std::vector<double> k, ratioBc, ratioTheta, corrBc, corrTheta, ratioT; //!< k in h/Mpc
    double aStart = 0;              //!< scale factor of the result
    double meanTemperature = 0;     //!< mean gas temperature at aStart, K
    double meanMolecularWeight = 0; //!< mean molecular weight at aStart (units of m_H)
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

    //! Natural cubic spline on increasing x, with first derivative
    class Spline {
      std::vector<double> x_, y_, y2_;
    public:
      Spline() = default;

      Spline(const std::vector<double> &x, const std::vector<double> &y) : x_(x), y_(y), y2_(x.size(), 0.0) {
        const size_t n = x.size();
        if (n < 3 || y.size() != n)
          throw std::runtime_error("finite_temperature: spline needs at least 3 matching points");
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
        else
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
    template<size_t N>
    void solveLinear(std::array<std::array<double, N>, N> &A, std::array<double, N> &b) {
      for (size_t c = 0; c < N; ++c) {
        size_t p = c;
        for (size_t r = c + 1; r < N; ++r)
          if (std::abs(A[r][c]) > std::abs(A[p][c])) p = r;
        std::swap(A[c], A[p]);
        std::swap(b[c], b[p]);
        for (size_t r = c + 1; r < N; ++r) {
          const double f = A[r][c] / A[c][c];
          if (f == 0.0) continue;
          for (size_t j = c; j < N; ++j) A[r][j] -= f * A[c][j];
          b[r] -= f * b[c];
        }
      }
      for (size_t i = N; i-- > 0;) {
        double s = b[i];
        for (size_t j = i + 1; j < N; ++j) s -= A[i][j] * b[j];
        b[i] = s / A[i][i];
      }
    }

    /*! \brief Adaptive, stiffly accurate, L-stable 5-stage SDIRK4(3) (Hairer & Wanner II, Eq. 6.18) for the linear
     *  non-autonomous system dY/dx = A(x) Y + F(x). The Compton coupling makes the temperature equation stiff just
     *  after the drag epoch (G_C/H ~ 10^3).
     */
    template<size_t N, typename MatrixFunc, typename ForcingFunc>
    void integrateSDIRK(double x0, double x1, std::array<double, N> &Y, MatrixFunc &&evalA, ForcingFunc &&evalF,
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
      std::array<std::array<double, N>, 5> K{};
      std::array<double, N> Ynew{};
      size_t nSteps = 0;
      while (x < x1 - 1e-15) {
        if (++nSteps > 1000000)
          throw std::runtime_error("finite_temperature: ODE integration did not converge");
        if (x + h > x1) h = x1 - x;
        for (int s = 0; s < 5; ++s) {
          const double xs = x + c[s] * h;
          const auto A = evalA(xs);
          const auto F = evalF(xs);
          std::array<double, N> rhsY = Y;
          for (int j = 0; j < s; ++j)
            for (size_t r = 0; r < N; ++r) rhsY[r] += h * at[s][j] * K[j][r];
          // (I - h g A) K_s = A rhsY + F
          std::array<double, N> b = F;
          std::array<std::array<double, N>, N> M{};
          for (size_t r = 0; r < N; ++r) {
            for (size_t q = 0; q < N; ++q) {
              b[r] += A[r][q] * rhsY[q];
              M[r][q] = -h * g * A[r][q];
            }
            M[r][r] += 1.0;
          }
          solveLinear<N>(M, b);
          K[s] = b;
          if (s == 4)
            for (size_t r = 0; r < N; ++r) Ynew[r] = rhsY[r] + h * g * K[4][r];
        }
        double errSq = 0.0;
        for (size_t r = 0; r < N; ++r) {
          double e = 0.0;
          for (int s = 0; s < 5; ++s) e += h * bErr[s] * K[s][r];
          const double sc = atol + rtol * std::max(std::abs(Y[r]), std::abs(Ynew[r]));
          errSq += (e / sc) * (e / sc);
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

    //! Contents of the file written by tools/camb_finite_temperature.py
    struct CambInput {
      std::string filename;
      double h = 0, OmegaB = 0, OmegaC = 0, TCMB = 0, YHe = 0, zDrag = 0, zStart = 0;
      std::vector<double> lnaBg, H, Tb, xe, opacity, cs2b; //!< H and opacity in 1/Mpc, Tb in K, cs2b in c^2
      std::vector<double> lnaT;                           //!< photon sample times
      std::vector<std::array<double, 10>> modes;          //!< k[1/Mpc], dc,uc,db,ub,dg at z_drag, dc,uc,db,ub at z_start
      std::vector<std::vector<double>> dg, ug;            //!< photon delta and u, [mode][time]

      static CambInput read(const std::string &filename) {
        std::ifstream in(filename);
        if (!in)
          throw std::runtime_error("Could not open finite-temperature input " + filename);
        CambInput d;
        d.filename = filename;
        std::string line;
        if (!std::getline(in, line) || line.find("genetIC finite-temperature CAMB input, version 1") == std::string::npos)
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
  }
}

#endif
