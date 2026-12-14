#ifndef IC_COSMOLOGY_GROWTH_HPP
#define IC_COSMOLOGY_GROWTH_HPP

#include <cmath>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <cctype>
#include <fstream>
#include <gsl/gsl_errno.h>
#include <gsl/gsl_odeiv2.h>

#include "src/cosmology/parameters.hpp"

namespace cosmology {

  //! Dealiasing strategies for non-linear LPT source convolutions
  enum class DealiasMode {
    None = 0,
    Truncate = 1,
    Orszag = 2
  };

  inline DealiasMode parseDealiasMode(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (s == "none") return DealiasMode::None;
    if (s == "truncate" || s == "2/3") return DealiasMode::Truncate;
    if (s == "orszag" || s == "3/2") return DealiasMode::Orszag;
    throw std::runtime_error("Unknown lpt_dealias mode '" + s + "' (expected none, truncate, or orszag)");
  }

  inline const char *dealiasModeName(DealiasMode mode) {
    switch (mode) {
      case DealiasMode::None: return "none";
      case DealiasMode::Truncate: return "truncate";
      case DealiasMode::Orszag: return "orszag";
    }
    return "unknown";
  }

  /*! \struct LPTGrowthFactors
      \brief First-, second-, and third-order LPT growth factors, logarithmic growth rates,
             and internal Gadget velocity-to-displacement conversion factors.

      Sign conventions follow monofonIC (arXiv:2205.11347, cosmology_calculator.hh & ic_generator.cc):
        - Linear potential: nabla^2 phi_1 = -delta  (where delta is the linear overdensity at a_start)
        - 2LPT potential:   nabla^2 phi_2 = g2 * S_2(H^(1)),      EdS limit: g2  = D2 / D1^2  -> -3/7
        - 3LPT potentials:  nabla^2 phi_3a = g3a * S_3a(H^(1)),   EdS limit: g3a = D3a / D1^3 -> -1/3
                            nabla^2 phi_3b = g3b * S_3b(H^(1), H_tilde^(2)), EdS: g3b = D3b / D1^3 -> +10/21
                            nabla^2 A_3,i  = g3c * S_3c,i(H^(1), H_tilde^(2)), EdS: g3c = D3c / D1^3 -> -1/7
          where H_tilde^(2) is the Hessian of nabla^-2 S_2(H^(1)) (without the g2 factor).
        - Displacements:    Psi = nabla phi_1 + nabla phi_2 + nabla phi_3a + nabla phi_3b + nabla x A_3
        - Velocities (internal Gadget units, v_pec / sqrt(a)):
                            v = vfac1 * Psi_1 + vfac2 * Psi_2 + vfac3a * Psi_3a + vfac3b * Psi_3b + vfac3c * Psi_3c
  */
  template<typename FloatType>
  struct LPTGrowthFactors {
    // Growth factors normalised to D1(a = 1) = 1
    FloatType D1;
    FloatType D2;
    FloatType D3a;
    FloatType D3b;
    FloatType D3c;

    // Dimensionless ratios relative to D1(a_start)^n (applied to fields built from delta(a_start))
    FloatType g2;   //!< D2 / D1^2   (EdS: -3/7)
    FloatType g3a;  //!< D3a / D1^3  (EdS: -1/3)
    FloatType g3b;  //!< D3b / D1^3  (EdS: +10/21)
    FloatType g3c;  //!< D3c / D1^3  (EdS: -1/7)

    // Logarithmic growth rates f_X = d ln |X| / d ln a
    FloatType f1;   //!< EdS: 1
    FloatType f2;   //!< EdS: 2
    FloatType f3a;  //!< EdS: 3
    FloatType f3b;  //!< EdS: 3
    FloatType f3c;  //!< EdS: 3

    // Internal Gadget velocity-to-displacement ratios: f_X * 100 * E_hubble(a) * sqrt(a) [km/s / sqrt(a) / (Mpc/h)]
    FloatType vfac1;
    FloatType vfac2;
    FloatType vfac3a;
    FloatType vfac3b;
    FloatType vfac3c;
  };

  namespace detail {

    struct GrowthODEParams {
      double OmegaM;
      double OmegaL;
      double OmegaK;
    };

    inline double hubbleDimensionless(double a, const GrowthODEParams &p) {
      double h2 = p.OmegaM / (a * a * a) + p.OmegaK / (a * a) + p.OmegaL;
      if (h2 <= 0.0) {
        throw std::runtime_error("Non-positive H^2(a) encountered while integrating LPT growth ODEs");
      }
      return std::sqrt(h2);
    }

    /*! \brief ODE system for 1st-, 2nd-, and 3rd-order growth factors in x = ln(a).
     *
     * Matches monofonIC's ode_system (cosmology_calculator.hh:59-94) with dimensionless H0 = 1
     * and independent variable transformed from conformal time tau_tilde to x = ln(a)
     * via d/dx = (1 / (a * E(a))) * d/dtau_tilde:
     *   y = [D, D', E, E', Fa, Fa', Fb, Fb', Fc]
     * where prime denotes d/dtau_tilde = a^2 E(a) d/da.
     */
    inline int growthODESystemLnA(double x, const double y[], double dydx[], void *rawParams) {
      const auto *p = static_cast<const GrowthODEParams *>(rawParams);
      const double a = std::exp(x);
      const double E_h = hubbleDimensionless(a, *p);
      const double aE = a * E_h;
      const double srcPrefac = 1.5 * p->OmegaM / (a * a * E_h); // (3/2 * OmegaM / a) / (a * E_h)

      const double D = y[0];
      const double Dp = y[1];
      const double E2 = y[2];
      const double E2p = y[3];
      const double Fa = y[4];
      const double Fap = y[5];
      const double Fb = y[6];
      const double Fbp = y[7];

      dydx[0] = Dp / aE;
      dydx[1] = -Dp + srcPrefac * D;

      dydx[2] = E2p / aE;
      dydx[3] = -E2p + srcPrefac * (E2 - D * D);

      dydx[4] = Fap / aE;
      dydx[5] = -Fap + srcPrefac * (Fa - 2.0 * D * D * D);

      dydx[6] = Fbp / aE;
      dydx[7] = -Fbp + srcPrefac * (Fb + 2.0 * D * D * D - 2.0 * E2 * D);

      dydx[8] = (D * E2p - E2 * Dp) / aE;

      return GSL_SUCCESS;
    }

    inline void integrateGrowthToScaleFactor(double aTarget, const GrowthODEParams &params, double yOut[9]) {
      if (aTarget <= 0.0) {
        throw std::runtime_error("Scale factor must be positive for LPT growth integration");
      }

      // Start deep in matter domination so non-EdS curvature/Lambda corrections are < 1e-14
      const double a0 = std::min(1e-7, 1e-4 * aTarget);
      const double E0_h = hubbleDimensionless(a0, params);

      // Growing-mode matter-dominated initial conditions:
      //   D = a,  E = -3/7 a^2,  Fa = -1/3 a^3,  Fb = +10/21 a^3,  Fc = -1/7 a^3
      //   with d(a^n)/dtau_tilde = n * a^(n+1) * E(a)
      const double a0_2 = a0 * a0;
      const double a0_3 = a0_2 * a0;
      const double a0_4 = a0_3 * a0;

      double y[9] = {
        a0,
        a0_2 * E0_h,
        (-3.0 / 7.0) * a0_2,
        (-6.0 / 7.0) * a0_3 * E0_h,
        (-1.0 / 3.0) * a0_3,
        (-1.0) * a0_4 * E0_h,
        (10.0 / 21.0) * a0_3,
        (10.0 / 7.0) * a0_4 * E0_h,
        (-1.0 / 7.0) * a0_3
      };

      GrowthODEParams mutableParams = params;
      gsl_odeiv2_system sys = {growthODESystemLnA, nullptr, 9, &mutableParams};

      const gsl_odeiv2_step_type *stepType = gsl_odeiv2_step_rk8pd;
      gsl_odeiv2_step *step = gsl_odeiv2_step_alloc(stepType, 9);
      gsl_odeiv2_control *ctrl = gsl_odeiv2_control_y_new(0.0, 1e-12);
      gsl_odeiv2_evolve *evol = gsl_odeiv2_evolve_alloc(9);

      double x = std::log(a0);
      const double xEnd = std::log(aTarget);
      double h = 1e-3;

      int status = GSL_SUCCESS;
      while (x < xEnd) {
        status = gsl_odeiv2_evolve_apply(evol, ctrl, step, &sys, &x, xEnd, &h, y);
        if (status != GSL_SUCCESS) {
          break;
        }
      }

      gsl_odeiv2_evolve_free(evol);
      gsl_odeiv2_control_free(ctrl);
      gsl_odeiv2_step_free(step);

      if (status != GSL_SUCCESS) {
        throw std::runtime_error(std::string("GSL ODE integration failed in LPT growth solver: ") +
                                 gsl_strerror(status));
      }

      for (int i = 0; i < 9; ++i) {
        yOut[i] = y[i];
      }
    }

  } // namespace detail

  //! Compute 1st-, 2nd-, and 3rd-order LPT growth factors and velocity ratios for the given cosmology
  template<typename FloatType>
  LPTGrowthFactors<FloatType> computeLPTGrowth(const CosmologicalParameters<FloatType> &cosmo) {
    const double Om = static_cast<double>(cosmo.OmegaM0);
    const double Ol = static_cast<double>(cosmo.OmegaLambda0);
    const double Ok = 1.0 - Om - Ol;
    const double a = static_cast<double>(cosmo.scalefactor);

    detail::GrowthODEParams params{Om, Ol, Ok};

    double yStart[9];
    double yNow[9];
    detail::integrateGrowthToScaleFactor(a, params, yStart);
    detail::integrateGrowthToScaleFactor(1.0, params, yNow);

    const double Dnow = yNow[0];
    const double D = yStart[0];
    const double Dp = yStart[1];
    const double E2 = yStart[2];
    const double E2p = yStart[3];
    const double Fa = yStart[4];
    const double Fap = yStart[5];
    const double Fb = yStart[6];
    const double Fbp = yStart[7];
    const double Fc = yStart[8];
    const double Fcp = D * E2p - E2 * Dp;

    const double E_h = detail::hubbleDimensionless(a, params);
    const double aE = a * E_h;

    LPTGrowthFactors<FloatType> out{};
    out.D1 = static_cast<FloatType>(D / Dnow);
    out.D2 = static_cast<FloatType>(E2 / (Dnow * Dnow));
    out.D3a = static_cast<FloatType>(Fa / (Dnow * Dnow * Dnow));
    out.D3b = static_cast<FloatType>(Fb / (Dnow * Dnow * Dnow));
    out.D3c = static_cast<FloatType>(Fc / (Dnow * Dnow * Dnow));

    out.g2 = static_cast<FloatType>(E2 / (D * D));
    out.g3a = static_cast<FloatType>(Fa / (D * D * D));
    out.g3b = static_cast<FloatType>(Fb / (D * D * D));
    out.g3c = static_cast<FloatType>(Fc / (D * D * D));

    const double f1 = Dp / (aE * D);
    const double f2 = E2p / (aE * E2);
    const double f3a = Fap / (aE * Fa);
    const double f3b = Fbp / (aE * Fb);
    const double f3c = Fcp / (aE * Fc);

    out.f1 = static_cast<FloatType>(f1);
    out.f2 = static_cast<FloatType>(f2);
    out.f3a = static_cast<FloatType>(f3a);
    out.f3b = static_cast<FloatType>(f3b);
    out.f3c = static_cast<FloatType>(f3c);

    // Match genetIC's internal velocity convention: v_gadget = v_pec / sqrt(a)
    // Note: in flat LCDM (Ok = 0), E_h = sqrt(Om / a^3 + Ol), matching zeldovichVelocityToOffsetRatio.
    const double baseVelRatio = 100.0 * E_h * std::sqrt(a);
    out.vfac1 = static_cast<FloatType>(f1 * baseVelRatio);
    out.vfac2 = static_cast<FloatType>(f2 * baseVelRatio);
    out.vfac3a = static_cast<FloatType>(f3a * baseVelRatio);
    out.vfac3b = static_cast<FloatType>(f3b * baseVelRatio);
    out.vfac3c = static_cast<FloatType>(f3c * baseVelRatio);

    return out;
  }

} // namespace cosmology

#endif // IC_COSMOLOGY_GROWTH_HPP
