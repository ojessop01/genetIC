#ifndef _CAMB_HPP_INCLUDED
#define _CAMB_HPP_INCLUDED

#include <cmath>
#include <memory>
#include <utility>
#include <map>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <iomanip>

#include "src/cosmology/parameters.hpp"
#include "src/cosmology/finitetemperature.hpp"
#include "src/tools/numerics/interpolation.hpp"
#include "src/io/input.hpp"
#include "src/simulation/particles/particle.hpp"
#include "src/tools/logging.hpp"
#include "src/tools/lru_cache.hpp"

/*!
    \namespace cosmology
    \brief Describe the cosmology adopted (parameters and transfer function)

    Allow to use cosmological parameters and to draw random fields with a cosmological power spectrum.
    The input transfer function is tied to CAMB format.
 */
namespace cosmology {

  /* \class CacheKeyComparator
   * Comparison class for pair<weak_ptr<...>,...>, using owner_less comparison on the weak_ptr
   * This enables maps with weak pointers as keys, as used by caching in the PowerSpectrum class.
   */
  template<typename F>
  struct CacheKeyComparator {
    bool operator()(const F &a, const F &b) const {
      return std::owner_less<typename F::first_type>()(a.first, b.first) ||
             (!std::owner_less<typename F::first_type>()(b.first, a.first) && a.second < b.second);

    }
  };

  size_t lru_cache_size = 10;

  /*! \class PowerSpectrum
  * \brief Abstract base class for power spectrum calculations.
  *
  * For practical runs, the CAMB child class performs the key work. For testing runs, a
  * PowerLawPowerSpectrum implementation is also provided.
  */
  template<typename DataType>
  class PowerSpectrum {
  public:
    using CoordinateType = tools::datatypes::strip_complex<DataType>;
    using FieldType = fields::Field<DataType, CoordinateType>;

  protected:

    using CacheKeyType = std::pair<std::weak_ptr<const grids::Grid<CoordinateType>>, particle::species>;

    //! A cache for previously calculated covariances. The key is a pair: (weak pointer to the grid, transfer fn)
    // mutable std::map<CacheKeyType, std::shared_ptr<FieldType>,
    //  CacheKeyComparator<CacheKeyType>> calculatedCovariancesCache;

    mutable tools::lru_cache<CacheKeyType,
      std::shared_ptr<FieldType>,
      CacheKeyComparator<CacheKeyType>> calculatedCovariancesCache{lru_cache_size};

  public:

    virtual ~PowerSpectrum() = default;

    //! \brief Evaluate power spectrum for a given species at wavenumber k (Mpc/h), including the normalisation
    //! transferType specifies the transfer function to use (currently dm or baryon)
    virtual CoordinateType operator()(CoordinateType k, particle::species transferType) const = 0;

    /*! \brief Signed amplitude S(k), with S(k)^2 = P(k), for species whose transfer function can be negative.
     *
     * Only the baryon-CDM relative species (see particle::isSignedTransfer) use this. Multiplying unit white noise
     * by S(k) gives a field with power spectrum P(k) that keeps the sign of its correlation with the matter field.
     */
    virtual CoordinateType signedAmplitude(CoordinateType /*k*/, particle::species transferType) const {
      throw std::runtime_error("This power spectrum does not provide baryon-CDM relative transfer functions "
                               "(requested species " + std::to_string(int(transferType)) + "); use a CAMB input");
    }

    //! Get the theoretical power spectrum appropriate for a given grid. This may be a cached copy if previously calculated.
    std::shared_ptr<fields::Field<DataType, CoordinateType>>
    getPowerSpectrumForGrid(const std::shared_ptr<const grids::Grid<CoordinateType>> &grid,
                            particle::species transferType = particle::species::dm) const {

      if(transferType == particle::species::whitenoise)
        return nullptr;

      if(lru_cache_size==0)
        return getPowerSpectrumForGridUncached(grid, transferType);

      auto cacheKey = std::make_pair(std::weak_ptr<const grids::Grid<CoordinateType>>(grid), transferType);

      auto result = this->calculatedCovariancesCache.get(cacheKey);

      if (result == boost::none) {
        auto psForGrid = getPowerSpectrumForGridUncached(grid, transferType);
        this->calculatedCovariancesCache.insert(cacheKey, psForGrid);
        return psForGrid;
      } else {
        return result.get();
      }
    }

  protected:
    //! Calculate the theoretical power spectrum for a given grid
    virtual std::shared_ptr<fields::Field<DataType, CoordinateType>>
    getPowerSpectrumForGridUncached(std::shared_ptr<const grids::Grid<CoordinateType>> grid,
                                    particle::species transferType = particle::species::dm) const {

      CoordinateType norm = this->getPowerSpectrumNormalizationForGrid(*grid);
      const bool isSigned = particle::isSignedTransfer(transferType);
      const CoordinateType sqrtNorm = std::sqrt(norm);

      auto P = std::make_shared<fields::Field<DataType, CoordinateType>>(*grid, true);

      // For ordinary species this holds P(k) (the square root is taken when it is applied to white noise).
      // For signed species it holds S(k) = sign(T) sqrt(P(k)) directly, see MultiLevelField::applyTransfer.
      P->forEachFourierCell([norm, sqrtNorm, isSigned, this, transferType]
                              (std::complex<CoordinateType>, CoordinateType kx, CoordinateType ky,
                               CoordinateType kz) {
        CoordinateType k = sqrt(kx * kx + ky * ky + kz * kz);
        CoordinateType value = isSigned ? this->signedAmplitude(k, transferType) * sqrtNorm
                                        : (*this)(k, transferType) * norm;
        return std::complex<CoordinateType>(value, 0);
      });

      return P;

    }

  public:

    //! Return the box- and fft-dependent part of the normalisation of the power spectrum
    static CoordinateType getPowerSpectrumNormalizationForGrid(const grids::Grid<CoordinateType> &grid) {

      CoordinateType kw = 2. * M_PI / grid.thisGridSize;
      CoordinateType norm = kw * kw * kw / pow(2.f * M_PI, 3.f); //since kw=2pi/L, this is just 1/V_box

      // This factor Ncells was first needed when FFT normalisation changed from 1/N to 1/sqrt(N). This knowledge was previously
      // incorporated as a normalisation of the random draw rather than to the power spectrum. It makes more sense to have
      // it as a PS normalisation and restores coherence between the P(k) estimated from the field (e.g. delta dagger * delta)
      // and the theoretical P(k) calculated here. MR 2018
      CoordinateType fft_normalisation = grid.size3;

      return norm * fft_normalisation;
    }



  };

  /*! \class PowerLawPowerSpectrum
   * \brief Pure power law power spectrum, for testing purposes only.
   *
   * ns is interpreted as the power law index, and sigma8 is ignored
   */
  template<typename DataType>
  class PowerLawPowerSpectrum : public PowerSpectrum<DataType> {
  protected:
    using typename PowerSpectrum<DataType>::CoordinateType;
    CoordinateType ns;
    CoordinateType amplitude;

  public:
    PowerLawPowerSpectrum(const CosmologicalParameters<CoordinateType> &cosmology, CoordinateType amplitude)
    : ns(cosmology.ns), amplitude(amplitude) { }

    CoordinateType operator()(CoordinateType k, particle::species transferType) const override {
      if(k==0)
        return 0;
      else
        return amplitude * pow(k, ns);
    }

  };

  /*! \struct CambTable
   * \brief Raw columns of a CAMB transfer-function file, divided by the first CDM entry.
   *
   * All columns of one file share that normalisation constant, so ratios between columns are physical.
   */
  struct CambTable {
    std::string filename;
    std::vector<double> k;      //!< wavenumber, h/Mpc
    std::vector<double> cdm;    //!< CDM density transfer (column 2)
    std::vector<double> baryon; //!< baryon density transfer (column 3)
    std::vector<double> total;  //!< total-matter density transfer (column 7)
    std::vector<double> vbc;    //!< v_b - v_c (column 13, post-2015 format only), same "T/k^2" convention as densities
    bool hasVelocity = false;
    double normalisation = 1;   //!< raw first CDM entry that all columns were divided by

    //! Read a pre-2015 (7-column) or post-2015 (13-column) CAMB transfer file
    static CambTable read(const std::string &filename) {
      const int c_old_camb = 7;   // number of columns in camb transfer function pre 2015
      const int c_new_camb = 13;  // number of columns in camb transfer function post 2015
      CambTable table;
      table.filename = filename;

      std::vector<double> input;
      io::getBufferIgnoringColumnHeaders(input, filename);
      const int numCols = io::getNumberOfColumns(filename);
      if (numCols != c_old_camb && numCols != c_new_camb)
        throw std::runtime_error("CAMB transfer file doesn't have a sensible number of columns");
      table.hasVelocity = (numCols == c_new_camb);

      // to normalise CAMB transfer function so T(0)= 1, doesn't matter if we normalise here in terms of accuracy,
      // but feels more natural
      const double transferNormalisation = input[1];
      table.normalisation = transferNormalisation;
      for (size_t j = 0; j < input.size() / numCols; j++) {
        if (input[numCols * j] > 0) {
          table.k.push_back(input[numCols * j]);
          table.cdm.push_back(input[numCols * j + 1] / transferNormalisation);
          table.baryon.push_back(input[numCols * j + 2] / transferNormalisation);
          table.total.push_back(input[numCols * j + 6] / transferNormalisation);
          if (table.hasVelocity)
            table.vbc.push_back(input[numCols * j + 12] / transferNormalisation);
        }
      }
      if (table.k.size() < 2)
        throw std::runtime_error("CAMB transfer table " + filename + " has insufficient points");
      return table;
    }
  };

  /*! \class CAMB
  * \brief Provides power spectra by using transfer functions from CAMB output
  *
  * Besides the usual total-matter (or CDM/baryon) spectra, this class can provide the two baryon-CDM relative
  * modes, used to perturb particle masses (relative density delta_bc) and velocities (relative velocity v_bc) in the
  * manner of monofonIC. See prepareRelativeModes() for the physics and conventions.
  */
  template<typename DataType>
  class CAMB : public PowerSpectrum<DataType> {
    using typename PowerSpectrum<DataType>::CoordinateType;

  protected:
    std::vector<double> kInterpolationPoints; //!< Wavenumbers read from CAMB file
    std::map<particle::species, std::vector<double>> speciesToInterpolationPoints; //!< Vector to store transfer functions

    const std::map<particle::species, size_t> speciesToCambColumn
      {{particle::species::dm, 1},
       {particle::species::baryon, 2},
       {particle::species::all, 6 // if using a single transfer function, use the column for total
     }};
      //!< Columns of CAMB that we request for DM and baryons respectively

    std::map<particle::species, tools::numerics::LogInterpolator<double>> speciesToTransferFunction; //!< Interpolation functions:
    CoordinateType amplitude; //!< Amplitude of the initial power spectrum, including growth to the IC redshift
    CoordinateType amplitudeAtZ0; //!< sigma8-normalised amplitude without the growth factor (relative modes do not grow)
    CoordinateType ns;        //!< tensor to scalar ratio of the initial power spectrum
    mutable CoordinateType kcamb_max_in_file; //!< Maximum CAMB wavenumber. If too small compared to grid resolution, Meszaros solution will be computed

    // --- Baryon-CDM relative modes ---
    CambTable mainTable;               //!< Columns of the main CAMB file (z=0; its normalisation is the reference)
    CambTable relativeTable;           //!< Table used for the relative modes, if set via setRelativeModeTable
    bool haveRelativeTable = false;    //!< True if a separate relative-mode table has been supplied
    double relativeTableRedshift = 0;  //!< Redshift of relativeTable
    bool relativeModesPrepared = false;
    bool relativeVelocityPrepared = false;
    double relativeLnKMin = 0, relativeLnKMax = 0;
    tools::numerics::Interpolator<double> relativeDensityTransfer;  //!< delta_bc(z_IC) transfer, vs ln k
    tools::numerics::Interpolator<double> relativeVelocityTransfer; //!< X = -theta_bc/(a H) transfer at z_IC, vs ln k
    tools::numerics::Interpolator<double> relativeDensityConstantTransfer; //!< delta_bc(z_target), no transport

    // --- First-order finite-temperature modes (finite_temperature command) ---
    FiniteTemperatureTable finiteTemperatureTable;
    bool haveFiniteTemperature = false;
    bool gasTemperaturePrepared = false;
    tools::numerics::Interpolator<double> gasTemperatureTransfer; //!< delta_T(z_IC) transfer, vs ln k

  public:
    //! Import data from CAMB file and initialise the interpolation functions used to compute the transfer functions:
    CAMB(const CosmologicalParameters<CoordinateType> &cosmology, const std::string &filename) {
      readLinesFromCambOutput(filename);
      for (auto i = speciesToInterpolationPoints.begin(); i != speciesToInterpolationPoints.end(); ++i) {
        this->speciesToTransferFunction[i->first].initialise(kInterpolationPoints, i->second);
      }
      ns = cosmology.ns;
      calculateOverallNormalization(cosmology);
    }

    CoordinateType operator()(CoordinateType k, particle::species transferType) const override {
      if (particle::isSignedTransfer(transferType))
        throw std::runtime_error("Signed relative species must be evaluated through signedAmplitude");

      CoordinateType linearTransfer;
      if (k != 0)
        linearTransfer = speciesToTransferFunction.at(transferType)(k);
      else
        linearTransfer = 0.0;

      if (k > kcamb_max_in_file) {
        kcamb_max_in_file = std::numeric_limits<CoordinateType>().max();
      }

      return amplitude * pow(k, ns) * linearTransfer * linearTransfer;
    }

    //! Use a separate CAMB file, output at redshift z (monofonIC's z_target), for the baryon-CDM relative modes.
    //! Without it the main table is used with z_target = 0. With z = z_start no transport in time is needed.
    void setRelativeModeTable(const std::string &filename, double z) {
      relativeTable = CambTable::read(filename);
      relativeTableRedshift = z;
      haveRelativeTable = true;
      relativeModesPrepared = false;
      logging::entry() << "Baryon-CDM relative modes will use " << filename << " (tabulated at z=" << z << ")"
                       << std::endl;
    }

    //! Solve for delta_bc, theta_bc and the gas temperature fluctuation delta_T at the IC redshift with the first-order
    //! finite-temperature equations, from a CAMB input written by tools/camb_finite_temperature.py. The input's
    //! cosmology must match genetIC's. Needs camb_relative at the IC redshift for the CDM normalisation.
    void setFiniteTemperatureInput(const std::string &filename, const CosmologicalParameters<CoordinateType> &cosmology) {
      const auto input = finitetemperature::CambInput::read(filename);
      auto mismatch = [](double a, double b) { return std::abs(a / b - 1) > 1e-4; };
      if (mismatch(input.h, cosmology.hubble) || mismatch(input.OmegaB, cosmology.OmegaBaryons0) ||
          mismatch(input.OmegaB + input.OmegaC, cosmology.OmegaM0))
        throw std::runtime_error("finite-temperature input " + filename + " is for another cosmology (h = " +
                                 std::to_string(input.h) + ", Omega_b = " + std::to_string(input.OmegaB) +
                                 ", Omega_m = " + std::to_string(input.OmegaB + input.OmegaC) +
                                 "); set hubble, Ob and Om to match");
      // genetIC's own T_CMB only enters its rough default gas temperature and the radiation term of the relative-mode
      // transport; the solve uses the input's T_CMB
      if (std::abs(input.TCMB / cosmology.TCMB - 1) > 1e-3)
        logging::entry(logging::level::warning) << "WARNING: finite-temperature input has T_CMB = " << input.TCMB
                                                << " K, genetIC's TCMB = " << cosmology.TCMB << " K" << std::endl;
      logging::entry() << "Solving the first-order finite-temperature equations for " << input.modes.size()
                       << " wavenumbers from z_drag = " << input.zDrag << " to z = " << input.zStart << " ("
                       << filename << ")" << std::endl;
      finiteTemperatureTable = finitetemperature::solve(input);
      haveFiniteTemperature = true;
      relativeModesPrepared = false;
      logging::entry() << "  mean T_b = " << finiteTemperatureTable.meanTemperature << " K, mu = "
                       << finiteTemperatureTable.meanMolecularWeight << " at z = " << input.zStart << std::endl;
    }

    bool hasFiniteTemperature() const { return haveFiniteTemperature; }

    //! Write the finite-temperature solution (shapes relative to delta_c at z_IC) as a text table
    void writeFiniteTemperatureTable(const std::string &filename) const {
      const auto &t = finiteTemperatureTable;
      std::ofstream out(filename);
      if (!out)
        throw std::runtime_error("Could not write " + filename);
      out << "# genetIC first-order finite-temperature solution at z = " << 1.0 / t.aStart - 1.0 << " (from "
          << t.filename << ")\n# mean T_b = " << std::setprecision(10) << t.meanTemperature << " K, mu = "
          << t.meanMolecularWeight << "\n# k[h/Mpc]  (delta_b-delta_c)/delta_c  theta_bc/delta_c[h km/s/Mpc]  "
          << "delta_T/delta_c  correction_delta_bc/delta_c  correction_theta_bc/delta_c[h km/s/Mpc]\n";
      for (size_t i = 0; i < t.k.size(); ++i)
        out << t.k[i] << " " << t.ratioBc[i] << " " << t.ratioTheta[i] << " " << t.ratioT[i] << " " << t.corrBc[i]
            << " " << t.corrTheta[i] << "\n";
    }
    double getFiniteTemperatureMeanTemperature() const { return finiteTemperatureTable.meanTemperature; }
    double getFiniteTemperatureMeanMolecularWeight() const { return finiteTemperatureTable.meanMolecularWeight; }

    /*! \brief Build the baryon-CDM relative transfer functions at the IC redshift.
     *
     * Conventions (all quantities per unit of the primordial amplitude, i.e. a mode is sqrt(A k^ns) T(k) times
     * unit white noise, with A fixed by sigma8 at z=0):
     *
     *  - Table columns use CAMB's "X/k^2" convention for both densities and v_b - v_c. CAMB writes every column
     *    per unit primordial curvature, and each file is divided only by its own first CDM entry, so the relative
     *    table is put on the main table's normalisation exactly by N = c0_relative / c0_main. delta_bc then has its
     *    absolute physical amplitude (it is not back-scaled with the growth factor, unlike delta_m). As a sanity
     *    check, N T_m,rel is compared with T_m,main D(z_t)/D(0) on large scales and a warning issued if they differ.
     *  - Relative velocity divergence at the table redshift: theta_bc = + k c T_vbc  [h km/s/Mpc], k in h/Mpc.
     *    The sign was fixed from CAMB's continuity equation, d(delta_b - delta_c)/dtau = -theta_bc.
     *  - Transport from a_t to a_IC for pressureless fluids without photon drag (v_bc ~ 1/a; z_t below ~300):
     *        theta_bc(a_IC) = theta_bc(a_t) a_t / a_IC
     *        delta_bc(a_IC) = delta_bc(a_t) + theta_bc(a_t) a_t * Integral_{a_IC}^{a_t} da / (a^3 H(a))
     *    (reduces to monofonIC's delta_bc + 2 theta~ (sqrt(a_t/a_IC) - 1) in Einstein-de Sitter).
     *    Without the velocity mode, delta_bc is held constant (monofonIC's DoBaryonVrel=no).
     *  - The velocity mode is stored as X = -theta_bc / (sqrt(a) R) with R = zeldovichVelocityToOffsetRatio, so that
     *    genetIC's Zeldovich generator applied to X returns exactly v_bc (in internal gadget units).
     *  - With finite_temperature, delta_bc, theta_bc and delta_T at z_IC take their shape from the first-order
     *    finite-temperature solve (finitetemperature.hpp) and their amplitude from the CAMB CDM column at z_IC:
     *        X(k) = T_c,CAMB(k) * [X / delta_c]_FT(k).
     *    On scales where gas temperature does not matter (1-10 h/Mpc) delta_bc and theta_bc must then equal CAMB's
     *    own; this is checked, and catches a different cosmology, redshift or sign convention.
     */
    void prepareRelativeModes(const CosmologicalParameters<CoordinateType> &cosmology, bool withVelocity,
                              bool monofonicLegacy = false) {
      // monofonIC conventions: z_target is where the transfer functions are taken (the camb_relative redshift, or
      // the main table at z_target = 0 by default), z_start is the IC redshift.
      const CambTable &table = haveRelativeTable ? relativeTable : mainTable;
      const double zTable = haveRelativeTable ? relativeTableRedshift : 0.0;
      const double c_kms = 299792.458;
      const double zStart = 1.0 / cosmology.scalefactor - 1.0;

      const FiniteTemperatureTable &ft = finiteTemperatureTable;
      if (haveFiniteTemperature) {
        const double zFT = 1.0 / ft.aStart - 1.0;
        if (!haveRelativeTable || std::abs(zTable - zStart) > 1e-3 * (1 + zStart))
          throw std::runtime_error("finite_temperature needs camb_relative with a CAMB table at the IC redshift (z = " +
                                   std::to_string(zStart) + "): the finite-temperature modes are the true state at "
                                   "z_start and are not transported in time");
        if (std::abs(zFT - zStart) > 1e-3 * (1 + zStart))
          throw std::runtime_error("finite-temperature input " + ft.filename + " is for z = " + std::to_string(zFT) +
                                   " but the ICs are at z = " + std::to_string(zStart));
        if (monofonicLegacy)
          throw std::runtime_error("finite_temperature cannot be combined with relative_modes_monofonic_legacy");
        if (!withVelocity)
          throw std::runtime_error("finite_temperature needs the relative velocity mode (streaming_velocity on)");
      }

      logging::entry() << "Preparing baryon-CDM relative modes: z_target = " << zTable << " (" << table.filename
                       << "), z_start = " << zStart
                       << (withVelocity ? ", with relative velocity" : ", constant density mode only") << std::endl;
      if (zTable < 30)
        logging::entry(logging::level::warning)
          << "WARNING: z_target = " << zTable << " (monofonIC's default convention): delta_bc and v_bc are back-scaled "
             "to z_start as pressureless modes, so a gravity-only evolution reproduces linear theory at z_target. Baryon "
             "pressure before z_target is then folded into the ICs; for hydrodynamical runs use the true state at "
             "z_start with camb_relative <CAMB table at z_start> <z_start>." << std::endl;

      if (withVelocity && !table.hasVelocity)
        throw std::runtime_error("Streaming velocity needs a 13-column (post-2015) CAMB table with v_b-v_c");

      const double aIC = cosmology.scalefactor;
      const double aT = 1.0 / (1.0 + zTable);

      // --- put the relative table on the main table's normalisation (exact: undo the per-file division)
      const double norm = table.normalisation / mainTable.normalisation;

      // sanity check: on large scales the total matter of the two tables should differ by the growth factor
      const double growthRatio = growthFactor(cosmologyAtRedshift(cosmology, zTable)) /
                                 growthFactor(cosmologyAtRedshift(cosmology, 0));
      const auto &mainTotal = speciesToTransferFunction.at(particle::species::all);
      double sumCheck = 0;
      size_t nCheck = 0;
      for (size_t i = 0; i < table.k.size(); ++i) {
        if (table.k[i] < 0.005 || table.k[i] > 0.02) continue;
        const double mainValue = mainTotal(table.k[i]);
        if (mainValue <= 0) continue;
        sumCheck += norm * table.total[i] / (mainValue * growthRatio);
        ++nCheck;
      }
      const double consistency = nCheck > 0 ? sumCheck / nCheck : std::numeric_limits<double>::quiet_NaN();
      logging::entry() << "  table normalisation N = c0_rel/c0_main = " << norm
                       << "; large-scale check N T_m,rel / (T_m,main D(z_t)/D(0)) = " << consistency
                       << " (expect ~1; genetIC's growth factor ignores radiation)" << std::endl;
      if (!(std::abs(consistency - 1) < 0.1))
        logging::entry(logging::level::warning)
          << "WARNING: the relative-mode table does not match the main table on large scales. Are both from the same "
             "cosmology, and is the redshift given to camb_relative correct?" << std::endl;

      // --- transport integral  I = Integral_{aIC}^{aT} da / (a^3 H(a)),  H in h km/s/Mpc
      // H includes radiation (photons + 3.046 massless neutrinos, from TCMB): delta_bc itself is independent of the
      // gravitational potential, but the expansion rate sets how fast v_bc decays.
      const double Om = cosmology.OmegaM0, Ol = cosmology.OmegaLambda0;
      const double Or = 4.183e-5 * std::pow(cosmology.TCMB / 2.7255, 4) / (cosmology.hubble * cosmology.hubble);
      auto H = [Om, Ol, Or](double a) {
        return 100.0 * std::sqrt(Or / (a * a * a * a) + Om / (a * a * a) + (1. - Om - Ol) / (a * a) + Ol);
      };
      double transportIntegral = 0.0;
      if (aT != aIC) {
        // Simpson's rule in ln a: integrand da/(a^3 H) = dln a / (a^2 H)
        const int nSteps = 4000;
        const double lna0 = std::log(aIC), lna1 = std::log(aT), h = (lna1 - lna0) / nSteps;
        for (int i = 0; i <= nSteps; ++i) {
          const double a = std::exp(lna0 + i * h);
          const double w = (i == 0 || i == nSteps) ? 1.0 : ((i % 2) ? 4.0 : 2.0);
          transportIntegral += w / (a * a * H(a));
        }
        transportIntegral *= h / 3.0;
      }
      const double velocityRatio = cosmology::zeldovichVelocityToOffsetRatio(cosmology); // R = f a H / sqrt(a)

      // --- build the transfer functions at z_IC
      std::vector<double> lnk, densityIC, velocityIC, densityConstant;
      double varianceDensity = 0, varianceVelocity = 0;
      std::vector<double> temperatureIC;
      tools::numerics::Interpolator<double> ftRatioBc, ftRatioTheta, ftRatioT, ftCorrBc, ftCorrTheta;
      double ftLnKMin = 0, ftLnKMax = 0;
      if (haveFiniteTemperature) {
        std::vector<double> lnkFT;
        for (double kk : ft.k) lnkFT.push_back(std::log(kk));
        std::vector<double> rBc(ft.ratioBc), rTheta(ft.ratioTheta), rT(ft.ratioT); // initialise() takes non-const
        std::vector<double> cBc(ft.corrBc), cTheta(ft.corrTheta);
        ftRatioBc.initialise(lnkFT, rBc);
        ftRatioTheta.initialise(lnkFT, rTheta);
        ftRatioT.initialise(lnkFT, rT);
        ftCorrBc.initialise(lnkFT, cBc);
        ftCorrTheta.initialise(lnkFT, cTheta);
        ftLnKMin = lnkFT.front();
        ftLnKMax = lnkFT.back();

        // CAMB and the finite-temperature solve must agree where gas temperature does not matter
        std::vector<double> checkBc, checkTheta;
        for (size_t i = 0; i < table.k.size(); ++i) {
          if (table.k[i] < 1.0 || table.k[i] > 10.0) continue;
          const double lk = std::log(table.k[i]);
          if (lk < ftLnKMin || lk > ftLnKMax) continue;
          checkBc.push_back(ftRatioBc(lk) / ((table.baryon[i] - table.cdm[i]) / table.cdm[i]));
          if (table.hasVelocity)
            checkTheta.push_back(ftRatioTheta(lk) / (table.k[i] * c_kms * table.vbc[i] / table.cdm[i]));
        }
        auto median = [](std::vector<double> v) {
          if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
          std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
          return v[v.size() / 2];
        };
        const double mBc = median(checkBc), mTheta = median(checkTheta);
        logging::entry() << "  finite-temperature vs CAMB at k = 1-10 h/Mpc (expect 1): delta_bc " << mBc
                         << ", theta_bc " << mTheta << " (" << checkBc.size() << " k values)" << std::endl;
        if (!(std::abs(mBc - 1) < 0.01) || !(std::abs(mTheta - 1) < 0.02))
          throw std::runtime_error("finite-temperature solve (" + ft.filename + ") disagrees with the CAMB table at "
                                   "z_IC on scales where gas temperature does not matter (delta_bc ratio " +
                                   std::to_string(mBc) + ", theta_bc ratio " + std::to_string(mTheta) +
                                   "). Are both from the same cosmology and redshift?");
      }

      // Wavenumbers the transfer functions are built on: the CAMB table's own, or with finite_temperature the union of
      // the CAMB and finite-temperature grids (where both have data). With finite_temperature, CAMB's own delta_bc and
      // theta_bc (exact at CAMB's nodes, cubic splines of X/delta_c in between) get the finite-temperature correction
      // [finite-T - barotropic], so scales where gas temperature does not matter are CAMB's exactly.
      std::vector<double> kNodes;
      tools::numerics::Interpolator<double> lnCdm, cambBc, cambTheta;
      if (haveFiniteTemperature) {
        std::vector<double> lnkC, lnTc, rBcC, rThC;
        for (size_t i = 0; i < table.k.size(); ++i) {
          if (!(table.cdm[i] > 0))
            throw std::runtime_error("finite_temperature: CAMB CDM transfer at z_IC must be positive");
          lnkC.push_back(std::log(table.k[i]));
          lnTc.push_back(std::log(table.cdm[i]));
          rBcC.push_back((table.baryon[i] - table.cdm[i]) / table.cdm[i]);
          rThC.push_back(table.k[i] * c_kms * table.vbc[i] / table.cdm[i]);
        }
        lnCdm.initialise(lnkC, lnTc);
        cambBc.initialise(lnkC, rBcC);
        cambTheta.initialise(lnkC, rThC);
        const double lo = std::max(lnkC.front(), ftLnKMin), hi = std::min(lnkC.back(), ftLnKMax);
        for (double kk : table.k)
          if (std::log(kk) >= lo && std::log(kk) <= hi) kNodes.push_back(kk);
        // below 1 h/Mpc the correction is < 1e-3 of delta_bc and theta_bc oscillates through zero (BAO), so keep
        // CAMB's own nodes there; add the finite-temperature nodes where the temperature physics varies
        for (double kk : ft.k)
          if (kk >= 1.0 && std::log(kk) >= lo && std::log(kk) <= hi) kNodes.push_back(kk);
        std::sort(kNodes.begin(), kNodes.end());
        kNodes.erase(std::unique(kNodes.begin(), kNodes.end(),
                                 [](double a, double b) { return std::abs(a / b - 1) < 1e-9; }), kNodes.end());
      } else {
        kNodes = table.k;
      }

      for (size_t i = 0; i < kNodes.size(); ++i) {
        const double k = kNodes[i];
        double deltaT, thetaT;
        if (haveFiniteTemperature) {
          const double lk = std::log(k);
          const double tc = norm * std::exp(lnCdm(lk));
          deltaT = tc * (cambBc(lk) + ftCorrBc(lk));
          thetaT = tc * (cambTheta(lk) + ftCorrTheta(lk));
          temperatureIC.push_back(tc * ftRatioT(lk));
        } else {
          deltaT = norm * (table.baryon[i] - table.cdm[i]);
          thetaT = table.hasVelocity ? norm * k * c_kms * table.vbc[i] : 0.0;
        }
        double deltaIC = deltaT;
        double thetaIC = 0.0;
        if (withVelocity) {
          deltaIC += thetaT * aT * transportIntegral;
          thetaIC = thetaT * aT / aIC;
        }
        lnk.push_back(std::log(k));
        densityIC.push_back(deltaIC);
        densityConstant.push_back(deltaT);
        // monofonIC's CLASS interface flips the sign of v_b - v_c (its delta_bc transport compensates, so delta_bc is
        // unaffected); the legacy mode reproduces that velocity sign
        velocityIC.push_back((monofonicLegacy ? 1.0 : -1.0) * thetaIC / (std::sqrt(aIC) * velocityRatio));
      }

      // variances over the tabulated range (trapezium in ln k): sigma^2 = A/(2 pi^2) Int k^(ns+3) T^2 dln k
      for (size_t i = 0; i + 1 < lnk.size(); ++i) {
        const double k1 = std::exp(lnk[i]), k2 = std::exp(lnk[i + 1]), dlnk = lnk[i + 1] - lnk[i];
        auto vel = [&](size_t j, double kk) { return velocityIC[j] * std::sqrt(aIC) * velocityRatio / kk; };
        varianceDensity += 0.5 * dlnk * (std::pow(k1, ns + 3) * densityIC[i] * densityIC[i] +
                                         std::pow(k2, ns + 3) * densityIC[i + 1] * densityIC[i + 1]);
        varianceVelocity += 0.5 * dlnk * (std::pow(k1, ns + 3) * std::pow(vel(i, k1), 2) +
                                          std::pow(k2, ns + 3) * std::pow(vel(i + 1, k2), 2));
      }
      varianceDensity *= amplitudeAtZ0 / (2 * M_PI * M_PI);
      varianceVelocity *= amplitudeAtZ0 / (2 * M_PI * M_PI);

      relativeDensityTransfer.initialise(lnk, densityIC);
      relativeVelocityTransfer.initialise(lnk, velocityIC);
      relativeDensityConstantTransfer.initialise(lnk, densityConstant);
      if (lnk.size() < 2)
        throw std::runtime_error("Relative-mode tables have fewer than two wavenumbers in common");
      gasTemperaturePrepared = haveFiniteTemperature;
      if (haveFiniteTemperature) {
        gasTemperatureTransfer.initialise(lnk, temperatureIC);
        double varianceT = 0;
        for (size_t i = 0; i + 1 < lnk.size(); ++i) {
          const double k1 = std::exp(lnk[i]), k2 = std::exp(lnk[i + 1]);
          varianceT += 0.5 * (lnk[i + 1] - lnk[i]) * (std::pow(k1, ns + 3) * temperatureIC[i] * temperatureIC[i] +
                                                       std::pow(k2, ns + 3) * temperatureIC[i + 1] * temperatureIC[i + 1]);
        }
        logging::entry() << "  sigma(delta_T) at z_IC over table k-range  = "
                         << std::sqrt(varianceT * amplitudeAtZ0 / (2 * M_PI * M_PI)) << std::endl;
      }
      if (monofonicLegacy)
        logging::entry(logging::level::warning) << "WARNING: relative_modes_monofonic_legacy on: v_bc has monofonIC's "
                                                   "(flipped) sign" << std::endl;
      relativeLnKMin = lnk.front();
      relativeLnKMax = lnk.back();
      relativeModesPrepared = true;
      relativeVelocityPrepared = withVelocity;

      logging::entry() << "  sigma(delta_bc) at z_IC over table k-range = " << std::sqrt(varianceDensity) << std::endl;
      if (withVelocity)
        logging::entry() << "  sigma(v_bc) at z_IC over table k-range     = " << std::sqrt(varianceVelocity)
                         << " km/s (3D rms, peculiar)" << std::endl;
      const double growthIC = growthFactor(cosmology) / growthFactor(cosmologyAtRedshift(cosmology, 0));
      for (double kprobe : {0.01, 0.1, 1.0, 10.0}) {
        if (std::log(kprobe) < relativeLnKMin || std::log(kprobe) > relativeLnKMax) continue;
        const double tm = mainTotal(kprobe) * growthIC;
        logging::entry() << "  delta_bc/delta_m at k=" << kprobe << " h/Mpc: " << relativeDensityTransfer(std::log(kprobe)) / tm
                         << std::endl;
      }
    }

    bool hasRelativeVelocity() const { return relativeVelocityPrepared; }

    //! True once camb_relative has supplied a relative-mode table
    bool hasRelativeModeTable() const { return haveRelativeTable; }

    //! True if the relative-mode table has the v_b - v_c column
    bool relativeTableHasVelocity() const { return haveRelativeTable ? relativeTable.hasVelocity : mainTable.hasVelocity; }

    //! Largest wavenumber (h/Mpc) for which the relative modes are tabulated
    double getRelativeModeKmax() const { return std::exp(relativeLnKMax); }

    CoordinateType signedAmplitude(CoordinateType k, particle::species transferType) const override {
      if (!relativeModesPrepared)
        throw std::runtime_error("Baryon-CDM relative modes requested before prepareRelativeModes was called");
      if (k <= 0) return 0;
      const double lnk = std::log(k);
      if (lnk < relativeLnKMin || lnk > relativeLnKMax) return 0;

      double transfer;
      if (transferType == particle::species::relative_density)
        transfer = relativeDensityTransfer(lnk);
      else if (transferType == particle::species::relative_density_constant)
        transfer = relativeDensityConstantTransfer(lnk);
      else if (transferType == particle::species::gas_temperature) {
        if (!gasTemperaturePrepared)
          throw std::runtime_error("Gas temperature fluctuations need the finite_temperature command");
        transfer = gasTemperatureTransfer(lnk);
      } else if (transferType == particle::species::relative_velocity) {
        if (!relativeVelocityPrepared)
          throw std::runtime_error("Relative velocity requested but streaming velocity was not prepared");
        transfer = relativeVelocityTransfer(lnk);
      } else
        throw std::runtime_error("signedAmplitude called for a species that is not a relative mode");

      return std::sqrt(amplitudeAtZ0 * std::pow(k, ns)) * transfer;
    }

  protected:

      //! \brief This function imports data from a CAMB file, supplied as a file-name string argument (filename).
      //! Both pre-2015 and post-2015 formats can be used, and the function will detect which.
      void readLinesFromCambOutput(std::string filename) {
        kInterpolationPoints.clear();
        speciesToInterpolationPoints.clear();

        mainTable = CambTable::read(filename);
        kInterpolationPoints = mainTable.k;
        speciesToInterpolationPoints[particle::species::dm] = mainTable.cdm;
        speciesToInterpolationPoints[particle::species::baryon] = mainTable.baryon;
        speciesToInterpolationPoints[particle::species::all] = mainTable.total;

        kcamb_max_in_file = kInterpolationPoints.back();
      }

    //! Calculate the theoretical power spectrum for a given grid
    std::shared_ptr<fields::Field<DataType, CoordinateType>>
    getPowerSpectrumForGridUncached(std::shared_ptr<const grids::Grid<CoordinateType>> grid,
                                    particle::species transferType = particle::species::dm) const override {

      auto P = PowerSpectrum<DataType>::getPowerSpectrumForGridUncached(grid, transferType);

      if (particle::isSignedTransfer(transferType)) {
        if (grid->getFourierKmax() > getRelativeModeKmax())
          logging::entry(logging::level::warning)
            << "WARNING: relative-mode CAMB table stops at k = " << getRelativeModeKmax()
            << " h/Mpc but the grid reaches k = " << grid->getFourierKmax()
            << " h/Mpc; delta_bc and v_bc are zero above the table." << std::endl;
        return P;
      }

      if (kcamb_max_in_file == std::numeric_limits<CoordinateType>().max()) {
        logging::entry(logging::level::warning) << "WARNING: Maximum k in CAMB input file is insufficient" << std::endl
                  << "*        You therefore have zero power in some of your modes, which is almost certainly not what you want" << std::endl
                  << "*        You need to generate a transfer function that reaches higher k." << std::endl
                  << "*        The current grid reaches k = " << grid->getFourierKmax() << " h/Mpc" << std::endl;
      }

      return P;

    }

      //! Return the cosmology-dependent part of the normalisation of the power spectrum.
      void calculateOverallNormalization(const CosmologicalParameters<CoordinateType> &cosmology) {
        CoordinateType ourGrowthFactor = growthFactor(cosmology);
        CoordinateType growthFactorNormalized = ourGrowthFactor / growthFactor(cosmologyAtRedshift(cosmology, 0));
        CoordinateType sigma8PreNormalization = calculateLinearVarianceInSphere(8.);
        CoordinateType linearRenormFactor = (cosmology.sigma8 / sigma8PreNormalization) * growthFactorNormalized;

        amplitude = linearRenormFactor * linearRenormFactor;
        amplitudeAtZ0 = std::pow(cosmology.sigma8 / sigma8PreNormalization, 2);
      }
    
      //! Compute the variance in a spherical top hat window
      CoordinateType calculateLinearVarianceInSphere(CoordinateType radius,
                                                     particle::species transferType = particle::species::all) const {

        CoordinateType s = 0., k, t;

        CoordinateType amp = 9. / 2. / M_PI / M_PI;
        CoordinateType kmax = std::min(kInterpolationPoints.back(), 200.0 / radius)*0.999999;
        CoordinateType kmin = kInterpolationPoints[0]*1.000001;

        CoordinateType dk = (kmax - kmin) / 50000.;
        auto &interpolator = this->speciesToTransferFunction.at(transferType);
        for (k = kmin; k < kmax; k += dk) {


          t = interpolator(k);

          // Multiply power spectrum by the fourier transform of the spherical top hat, to give the fourier transform
          // of the averaged (convolved) power spectrum over the sphere.
          s += pow(k, ns + 2.) *
               ((sin(k * radius) - k * radius * cos(k * radius)) / ((k * radius) * (k * radius) * (k * radius))) *
               ((sin(k * radius) - k * radius * cos(k * radius)) / ((k * radius) * (k * radius) * (k * radius))) * t * t;

        }


        s = sqrt(s * amp * dk);
        return s;

      }
    
  };

}

#endif
