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
#include "src/tools/numerics/fourier.hpp"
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

    //! True when a signed transfer species carries an anisotropic complex Fourier multiplier (coherent streaming)
    virtual bool hasAnisotropicTransfer(particle::species /*transferType*/) const {
      return false;
    }

    //! Unit streaming direction \hat{n} for anisotropic signed transfer functions
    virtual std::array<double, 3> getAnisotropicDirection() const {
      return {1.0, 0.0, 0.0};
    }

    //! Direction-dependent complex Fourier amplitude S(k, mu) multiplying unit white noise
    virtual std::complex<CoordinateType> complexAmplitude(CoordinateType k, CoordinateType /*mu*/,
                                                          particle::species transferType) const {
      return std::complex<CoordinateType>(signedAmplitude(k, transferType), CoordinateType(0));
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
      // For signed species it holds S(k) = sign(T) sqrt(P(k)) directly, or complex S(k, mu) with coherent streaming.
      if (isSigned && this->hasAnisotropicTransfer(transferType)) {
        const auto dir = this->getAnisotropicDirection();
        const CoordinateType kMin = grid->getFourierKmin();
        const int nyq = tools::numerics::fourier::getNyquistModeThatMustBeReal(*grid);
        P->forEachFourierCellInt([sqrtNorm, kMin, nyq, dir, this, transferType]
                                   (std::complex<CoordinateType>, int ix, int iy, int iz) {
          const CoordinateType kx = ix * kMin, ky = iy * kMin, kz = iz * kMin;
          const CoordinateType k = std::sqrt(kx * kx + ky * ky + kz * kz);
          if (k <= CoordinateType(0))
            return std::complex<CoordinateType>(0, 0);
          // Even-grid Nyquist components (+N/2 == -N/2 mod N) have zero discrete advection/gradient component along
          // that axis (matching zeldovich.hpp and ppt.hpp), keeping exact Hermitian symmetry on all Nyquist planes.
          const int ixAdv = (std::abs(ix) == nyq) ? 0 : ix;
          const int iyAdv = (std::abs(iy) == nyq) ? 0 : iy;
          const int izAdv = (std::abs(iz) == nyq) ? 0 : iz;
          const double iNorm = std::sqrt(double(ix) * ix + double(iy) * iy + double(iz) * iz);
          double muD = (ixAdv * dir[0] + iyAdv * dir[1] + izAdv * dir[2]) / iNorm;
          if (std::abs(muD) <= 1e-13) muD = 0.0;
          muD = std::clamp(muD, -1.0, 1.0);
          return this->complexAmplitude(k, CoordinateType(muD), transferType) * sqrtNorm;
        });
      } else {
        P->forEachFourierCell([norm, sqrtNorm, isSigned, this, transferType]
                                (std::complex<CoordinateType>, CoordinateType kx, CoordinateType ky,
                                 CoordinateType kz) {
          CoordinateType k = sqrt(kx * kx + ky * ky + kz * kz);
          CoordinateType value = isSigned ? this->signedAmplitude(k, transferType) * sqrtNorm
                                          : (*this)(k, transferType) * norm;
          return std::complex<CoordinateType>(value, 0);
        });
      }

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

  enum class StreamingPatchMode { None, Sigma, Kms };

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

    // --- First-order finite-temperature & coherent patch streaming modes ---
    finitetemperature::CambInput finiteTemperatureInput;
    FiniteTemperatureTable finiteTemperatureTable;
    bool haveFiniteTemperature = false;
    bool gasTemperaturePrepared = false;
    tools::numerics::Interpolator<double> gasTemperatureTransfer; //!< delta_T(z_IC) transfer, vs ln k

    StreamingPatchMode streamingPatchMode = StreamingPatchMode::None;
    double streamingPatchValue = 0.0;
    std::array<double, 3> streamingPatchDirection{1.0, 0.0, 0.0};
    bool streamingPatchDirectionSet = false;
    double barotropicSigmaVbcStartKms = 0.0;

    // Cubic-in-ln(k) splines at each mu_j in [0, 1] when coherent streaming is active
    std::vector<tools::numerics::Interpolator<double>> streamingDensityRe, streamingDensityIm;
    std::vector<tools::numerics::Interpolator<double>> streamingVelocityRe, streamingVelocityIm;
    std::vector<tools::numerics::Interpolator<double>> streamingTemperatureRe, streamingTemperatureIm;
    std::vector<tools::numerics::Interpolator<double>> streamingMatterRatioRe, streamingMatterRatioIm;
    std::vector<tools::numerics::Interpolator<double>> streamingThetaMatterRatioRe, streamingThetaMatterRatioIm;
    double streamingRatioLnKMin = 0, streamingRatioLnKMax = 0;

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

    //! Parse and cosmology-check a CAMB input written by tools/camb_finite_temperature.py. The actual ODE solve runs
    //! in prepareRelativeModes() once streaming_patch_* and all grid Nyquist wavenumbers are known.
    void setFiniteTemperatureInput(const std::string &filename, const CosmologicalParameters<CoordinateType> &cosmology) {
      const auto input = finitetemperature::CambInput::read(filename);
      validateFiniteTemperatureCosmology(input, cosmology);
      finiteTemperatureInput = input;
      haveFiniteTemperature = true;
      relativeModesPrepared = false;
      logging::entry() << "Loaded finite-temperature CAMB input " << filename << " (version " << input.version << ", "
                       << input.modes.size() << " wavenumbers, z_drag = " << input.zDrag << " -> z_start = "
                       << input.zStart << ")" << std::endl;
    }

    void validateFiniteTemperatureCosmology(const finitetemperature::CambInput &input,
                                            const CosmologicalParameters<CoordinateType> &cosmology) const {
      auto mismatch = [](double a, double b) { return std::abs(a / b - 1) > 1e-4; };
      if (mismatch(input.h, cosmology.hubble) || mismatch(input.OmegaB, cosmology.OmegaBaryons0) ||
          mismatch(input.OmegaB + input.OmegaC, cosmology.OmegaM0))
        throw std::runtime_error("finite-temperature input " + input.filename + " is for another cosmology (h = " +
                                 std::to_string(input.h) + ", Omega_b = " + std::to_string(input.OmegaB) +
                                 ", Omega_m = " + std::to_string(input.OmegaB + input.OmegaC) +
                                 "); set hubble, Ob and Om to match");
      if (std::abs(input.TCMB / cosmology.TCMB - 1) > 1e-3)
        logging::entry(logging::level::warning) << "WARNING: finite-temperature input has T_CMB = " << input.TCMB
                                                << " K, genetIC's TCMB = " << cosmology.TCMB << " K" << std::endl;
    }

    void setStreamingPatch(StreamingPatchMode mode, double value, std::array<double, 3> direction, bool directionSet) {
      streamingPatchMode = mode;
      streamingPatchValue = value;
      streamingPatchDirection = direction;
      streamingPatchDirectionSet = directionSet;
      relativeModesPrepared = false;
    }

    bool hasFiniteTemperature() const { return haveFiniteTemperature; }

    bool hasCoherentStreaming() const { return haveFiniteTemperature && finiteTemperatureTable.hasStreaming; }

    Coordinate<CoordinateType> getCoherentStreamingVelocityKms() const {
      if (!hasCoherentStreaming())
        return Coordinate<CoordinateType>(0, 0, 0);
      const double v = finiteTemperatureTable.vbcStartKms;
      const auto &d = finiteTemperatureTable.direction;
      return Coordinate<CoordinateType>(CoordinateType(v * d[0]), CoordinateType(v * d[1]), CoordinateType(v * d[2]));
    }

    //! Write the finite-temperature solution (shapes relative to delta_c at z_IC) as a text table
    void writeFiniteTemperatureTable(const std::string &filename) const {
      const auto &t = finiteTemperatureTable;
      std::ofstream out(filename);
      if (!out)
        throw std::runtime_error("Could not write " + filename);
      out << "# genetIC first-order finite-temperature solution at z = " << 1.0 / t.aStart - 1.0 << " (from "
          << t.filename << ")\n# mean T_b = " << std::setprecision(10) << t.meanTemperature << " K, mu = "
          << t.meanMolecularWeight;
      if (t.hasStreaming) {
        out << "\n# coherent streaming: V_bc(z_start) = " << t.vbcStartKms << " km/s, V_bc(z_drag) = " << t.vbcDragKms
            << " km/s, sigma_vbc(z_start) = " << barotropicSigmaVbcStartKms << " km/s, direction = ("
            << t.direction[0] << ", " << t.direction[1] << ", " << t.direction[2] << "), n_mu_angles = "
            << t.mu.size();
        out << "\n# k[h/Mpc]  (delta_b-delta_c)/delta_c[mu=0]  theta_bc/delta_c[mu=0]  delta_T/delta_c[mu=0]  "
            << "corr_delta_bc/delta_c[mu=0]  corr_theta_bc/delta_c[mu=0]  "
            << "Re[(delta_b-delta_c)/delta_c_0][mu=1]  Im[(delta_b-delta_c)/delta_c_0][mu=1]  "
            << "Re[theta_bc/delta_c_0][mu=1]  Im[theta_bc/delta_c_0][mu=1]  "
            << "Re[delta_T/delta_c_0][mu=1]  Im[delta_T/delta_c_0][mu=1]  "
            << "Re[corr_delta_bc/delta_c_CAMB][mu=1]  Im[corr_delta_bc/delta_c_CAMB][mu=1]  "
            << "Re[corr_theta_bc/delta_c_CAMB][mu=1]  Im[corr_theta_bc/delta_c_CAMB][mu=1]  "
            << "Re[delta_m/delta_m_0][mu=1]  Im[delta_m/delta_m_0][mu=1]  "
            << "Re[theta_m/theta_m_0][mu=1]  Im[theta_m/theta_m_0][mu=1]\n";
        const size_t nMu = t.mu.size();
        for (size_t i = 0; i < t.k.size(); ++i) {
          const size_t idx1 = i * nMu + (nMu - 1);
          out << t.k[i] << " " << t.ratioBc[i] << " " << t.ratioTheta[i] << " " << t.ratioT[i] << " " << t.corrBc[i]
              << " " << t.corrTheta[i] << " "
              << t.ratioBcComplex[idx1].real() << " " << t.ratioBcComplex[idx1].imag() << " "
              << t.ratioThetaComplex[idx1].real() << " " << t.ratioThetaComplex[idx1].imag() << " "
              << t.ratioTComplex[idx1].real() << " " << t.ratioTComplex[idx1].imag() << " "
              << t.corrBcComplex[idx1].real() << " " << t.corrBcComplex[idx1].imag() << " "
              << t.corrThetaComplex[idx1].real() << " " << t.corrThetaComplex[idx1].imag() << " "
              << t.ratioMatterComplex[idx1].real() << " " << t.ratioMatterComplex[idx1].imag() << " "
              << t.ratioThetaMatterComplex[idx1].real() << " " << t.ratioThetaMatterComplex[idx1].imag() << "\n";
        }
      } else {
        out << "\n# k[h/Mpc]  (delta_b-delta_c)/delta_c  theta_bc/delta_c[h km/s/Mpc]  "
            << "delta_T/delta_c  correction_delta_bc/delta_c  correction_theta_bc/delta_c[h km/s/Mpc]\n";
        for (size_t i = 0; i < t.k.size(); ++i)
          out << t.k[i] << " " << t.ratioBc[i] << " " << t.ratioTheta[i] << " " << t.ratioT[i] << " " << t.corrBc[i]
              << " " << t.corrTheta[i] << "\n";
      }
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
                              bool monofonicLegacy = false, double kMaxGrid_hMpc = 0.0) {
      // monofonIC conventions: z_target is where the transfer functions are taken (the camb_relative redshift, or
      // the main table at z_target = 0 by default), z_start is the IC redshift.
      const CambTable &table = haveRelativeTable ? relativeTable : mainTable;
      const double zTable = haveRelativeTable ? relativeTableRedshift : 0.0;
      const double c_kms = 299792.458;
      const double zStart = 1.0 / cosmology.scalefactor - 1.0;
      const double norm = table.normalisation / mainTable.normalisation;

      if ((streamingPatchMode != StreamingPatchMode::None || streamingPatchDirectionSet) && !haveFiniteTemperature)
        throw std::runtime_error("streaming_patch_sigma / streaming_patch_kms / streaming_patch_direction require "
                                 "the finite_temperature command");
      if (streamingPatchDirectionSet && streamingPatchMode == StreamingPatchMode::None)
        throw std::runtime_error("streaming_patch_direction requires streaming_patch_sigma or streaming_patch_kms");

      if (haveFiniteTemperature) {
        validateFiniteTemperatureCosmology(finiteTemperatureInput, cosmology);
        const double zFT = finiteTemperatureInput.zStart;
        if (!haveRelativeTable || std::abs(zTable - zStart) > 1e-3 * (1 + zStart))
          throw std::runtime_error("finite_temperature needs camb_relative with a CAMB table at the IC redshift (z = " +
                                   std::to_string(zStart) + "): the finite-temperature modes are the true state at "
                                   "z_start and are not transported in time");
        if (std::abs(zFT - zStart) > 1e-3 * (1 + zStart))
          throw std::runtime_error("finite-temperature input " + finiteTemperatureInput.filename + " is for z = " +
                                   std::to_string(zFT) + " but the ICs are at z = " + std::to_string(zStart));
        if (monofonicLegacy)
          throw std::runtime_error("finite_temperature cannot be combined with relative_modes_monofonic_legacy");
        if (!withVelocity)
          throw std::runtime_error("finite_temperature needs the relative velocity mode (streaming_velocity on)");
        if (!table.hasVelocity)
          throw std::runtime_error("Streaming velocity needs a 13-column (post-2015) CAMB table with v_b-v_c");

        // Barotropic 3D RMS baryon-CDM relative velocity sigma_vbc(z_start) [peculiar km/s], normalised to genetIC's s8
        double baroVarVbc = 0.0;
        for (size_t i = 0; i + 1 < table.k.size(); ++i) {
          const double k1 = table.k[i], k2 = table.k[i + 1];
          const double dlnk = std::log(k2 / k1);
          const double v1 = norm * c_kms * table.vbc[i];
          const double v2 = norm * c_kms * table.vbc[i + 1];
          baroVarVbc += 0.5 * dlnk * (std::pow(k1, ns + 3) * v1 * v1 + std::pow(k2, ns + 3) * v2 * v2);
        }
        baroVarVbc *= amplitudeAtZ0 / (2.0 * M_PI * M_PI);
        barotropicSigmaVbcStartKms = std::sqrt(std::max(0.0, baroVarVbc));

        double vbcStartKms = 0.0;
        if (streamingPatchMode == StreamingPatchMode::Sigma)
          vbcStartKms = streamingPatchValue * barotropicSigmaVbcStartKms;
        else if (streamingPatchMode == StreamingPatchMode::Kms)
          vbcStartKms = streamingPatchValue;

        if (vbcStartKms == 0.0) {
          logging::entry() << "Solving the first-order finite-temperature equations for "
                           << finiteTemperatureInput.modes.size() << " wavenumbers from z_drag = "
                           << finiteTemperatureInput.zDrag << " to z = " << finiteTemperatureInput.zStart << " ("
                           << finiteTemperatureInput.filename << ")" << std::endl;
          finiteTemperatureTable = finitetemperature::solve(finiteTemperatureInput);
        } else {
          logging::entry() << "Solving the first-order finite-temperature + coherent-streaming equations for "
                           << finiteTemperatureInput.modes.size() << " wavenumbers from z_drag = "
                           << finiteTemperatureInput.zDrag << " to z = " << finiteTemperatureInput.zStart << " ("
                           << finiteTemperatureInput.filename << ")" << std::endl;
          finiteTemperatureTable = finitetemperature::solveStreaming(
            finiteTemperatureInput, vbcStartKms, streamingPatchDirection, kMaxGrid_hMpc);
          const double fb = cosmology.OmegaBaryons0 / cosmology.OmegaM0;
          const double fc = 1.0 - fb;
          logging::entry() << "  coherent patch streaming: V_bc(z_start) = " << finiteTemperatureTable.vbcStartKms
                           << " km/s (" << (barotropicSigmaVbcStartKms > 0
                                              ? finiteTemperatureTable.vbcStartKms / barotropicSigmaVbcStartKms : 0.0)
                           << " sigma; barotropic sigma_vbc = " << barotropicSigmaVbcStartKms
                           << " km/s), V_bc(z_drag) = " << finiteTemperatureTable.vbcDragKms << " km/s, direction = ("
                           << finiteTemperatureTable.direction[0] << ", " << finiteTemperatureTable.direction[1] << ", "
                           << finiteTemperatureTable.direction[2] << "), n_mu = " << finiteTemperatureTable.mu.size()
                           << std::endl;
          logging::entry() << "  CoM bulk peculiar velocity offsets at z_start: gas +"
                           << fc * finiteTemperatureTable.vbcStartKms << " km/s, CDM -"
                           << fb * finiteTemperatureTable.vbcStartKms << " km/s along direction" << std::endl;
        }
        logging::entry() << "  mean T_b = " << finiteTemperatureTable.meanTemperature << " K, mu = "
                         << finiteTemperatureTable.meanMolecularWeight << " (T_b/mu = "
                         << finiteTemperatureTable.meanTemperature / finiteTemperatureTable.meanMolecularWeight
                         << " K) at z = " << finiteTemperatureInput.zStart << std::endl;
      }
      const FiniteTemperatureTable &ft = finiteTemperatureTable;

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

      // The relative modes are put on the normalisation of the total-matter field genetIC generates: the
      // table's delta_bc, theta_bc and delta_T are multiplied by
      //     F(k) = T_m,main(k) D(z_t)/D(0) / delta_m,table(k),   delta_m,table = delta_c + f_b delta_bc,
      // so that delta_bc/delta_m (and hence P_b/P_c) is the table's (CAMB's or the finite-temperature solve's) at
      // every k. genetIC back-scales delta_m with a radiation-free growth factor, about 2% below CAMB's own total
      // matter at z_t, and P_b/P_c would otherwise be ~1.5% low. This is done when the table is at the IC redshift
      // (always the case with finite_temperature): F is then the exact ratio of the two matter fields at z_IC. A table
      // at another redshift is transported in time as a pressureless mode, and genetIC has no model of the true matter
      // growth between z_t and z_IC to evaluate F at z_IC, so F = 1 there (and without camb_relative).
      const bool rescaleToMainNormalisation =
        haveRelativeTable && std::abs(zTable - zStart) <= 1e-3 * (1 + zStart);
      if (haveRelativeTable && !rescaleToMainNormalisation)
        logging::entry() << "  relative-mode table at z_t != z_start: delta_bc keeps CAMB's amplitude, ~2% above the "
                            "back-scaled delta_m (P_b/P_c ~1.5% low); use camb_relative at z_start to avoid this"
                         << std::endl;
      const double fbCosmo = cosmology.OmegaBaryons0 / cosmology.OmegaM0;
      const double lnkMainMin = std::log(kInterpolationPoints.front()), lnkMainMax = std::log(kInterpolationPoints.back());
      auto mainNormalisationFactor = [&](double k, double deltaC, double deltaBc) {
        if (!rescaleToMainNormalisation) return 1.0;
        const double kc = std::exp(std::min(std::max(std::log(k), lnkMainMin), lnkMainMax));
        return mainTotal(kc) * growthRatio / (deltaC + fbCosmo * deltaBc);
      };
      double sumFactor = 0;
      size_t nFactor = 0;
      std::vector<double> nodeFactor; // F(k) at each node, also applied to the streaming (mu > 0) transfers below

      for (size_t i = 0; i < kNodes.size(); ++i) {
        const double k = kNodes[i];
        double deltaT, thetaT, factor;
        if (haveFiniteTemperature) {
          const double lk = std::log(k);
          const double tc = norm * std::exp(lnCdm(lk));
          deltaT = tc * (cambBc(lk) + ftCorrBc(lk));
          thetaT = tc * (cambTheta(lk) + ftCorrTheta(lk));
          factor = mainNormalisationFactor(k, tc, deltaT);
          temperatureIC.push_back(factor * tc * ftRatioT(lk));
        } else {
          deltaT = norm * (table.baryon[i] - table.cdm[i]);
          thetaT = table.hasVelocity ? norm * k * c_kms * table.vbc[i] : 0.0;
          factor = mainNormalisationFactor(k, norm * table.cdm[i], deltaT);
        }
        deltaT *= factor;
        thetaT *= factor;
        nodeFactor.push_back(factor);
        if (k >= 0.1 && k <= 30.0) {
          sumFactor += factor;
          ++nFactor;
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

      if (rescaleToMainNormalisation && nFactor > 0)
        logging::entry() << "  relative modes put on genetIC's back-scaled total-matter normalisation: mean factor "
                         << sumFactor / nFactor << " at k = 0.1-30 h/Mpc" << std::endl;

      relativeDensityTransfer.initialise(lnk, densityIC);
      relativeVelocityTransfer.initialise(lnk, velocityIC);
      relativeDensityConstantTransfer.initialise(lnk, densityConstant);
      if (lnk.size() < 2)
        throw std::runtime_error("Relative-mode tables have fewer than two wavenumbers in common");
      gasTemperaturePrepared = haveFiniteTemperature;
      streamingDensityRe.clear(); streamingDensityIm.clear();
      streamingVelocityRe.clear(); streamingVelocityIm.clear();
      streamingTemperatureRe.clear(); streamingTemperatureIm.clear();
      streamingMatterRatioRe.clear(); streamingMatterRatioIm.clear();
      streamingThetaMatterRatioRe.clear(); streamingThetaMatterRatioIm.clear();

      if (haveFiniteTemperature && ft.hasStreaming) {
        const size_t nMu = ft.mu.size();
        const size_t nkFT = ft.k.size();
        std::vector<double> lnkFT(nkFT);
        for (size_t ik = 0; ik < nkFT; ++ik) lnkFT[ik] = std::log(ft.k[ik]);
        streamingRatioLnKMin = lnkFT.front();
        streamingRatioLnKMax = lnkFT.back();
        std::vector<double> zeroVec(lnk.size(), 0.0);
        std::vector<double> oneVecFT(nkFT, 1.0), zeroVecFT(nkFT, 0.0);

        streamingDensityRe.resize(nMu); streamingDensityIm.resize(nMu);
        streamingVelocityRe.resize(nMu); streamingVelocityIm.resize(nMu);
        streamingTemperatureRe.resize(nMu); streamingTemperatureIm.resize(nMu);
        streamingMatterRatioRe.resize(nMu); streamingMatterRatioIm.resize(nMu);
        streamingThetaMatterRatioRe.resize(nMu); streamingThetaMatterRatioIm.resize(nMu);

        // mu = 0 uses the exact isotropic vectors so mu = 0 modes match the no-streaming solution identically
        streamingDensityRe[0].initialise(lnk, densityIC);
        streamingDensityIm[0].initialise(lnk, zeroVec);
        streamingVelocityRe[0].initialise(lnk, velocityIC);
        streamingVelocityIm[0].initialise(lnk, zeroVec);
        streamingTemperatureRe[0].initialise(lnk, temperatureIC);
        streamingTemperatureIm[0].initialise(lnk, zeroVec);
        streamingMatterRatioRe[0].initialise(lnkFT, oneVecFT);
        streamingMatterRatioIm[0].initialise(lnkFT, zeroVecFT);
        streamingThetaMatterRatioRe[0].initialise(lnkFT, oneVecFT);
        streamingThetaMatterRatioIm[0].initialise(lnkFT, zeroVecFT);

        const double velFactorFromTheta = -1.0 / (std::sqrt(aIC) * velocityRatio);
        std::vector<std::vector<double>> dReAll(nMu, densityIC), dImAll(nMu, zeroVec);
        std::vector<std::vector<double>> vReAll(nMu, velocityIC), vImAll(nMu, zeroVec);
        std::vector<std::vector<double>> tReAll(nMu, temperatureIC), tImAll(nMu, zeroVec);

        for (size_t imu = 1; imu < nMu; ++imu) {
          std::vector<double> cBcRe(nkFT), cBcIm(nkFT), cThRe(nkFT), cThIm(nkFT), rTRe(nkFT), rTIm(nkFT);
          std::vector<double> rMRe(nkFT), rMIm(nkFT), rThMRe(nkFT), rThMIm(nkFT);
          for (size_t ik = 0; ik < nkFT; ++ik) {
            const size_t idx = ik * nMu + imu;
            cBcRe[ik] = ft.corrBcComplex[idx].real();
            cBcIm[ik] = ft.corrBcComplex[idx].imag();
            cThRe[ik] = ft.corrThetaComplex[idx].real();
            cThIm[ik] = ft.corrThetaComplex[idx].imag();
            rTRe[ik] = ft.ratioTComplex[idx].real();
            rTIm[ik] = ft.ratioTComplex[idx].imag();
            rMRe[ik] = ft.ratioMatterComplex[idx].real();
            rMIm[ik] = ft.ratioMatterComplex[idx].imag();
            rThMRe[ik] = ft.ratioThetaMatterComplex[idx].real();
            rThMIm[ik] = ft.ratioThetaMatterComplex[idx].imag();
          }
          streamingMatterRatioRe[imu].initialise(lnkFT, rMRe);
          streamingMatterRatioIm[imu].initialise(lnkFT, rMIm);
          streamingThetaMatterRatioRe[imu].initialise(lnkFT, rThMRe);
          streamingThetaMatterRatioIm[imu].initialise(lnkFT, rThMIm);
          tools::numerics::Interpolator<double> sBcRe, sBcIm, sThRe, sThIm, sTRe, sTIm;
          sBcRe.initialise(lnkFT, cBcRe); sBcIm.initialise(lnkFT, cBcIm);
          sThRe.initialise(lnkFT, cThRe); sThIm.initialise(lnkFT, cThIm);
          sTRe.initialise(lnkFT, rTRe);   sTIm.initialise(lnkFT, rTIm);

          for (size_t i = 0; i < kNodes.size(); ++i) {
            const double lk = lnk[i];
            const double tc = nodeFactor[i] * norm * std::exp(lnCdm(lk));
            dReAll[imu][i] = tc * (cambBc(lk) + sBcRe(lk));
            dImAll[imu][i] = tc * sBcIm(lk);
            const double thRe = tc * (cambTheta(lk) + sThRe(lk));
            const double thIm = tc * sThIm(lk);
            vReAll[imu][i] = velFactorFromTheta * thRe;
            vImAll[imu][i] = velFactorFromTheta * thIm;
            tReAll[imu][i] = tc * sTRe(lk);
            tImAll[imu][i] = tc * sTIm(lk);
          }
          streamingDensityRe[imu].initialise(lnk, dReAll[imu]);
          streamingDensityIm[imu].initialise(lnk, dImAll[imu]);
          streamingVelocityRe[imu].initialise(lnk, vReAll[imu]);
          streamingVelocityIm[imu].initialise(lnk, vImAll[imu]);
          streamingTemperatureRe[imu].initialise(lnk, tReAll[imu]);
          streamingTemperatureIm[imu].initialise(lnk, tImAll[imu]);
        }

        // Angle-averaged variances over (ln k, mu in [0, 1]) when streaming is anisotropic
        varianceDensity = 0.0;
        varianceVelocity = 0.0;
        double varianceTStream = 0.0;
        const double dmu = 1.0 / double(nMu - 1);
        for (size_t i = 0; i + 1 < lnk.size(); ++i) {
          const double k1 = std::exp(lnk[i]), k2 = std::exp(lnk[i + 1]), dlnk = lnk[i + 1] - lnk[i];
          double d2_1 = 0, d2_2 = 0, v2_1 = 0, v2_2 = 0, t2_1 = 0, t2_2 = 0;
          const double vScale1 = std::sqrt(aIC) * velocityRatio / k1;
          const double vScale2 = std::sqrt(aIC) * velocityRatio / k2;
          for (size_t imu = 0; imu < nMu; ++imu) {
            const double wm = (imu == 0 || imu == nMu - 1) ? 0.5 * dmu : dmu;
            d2_1 += wm * (dReAll[imu][i] * dReAll[imu][i] + dImAll[imu][i] * dImAll[imu][i]);
            d2_2 += wm * (dReAll[imu][i + 1] * dReAll[imu][i + 1] + dImAll[imu][i + 1] * dImAll[imu][i + 1]);
            v2_1 += wm * (vReAll[imu][i] * vReAll[imu][i] + vImAll[imu][i] * vImAll[imu][i]) * vScale1 * vScale1;
            v2_2 += wm * (vReAll[imu][i + 1] * vReAll[imu][i + 1] + vImAll[imu][i + 1] * vImAll[imu][i + 1]) * vScale2 * vScale2;
            t2_1 += wm * (tReAll[imu][i] * tReAll[imu][i] + tImAll[imu][i] * tImAll[imu][i]);
            t2_2 += wm * (tReAll[imu][i + 1] * tReAll[imu][i + 1] + tImAll[imu][i + 1] * tImAll[imu][i + 1]);
          }
          varianceDensity += 0.5 * dlnk * (std::pow(k1, ns + 3) * d2_1 + std::pow(k2, ns + 3) * d2_2);
          varianceVelocity += 0.5 * dlnk * (std::pow(k1, ns + 3) * v2_1 + std::pow(k2, ns + 3) * v2_2);
          varianceTStream += 0.5 * dlnk * (std::pow(k1, ns + 3) * t2_1 + std::pow(k2, ns + 3) * t2_2);
        }
        varianceDensity *= amplitudeAtZ0 / (2 * M_PI * M_PI);
        varianceVelocity *= amplitudeAtZ0 / (2 * M_PI * M_PI);
        gasTemperatureTransfer.initialise(lnk, temperatureIC);
        logging::entry() << "  sigma(delta_T) at z_IC over table k-range  = "
                         << std::sqrt(varianceTStream * amplitudeAtZ0 / (2 * M_PI * M_PI)) << " (angle-averaged)"
                         << std::endl;
      } else if (haveFiniteTemperature) {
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

    bool hasAnisotropicTransfer(particle::species transferType) const override {
      if (!(haveFiniteTemperature && finiteTemperatureTable.hasStreaming))
        return false;
      return transferType == particle::species::relative_density ||
             transferType == particle::species::relative_velocity ||
             transferType == particle::species::gas_temperature;
    }

    std::array<double, 3> getAnisotropicDirection() const override {
      return finiteTemperatureTable.direction;
    }

    std::complex<CoordinateType> complexAmplitude(CoordinateType k, CoordinateType mu,
                                                  particle::species transferType) const override {
      if (!relativeModesPrepared)
        throw std::runtime_error("Baryon-CDM relative modes requested before prepareRelativeModes was called");
      if (!hasAnisotropicTransfer(transferType))
        return std::complex<CoordinateType>(signedAmplitude(k, transferType), CoordinateType(0));
      if (k <= CoordinateType(0))
        return std::complex<CoordinateType>(0, 0);
      const double lnk = std::log(double(k));
      if (lnk < relativeLnKMin || lnk > relativeLnKMax)
        return std::complex<CoordinateType>(0, 0);

      const std::vector<tools::numerics::Interpolator<double>> *reSp = nullptr;
      const std::vector<tools::numerics::Interpolator<double>> *imSp = nullptr;
      if (transferType == particle::species::relative_density) {
        reSp = &streamingDensityRe; imSp = &streamingDensityIm;
      } else if (transferType == particle::species::relative_velocity) {
        reSp = &streamingVelocityRe; imSp = &streamingVelocityIm;
      } else if (transferType == particle::species::gas_temperature) {
        reSp = &streamingTemperatureRe; imSp = &streamingTemperatureIm;
      } else {
        return std::complex<CoordinateType>(signedAmplitude(k, transferType), CoordinateType(0));
      }

      const size_t nMu = finiteTemperatureTable.mu.size();
      const double absMu = std::abs(double(mu));
      double tr = 0.0, ti = 0.0;
      if (absMu == 0.0) {
        tr = (*reSp)[0](lnk);
        ti = 0.0;
      } else if (absMu >= 1.0) {
        tr = (*reSp)[nMu - 1](lnk);
        ti = (*imSp)[nMu - 1](lnk);
      } else {
        // 4-point cubic Lagrange interpolation on the uniform mu grid in [0, 1]
        const double u = absMu * double(nMu - 1);
        const int m0 = std::clamp<int>(int(std::floor(u)) - 1, 0, int(nMu) - 4);
        const double t = u - double(m0);
        const double w[4] = {-(t - 1.0) * (t - 2.0) * (t - 3.0) / 6.0,
                             +0.5 * t * (t - 2.0) * (t - 3.0),
                             -0.5 * t * (t - 1.0) * (t - 3.0),
                             +t * (t - 1.0) * (t - 2.0) / 6.0};
        for (int q = 0; q < 4; ++q) {
          tr += w[q] * (*reSp)[size_t(m0 + q)](lnk);
          ti += w[q] * (*imSp)[size_t(m0 + q)](lnk);
        }
      }
      if (mu < CoordinateType(0))
        ti = -ti;

      const double amp = std::sqrt(double(amplitudeAtZ0) * std::pow(double(k), double(ns)));
      return std::complex<CoordinateType>(CoordinateType(amp * tr), CoordinateType(amp * ti));
    }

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

    //! Evaluate complex streaming ratio R_m(k, mu) = delta_m^FT(k, mu) / delta_m^FT(k, 0)
    std::complex<CoordinateType> matterStreamingMultiplier(CoordinateType k, CoordinateType mu) const {
      return evalStreamingRatioSplines(k, mu, streamingMatterRatioRe, streamingMatterRatioIm);
    }

    //! Evaluate complex streaming velocity ratio R_{theta_m}(k, mu) = theta_m^FT(k, mu) / theta_m^FT(k, 0)
    std::complex<CoordinateType> thetaMatterStreamingMultiplier(CoordinateType k, CoordinateType mu) const {
      return evalStreamingRatioSplines(k, mu, streamingThetaMatterRatioRe, streamingThetaMatterRatioIm);
    }

    /*! \brief Apply R_m(k, mu) to the multi-level total-matter field and populate velCorrDiffField with
     *         [R_{theta_m}(k, mu) - R_m(k, mu)] * velScaleRatio * delta_m(k, 0) for first-order velocity generation.
     *
     *  Both matterField and velCorrDiffField must initially contain the unmodified isotropic matter overdensity
     *  (after any genetic modifications/constraints). Modes with mu == 0 are left bit-identical in matterField
     *  and set to exact zero in velCorrDiffField.
     */
    void applyMatterStreamingToField(fields::OutputField<DataType> &matterField,
                                     fields::OutputField<DataType> &velCorrDiffField,
                                     CoordinateType velScaleRatio) const {
      if (!hasCoherentStreaming()) return;
      matterField.toFourier();
      velCorrDiffField.toFourier();
      const auto dir = this->getAnisotropicDirection();
      for (size_t lvl = 0; lvl < matterField.getNumLevels(); ++lvl) {
        auto &fMatter = matterField.getFieldForLevel(lvl);
        auto &fVelDiff = velCorrDiffField.getFieldForLevel(lvl);
        const auto &grid = fMatter.getGrid();
        const CoordinateType kMin = grid.getFourierKmin();
        const int nyq = tools::numerics::fourier::getNyquistModeThatMustBeReal(grid);

        fVelDiff.forEachFourierCellInt([kMin, nyq, dir, velScaleRatio, this]
                                         (std::complex<CoordinateType> existingVal, int ix, int iy, int iz) {
          if (ix == 0 && iy == 0 && iz == 0)
            return std::complex<CoordinateType>(0, 0);
          const CoordinateType kx = ix * kMin, ky = iy * kMin, kz = iz * kMin;
          const CoordinateType k = std::sqrt(kx * kx + ky * ky + kz * kz);
          const int ixAdv = (std::abs(ix) == nyq) ? 0 : ix;
          const int iyAdv = (std::abs(iy) == nyq) ? 0 : iy;
          const int izAdv = (std::abs(iz) == nyq) ? 0 : iz;
          const double iNorm = std::sqrt(double(ix) * ix + double(iy) * iy + double(iz) * iz);
          double muD = (ixAdv * dir[0] + iyAdv * dir[1] + izAdv * dir[2]) / iNorm;
          if (std::abs(muD) <= 1e-13)
            return std::complex<CoordinateType>(0, 0);
          muD = std::clamp(muD, -1.0, 1.0);
          const CoordinateType mu = CoordinateType(muD);
          const auto Rm = this->matterStreamingMultiplier(k, mu);
          const auto Rth = this->thetaMatterStreamingMultiplier(k, mu);
          return existingVal * ((Rth - Rm) * velScaleRatio);
        });

        fMatter.forEachFourierCellInt([kMin, nyq, dir, this]
                                        (std::complex<CoordinateType> existingVal, int ix, int iy, int iz) {
          if (ix == 0 && iy == 0 && iz == 0)
            return existingVal;
          const CoordinateType kx = ix * kMin, ky = iy * kMin, kz = iz * kMin;
          const CoordinateType k = std::sqrt(kx * kx + ky * ky + kz * kz);
          const int ixAdv = (std::abs(ix) == nyq) ? 0 : ix;
          const int iyAdv = (std::abs(iy) == nyq) ? 0 : iy;
          const int izAdv = (std::abs(iz) == nyq) ? 0 : iz;
          const double iNorm = std::sqrt(double(ix) * ix + double(iy) * iy + double(iz) * iz);
          double muD = (ixAdv * dir[0] + iyAdv * dir[1] + izAdv * dir[2]) / iNorm;
          if (std::abs(muD) <= 1e-13)
            return existingVal;
          muD = std::clamp(muD, -1.0, 1.0);
          return existingVal * this->matterStreamingMultiplier(k, CoordinateType(muD));
        });
      }
    }

  protected:

    std::complex<CoordinateType> evalStreamingRatioSplines(
      CoordinateType k, CoordinateType mu,
      const std::vector<tools::numerics::Interpolator<double>> &reSp,
      const std::vector<tools::numerics::Interpolator<double>> &imSp) const {
      if (!hasCoherentStreaming() || k <= CoordinateType(0) || std::abs(double(mu)) <= 1e-14)
        return std::complex<CoordinateType>(CoordinateType(1), CoordinateType(0));
      const double lnkRaw = std::log(double(k));
      if (lnkRaw > streamingRatioLnKMax)
        return std::complex<CoordinateType>(CoordinateType(1), CoordinateType(0));
      const double lnk = std::max(lnkRaw, streamingRatioLnKMin);
      const size_t nMu = finiteTemperatureTable.mu.size();
      const double absMu = std::abs(double(mu));
      double tr = 0.0, ti = 0.0;
      if (absMu >= 1.0) {
        tr = reSp[nMu - 1](lnk);
        ti = imSp[nMu - 1](lnk);
      } else {
        const double u = absMu * double(nMu - 1);
        const int m0 = std::clamp<int>(int(std::floor(u)) - 1, 0, int(nMu) - 4);
        const double t = u - double(m0);
        const double w[4] = {-(t - 1.0) * (t - 2.0) * (t - 3.0) / 6.0,
                             +0.5 * t * (t - 2.0) * (t - 3.0),
                             -0.5 * t * (t - 1.0) * (t - 3.0),
                             +t * (t - 1.0) * (t - 2.0) / 6.0};
        for (int q = 0; q < 4; ++q) {
          tr += w[q] * reSp[size_t(m0 + q)](lnk);
          ti += w[q] * imSp[size_t(m0 + q)](lnk);
        }
      }
      if (mu < CoordinateType(0))
        ti = -ti;
      return std::complex<CoordinateType>(CoordinateType(tr), CoordinateType(ti));
    }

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
