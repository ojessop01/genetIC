#ifndef _CAMB_HPP_INCLUDED
#define _CAMB_HPP_INCLUDED

#include <cmath>
#include <memory>
#include <utility>
#include <map>


#include "src/cosmology/parameters.hpp"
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

      auto P = std::make_shared<fields::Field<DataType, CoordinateType>>(*grid, true);

      P->forEachFourierCell([norm, this, transferType]
                              (std::complex<CoordinateType>, CoordinateType kx, CoordinateType ky,
                               CoordinateType kz) {
        CoordinateType k = sqrt(kx * kx + ky * ky + kz * kz);
        auto spec = std::complex<CoordinateType>((*this)(k, transferType) * norm, 0);
        return spec;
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

  /*! \class CAMB
  * \brief Provides power spectra by using transfer functions from CAMB output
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
    CoordinateType amplitude; //!< Amplitude of the initial power spectrum
    CoordinateType amplitudeAtZ0; //!< As amplitude, but without the growth factor
    CoordinateType ns;        //!< tensor to scalar ratio of the initial power spectrum
    mutable CoordinateType kcamb_max_in_file; //!< Maximum CAMB wavenumber. If too small compared to grid resolution, Meszaros solution will be computed
    double fileNormalisation; //!< Value by which the transfer functions in the file were divided

    std::string relativeModeFilename; //!< CAMB file for the baryon-CDM relative modes
    double relativeModeRedshift = 0;  //!< Redshift of that file
    std::map<particle::species, tools::numerics::Interpolator<double>> relativeModeTransfer; //!< As a function of ln k
    double kmaxRelativeModes = 0; //!< Maximum wavenumber for the relative modes

  public:
    //! Import data from CAMB file and initialise the interpolation functions used to compute the transfer functions:
    CAMB(const CosmologicalParameters<CoordinateType> &cosmology, const std::string &filename) :
      relativeModeFilename(filename) {
      readLinesFromCambOutput(filename);
      for (auto i = speciesToInterpolationPoints.begin(); i != speciesToInterpolationPoints.end(); ++i) {
        this->speciesToTransferFunction[i->first].initialise(kInterpolationPoints, i->second);
      }
      ns = cosmology.ns;
      calculateOverallNormalization(cosmology);
    }

    CoordinateType operator()(CoordinateType k, particle::species transferType) const override {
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

    //! Use the specified CAMB file, for redshift z, for the baryon-CDM relative modes. (The default is the main file.)
    void setRelativeModeFile(const std::string &filename, double z) {
      relativeModeFilename = filename;
      relativeModeRedshift = z;
    }

    /*! \brief Calculate transfer functions for the baryon-CDM relative density and velocity at the initial redshift

        \param cosmology - cosmological parameters
        \param withVelocity - if true, include the relative velocity; if false, the relative density is constant in time

        If the CAMB file is for a redshift z_t other than the initial redshift, the modes are evolved between the two
        neglecting baryon pressure and photon drag. The relative velocity then decays as 1/a, and continuity gives

          delta_bc(a) = delta_bc(a_t) + theta_bc(a_t) a_t int_a^{a_t} da' / (a'^3 H(a')),   theta_bc = div v_bc.

        monofonIC uses the Einstein-de Sitter limit of this expression.

        If the file is for the initial redshift, the modes are rescaled by the ratio of genetIC's total matter transfer
        function to that in the file, so that delta_bc/delta_m is exactly as given by CAMB. The ratio differs from one
        (by about 2% at z=100) because growthFactor neglects radiation.
    */
    void prepareRelativeModes(const CosmologicalParameters<CoordinateType> &cosmology, bool withVelocity) {
      const double speedOfLight = 299792.458; // km/s
      const double a = cosmology.scalefactor;
      const double aFile = 1. / (1. + relativeModeRedshift);
      const double baryonFraction = cosmology.OmegaBaryons0 / cosmology.OmegaM0;
      const bool fileIsAtInitialRedshift = std::abs(aFile / a - 1.) < 1e-3;

      logging::entry() << "Baryon-CDM relative modes: using " << relativeModeFilename << " at z="
                       << relativeModeRedshift << std::endl;

      if (relativeModeRedshift < 30)
        logging::entry(logging::level::warning)
          << "WARNING: The baryon-CDM relative modes are scaled back from low redshift neglecting baryon pressure. This is "
          << "not suitable for hydrodynamical simulations; use camb_relative with a CAMB file for the initial redshift."
          << std::endl;

      std::vector<double> input;
      io::getBufferIgnoringColumnHeaders(input, relativeModeFilename);
      const size_t numCols = io::getNumberOfColumns(relativeModeFilename);
      if (numCols != 13 && (numCols != 7 || withVelocity))
        throw std::runtime_error("The CAMB file for the baryon-CDM relative modes must be in the 13-column (post-2015) "
                                 "format, or the 7-column format if streaming_velocity is off");

      // Integral above, by the midpoint rule in ln a. H is in h km/s/Mpc, and includes photons and massless neutrinos.
      const double Om = cosmology.OmegaM0, Ol = cosmology.OmegaLambda0;
      const double Or = 4.183e-5 * pow(cosmology.TCMB / 2.7255, 4) / (cosmology.hubble * cosmology.hubble);
      const int numSteps = 10000;
      const double dlna = std::log(aFile / a) / numSteps;
      double integral = 0;
      for (int i = 0; i < numSteps; ++i) {
        const double ai = a * std::exp((i + 0.5) * dlna);
        const double H = 100. * std::sqrt(Or / pow(ai, 4) + Om / pow(ai, 3) + (1. - Om - Ol) / (ai * ai) + Ol);
        integral += dlna / (ai * ai * H);
      }

      const double growthToFile = growthFactor(cosmologyAtRedshift(cosmology, relativeModeRedshift)) /
                                  growthFactor(cosmologyAtRedshift(cosmology, 0));
      const auto &totalMatterTransfer = speciesToTransferFunction.at(particle::species::all);

      std::vector<double> lnk, density, velocity;
      double matterRatio = 1, sumMatterRatio = 0, varDensity = 0, varVelocity = 0;
      size_t numMatterRatio = 0;

      for (size_t j = 0; j < input.size(); j += numCols) {
        const double k = input[j];
        if (k <= 0) continue;

        const double deltaC = input[j + 1] / fileNormalisation;
        double deltaBC = input[j + 2] / fileNormalisation - deltaC;
        // CAMB's v_b - v_c has the same 1/k^2 factor as the densities; theta is in h km/s/Mpc
        double thetaBC = withVelocity ? k * speedOfLight * input[j + 12] / fileNormalisation : 0;

        if (totalMatterTransfer(k) > 0) // zero outside the range of the main file
          matterRatio = totalMatterTransfer(k) * growthToFile / (deltaC + baryonFraction * deltaBC);
        if (k > 0.005 && k < 0.02) {
          sumMatterRatio += matterRatio;
          ++numMatterRatio;
        }

        if (fileIsAtInitialRedshift) {
          deltaBC *= matterRatio;
          thetaBC *= matterRatio;
        }
        deltaBC += thetaBC * aFile * integral;
        thetaBC *= aFile / a;

        // Contributions to the variances, by the trapezium rule in ln k
        lnk.push_back(std::log(k));
        density.push_back(deltaBC);
        velocity.push_back(thetaBC);
        if (lnk.size() > 1) {
          const size_t n = lnk.size() - 1;
          for (size_t i : {n - 1, n}) {
            const double weight = 0.5 * (lnk[n] - lnk[n - 1]) * amplitudeAtZ0 * std::exp((ns + 3) * lnk[i]) / (2 * M_PI * M_PI);
            varDensity += weight * density[i] * density[i];
            varVelocity += weight * velocity[i] * velocity[i] * std::exp(-2 * lnk[i]);
          }
        }
      }

      if (lnk.size() < 3)
        throw std::runtime_error("The CAMB file for the baryon-CDM relative modes has insufficient points");

      // The ratio can differ from one by about 10% at high redshift, because growthFactor neglects radiation
      if (numMatterRatio > 0 && std::abs(sumMatterRatio / numMatterRatio - 1) > 0.2)
        logging::entry(logging::level::warning)
          << "WARNING: The large-scale matter power in " << relativeModeFilename << " does not match the main CAMB file. "
          << "Check that the cosmology is the same and that the redshift given is correct." << std::endl;

      logging::entry() << "  sigma(delta_bc) = " << std::sqrt(varDensity) << std::endl;
      if (withVelocity)
        logging::entry() << "  sigma(v_bc) = " << std::sqrt(varVelocity) << " km/s" << std::endl;

      // Convert theta_bc to a field for which genetIC's Zeldovich velocity (in units of km a^1/2 s^-1) is v_bc
      for (auto &v : velocity)
        v *= -1. / (std::sqrt(a) * zeldovichVelocityToOffsetRatio(cosmology));

      relativeModeTransfer[particle::species::relative_density].initialise(lnk, density);
      relativeModeTransfer[particle::species::relative_velocity].initialise(lnk, velocity);
      kmaxRelativeModes = std::exp(lnk.back());
    }

  protected:

      //! \brief This function imports data from a CAMB file, supplied as a file-name string argument (filename).
      //! Both pre-2015 and post-2015 formats can be used, and the function will detect which.
      void readLinesFromCambOutput(std::string filename) {
        kInterpolationPoints.clear();
        speciesToInterpolationPoints.clear();

        // Dealing with the update of the CAMB TF output. Both are kept for backward compatibility.
        const int c_old_camb = 7; // number of columns in camb transfer function pre 2015
        const int c_new_camb = 13; // number of columns in camb transfer function post 2015
        int numCols;
        size_t j;

        // Import data from CAMB file:
        std::vector<double> input;
        io::getBufferIgnoringColumnHeaders(input, filename);

        // Check whether the input file is in the pre-2015 or post-2015 format (and throw an error if it is neither).
        numCols = io::getNumberOfColumns(filename);

        if (numCols == c_old_camb) {
#ifdef DEBUG_INFO
          logging::entry() << "Using pre 2015 CAMB transfer function" << std::endl;
#endif
        } else if (numCols == c_new_camb) {
#ifdef DEBUG_INFO
          logging::entry() << "Using post 2015 CAMB transfer function" << std::endl;
#endif
        } else {
          throw std::runtime_error("CAMB transfer file doesn't have a sensible number of columns");
        }


        fileNormalisation = input[1];
        CoordinateType transferNormalisation = input[1]; // to normalise CAMB transfer function so T(0)= 1, doesn't matter if we normalise here in terms of accuracy, but feels more natural
        // Copy file into vectors. Normalise both so that the DM tranfer function starts at 1.
        for (j = 0; j < input.size() / numCols; j++) {
          if (input[numCols * j] > 0) {
            // hard-coded to first two columns of CAMB file -
            kInterpolationPoints.push_back(CoordinateType(input[numCols * j]));
            for (auto i = speciesToCambColumn.begin(); i != speciesToCambColumn.end(); ++i) {
              speciesToInterpolationPoints[i->first].push_back(CoordinateType(input[numCols * j + i->second]) / transferNormalisation);
            }
          } else continue;
        }

        kcamb_max_in_file = kInterpolationPoints.back();

      }

    //! Calculate the theoretical power spectrum for a given grid
    std::shared_ptr<fields::Field<DataType, CoordinateType>>
    getPowerSpectrumForGridUncached(std::shared_ptr<const grids::Grid<CoordinateType>> grid,
                                    particle::species transferType = particle::species::dm) const override {

      if (particle::isRelativeMode(transferType))
        return getRelativeModeAmplitudeForGrid(*grid, transferType);

      auto P = PowerSpectrum<DataType>::getPowerSpectrumForGridUncached(grid, transferType);

      if (kcamb_max_in_file == std::numeric_limits<CoordinateType>().max()) {
        logging::entry(logging::level::warning) << "WARNING: Maximum k in CAMB input file is insufficient" << std::endl
                  << "*        You therefore have zero power in some of your modes, which is almost certainly not what you want" << std::endl
                  << "*        You need to generate a transfer function that reaches higher k." << std::endl
                  << "*        The current grid reaches k = " << grid->getFourierKmax() << " h/Mpc" << std::endl;
      }

      return P;

    }

    //! Calculate the signed amplitude, by which white noise is multiplied to give a baryon-CDM relative mode
    std::shared_ptr<fields::Field<DataType, CoordinateType>>
    getRelativeModeAmplitudeForGrid(const grids::Grid<CoordinateType> &grid, particle::species transferType) const {
      const auto &transfer = relativeModeTransfer.at(transferType);
      const double norm = amplitudeAtZ0 * PowerSpectrum<DataType>::getPowerSpectrumNormalizationForGrid(grid);

      if (grid.getFourierKmax() > kmaxRelativeModes)
        logging::entry(logging::level::warning)
          << "WARNING: The CAMB file for the baryon-CDM relative modes stops at k = " << kmaxRelativeModes
          << " h/Mpc, but the grid reaches k = " << grid.getFourierKmax() << " h/Mpc" << std::endl;

      auto result = std::make_shared<fields::Field<DataType, CoordinateType>>(grid, true);
      result->forEachFourierCell([&transfer, norm, this]
                                   (std::complex<CoordinateType>, CoordinateType kx, CoordinateType ky,
                                    CoordinateType kz) {
        const double k = sqrt(kx * kx + ky * ky + kz * kz);
        return std::complex<CoordinateType>(k > 0 ? std::sqrt(norm * std::pow(k, ns)) * transfer(std::log(k)) : 0, 0);
      });
      return result;
    }

      //! Return the cosmology-dependent part of the normalisation of the power spectrum.
      void calculateOverallNormalization(const CosmologicalParameters<CoordinateType> &cosmology) {
        CoordinateType ourGrowthFactor = growthFactor(cosmology);
        CoordinateType growthFactorNormalized = ourGrowthFactor / growthFactor(cosmologyAtRedshift(cosmology, 0));
        CoordinateType sigma8PreNormalization = calculateLinearVarianceInSphere(8.);
        CoordinateType linearRenormFactor = (cosmology.sigma8 / sigma8PreNormalization) * growthFactorNormalized;

        amplitude = linearRenormFactor * linearRenormFactor;
        amplitudeAtZ0 = pow(cosmology.sigma8 / sigma8PreNormalization, 2);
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
