#include <sys/stat.h>
#include <src/simulation/particles/multilevelgenerator.hpp>
#include "src/simulation/particles/relativemodes.hpp"
#include "src/simulation/particles/ppt.hpp"
#include "src/simulation/particles/offsetgenerator.hpp"
#include "src/simulation/particles/lpt.hpp"
#include <src/simulation/multilevelgrid/mask.hpp>
#include "src/tools/memmap.hpp"
#include "src/cosmology/parameters.hpp"
#include <memory>
#include <vector>
#include <algorithm>
#include <string>
#include <cmath>
#include <iomanip>
#include <fstream>
#include "src/simulation/particles/species.hpp"

namespace io {
  namespace grafic {

    /*! \namespace io::grafic
        \brief Classes to handle output of particles in the grafic format.
    */

    using std::ofstream;

    /*! \struct io_header_grafic
        \brief Contains data for grafic-format headers.
    */
    struct io_header_grafic {
      int nx, ny, nz;
      float dx;
      float xOffset, yOffset, zOffset;
      float scalefactor;
      float omegaM, omegaL, h0;
    } header_grafic;

    /*! \class GraficOutput
        \brief Export initial conditions in grafIC format, most likely for use with RAMSES.

     * WARNING: Grafic as described in Bertschinger 2001 uses "Mpc a" for header lengths and displacements, and
       "proper km s**-1" for velocities.
       However, RAMSES expects "Mpc a" for header, "Mpc a h^-1" for displacements and "proper km s**-1" for velocities,
       hence the need for the following three conversion factors.
       Beware of these units if using the displacements for other purposes than Ramses.
     */
    /*! \struct RelativeModeGasOptions
        \brief How the Eulerian gas fields are written when baryon-CDM relative modes are on (as monofonIC grafic2).

        useSPT = false (default): gas density and velocity from propagator perturbation theory (PPT), monofonIC's
        default for grafic; useSPT = true: linear SPT, delta_b = delta_m + f_c delta_bc, v_b = v_m + f_c v_bc.
        legacy reproduces monofonIC exactly: in PPT the amplitude uses delta_bc without its transport term
        (densityConstant) and the gas gets no v_bc; in SPT the gas density is delta_m alone. */
    template<typename DataType>
    struct RelativeModeGasOptions {
      bool useSPT = false;
      bool legacy = false;
      std::shared_ptr<particle::CombinedScalarField<DataType>> densityConstant;
    };

    template<typename DataType, typename T=tools::datatypes::strip_complex<DataType>>
    class GraficOutput {
    protected:
      std::string outputFilename; //!< Filename used for the output files.
      multilevelgrid::MultiLevelGrid<DataType> context; //!< Multi-level context for grafic output.
      particle::SpeciesToGeneratorMap<DataType> generators; //!< Vector of generators used to create particles of different species.
      const cosmology::CosmologicalParameters<T> &cosmology; //!< Struct containing cosmological parameters.
      multilevelgrid::GraficMask<DataType, T> *mask; //!< Grafic mask to be used.
      std::vector<std::shared_ptr<fields::OutputField<DataType>>> outputFields; //!< Vector of output fields (needed for baryon overdensity).

      T pvarValue; //!< Passive variable.

      T lengthFactorHeader; //!< Multiplicative factor from internal units to GRAFIC/RAMSES header units
      T lengthFactorDisplacements; //!< Multiplicative factor from internal position units to GRAFIC/RAMSES displacement units
      T velFactor; //!< Multiplicative factor from internal velocity units to GRAFIC output velocities.
      size_t iordOffset; //!< Offset for converting grid indices on each level into global grid cell indices.


      // --- Baryon-CDM relative modes (nullptr when disabled) ---
      std::shared_ptr<particle::CombinedScalarField<DataType>> relativeDensity; //!< delta_bc
      std::shared_ptr<particle::AbstractMultiLevelParticleGenerator<DataType>> relativeVelocity; //!< velocities = v_bc
      RelativeModeGasOptions<DataType> gasOptions; //!< PPT / SPT gas and monofonIC legacy conventions
      std::shared_ptr<particle::CombinedScalarField<DataType>> gasTemperature; //!< delta_T (finite_temperature only)
      Coordinate<T> bulkRelativeVelocityKms{0, 0, 0}; //!< Uniform patch V_bc(z_start) in proper peculiar km/s
      bool hasBulkVelocity = false;

      // --- Cosmological mass fractions ---
      T fbaryon; //!< Omega_b / Omega_m
      T fc;    //!< Omega_cdm / Omega_m

    public:
      /*! \brief Constructor

          \param fname - filename used for output.
          \param levelContext - multi-level context object used internally.
          \param particleGenerators - particle generators for each particle species.
          \param cosmology - struct storing cosmological parameters.
          \param pvarValue - value of passive variable.
          \param center - location of center of the simulation.
          \param subsample - factor to subsample dark matter by.
          \param supersample - factor to supersample dark matter by.
          \param input_mask - masks used on each level.
          \param outFields - vector of output overdensity fields (needed for baryon output).
          \param relDensity - baryon-CDM relative density delta_bc, or nullptr
          \param relVelocity - generator whose velocities are the baryon-CDM relative velocity v_bc, or nullptr

          With relative modes, for every cell (f_b = Omega_b/Omega_m, f_c = 1 - f_b):
            ic_deltab = delta_m + f_c delta_bc,   ic_deltac = delta_m - f_b delta_bc,
            ic_massc  = f_c (1 - f_b delta_bc),
            ic_velb   = v_m + f_c v_bc,           ic_velc   = v_m - f_b v_bc.
          Without them, both species follow the total matter and ic_massc = f_c.
      */
      GraficOutput(const std::string &fname,
                   multilevelgrid::MultiLevelGrid<DataType> &levelContext,
                   const particle::SpeciesToGeneratorMap<DataType> &particleGenerators,
                   const cosmology::CosmologicalParameters<T> &cosmology,
                   std::shared_ptr<particle::CombinedScalarField<DataType>> relDensity,
                   std::shared_ptr<particle::AbstractMultiLevelParticleGenerator<DataType>> relVelocity,
                   RelativeModeGasOptions<DataType> gasOpts,
                   const T pvarValue,
                   Coordinate<T> center,
                   size_t subsample,
                   size_t supersample,
                   std::vector<std::vector<size_t>> &input_mask,
                   std::vector<std::shared_ptr<fields::OutputField<DataType>>> outFields,
                   std::shared_ptr<particle::CombinedScalarField<DataType>> gasTemp = nullptr,
                   Coordinate<T> bulkVbcKms = {0, 0, 0}) :
        outputFilename(fname),
        cosmology(cosmology),
        pvarValue(pvarValue),
        relativeDensity(relDensity),
        relativeVelocity(relVelocity),
        gasOptions(gasOpts),
        gasTemperature(gasTemp),
        bulkRelativeVelocityKms(bulkVbcKms),
        hasBulkVelocity(bulkVbcKms.x != T(0) || bulkVbcKms.y != T(0) || bulkVbcKms.z != T(0)),
        fbaryon(T(0)),
        fc(T(0)) {

        this->generators = particleGenerators;
        this->outputFields = outFields;

        levelContext.copyContextWithCenteredIntermediate(context, center, 2, subsample, supersample);

        mask = new multilevelgrid::GraficMask<DataType, T>(&context, input_mask);
        mask->calculateMask();

        lengthFactorHeader = 1. / cosmology.hubble; // Gadget Mpc a h^-1 -> GrafIC file Mpc a
        lengthFactorDisplacements = 1.; // Mpc a h^-1 expected.
        velFactor = std::pow(cosmology.scalefactor, 0.5f); // Gadget km s^-1 a^1/2 -> GrafIC km s^-1

        const T OmegaM0 = cosmology.OmegaM0;
        const T OmegaB0 = cosmology.OmegaBaryons0;

        fbaryon = OmegaB0 / OmegaM0;
        fc    = (OmegaM0 - OmegaB0) / OmegaM0;
      }

      //! \brief Output particles on all levels
      void write() {
        iordOffset = 0;

        for (size_t level = 0; level < this->context.getNumLevels(); ++level) {
          writeGrid(this->context.getGridForLevel(level), level);
        }

        if (gasTemperature) {
          const double Tb = cosmology.gasTemperatureAtIC;
          const double mu = cosmology.gasMeanMolecularWeight;
          const double T2 = (mu > 0.0) ? (Tb / mu) : 0.0;
          const double vbcMag = std::sqrt(double(bulkRelativeVelocityKms.x * bulkRelativeVelocityKms.x +
                                                 bulkRelativeVelocityKms.y * bulkRelativeVelocityKms.y +
                                                 bulkRelativeVelocityKms.z * bulkRelativeVelocityKms.z));
          const std::string metaFilename = outputFilename + "_temperature.txt";
          std::ofstream meta(metaFilename);
          if (!meta)
            throw std::runtime_error("Could not write grafic gas temperature metadata file " + metaFilename);
          meta << std::setprecision(12)
               << "# genetIC grafic gas temperature metadata (first-order finite-temperature ICs)\n"
               << "# RAMSES sets T/mu = (1 + ic_tempb) * T2_start; set T2_start_ic = " << T2
               << " in &INIT_PARAMS to match the IC mean T_b/mu.\n"
               << "z_start = " << cosmology.redshift << "\n"
               << "a_start = " << cosmology.scalefactor << "\n"
               << "T_b_K = " << Tb << "\n"
               << "mu = " << mu << "\n"
               << "T2_start_K = " << T2 << "\n"
               << "V_bc_kms = " << vbcMag << "\n"
               << "V_bc_x_kms = " << bulkRelativeVelocityKms.x << "\n"
               << "V_bc_y_kms = " << bulkRelativeVelocityKms.y << "\n"
               << "V_bc_z_kms = " << bulkRelativeVelocityKms.z << "\n";
          logging::entry() << "  grafic gas temperature: wrote ic_tempb (= delta_T) on all " << context.getNumLevels()
                           << " level(s) and " << metaFilename << " (mean T_b = " << Tb << " K, mu = " << mu
                           << ", T_b/mu = " << T2 << " K)" << std::endl;
        }
      }

    protected:

      //! \brief Output particles on a specified level
      /*!
      \param targetGrid - pointer to grid for specified level
      \param level - level to output.
      */
      void writeGrid(const grids::Grid<T> &targetGrid, size_t level) {

        auto evaluator_dm = generators[particle::dm]->makeParticleEvaluatorForGrid(targetGrid);
        auto overdensityFieldEvaluator = generators[particle::baryon]->makeOverdensityEvaluatorForGrid(targetGrid);
        auto relativeDensityEvaluator =
          relativeDensity ? relativeDensity->makeEvaluatorForGrid(targetGrid) : nullptr;
        auto relativeVelocityEvaluator =
          relativeVelocity ? relativeVelocity->makeParticleEvaluatorForGrid(targetGrid) : nullptr;
        auto gasTemperatureEvaluator =
          gasTemperature ? gasTemperature->makeEvaluatorForGrid(targetGrid) : nullptr;
        const float fb = static_cast<float>(fbaryon), fcdm = static_cast<float>(fc);
        const Coordinate<float> bulkVbc(static_cast<float>(bulkRelativeVelocityKms.x),
                                        static_cast<float>(bulkRelativeVelocityKms.y),
                                        static_cast<float>(bulkRelativeVelocityKms.z));

        // PPT gas (relative modes on, grafic_use_spt off): computed for the whole grid first
        const bool usePPT = relativeDensityEvaluator && !gasOptions.useSPT;
        std::vector<double> pptRho;
        std::array<std::vector<double>, 3> pptVel;
        if (usePPT)
          computePPTGas(targetGrid, level, *evaluator_dm, *overdensityFieldEvaluator, *relativeDensityEvaluator,
                        pptRho, pptVel);

        const grids::Grid<T> &baseGrid = context.getGridForLevel(0);
        size_t effective_size = tools::getRatioAndAssertPositiveInteger(
                                  baseGrid.cellSize * baseGrid.size,
                                  targetGrid.cellSize);

        tools::progress::ProgressBar pb("write grid " + std::to_string(effective_size), targetGrid.size);

        std::string thisGridFilename = outputFilename + "_" + std::to_string(effective_size);
        mkdir(thisGridFilename.c_str(), 0777);

        // The float fields, in a fixed logical order. The baryon-specific files (ic_velb*, ic_deltac, ic_massc) are
        // written only with relative modes on: without them velb = velc, deltac = deltab and massc = f_c, which is what
        // RAMSES assumes when they are absent, and the output stays identical to upstream genetIC.
        // With finite_temperature on, ic_tempb = delta_T (fractional gas temperature fluctuation; at z ~ 100 residual
        // x_e ~ 3e-4 makes |delta_(1/mu) / delta_T| < 1e-4, and RAMSES-RT recomputes equilibrium mu at startup) is
        // written on every level with identical header, centering/offsets and zoom handling as ic_deltab.
        const std::vector<std::string> fieldNames = {
          "ic_velcx", "ic_velcy", "ic_velcz",
          "ic_velbx", "ic_velby", "ic_velbz",
          "ic_poscx", "ic_poscy", "ic_poscz",
          "ic_deltab", "ic_refmap", "ic_pvar_00001",
          "ic_deltac", "ic_massc", "ic_tempb"};
        const bool writeBaryonFields = static_cast<bool>(relativeDensity);
        const bool writeTempField = static_cast<bool>(gasTemperatureEvaluator);
        std::vector<int> slot(fieldNames.size(), -1);   // logical field -> index in files, or -1 if not written
        std::vector<tools::MemMapFileWriter> files;
        for (size_t m = 0; m < fieldNames.size(); ++m) {
          const bool baryonOnly = (m >= 3 && m <= 5) || m == 12 || m == 13;
          if (baryonOnly && !writeBaryonFields) continue;
          if (m == 14 && !writeTempField) continue;
          slot[m] = static_cast<int>(files.size());
          files.emplace_back(thisGridFilename + "/" + fieldNames[m]);
          writeHeaderForGrid(files.back(), targetGrid);
        }
        const size_t idFile = files.size();
        files.emplace_back(thisGridFilename + "/ic_particle_ids");
        writeHeaderForGrid(files.back(), targetGrid);

        std::string massError;
        // Fill each slice in memory and write it with a single write call per file; creating a memory map per
        // slice was slow on network file systems
        std::vector<std::vector<float>> varSlices(idFile, std::vector<float>(targetGrid.size2));
        std::vector<size_t> idSlice(targetGrid.size2);

        for (size_t i_z = 0; i_z < targetGrid.size; ++i_z) {
          pb.tick();

#pragma omp parallel for
        for (size_t i_y = 0; i_y < targetGrid.size; ++i_y) {
          for (size_t i_x = 0; i_x < targetGrid.size; ++i_x) {
        
            size_t i = targetGrid.getIndexFromCoordinateNoWrap(i_x, i_y, i_z);
            size_t global_index = i + iordOffset;
            auto particle = evaluator_dm->getParticleNoOffset(i);
        
            Coordinate<float> velScaled(particle.vel * velFactor);
            Coordinate<float> posScaled(particle.pos * lengthFactorDisplacements);
        
            float deltam = (*overdensityFieldEvaluator)[i];
            float deltabc = relativeDensityEvaluator ?
                            static_cast<float>(tools::datatypes::real_part_if_complex((*relativeDensityEvaluator)[i])) : 0.0f;
            Coordinate<float> vbc;
            if (relativeVelocityEvaluator)
              vbc = Coordinate<float>(relativeVelocityEvaluator->getParticleNoOffset(i).vel * velFactor);

            // Both species share the total-matter displacement; the relative mode is in densities/masses/velocities
            float deltab = deltam + ((gasOptions.legacy && !usePPT) ? 0.0f : fcdm * deltabc); // legacy SPT: delta_m
            float deltac = deltam - fb * deltabc;
            const size_t ippt = (i_x * targetGrid.size + i_y) * targetGrid.size + i_z;
            if (usePPT)
              deltab = static_cast<float>(pptRho[ippt]);
            float massc  = fcdm * (1.0f - fb * deltabc);
            if (relativeDensityEvaluator && !(massc > 0.0f && (1.0f + fcdm * deltabc) > 0.0f)) {
#pragma omp critical
              if (massError.empty())
                massError = "Non-positive species mass factor in grafic output from baryon-CDM delta_bc";
            }

              float maskVal = this->mask->isInMask(level, i);
              float pvar = pvarValue * maskVal;
              
              size_t file_index = i_y * targetGrid.size + i_x;

              float velcx = velScaled.x - fb * vbc.x;
              float velcy = velScaled.y - fb * vbc.y;
              float velcz = velScaled.z - fb * vbc.z;

              float velbx = velScaled.x + fcdm * vbc.x;
              float velby = velScaled.y + fcdm * vbc.y;
              float velbz = velScaled.z + fcdm * vbc.z;
              if (usePPT) {
                // legacy: monofonIC writes no v_bc into the PPT gas
                const float c = gasOptions.legacy ? 0.0f : fcdm;
                velbx = static_cast<float>(pptVel[0][ippt]) + c * vbc.x;
                velby = static_cast<float>(pptVel[1][ippt]) + c * vbc.y;
                velbz = static_cast<float>(pptVel[2][ippt]) + c * vbc.z;
              }
              if (hasBulkVelocity) {
                velcx -= fb * bulkVbc.x;
                velcy -= fb * bulkVbc.y;
                velcz -= fb * bulkVbc.z;
                velbx += fcdm * bulkVbc.x;
                velby += fcdm * bulkVbc.y;
                velbz += fcdm * bulkVbc.z;
              }

              // CDM velocities
              if (slot[0] >= 0) varSlices[slot[0]][file_index] = velcx;
              if (slot[1] >= 0) varSlices[slot[1]][file_index] = velcy;
              if (slot[2] >= 0) varSlices[slot[2]][file_index] = velcz;

              // Baryon velocities
              if (slot[3] >= 0) varSlices[slot[3]][file_index] = velbx;
              if (slot[4] >= 0) varSlices[slot[4]][file_index] = velby;
              if (slot[5] >= 0) varSlices[slot[5]][file_index] = velbz;

              // CDM Positions
              if (slot[6] >= 0) varSlices[slot[6]][file_index] = posScaled.x;
              if (slot[7] >= 0) varSlices[slot[7]][file_index] = posScaled.y;
              if (slot[8] >= 0) varSlices[slot[8]][file_index] = posScaled.z;

              // Scalar Fields
              if (slot[9] >= 0) varSlices[slot[9]][file_index] = deltab;
              if (slot[10] >= 0) varSlices[slot[10]][file_index] = maskVal;
              if (slot[11] >= 0) varSlices[slot[11]][file_index] = pvar;
              if (slot[12] >= 0) varSlices[slot[12]][file_index] = deltac;
              if (slot[13] >= 0) varSlices[slot[13]][file_index] = massc;
              if (slot[14] >= 0)
                varSlices[slot[14]][file_index] =
                  static_cast<float>(tools::datatypes::real_part_if_complex((*gasTemperatureEvaluator)[i]));

              // CDM particle IDs
              idSlice[file_index] = global_index;
            }
          }

          for (size_t m = 0; m < idFile; ++m)
            files[m].writeFortran(varSlices[m].data(), targetGrid.size2);
          files[idFile].writeFortran(idSlice.data(), targetGrid.size2);
        }
        if (!massError.empty())
          throw std::runtime_error(massError);

        iordOffset += targetGrid.size3;
      }

      /*! \brief Gas density and velocity on targetGrid from PPT (see ppt.hpp), in grafic units (km/s).

          Arrays are indexed (x, y, z) row-major. On the periodic base grid this is monofonIC's PPT exactly. On zoom
          grids the potential comes from the grid's own overdensity by FFT; the grid-mean density and the grid-mean
          displacement, which that FFT drops, are restored exactly (the pattern is advected by the mean displacement).
          Residual edge effects are second order and confined to a few cells at the grid boundary. */
      void computePPTGas(const grids::Grid<T> &targetGrid, size_t level, particle::ParticleEvaluator<DataType> &dm,
                         fields::EvaluatorBase<DataType, T> &deltaEval, fields::EvaluatorBase<DataType, T> &dbcEval,
                         std::vector<double> &rho, std::array<std::vector<double>, 3> &vel) {
        const int n = static_cast<int>(targetGrid.size);
        const size_t N = size_t(n) * n * n;
        const double h = targetGrid.cellSize;
        std::shared_ptr<fields::EvaluatorBase<DataType, T>> constEval;
        if (gasOptions.legacy && gasOptions.densityConstant)
          constEval = gasOptions.densityConstant->makeEvaluatorForGrid(targetGrid);
        std::vector<double> delta(N), amp2(N);
        double meanDelta = 0;
        std::array<double, 3> meanDisp = {0, 0, 0};
#pragma omp parallel for reduction(+ : meanDelta)
        for (int x = 0; x < n; ++x)
          for (int y = 0; y < n; ++y)
            for (int z = 0; z < n; ++z) {
              const size_t i = targetGrid.getIndexFromCoordinateNoWrap(x, y, z);
              const size_t j = particle::ppt::at(n, x, y, z);
              delta[j] = tools::datatypes::real_part_if_complex(deltaEval[i]);
              const double dbc = tools::datatypes::real_part_if_complex(constEval ? (*constEval)[i] : dbcEval[i]);
              amp2[j] = 1.0 + fc * dbc;
              meanDelta += delta[j];
            }
        meanDelta /= double(N);
        // grid-mean displacement, in parallel: each evaluation can be expensive (supersampled levels, streaming
        // velocity correction)
        double meanDispX = 0, meanDispY = 0, meanDispZ = 0;
#pragma omp parallel for reduction(+ : meanDispX, meanDispY, meanDispZ)
        for (int x = 0; x < n; ++x)
          for (int y = 0; y < n; ++y)
            for (int z = 0; z < n; ++z) {
              auto p = dm.getParticleNoOffset(targetGrid.getIndexFromCoordinateNoWrap(x, y, z)).pos;
              meanDispX += p.x;
              meanDispY += p.y;
              meanDispZ += p.z;
            }
        meanDisp = {meanDispX / double(N), meanDispY / double(N), meanDispZ / double(N)};
        const bool periodic = std::abs(targetGrid.cellSize * targetGrid.size - targetGrid.periodicDomainSize) <
                              1e-6 * targetGrid.periodicDomainSize;
        std::array<std::vector<double>, 3> dispVel;
        // Higher-order LPT (Hahn, Rampf & Uhlemann 2021; monofonIC): the gas phase includes the 2LPT potential, built
        // from the same Psi_2 the particles get, and the current is normalised with the LPT first-order factor.
        // Unwrap velocity-offset and streaming-velocity-correction wrappers to reach the LPT evaluator;
        // uniform offsets and spatially varying Delta v_m(q) are added back explicitly below.
        const particle::ParticleEvaluator<DataType> *base = &dm;
        const particle::VelocityCorrectionEvaluator<DataType> *velCorr = nullptr;
        Coordinate<T> velOffsetInternal(0, 0, 0);
        while (true) {
          if (auto off = dynamic_cast<const particle::OffsetEvaluator<DataType> *>(base)) {
            const auto vo = off->getVelOffset();
            velOffsetInternal.x += tools::datatypes::real_part_if_complex(vo.x);
            velOffsetInternal.y += tools::datatypes::real_part_if_complex(vo.y);
            velOffsetInternal.z += tools::datatypes::real_part_if_complex(vo.z);
            base = off->getUnderlying().get();
          } else if (auto vc = dynamic_cast<const particle::VelocityCorrectionEvaluator<DataType> *>(base)) {
            velCorr = vc;
            base = vc->getUnderlying().get();
          } else {
            break;
          }
        }
        auto lpt = dynamic_cast<const particle::LPTParticleEvaluator<DataType, T> *>(base);
        std::vector<double> phi2;
        if (lpt && lpt->getLPTOrder() >= 2) {
          std::array<std::vector<double>, 3> psi2;
          for (int d = 0; d < 3; ++d) psi2[d].assign(N, 0);
#pragma omp parallel for
          for (int x = 0; x < n; ++x)
            for (int y = 0; y < n; ++y)
              for (int z = 0; z < n; ++z) {
                const auto q = lpt->getPsi2NoOffset(targetGrid.getIndexFromCoordinateNoWrap(x, y, z));
                const size_t j = particle::ppt::at(n, x, y, z);
                psi2[0][j] = q.x; psi2[1][j] = q.y; psi2[2][j] = q.z;
              }
          phi2 = particle::ppt::potentialFromDisplacement(psi2, n, h);
        }
        const double s = particle::ppt::evolve(n, h, delta, amp2, rho, dispVel, phi2.empty() ? nullptr : &phi2);
        if (!periodic) {
          particle::ppt::shift(rho, n, h, meanDisp);
          for (int d = 0; d < 3; ++d) particle::ppt::shift(dispVel[d], n, h, meanDisp);
        }
        const double ratio = (lpt ? lpt->getVfac1() : cosmology::zeldovichVelocityToOffsetRatio(cosmology)) *
                             velFactor; // -> grafic km/s
        for (int d = 0; d < 3; ++d) vel[d].assign(N, 0);
#pragma omp parallel for
        for (int x = 0; x < n; ++x)
          for (int y = 0; y < n; ++y)
            for (int z = 0; z < n; ++z) {
              const size_t i = targetGrid.getIndexFromCoordinateNoWrap(x, y, z);
              const size_t j = particle::ppt::at(n, x, y, z);
              if (!periodic) rho[j] += meanDelta;
              const Coordinate<T> dvCorr = velCorr ? velCorr->getVelocityDelta(i) : Coordinate<T>(0, 0, 0);
              for (int d = 0; d < 3; ++d) {
                double vCell = ratio * (dispVel[d][j] + (periodic ? 0.0 : meanDisp[d])) +
                               velOffsetInternal[d] * velFactor;
                if (velCorr) vCell += dvCorr[d] * velFactor;
                vel[d][j] = vCell;
              }
            }
        logging::entry() << "  grafic level " << level << ": PPT gas, hbar*D+ = " << s << " (Mpc/h)^2"
                         << (periodic ? " (periodic)" : ", grid-mean delta and displacement restored") << std::endl;
      }

      //! \brief Output the header for a given level of the simulation.
      /*!
      Every file gets the same header.
      */
      void writeHeaderForGrid(tools::MemMapFileWriter &file,
                              const grids::Grid<T> &targetGrid) {
        io_header_grafic header = getHeaderForGrid(targetGrid);
        int header_length = static_cast<int>(sizeof(io_header_grafic));
        file.write<int>(header_length);
        file.write<io_header_grafic>(header);
        file.write<int>(header_length);
      }

      //! \brief Returns a grafic header appropriate for the specified grid
      io_header_grafic getHeaderForGrid(const grids::Grid<T> &targetGrid) const {
        io_header_grafic header;
        header.nx = header.ny = header.nz = targetGrid.size;
        header.dx = targetGrid.cellSize * lengthFactorHeader;
        header.xOffset = targetGrid.offsetLower.x * lengthFactorHeader;
        header.yOffset = targetGrid.offsetLower.y * lengthFactorHeader;
        header.zOffset = targetGrid.offsetLower.z * lengthFactorHeader;
        header.scalefactor = cosmology.scalefactor;
        header.omegaM = cosmology.OmegaM0;
        header.omegaL = cosmology.OmegaLambda0;
        header.h0 = cosmology.hubble * 100;
        return header;
      }

    };

    //! \brief Save all grids in the given multi-level context, in grafic format.
    template<typename DataType, typename T=tools::datatypes::strip_complex<DataType>>
    void save(const std::string &filename,
              const particle::SpeciesToGeneratorMap<DataType> &generators,
              multilevelgrid::MultiLevelGrid<DataType> &context,
              const cosmology::CosmologicalParameters<T> &cosmology,
              std::shared_ptr<particle::CombinedScalarField<DataType>> relativeDensity,
              std::shared_ptr<particle::AbstractMultiLevelParticleGenerator<DataType>> relativeVelocity,
              RelativeModeGasOptions<DataType> gasOptions,
              const T pvarValue,
              Coordinate<T> center,
              size_t subsample,
              size_t supersample,
              std::vector<std::vector<size_t>> &input_mask,
              std::vector<std::shared_ptr<fields::OutputField<DataType>>> &outputFields,
              std::shared_ptr<particle::CombinedScalarField<DataType>> gasTemperature = nullptr,
              Coordinate<T> bulkRelativeVelocityKms = {0, 0, 0}) {

      GraficOutput<DataType> output(filename, context, generators,
                                    cosmology, relativeDensity, relativeVelocity, gasOptions, pvarValue,
                                    center, subsample, supersample,
                                    input_mask, outputFields, gasTemperature, bulkRelativeVelocityKms);
      output.write();
    }

  }
}
