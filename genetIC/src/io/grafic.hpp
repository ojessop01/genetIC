#include <sys/stat.h>
#include <src/simulation/particles/multilevelgenerator.hpp>
#include <src/simulation/multilevelgrid/mask.hpp>
#include "src/tools/memmap.hpp"
#include <memory>
#include <vector>
#include <algorithm>
#include <string>
#include "src/simulation/particles/species.hpp"
#include "src/simulation/particles/ppt.hpp"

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
      size_t iordOffset; //!< Offset for converting grid indices on each level into global grid cell indices. Accumulates as levels are sequentially processed.

      std::shared_ptr<fields::OutputField<DataType>> relativeDensity; //!< Baryon-CDM relative density, or nullptr
      std::shared_ptr<particle::AbstractMultiLevelParticleGenerator<DataType>> relativeVelocity; //!< Generates particles with the baryon-CDM relative velocity, or nullptr
      bool useLinearBaryons; //!< If true, use linear theory instead of PPT for the baryons when there are relative modes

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
          \param relativeDensity - baryon-CDM relative density field delta_bc, or nullptr
          \param relativeVelocity - generator of particles with the baryon-CDM relative velocity v_bc, or nullptr
          \param useLinearBaryons - if true, use linear theory instead of PPT for the baryons in the presence of
                                    relative modes
      */
      GraficOutput(const std::string &fname,
                   multilevelgrid::MultiLevelGrid<DataType> &levelContext,
                   const particle::SpeciesToGeneratorMap<DataType> &particleGenerators,
                   const cosmology::CosmologicalParameters<T> &cosmology,
                   const T pvarValue,
                   Coordinate<T> center,
                   size_t subsample,
                   size_t supersample,
                   std::vector<std::vector<size_t>> &input_mask,
                   std::vector<std::shared_ptr<fields::OutputField<DataType>>> outFields,
                   std::shared_ptr<fields::OutputField<DataType>> relativeDensity = nullptr,
                   std::shared_ptr<particle::AbstractMultiLevelParticleGenerator<DataType>> relativeVelocity = nullptr,
                   bool useLinearBaryons = false) :
        outputFilename(fname),
        cosmology(cosmology),
        pvarValue(pvarValue),
        relativeDensity(relativeDensity),
        relativeVelocity(relativeVelocity),
        useLinearBaryons(useLinearBaryons) {

        this->generators = particleGenerators;
        this->outputFields = outFields;

        levelContext.copyContextWithCenteredIntermediate(context, center, 2, subsample, supersample);

        mask = new multilevelgrid::GraficMask<DataType, T>(&context, input_mask);
        mask->calculateMask();

        lengthFactorHeader = 1. / cosmology.hubble; // Gadget Mpc a h^-1 -> GrafIC file Mpc a
        lengthFactorDisplacements = 1.; // Mpc a h^-1 expected. Strange inconsistency with header, but this seems to be correct (see note on RAMSES above).
        velFactor = std::pow(cosmology.scalefactor, 0.5f); // Gadget km s^-1 a^1/2 -> GrafIC km s^-1
      }

      //! \brief Output particles on all levels
      void write() {
        iordOffset = 0;

        for (size_t level = 0; level < this->context.getNumLevels(); ++level) {
          writeGrid(this->context.getGridForLevel(level), level);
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

        const grids::Grid<T> &baseGrid = context.getGridForLevel(0);
        size_t effective_size = tools::getRatioAndAssertPositiveInteger(baseGrid.cellSize * baseGrid.size,
                                                                        targetGrid.cellSize);
        tools::progress::ProgressBar pb("write grid " + std::to_string(effective_size), targetGrid.size);


        std::string thisGridFilename = outputFilename + "_" + std::to_string(effective_size);
        mkdir(thisGridFilename.c_str(), 0777);


        std::vector<std::string> filenames = {"ic_velcx", "ic_velcy", "ic_velcz", "ic_poscx", "ic_poscy",
                                              "ic_poscz", "ic_deltab", "ic_refmap", "ic_pvar_00001", "ic_particle_ids"};

        std::vector<size_t> block_lengths = {sizeof(float) * targetGrid.size2,
                                             sizeof(float) * targetGrid.size2,
                                             sizeof(float) * targetGrid.size2,
                                             sizeof(float) * targetGrid.size2,
                                             sizeof(float) * targetGrid.size2,
                                             sizeof(float) * targetGrid.size2,
                                             sizeof(float) * targetGrid.size2,
                                             sizeof(float) * targetGrid.size2,
                                             sizeof(float) * targetGrid.size2,
                                             sizeof(size_t) * targetGrid.size2};

        // With the baryon-CDM relative modes, the species have different densities and velocities, so write both.
        // ic_massc is the CDM mass in units of the mean total mass per cell.
        std::shared_ptr<fields::EvaluatorBase<DataType, T>> relativeDensityEvaluator;
        std::shared_ptr<particle::ParticleEvaluator<DataType>> relativeVelocityEvaluator;
        const float fBaryon = cosmology.OmegaBaryons0 / cosmology.OmegaM0;
        if (relativeDensity != nullptr) {
          relativeDensityEvaluator = fields::makeEvaluator(*relativeDensity, targetGrid);
          if (relativeVelocity != nullptr)
            relativeVelocityEvaluator = relativeVelocity->makeParticleEvaluatorForGrid(targetGrid);
          for (auto name : {"ic_velbx", "ic_velby", "ic_velbz", "ic_deltac", "ic_massc"})
            filenames.push_back(name);
        }

        const bool usePPT = relativeDensity != nullptr && !useLinearBaryons;
        std::vector<double> pptDensity;
        std::array<std::vector<double>, 3> pptVelocity;
        if (usePPT)
          calculatePPTBaryons(targetGrid, *evaluator_dm, *overdensityFieldEvaluator, *relativeDensityEvaluator,
                              pptDensity, pptVelocity);

        std::vector<tools::MemMapFileWriter> files;


        for (size_t i = 0; i < filenames.size(); ++i) {
          auto filename_i = filenames[i];
          files.emplace_back(thisGridFilename + "/" + filename_i);
          writeHeaderForGrid(files.back(), targetGrid);
        }

        std::shared_ptr<fields::Field<DataType, T>> baryonFieldOnLevelPtr = nullptr;
        if (this->outputFields.size() > 1) {
          for (size_t i = 0; i < outputFields.size(); i++) {
            this->outputFields[i]->toReal(); // Field should be output in real space
          }

          baryonFieldOnLevelPtr = outputFields[1]->getFieldForLevel(level).shared_from_this();
        }

        for (size_t i_z = 0; i_z < targetGrid.size; ++i_z) {
          pb.tick();

          std::vector<tools::MemMapRegion<float>> varMaps;
          for (int m = 0; m < 9; ++m)
            varMaps.push_back(files[m].getMemMapFortran<float>(targetGrid.size2));

          tools::MemMapRegion<size_t> idMap = files[9].getMemMapFortran<size_t>(targetGrid.size2);

          std::vector<tools::MemMapRegion<float>> relativeModeMaps;
          for (size_t m = 10; m < files.size(); ++m)
            relativeModeMaps.push_back(files[m].getMemMapFortran<float>(targetGrid.size2));

#pragma omp parallel for
          for (size_t i_y = 0; i_y < targetGrid.size; ++i_y) {
            for (size_t i_x = 0; i_x < targetGrid.size; ++i_x) {
              size_t i = targetGrid.getIndexFromCoordinateNoWrap(i_x, i_y, i_z);
              size_t global_index = i + iordOffset;
              auto particle = evaluator_dm->getParticleNoOffset(i);

              Coordinate<float> velScaled(particle.vel * velFactor);
              Coordinate<float> posScaled(particle.pos * lengthFactorDisplacements);


              float deltab = (*overdensityFieldEvaluator)[i];

              // Detect whether we are using baryons:
              float mask = this->mask->isInMask(level, i);
              float pvar = pvarValue * mask;
              size_t file_index = i_y * targetGrid.size + i_x;

              if (relativeDensityEvaluator != nullptr) {
                const float deltaBC = tools::datatypes::real_part_if_complex((*relativeDensityEvaluator)[i]);
                Coordinate<float> velBC;
                if (relativeVelocityEvaluator != nullptr)
                  velBC = Coordinate<float>(relativeVelocityEvaluator->getParticleNoOffset(i).vel * velFactor);

                relativeModeMaps[3][file_index] = deltab - fBaryon * deltaBC;
                relativeModeMaps[4][file_index] = (1 - fBaryon) * (1 - fBaryon * deltaBC);

                Coordinate<float> velBaryon = velScaled;
                if (usePPT) {
                  const size_t i_ppt = (i_x * targetGrid.size + i_y) * targetGrid.size + i_z;
                  deltab = pptDensity[i_ppt];
                  velBaryon = Coordinate<float>(pptVelocity[0][i_ppt], pptVelocity[1][i_ppt], pptVelocity[2][i_ppt]);
                } else {
                  deltab += (1 - fBaryon) * deltaBC;
                }
                velBaryon += velBC * (1 - fBaryon);
                velScaled -= velBC * fBaryon;

                relativeModeMaps[0][file_index] = velBaryon.x;
                relativeModeMaps[1][file_index] = velBaryon.y;
                relativeModeMaps[2][file_index] = velBaryon.z;
              }

              varMaps[0][file_index] = velScaled.x;
              varMaps[1][file_index] = velScaled.y;
              varMaps[2][file_index] = velScaled.z;
              varMaps[3][file_index] = posScaled.x;
              varMaps[4][file_index] = posScaled.y;
              varMaps[5][file_index] = posScaled.z;
              varMaps[6][file_index] = deltab;
              varMaps[7][file_index] = mask;
              varMaps[8][file_index] = pvar;
              idMap[file_index] = global_index;

            }
          }
        }
        iordOffset += targetGrid.size3;
      }


      /*! \brief Calculate the baryon density and velocity (in grafic units) on the given grid using PPT

      The relative velocity is not included: PPT cannot describe this decaying mode (see section 2.7 of Hahn, Rampf &
      Uhlemann 2021), so it has to be added at first order afterwards.

      PPT assumes a periodic grid. For zoom grids, the mean density and the contribution to the displacement from scales
      larger than the grid have to be taken from the multi-level matter field.
      */
      void calculatePPTBaryons(const grids::Grid<T> &targetGrid, const particle::ParticleEvaluator<DataType> &matter,
                               const fields::EvaluatorBase<DataType, T> &matterOverdensity,
                               const fields::EvaluatorBase<DataType, T> &relativeDensity,
                               std::vector<double> &density, std::array<std::vector<double>, 3> &velocity) const {
        const int n = targetGrid.size;
        const double fCDM = 1 - cosmology.OmegaBaryons0 / cosmology.OmegaM0;

        std::vector<double> deltaM(targetGrid.size3), delta0(targetGrid.size3);
        std::array<std::vector<double>, 3> displacement;
        if (!targetGrid.coversFullSimulation())
          displacement.fill(std::vector<double>(targetGrid.size3));
        double meanDelta = 0, meanX = 0, meanY = 0, meanZ = 0, meanVx = 0, meanVy = 0, meanVz = 0;

#pragma omp parallel for reduction(+ : meanDelta, meanX, meanY, meanZ, meanVx, meanVy, meanVz)
        for (int i_x = 0; i_x < n; ++i_x) {
          for (int i_y = 0; i_y < n; ++i_y) {
            for (int i_z = 0; i_z < n; ++i_z) {
              const size_t i = targetGrid.getIndexFromCoordinateNoWrap(i_x, i_y, i_z);
              const size_t i_ppt = (size_t(i_x) * n + i_y) * n + i_z;
              deltaM[i_ppt] = tools::datatypes::real_part_if_complex(matterOverdensity[i]);
              delta0[i_ppt] = fCDM * tools::datatypes::real_part_if_complex(relativeDensity[i]);

              const auto particle = matter.getParticleNoOffset(i);
              if (!targetGrid.coversFullSimulation()) {
                displacement[0][i_ppt] = particle.pos.x;
                displacement[1][i_ppt] = particle.pos.y;
                displacement[2][i_ppt] = particle.pos.z;
              }
              meanDelta += deltaM[i_ppt] / targetGrid.size3;
              meanX += particle.pos.x / targetGrid.size3;
              meanY += particle.pos.y / targetGrid.size3;
              meanZ += particle.pos.z / targetGrid.size3;
              meanVx += particle.vel.x / targetGrid.size3;
              meanVy += particle.vel.y / targetGrid.size3;
              meanVz += particle.vel.z / targetGrid.size3;
            }
          }
        }

        const double hbar = particle::ppt::evolve(n, targetGrid.cellSize, deltaM, delta0, std::move(displacement),
                                                  density, velocity);
        logging::entry() << "Calculated baryon density and velocity using PPT with hbar = " << hbar << std::endl;

        // Any velocity_offset is included in the matter velocity, but not the displacement
        const double velocityRatio = cosmology::zeldovichVelocityToOffsetRatio(cosmology);
        const std::array<double, 3> velocityOffset{meanVx - velocityRatio * meanX, meanVy - velocityRatio * meanY,
                                                   meanVz - velocityRatio * meanZ};
#pragma omp parallel for
        for (size_t i = 0; i < targetGrid.size3; ++i) {
          density[i] += meanDelta;
          for (int dir = 0; dir < 3; ++dir)
            velocity[dir][i] = (velocity[dir][i] * velocityRatio + velocityOffset[dir]) * velFactor;
        }
      }

      //! \brief Output the header for a given level of the simulation.
      /*!
      Every file gets the same header.
      
      \param file - file to output the header to
      \param targetGrid - grid to output header for
      */
      void writeHeaderForGrid(tools::MemMapFileWriter &file, const grids::Grid<T> &targetGrid) {
        io_header_grafic header = getHeaderForGrid(targetGrid);
        int header_length = static_cast<int>(sizeof(io_header_grafic));
        file.write<int>(header_length);
        file.write<io_header_grafic>(header);
        file.write<int>(header_length);
      }

      //! \brief Returns a grafic header appropriate for the specified grid
      /*!
      \param targetGrid - grid to retrieve the header for
      */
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
    /*!
    \param filename - name of output file
    \param generators - vector of particles generators for each type of particle (dark matter, baryons)
    \param context - multi-level context on which the overdensity fields are defined.
    \param cosmology - cosmological parameters
    \param pvarValue - passive variables for refinement masks
    \param center - centre point to use for centred grids
    \param subsample - subsample factor specified in paramter file
    \param supersample - supersample factor specified in paramter file
    \param input_mask - Grafic mask being used
    \param outputFields - Vector of references to underlying overdensity fields
    \param relativeDensity - baryon-CDM relative density field, or nullptr
    \param relativeVelocity - generator of particles with the baryon-CDM relative velocity, or nullptr
    \param useLinearBaryons - if true, use linear theory instead of PPT for the baryons when there are relative modes
    */
    template<typename DataType, typename T=tools::datatypes::strip_complex<DataType>>
    void save(const std::string &filename,
              const particle::SpeciesToGeneratorMap<DataType> &generators,
              multilevelgrid::MultiLevelGrid<DataType> &context,
              const cosmology::CosmologicalParameters<T> &cosmology,
              const T pvarValue, Coordinate<T> center, size_t subsample, size_t supersample,
              std::vector<std::vector<size_t>> &input_mask,
              std::vector<std::shared_ptr<fields::OutputField<DataType>>> &outputFields,
              std::shared_ptr<fields::OutputField<DataType>> relativeDensity = nullptr,
              std::shared_ptr<particle::AbstractMultiLevelParticleGenerator<DataType>> relativeVelocity = nullptr,
              bool useLinearBaryons = false) {
      GraficOutput<DataType> output(filename, context, generators,
                                    cosmology, pvarValue, center, subsample, supersample, input_mask, outputFields,
                                    relativeDensity, relativeVelocity, useLinearBaryons);
      output.write();
    }

  }
}
