#ifndef IC_RELATIVEMODES_HPP
#define IC_RELATIVEMODES_HPP

#include <cmath>
#include <memory>
#include "src/simulation/field/multilevelfield.hpp"
#include "src/simulation/field/evaluator.hpp"
#include "src/simulation/particles/generator.hpp"
#include "src/simulation/particles/multilevelgenerator.hpp"

namespace particle {

  /*! \class RelativeModeEvaluator
      \brief Adds the baryon-CDM relative density and velocity to particles from an underlying evaluator

      Baryons and CDM are both displaced by the total matter field, as in monofonIC (Hahn, Rampf & Uhlemann 2021).
      The relative modes delta_bc = delta_b - delta_c and v_bc = v_b - v_c only enter the masses and velocities:

         m -> m (1 + C delta_bc),   v -> v + C v_bc,

      with C = f_c = 1 - Omega_b/Omega_m for baryons and C = -f_b = -Omega_b/Omega_m for CDM. This conserves the
      total mass and momentum of each baryon-CDM pair.
  */
  template<typename GridDataType>
  class RelativeModeEvaluator : public ParticleEvaluator<GridDataType> {
  protected:
    using T = tools::datatypes::strip_complex<GridDataType>;
    std::shared_ptr<ParticleEvaluator<GridDataType>> underlying;
    std::shared_ptr<fields::EvaluatorBase<GridDataType, T>> relativeDensity; //!< Evaluates delta_bc
    std::shared_ptr<ParticleEvaluator<GridDataType>> relativeVelocity; //!< Particles with velocity v_bc, or nullptr
    T coefficient; //!< The coefficient C above

    Particle<T> addRelativeModes(Particle<T> particle, size_t id) const {
      particle.mass = getMassForParticle(id);
      if (relativeVelocity != nullptr)
        particle.vel += relativeVelocity->getParticleNoOffset(id).vel * coefficient;
      return particle;
    }

  public:
    RelativeModeEvaluator(std::shared_ptr<ParticleEvaluator<GridDataType>> underlying,
                          std::shared_ptr<fields::EvaluatorBase<GridDataType, T>> relativeDensity,
                          std::shared_ptr<ParticleEvaluator<GridDataType>> relativeVelocity,
                          T coefficient) :
      ParticleEvaluator<GridDataType>(underlying->getGrid()), underlying(underlying),
      relativeDensity(relativeDensity), relativeVelocity(relativeVelocity), coefficient(coefficient) {}

    Particle<T> getParticleNoWrap(size_t id) const override {
      return addRelativeModes(underlying->getParticleNoWrap(id), id);
    }

    Particle<T> getParticleNoOffset(size_t id) const override {
      return addRelativeModes(underlying->getParticleNoOffset(id), id);
    }

    //! Gets the mean mass of the particles
    T getMass() const override {
      return underlying->getMass();
    }

    T getMassForParticle(size_t id) const override {
      return getMass() * (1 + coefficient * tools::datatypes::real_part_if_complex((*relativeDensity)[id]));
    }

    T getEps() const override {
      return underlying->getEps();
    }

    T getSmoothingScale() const override {
      return underlying->getSmoothingScale();
    }
  };


  /*! \class RelativeModeMultiLevelParticleGenerator
      \brief Generator that adds the baryon-CDM relative modes to one species

      Grids on which the DM particles represent all of the matter (i.e. zoom levels without gas) are left unchanged.
  */
  template<typename GridDataType>
  class RelativeModeMultiLevelParticleGenerator : public AbstractMultiLevelParticleGenerator<GridDataType> {
  protected:
    using T = tools::datatypes::strip_complex<GridDataType>;
    using GeneratorType = AbstractMultiLevelParticleGenerator<GridDataType>;
    std::shared_ptr<GeneratorType> underlying;
    std::shared_ptr<fields::OutputField<GridDataType>> relativeDensity; //!< delta_bc, combined across levels
    std::shared_ptr<GeneratorType> relativeVelocity; //!< Generates particles with velocity v_bc, or nullptr
    T baryonFraction; //!< Omega_b / Omega_m
    species forSpecies; //!< The species generated: dm or baryon

    //! Returns true if DM particles on this grid carry all of the matter, rather than only the CDM
    bool gridIsTotalMatter(const grids::Grid<T> &grid) const {
      const T massRatio = grid.cellMassFrac / std::pow(grid.cellSize / grid.periodicDomainSize, 3);
      return massRatio > 1 - baryonFraction / 2;
    }

  public:
    RelativeModeMultiLevelParticleGenerator(std::shared_ptr<GeneratorType> underlying,
                                            std::shared_ptr<fields::OutputField<GridDataType>> relativeDensity,
                                            std::shared_ptr<GeneratorType> relativeVelocity,
                                            T baryonFraction, species forSpecies) :
      underlying(underlying), relativeDensity(relativeDensity), relativeVelocity(relativeVelocity),
      baryonFraction(baryonFraction), forSpecies(forSpecies) {}

    ParticleGenerator<GridDataType> &getGeneratorForLevel(size_t level) override {
      return underlying->getGeneratorForLevel(level);
    }

    std::shared_ptr<ParticleEvaluator<GridDataType>> makeParticleEvaluatorForGrid(const grids::Grid<T> &grid) override {
      auto evaluator = underlying->makeParticleEvaluatorForGrid(grid);
      if (forSpecies == species::dm && gridIsTotalMatter(grid))
        return evaluator;

      return std::make_shared<RelativeModeEvaluator<GridDataType>>(
        evaluator, fields::makeEvaluator(*relativeDensity, grid),
        relativeVelocity != nullptr ? relativeVelocity->makeParticleEvaluatorForGrid(grid) : nullptr,
        forSpecies == species::dm ? -baryonFraction : 1 - baryonFraction);
    }

    std::shared_ptr<fields::EvaluatorBase<GridDataType, T>>
    makeOverdensityEvaluatorForGrid(const grids::Grid<T> &grid) override {
      return underlying->makeOverdensityEvaluatorForGrid(grid);
    }
  };
}

#endif
