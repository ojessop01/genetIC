#ifndef IC_RELATIVEMODES_HPP
#define IC_RELATIVEMODES_HPP

/*!
 * \file relativemodes.hpp
 * \brief Baryon-CDM relative density and velocity modes, applied in the manner of monofonIC.
 *
 * Both species are displaced by the total-matter field (unchanged). The relative modes enter only through
 *
 *    mass:      m = mbar (1 + C delta_bc(q))
 *    velocity:  v = v_m + C v_bc(q)
 *
 * with C = +f_c for baryons and C = -f_b for CDM (f_b = Omega_b/Omega_m, f_c = 1 - f_b). This conserves mass and
 * momentum cell by cell. Particles that represent the total matter (grids without a gas partner) get C = 0.
 *
 * With the finite_temperature command, gas particles also carry their temperature in units of the mean,
 * thermalFactor = 1 + delta_T(q), evaluated at the Lagrangian position like delta_bc.
 */

#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include "src/simulation/field/multilevelfield.hpp"
#include "src/simulation/field/evaluator.hpp"
#include "src/simulation/particles/generator.hpp"
#include "src/simulation/particles/multilevelgenerator.hpp"
#include "src/tools/logging.hpp"

namespace particle {

  /*! \class CombinedScalarField
      \brief A multi-level scalar field whose levels are combined exactly as genetIC combines the overdensity field.

      Lighter than a full Zeldovich particle generator: only the field itself is kept (no displacement fields).
      Used for the relative density delta_bc.
  */
  template<typename GridDataType>
  class CombinedScalarField {
  protected:
    using T = tools::datatypes::strip_complex<GridDataType>;
    fields::OutputField<GridDataType> &field; //!< Field to combine (owned by the caller)

  public:
    explicit CombinedScalarField(fields::OutputField<GridDataType> &field) : field(field) {
      const size_t nlevels = field.getNumLevels();
      field.toFourier();
      if (nlevels >= 2) {
        auto filters = field.getCombinationFilters();
        for (size_t level = 1; level < nlevels; ++level) {
          // remove the low-frequency information from this level
          field.getFieldForLevel(level).applyFilter(filters.getHighPassFilterForLevel(level));
          // replace with the low-frequency information from the level below
          field.getFieldForLevel(level).addFieldFromDifferentGridWithFilter(
            field.getFieldForLevel(level - 1), filters.getLowPassFilterForLevel(level - 1));
        }
      }
      field.toReal();
    }

    //! Evaluator for the combined field on any grid of the context (including virtual grids)
    std::shared_ptr<fields::EvaluatorBase<GridDataType, T>> makeEvaluatorForGrid(const grids::Grid<T> &grid) {
      field.toReal();
      return fields::makeEvaluator(field, grid);
    }
  };


  /*! \class RelativeModeEvaluator
      \brief Wraps a particle evaluator, adding C delta_bc to the mass and C v_bc to the velocity.
  */
  template<typename GridDataType>
  class RelativeModeEvaluator : public ParticleEvaluator<GridDataType> {
  protected:
    using T = tools::datatypes::strip_complex<GridDataType>;
    std::shared_ptr<ParticleEvaluator<GridDataType>> underlying;
    std::shared_ptr<fields::EvaluatorBase<GridDataType, T>> densityEvaluator;   //!< delta_bc; nullptr if absent
    std::shared_ptr<ParticleEvaluator<GridDataType>> velocityEvaluator;         //!< "particles" whose vel is v_bc
    std::shared_ptr<fields::EvaluatorBase<GridDataType, T>> temperatureEvaluator; //!< delta_T (gas only); may be nullptr
    T coefficient; //!< C: +f_c for baryons, -f_b for CDM
    Coordinate<T> bulkRelativeVelocityInternal{0, 0, 0}; //!< V_bc(z_start) / sqrt(a_IC) in internal Gadget units
    bool hasBulkVelocity = false;

    T massFactor(size_t id) const {
      if (!densityEvaluator) return T(1);
      const T factor = T(1) + coefficient * tools::datatypes::real_part_if_complex((*densityEvaluator)[id]);
      if (!(factor > T(0)))
        throw std::runtime_error("Non-positive particle mass factor (" + std::to_string(factor) +
                                 ") from baryon-CDM relative density delta_bc");
      return factor;
    }

    void applyTo(Particle<T> &particle, size_t id) const {
      particle.mass *= massFactor(id);
      if (velocityEvaluator)
        particle.vel += velocityEvaluator->getParticleNoOffset(id).vel * coefficient;
      if (hasBulkVelocity)
        particle.vel += bulkRelativeVelocityInternal * coefficient;
      if (temperatureEvaluator)
        particle.thermalFactor = T(1) + tools::datatypes::real_part_if_complex((*temperatureEvaluator)[id]);
    }

  public:
    RelativeModeEvaluator(std::shared_ptr<ParticleEvaluator<GridDataType>> underlying,
                          std::shared_ptr<fields::EvaluatorBase<GridDataType, T>> densityEvaluator,
                          std::shared_ptr<ParticleEvaluator<GridDataType>> velocityEvaluator,
                          T coefficient,
                          std::shared_ptr<fields::EvaluatorBase<GridDataType, T>> temperatureEvaluator = nullptr,
                          Coordinate<T> bulkVelInternal = {0, 0, 0}) :
      ParticleEvaluator<GridDataType>(underlying->getGrid()), underlying(underlying),
      densityEvaluator(densityEvaluator), velocityEvaluator(velocityEvaluator),
      temperatureEvaluator(temperatureEvaluator), coefficient(coefficient),
      bulkRelativeVelocityInternal(bulkVelInternal),
      hasBulkVelocity(bulkVelInternal.x != T(0) || bulkVelInternal.y != T(0) || bulkVelInternal.z != T(0)) {}

    Particle<T> getParticleNoWrap(size_t id) const override {
      auto particle = underlying->getParticleNoWrap(id);
      applyTo(particle, id);
      return particle;
    }

    Particle<T> getParticleNoOffset(size_t id) const override {
      auto particle = underlying->getParticleNoOffset(id);
      applyTo(particle, id);
      return particle;
    }

    //! Mean (unperturbed) mass of particles on this grid
    T getMass() const override { return underlying->getMass(); }

    T getMassForParticle(size_t id) const override { return underlying->getMassForParticle(id) * massFactor(id); }

    T getEps() const override { return underlying->getEps(); }

    T getSmoothingScale() const override { return underlying->getSmoothingScale(); }
  };


  /*! \class RelativeModeMultiLevelParticleGenerator
      \brief Generator wrapper applying the baryon-CDM relative modes to one species.

      Which coefficient applies is decided per grid from its mass fraction. A grid's cellMassFrac divided by its
      geometric volume fraction (cellSize/L)^3 is 1 for total matter, f_b for gas and f_c for CDM paired with gas.
      Only gas and paired CDM are perturbed; total-matter particles (e.g. coarse levels when gas is only on the
      finest level) are left unchanged.
  */
  template<typename GridDataType>
  class RelativeModeMultiLevelParticleGenerator : public AbstractMultiLevelParticleGenerator<GridDataType> {
  protected:
    using T = tools::datatypes::strip_complex<GridDataType>;
    std::shared_ptr<AbstractMultiLevelParticleGenerator<GridDataType>> underlying;
    std::shared_ptr<CombinedScalarField<GridDataType>> density;                    //!< delta_bc, may be nullptr
    std::shared_ptr<AbstractMultiLevelParticleGenerator<GridDataType>> velocity;   //!< v_bc generator, may be nullptr
    std::shared_ptr<CombinedScalarField<GridDataType>> temperature;                //!< delta_T (gas only), may be nullptr
    T fBaryon;    //!< Omega_b / Omega_m
    bool isGas;   //!< true: this wraps the baryon generator; false: the dark matter generator
    Coordinate<T> bulkRelativeVelocityInternal{0, 0, 0}; //!< V_bc(z_start) / sqrt(a_IC)

  public:
    RelativeModeMultiLevelParticleGenerator(std::shared_ptr<AbstractMultiLevelParticleGenerator<GridDataType>> underlying,
                                            std::shared_ptr<CombinedScalarField<GridDataType>> density,
                                            std::shared_ptr<AbstractMultiLevelParticleGenerator<GridDataType>> velocity,
                                            T fBaryon, bool isGas,
                                            std::shared_ptr<CombinedScalarField<GridDataType>> temperature = nullptr,
                                            Coordinate<T> bulkVelInternal = {0, 0, 0}) :
      underlying(underlying), density(density), velocity(velocity), temperature(isGas ? temperature : nullptr),
      fBaryon(fBaryon), isGas(isGas), bulkRelativeVelocityInternal(bulkVelInternal) {}

    //! Coefficient C for particles on this grid (0 if the grid carries the total matter)
    T coefficientForGrid(const grids::Grid<T> &grid) const {
      const T volumeFraction = std::pow(grid.cellSize / grid.periodicDomainSize, 3);
      const T massRatio = grid.cellMassFrac / volumeFraction;
      const T tol = 1e-5;
      if (isGas) {
        if (std::abs(massRatio - fBaryon) > tol)
          logging::entry(logging::level::warning) << "WARNING: gas grid has unexpected mass ratio " << massRatio
                                                  << "; applying baryon relative modes anyway" << std::endl;
        return T(1) - fBaryon;
      }
      if (std::abs(massRatio - (T(1) - fBaryon)) < tol) return -fBaryon; // CDM paired with gas
      return T(0);                                                          // total matter
    }

    ParticleGenerator<GridDataType> &getGeneratorForLevel(size_t level) override {
      return underlying->getGeneratorForLevel(level);
    }

    std::shared_ptr<ParticleEvaluator<GridDataType>> makeParticleEvaluatorForGrid(const grids::Grid<T> &grid) override {
      auto base = underlying->makeParticleEvaluatorForGrid(grid);
      const T coefficient = coefficientForGrid(grid);
      if (coefficient == T(0))
        return base;
      return std::make_shared<RelativeModeEvaluator<GridDataType>>(
        base,
        density ? density->makeEvaluatorForGrid(grid) : nullptr,
        velocity ? velocity->makeParticleEvaluatorForGrid(grid) : nullptr,
        coefficient,
        temperature ? temperature->makeEvaluatorForGrid(grid) : nullptr,
        bulkRelativeVelocityInternal);
    }

    std::shared_ptr<fields::EvaluatorBase<GridDataType, T>> makeOverdensityEvaluatorForGrid(const grids::Grid<T> &grid) override {
      return underlying->makeOverdensityEvaluatorForGrid(grid);
    }
  };


  /*! \class VelocityCorrectionEvaluator
      \brief Adds a spatially varying first-order total-matter velocity correction Delta v_m(q) when coherent
             baryon-CDM streaming makes R_{theta_m}(k, mu) != R_m(k, mu).
  */
  template<typename GridDataType>
  class VelocityCorrectionEvaluator : public ParticleEvaluator<GridDataType> {
  protected:
    using T = tools::datatypes::strip_complex<GridDataType>;
    std::shared_ptr<ParticleEvaluator<GridDataType>> underlying;
    std::shared_ptr<ParticleEvaluator<GridDataType>> velocityDeltaEvaluator;

  public:
    VelocityCorrectionEvaluator(std::shared_ptr<ParticleEvaluator<GridDataType>> underlying,
                                std::shared_ptr<ParticleEvaluator<GridDataType>> velocityDeltaEvaluator) :
      ParticleEvaluator<GridDataType>(underlying->getGrid()),
      underlying(underlying), velocityDeltaEvaluator(velocityDeltaEvaluator) {}

    std::shared_ptr<ParticleEvaluator<GridDataType>> getUnderlying() const { return underlying; }

    Coordinate<T> getVelocityDelta(size_t id) const {
      return velocityDeltaEvaluator ? velocityDeltaEvaluator->getParticleNoOffset(id).vel : Coordinate<T>(0, 0, 0);
    }

    Particle<T> getParticleNoWrap(size_t id) const override {
      auto output = underlying->getParticleNoWrap(id);
      if (velocityDeltaEvaluator)
        output.vel += velocityDeltaEvaluator->getParticleNoOffset(id).vel;
      return output;
    }

    Particle<T> getParticleNoOffset(size_t id) const override {
      auto output = underlying->getParticleNoOffset(id);
      if (velocityDeltaEvaluator)
        output.vel += velocityDeltaEvaluator->getParticleNoOffset(id).vel;
      return output;
    }

    T getMass() const override { return underlying->getMass(); }
    T getMassForParticle(size_t id) const override { return underlying->getMassForParticle(id); }
    T getEps() const override { return underlying->getEps(); }
    T getSmoothingScale() const override { return underlying->getSmoothingScale(); }
  };


  /*! \class VelocityCorrectionMultiLevelParticleGenerator
      \brief Multi-level generator wrapper adding Delta v_m(q) from [R_{theta_m}(k,mu) - R_m(k,mu)] to all matter particles.
  */
  template<typename GridDataType>
  class VelocityCorrectionMultiLevelParticleGenerator : public AbstractMultiLevelParticleGenerator<GridDataType> {
  protected:
    using T = tools::datatypes::strip_complex<GridDataType>;
    std::shared_ptr<AbstractMultiLevelParticleGenerator<GridDataType>> underlying;
    std::shared_ptr<AbstractMultiLevelParticleGenerator<GridDataType>> velocityDelta;

  public:
    VelocityCorrectionMultiLevelParticleGenerator(
      std::shared_ptr<AbstractMultiLevelParticleGenerator<GridDataType>> underlying,
      std::shared_ptr<AbstractMultiLevelParticleGenerator<GridDataType>> velocityDelta) :
      underlying(underlying), velocityDelta(velocityDelta) {}

    ParticleGenerator<GridDataType> &getGeneratorForLevel(size_t level) override {
      return underlying->getGeneratorForLevel(level);
    }

    std::shared_ptr<ParticleEvaluator<GridDataType>> makeParticleEvaluatorForGrid(const grids::Grid<T> &grid) override {
      return std::make_shared<VelocityCorrectionEvaluator<GridDataType>>(
        underlying->makeParticleEvaluatorForGrid(grid),
        velocityDelta ? velocityDelta->makeParticleEvaluatorForGrid(grid) : nullptr);
    }

    std::shared_ptr<fields::EvaluatorBase<GridDataType, T>> makeOverdensityEvaluatorForGrid(const grids::Grid<T> &grid) override {
      return underlying->makeOverdensityEvaluatorForGrid(grid);
    }
  };
}

#endif
