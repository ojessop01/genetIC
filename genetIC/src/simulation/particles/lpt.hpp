#ifndef IC_SIMULATION_PARTICLES_LPT_HPP
#define IC_SIMULATION_PARTICLES_LPT_HPP

#include <array>
#include <complex>
#include <memory>
#include <vector>

#include "src/cosmology/growth.hpp"
#include "src/cosmology/parameters.hpp"
#include "src/simulation/field/convolution.hpp"
#include "src/simulation/field/evaluator.hpp"
#include "src/simulation/field/field.hpp"
#include "src/simulation/field/multilevelfield.hpp"
#include "src/simulation/particles/generator.hpp"
#include "src/simulation/particles/multilevelgenerator.hpp"
#include "src/simulation/particles/zeldovich.hpp"
#include "src/tools/logging.hpp"

namespace particle {

  template<typename GridDataType, typename T>
  class LPTParticleGenerator;

  /*! \class LPTParticleEvaluator
   *  \brief Evaluates particle positions and velocities up to 2nd or 3rd order in LPT on any grid
   *         (including virtual subsampled, supersampled, section, and resolution-matching grids).
   */
  template<typename GridDataType, typename T = tools::datatypes::strip_complex<GridDataType>>
  class LPTParticleEvaluator : public ParticleEvaluator<GridDataType> {
  public:
    using EvaluatorType = std::shared_ptr<fields::EvaluatorBase<GridDataType, T>>;
    using GridType = grids::Grid<T>;

  protected:
    int lptOrder;
    std::array<EvaluatorType, 3> pPsi1Eval;
    std::array<EvaluatorType, 3> pPsi2Eval;
    std::array<EvaluatorType, 3> pPsi3Eval;
    std::array<EvaluatorType, 3> pVel3Eval;

    const cosmology::CosmologicalParameters<T> &cosmology;
    cosmology::LPTGrowthFactors<T> growth;
    T boxMass;
    T epsNorm;
    std::shared_ptr<const GridType> onGrid;

    void calculateSimulationMass() {
      boxMass = T(27.744948) * cosmology.OmegaM0 * std::pow(onGrid->periodicDomainSize, T(3.0));
    }

  public:
    LPTParticleEvaluator(const std::vector<EvaluatorType> &fieldEvaluators,
                         int lptOrder_,
                         const GridType &grid,
                         const cosmology::CosmologicalParameters<T> &cosmology_,
                         const cosmology::LPTGrowthFactors<T> &growth_,
                         T epsNorm_ = T(0.01075))
      : ParticleEvaluator<GridDataType>(grid),
        lptOrder(lptOrder_),
        cosmology(cosmology_),
        growth(growth_),
        epsNorm(epsNorm_),
        onGrid(grid.shared_from_this()) {

      assert((lptOrder == 2 && fieldEvaluators.size() == 6) ||
             (lptOrder == 3 && fieldEvaluators.size() == 12));

      for (int m = 0; m < 3; ++m) {
        pPsi1Eval[m] = fieldEvaluators[m];
        pPsi2Eval[m] = fieldEvaluators[3 + m];
        if (lptOrder == 3) {
          pPsi3Eval[m] = fieldEvaluators[6 + m];
          pVel3Eval[m] = fieldEvaluators[9 + m];
        }
      }
      calculateSimulationMass();
    }

    //! LPT order of this evaluator
    int getLPTOrder() const { return lptOrder; }

    //! First-order velocity / displacement ratio (proper f_1), internal units
    T getVfac1() const { return growth.vfac1; }

    //! Second-order displacement Psi_2 alone at cell id (zero for lpt_order < 2)
    Coordinate<T> getPsi2NoOffset(size_t id) const {
      if (lptOrder < 2) return Coordinate<T>(0, 0, 0);
      return Coordinate<T>(tools::datatypes::real_part_if_complex((*pPsi2Eval[0])[id]),
                           tools::datatypes::real_part_if_complex((*pPsi2Eval[1])[id]),
                           tools::datatypes::real_part_if_complex((*pPsi2Eval[2])[id]));
    }

    //! Evaluate only the 1st-order LPT displacement and velocity (using proper f_1) at cell id
    particle::Particle<T> getLinearParticleNoOffset(size_t id) const {
      particle::Particle<T> p;
      p.pos.x = tools::datatypes::real_part_if_complex((*pPsi1Eval[0])[id]);
      p.pos.y = tools::datatypes::real_part_if_complex((*pPsi1Eval[1])[id]);
      p.pos.z = tools::datatypes::real_part_if_complex((*pPsi1Eval[2])[id]);
      p.vel = p.pos * growth.vfac1;
      p.mass = getMass();
      p.soft = getEps();
      return p;
    }

    particle::Particle<T> getParticleNoOffset(size_t id) const override {
      particle::Particle<T> p;

      Coordinate<T> psi1(
        tools::datatypes::real_part_if_complex((*pPsi1Eval[0])[id]),
        tools::datatypes::real_part_if_complex((*pPsi1Eval[1])[id]),
        tools::datatypes::real_part_if_complex((*pPsi1Eval[2])[id]));

      Coordinate<T> psi2(
        tools::datatypes::real_part_if_complex((*pPsi2Eval[0])[id]),
        tools::datatypes::real_part_if_complex((*pPsi2Eval[1])[id]),
        tools::datatypes::real_part_if_complex((*pPsi2Eval[2])[id]));

      p.pos = psi1 + psi2;
      p.vel = psi1 * growth.vfac1 + psi2 * growth.vfac2;

      if (lptOrder == 3) {
        Coordinate<T> psi3(
          tools::datatypes::real_part_if_complex((*pPsi3Eval[0])[id]),
          tools::datatypes::real_part_if_complex((*pPsi3Eval[1])[id]),
          tools::datatypes::real_part_if_complex((*pPsi3Eval[2])[id]));
        Coordinate<T> vel3(
          tools::datatypes::real_part_if_complex((*pVel3Eval[0])[id]),
          tools::datatypes::real_part_if_complex((*pVel3Eval[1])[id]),
          tools::datatypes::real_part_if_complex((*pVel3Eval[2])[id]));
        p.pos += psi3;
        p.vel += vel3;
      }

      p.mass = getMass();
      p.soft = getEps();
      return p;
    }

    particle::Particle<T> getParticleNoWrap(size_t id) const override {
      auto p = getParticleNoOffset(id);
      p.pos += onGrid->getCentroidFromIndex(id);
      return p;
    }

    T getMass() const override {
      return boxMass * onGrid->cellMassFrac;
    }

    T getEps() const override {
      return onGrid->cellSize * onGrid->cellSofteningScale * epsNorm;
    }

    T getSmoothingScale() const override {
      return onGrid->cellSize * cosmology.smoothNorm;
    }
  };

  /*! \class LPTParticleGenerator
   *  \brief Per-level storage and linear initialisation for 2LPT / 3LPT displacement fields.
   */
  template<typename GridDataType, typename T>
  class LPTParticleGenerator : public ParticleGenerator<GridDataType> {
  public:
    using TField = fields::Field<GridDataType, T>;

    int lptOrder;
    cosmology::LPTGrowthFactors<T> growth;
    TField &linearOverdensityField;

    std::array<std::shared_ptr<TField>, 3> pPsi1;
    std::array<std::shared_ptr<TField>, 3> pPsi2;
    std::array<std::shared_ptr<TField>, 3> pPsi3;
    std::array<std::shared_ptr<TField>, 3> pVel3;

    LPTParticleGenerator(TField &linearOverdensityField_,
                         int lptOrder_,
                         const cosmology::LPTGrowthFactors<T> &growth_)
      : ParticleGenerator<GridDataType>(linearOverdensityField_.getGrid()),
        lptOrder(lptOrder_),
        growth(growth_),
        linearOverdensityField(linearOverdensityField_) {
      recalculate();
    }

    void recalculate() override {
      // Reuse ZeldovichParticleGenerator to compute exact 1LPT displacements under all compile options
      ZeldovichParticleGenerator<GridDataType, T> zpg(linearOverdensityField);
      auto zFields = zpg.getGeneratedFields();
      for (int m = 0; m < 3; ++m) {
        pPsi1[m] = zFields[m];
      }
    }

    void toReal() {
      for (int m = 0; m < 3; ++m) {
        if (pPsi1[m]) pPsi1[m]->toReal();
        if (pPsi2[m]) pPsi2[m]->toReal();
        if (lptOrder == 3) {
          if (pPsi3[m]) pPsi3[m]->toReal();
          if (pVel3[m]) pVel3[m]->toReal();
        }
      }
    }

    std::vector<std::shared_ptr<fields::Field<GridDataType>>> getGeneratedFields() override {
      if (lptOrder == 2) {
        return {pPsi1[0], pPsi1[1], pPsi1[2], pPsi2[0], pPsi2[1], pPsi2[2]};
      }
      return {
        pPsi1[0], pPsi1[1], pPsi1[2],
        pPsi2[0], pPsi2[1], pPsi2[2],
        pPsi3[0], pPsi3[1], pPsi3[2],
        pVel3[0], pVel3[1], pVel3[2]
      };
    }
  };

  /*! \struct PrecomputedHigherOrderLPT
   *  \brief Holds multi-level 2LPT and 3LPT displacement/velocity fields computed once from the
   *         total-matter linear field (particle::species::all) so multiple species generators
   *         (e.g. DM and baryons under baryon_tf_on) share the exact same higher-order fields.
   */
  template<typename GridDataType, typename T>
  struct PrecomputedHigherOrderLPT {
    using TField = fields::Field<GridDataType, T>;
    int lptOrder = 2;
    cosmology::LPTGrowthFactors<T> growth{};
    std::vector<std::array<std::shared_ptr<TField>, 3>> psi2ByLevel;
    std::vector<std::array<std::shared_ptr<TField>, 3>> psi3ByLevel;
    std::vector<std::array<std::shared_ptr<TField>, 3>> vel3ByLevel;
  };

  //! Compute 2LPT (and 3LPT when lptOrder == 3) fields across all levels from an uncombined total-matter linear field
  template<typename GridDataType, typename T = tools::datatypes::strip_complex<GridDataType>>
  std::shared_ptr<PrecomputedHigherOrderLPT<GridDataType, T>> computeHigherOrderLPTFields(
    fields::OutputField<GridDataType> &totalMatterField,
    const cosmology::CosmologicalParameters<T> &cosmoParams,
    bool combineInputOverdensity = true,
    bool logHeader = true,
    const cosmology::LPTGrowthFactors<T> *precomputedGrowth = nullptr) {

    using TField = fields::Field<GridDataType, T>;

    auto &context = totalMatterField.getContext();
    const size_t nlevels = context.getNumLevels();
    if (nlevels == 0) {
      throw std::runtime_error("Trying to apply LPT approximation, but no grids have been created");
    }

    const int lptOrder = cosmoParams.lptOrder;
    assert(lptOrder == 2 || lptOrder == 3);
    const auto dealiasMode = static_cast<cosmology::DealiasMode>(cosmoParams.lptDealias);
    const int termMask = cosmoParams.lpt3TermMask;
    const auto growth = (precomputedGrowth != nullptr) ? *precomputedGrowth : cosmology::computeLPTGrowth(cosmoParams);

    if (logHeader) {
      logging::entry() << "Calculating shared " << lptOrder
                       << "LPT higher-order fields from total-matter overdensity (species::all, dealiasing: "
                       << cosmology::dealiasModeName(dealiasMode) << ")..." << std::endl;
      logging::entry() << "  LPT 1st order: D1 = " << growth.D1 << ", f1 = " << growth.f1
                       << ", vfac1 = " << growth.vfac1 << std::endl;
      logging::entry() << "  LPT 2nd order: D2 = " << growth.D2 << ", D2/D1^2 = " << growth.g2
                       << ", f2 = " << growth.f2 << ", vfac2 = " << growth.vfac2 << std::endl;
      if (lptOrder == 3) {
        logging::entry() << "  LPT 3rd order: D3a/D1^3 = " << growth.g3a << " (f3a = " << growth.f3a << "), "
                         << "D3b/D1^3 = " << growth.g3b << " (f3b = " << growth.f3b << "), "
                         << "D3c/D1^3 = " << growth.g3c << " (f3c = " << growth.f3c << ")" << std::endl;
        if (termMask != 7) {
          logging::entry() << "  LPT 3rd order active term mask = " << termMask << std::endl;
        }
      }
    }

    auto out = std::make_shared<PrecomputedHigherOrderLPT<GridDataType, T>>();
    out->lptOrder = lptOrder;
    out->growth = growth;
    out->psi2ByLevel.resize(nlevels);
    if (lptOrder == 3) {
      out->psi3ByLevel.resize(nlevels);
      out->vel3ByLevel.resize(nlevels);
    }

    totalMatterField.toFourier();
    auto filters = totalMatterField.getFilters(true);

    // Helper: combine a linear field (e.g. H^(1)_ab) across levels with HP + prolonged LP, ending in real space
    auto combineLinearFieldAcrossLevels = [&](std::vector<std::shared_ptr<TField>> &fByLevel) {
      if (nlevels >= 2) {
        for (size_t level = 1; level < nlevels; ++level) {
          fByLevel[level]->toFourier();
          fByLevel[level]->applyFilter(filters.getHighPassFilterForLevel(level));
          fByLevel[level - 1]->toFourier();
          fByLevel[level]->addFieldFromDifferentGridWithFilter(
            *fByLevel[level - 1], filters.getLowPassFilterForLevel(level - 1));
        }
      }
      for (size_t level = 0; level < nlevels; ++level) {
        fByLevel[level]->toReal();
      }
    };

    // Helper: combine a residual field (e.g. H^(2)_ab from R_2) across levels: d_res + prolonged LP(parent)
    auto combineResidualFieldAcrossLevels = [&](std::vector<std::shared_ptr<TField>> &fByLevel) {
      for (size_t level = 0; level < nlevels; ++level) {
        fByLevel[level]->toReal();
      }
      if (nlevels >= 2) {
        for (size_t level = 1; level < nlevels; ++level) {
          fByLevel[level - 1]->toFourier();
          fByLevel[level]->addFieldFromDifferentGridWithFilter(
            *fByLevel[level - 1], filters.getLowPassFilterForLevel(level - 1));
        }
      }
      for (size_t level = 0; level < nlevels; ++level) {
        fByLevel[level]->toReal();
      }
    };

    // Helper: combine totalMatterField across levels once raw periodic delta(k) is no longer needed
    auto finaliseCombinedOverdensityField = [&]() {
      if (combineInputOverdensity && nlevels >= 2) {
        for (size_t level = 1; level < nlevels; ++level) {
          auto &dFine = totalMatterField.getFieldForLevel(level);
          auto &dCoarse = totalMatterField.getFieldForLevel(level - 1);
          dFine.toFourier();
          dFine.applyFilter(filters.getHighPassFilterForLevel(level));
          dCoarse.toFourier();
          dFine.addFieldFromDifferentGridWithFilter(dCoarse, filters.getLowPassFilterForLevel(level - 1));
        }
        context.setLevelsAreCombined();
      }
    };

    // Helper: Step C (restrict fine -> coarse) + Step D prep (residual R^(l) = S^(l) - P[F_LP S^(l-1)] -> Fourier)
    auto restrictAndFormResidualsFourier = [&](std::vector<std::shared_ptr<TField>> &srcByLevel) {
      for (size_t level = 0; level < nlevels; ++level) {
        srcByLevel[level]->toReal();
      }
      if (nlevels >= 2) {
        for (size_t level = nlevels - 1; level > 0; --level) {
          fields::lpt::restrictFineToCoarse(*srcByLevel[level - 1], *srcByLevel[level]);
        }
        for (size_t level = nlevels - 1; level > 0; --level) {
          srcByLevel[level - 1]->toFourier();
          TField prolongedParent(srcByLevel[level]->getGrid(), false);
          prolongedParent.addFieldFromDifferentGridWithFilter(
            *srcByLevel[level - 1], filters.getLowPassFilterForLevel(level - 1));
          srcByLevel[level]->toReal();
          *srcByLevel[level] -= prolongedParent;
          srcByLevel[level]->toFourier();
          srcByLevel[level]->ensureFourierModesAreMirrored();
          if (level - 1 > 0) {
            srcByLevel[level - 1]->toReal();
          }
        }
      }
      srcByLevel[0]->toFourier();
      srcByLevel[0]->ensureFourierModesAreMirrored();
    };

    // Helper: solve Psi_2 from residual R_2(k) on all levels and free R_2(k)
    auto solvePsi2FromResidualFourier = [&](std::vector<std::shared_ptr<TField>> &r2ByLevel) {
      for (size_t level = 0; level < nlevels; ++level) {
        auto dPsi2 = fields::lpt::solvePoissonGradientFourier(*r2ByLevel[level], growth.g2);
        r2ByLevel[level].reset();
        if (level > 0) {
          for (int m = 0; m < 3; ++m) {
            auto &parentPsi2 = *out->psi2ByLevel[level - 1][m];
            parentPsi2.toFourier();
            dPsi2[m]->addFieldFromDifferentGridWithFilter(
              parentPsi2, filters.getLowPassFilterForLevel(level - 1));
          }
        }
        out->psi2ByLevel[level] = dPsi2;
      }
      for (size_t level = 0; level < nlevels; ++level) {
        for (int m = 0; m < 3; ++m) {
          out->psi2ByLevel[level][m]->toReal();
        }
      }
    };

    if (lptOrder == 2) {
      // Streamed 2LPT: hold only 1 Hessian component at a time across levels
      std::vector<std::shared_ptr<TField>> s2(nlevels);
      std::vector<std::shared_ptr<TField>> trH1(nlevels);
      for (size_t level = 0; level < nlevels; ++level) {
        const auto &g = context.getGridForLevel(level);
        s2[level] = std::make_shared<TField>(g, false);
        trH1[level] = std::make_shared<TField>(g, false);
      }

      for (int c = 0; c < 6; ++c) {
        const auto [dirA, dirB] = fields::lpt::symTensorPairs[c];
        std::vector<std::shared_ptr<TField>> h1Comp(nlevels);
        for (size_t level = 0; level < nlevels; ++level) {
          auto &deltaRaw = totalMatterField.getFieldForLevel(level);
          deltaRaw.toFourier();
          h1Comp[level] = fields::lpt::computeHessianFourier(deltaRaw, dirA, dirB, T(-1));
        }
        combineLinearFieldAcrossLevels(h1Comp);

        const T w = (dirA == dirB) ? T(-1) : T(-2);
        for (size_t level = 0; level < nlevels; ++level) {
          fields::lpt::FieldConvolver<GridDataType, T> conv(context.getGridForLevel(level), dealiasMode);
          if (c < 3) {
            *trH1[level] += *h1Comp[level];
          }
          conv.addWeightedSquareReal(*h1Comp[level], *s2[level], w, true);
          if (c == 2) {
            conv.addWeightedSquareReal(*trH1[level], *s2[level], T(1), true);
            trH1[level].reset();
          }
        }
      }

      for (size_t level = 0; level < nlevels; ++level) {
        *s2[level] *= T(0.5);
      }

      finaliseCombinedOverdensityField();
      restrictAndFormResidualsFourier(s2);
      solvePsi2FromResidualFourier(s2);
      return out;
    }

    // =========================================================================
    // lptOrder == 3: cache H^(1) across 2LPT + 3LPT, stream H_tilde^(2) from R_2(k)
    // =========================================================================
    std::array<std::vector<std::shared_ptr<TField>>, 6> H1;
    std::vector<std::shared_ptr<TField>> s2(nlevels);
    std::vector<std::shared_ptr<TField>> trH1(nlevels);
    for (size_t level = 0; level < nlevels; ++level) {
      const auto &g = context.getGridForLevel(level);
      s2[level] = std::make_shared<TField>(g, false);
      trH1[level] = std::make_shared<TField>(g, false);
    }

    for (int c = 0; c < 6; ++c) {
      const auto [dirA, dirB] = fields::lpt::symTensorPairs[c];
      H1[c].resize(nlevels);
      for (size_t level = 0; level < nlevels; ++level) {
        auto &deltaRaw = totalMatterField.getFieldForLevel(level);
        deltaRaw.toFourier();
        H1[c][level] = fields::lpt::computeHessianFourier(deltaRaw, dirA, dirB, T(-1));
      }
      combineLinearFieldAcrossLevels(H1[c]);

      const T w = (dirA == dirB) ? T(-1) : T(-2);
      for (size_t level = 0; level < nlevels; ++level) {
        fields::lpt::FieldConvolver<GridDataType, T> conv(context.getGridForLevel(level), dealiasMode);
        if (c < 3) {
          *trH1[level] += *H1[c][level];
        }
        conv.addWeightedSquareReal(*H1[c][level], *s2[level], w, true);
        if (c == 2) {
          conv.addWeightedSquareReal(*trH1[level], *s2[level], T(1), true);
          trH1[level].reset();
        }
      }
    }

    for (size_t level = 0; level < nlevels; ++level) {
      *s2[level] *= T(0.5);
    }

    finaliseCombinedOverdensityField();
    restrictAndFormResidualsFourier(s2); // s2 now holds R_2^(level)(k)

    const bool use3a = (termMask & 1) != 0;
    const bool use3b = (termMask & 2) != 0;
    const bool use3c = (termMask & 4) != 0;

    // Stream H_tilde^(2) from R_2(k) to build S_3b and S_3c[0..2] before allocating S_3a
    std::vector<std::shared_ptr<TField>> s3b(nlevels);
    std::array<std::vector<std::shared_ptr<TField>>, 3> s3c;
    if (use3b || use3c) {
      std::vector<std::shared_ptr<TField>> trH2(nlevels);
      for (int m = 0; m < 3; ++m) {
        s3c[m].resize(nlevels);
      }
      for (size_t level = 0; level < nlevels; ++level) {
        const auto &g = context.getGridForLevel(level);
        if (use3b) {
          s3b[level] = std::make_shared<TField>(g, false);
          trH2[level] = std::make_shared<TField>(g, false);
        }
        if (use3c) {
          for (int m = 0; m < 3; ++m) {
            s3c[m][level] = std::make_shared<TField>(g, false);
          }
        }
      }

      for (int c = 0; c < 6; ++c) {
        const auto [dirA, dirB] = fields::lpt::symTensorPairs[c];
        std::vector<std::shared_ptr<TField>> h2Comp(nlevels);
        for (size_t level = 0; level < nlevels; ++level) {
          h2Comp[level] = fields::lpt::computeHessianFourier(*s2[level], dirA, dirB, T(+1));
        }
        combineResidualFieldAcrossLevels(h2Comp);

        for (size_t level = 0; level < nlevels; ++level) {
          const auto &g = context.getGridForLevel(level);
          fields::lpt::FieldConvolver<GridDataType, T> conv(g, dealiasMode);

          if (use3b) {
            const T w = (c < 3) ? T(-1) : T(-2);
            conv.addWeightedProductReal(*H1[c][level], *h2Comp[level], *s3b[level], w, true);
            if (c < 3) {
              *trH2[level] += *h2Comp[level];
            }
            if (c == 2) {
              TField trH1Level(g, false);
              trH1Level += *H1[0][level];
              trH1Level += *H1[1][level];
              trH1Level += *H1[2][level];
              conv.addWeightedProductReal(trH1Level, *trH2[level], *s3b[level], T(1), true);
              trH2[level].reset();
            }
          }

          if (use3c) {
            if (c == 0) {
              conv.addWeightedProductReal(*h2Comp[level], *H1[4][level], *s3c[1][level], T(-1), true);
              conv.addWeightedProductReal(*h2Comp[level], *H1[3][level], *s3c[2][level], T(+1), true);
            } else if (c == 1) {
              conv.addWeightedProductReal(*h2Comp[level], *H1[5][level], *s3c[0][level], T(+1), true);
              conv.addWeightedProductReal(*h2Comp[level], *H1[3][level], *s3c[2][level], T(-1), true);
            } else if (c == 2) {
              conv.addWeightedProductReal(*h2Comp[level], *H1[5][level], *s3c[0][level], T(-1), true);
              conv.addWeightedProductReal(*h2Comp[level], *H1[4][level], *s3c[1][level], T(+1), true);
            } else if (c == 3) {
              conv.addWeightedProductReal(*h2Comp[level], *H1[4][level], *s3c[0][level], T(+1), true);
              conv.addWeightedProductReal(*h2Comp[level], *H1[5][level], *s3c[1][level], T(-1), true);
              TField diff01 = *H1[0][level] - *H1[1][level];
              conv.addWeightedProductReal(*h2Comp[level], diff01, *s3c[2][level], T(-1), true);
            } else if (c == 4) {
              conv.addWeightedProductReal(*h2Comp[level], *H1[3][level], *s3c[0][level], T(-1), true);
              TField diff20 = *H1[2][level] - *H1[0][level];
              conv.addWeightedProductReal(*h2Comp[level], diff20, *s3c[1][level], T(-1), true);
              conv.addWeightedProductReal(*h2Comp[level], *H1[5][level], *s3c[2][level], T(+1), true);
            } else if (c == 5) {
              TField diff12 = *H1[1][level] - *H1[2][level];
              conv.addWeightedProductReal(*h2Comp[level], diff12, *s3c[0][level], T(-1), true);
              conv.addWeightedProductReal(*h2Comp[level], *H1[3][level], *s3c[1][level], T(+1), true);
              conv.addWeightedProductReal(*h2Comp[level], *H1[4][level], *s3c[2][level], T(-1), true);
            }
          }
        }
      }

      if (use3b) {
        for (size_t level = 0; level < nlevels; ++level) {
          *s3b[level] *= T(0.5);
        }
      }
    }

    // S_3a = det(H^(1)), computed after trH2 & h2Comp are freed
    std::vector<std::shared_ptr<TField>> s3a(nlevels);
    if (use3a) {
      for (size_t level = 0; level < nlevels; ++level) {
        const auto &g = context.getGridForLevel(level);
        s3a[level] = std::make_shared<TField>(g, false);
        std::array<std::shared_ptr<TField>, 6> h1Level;
        for (int c = 0; c < 6; ++c) {
          h1Level[c] = H1[c][level];
        }
        fields::lpt::FieldConvolver<GridDataType, T> conv(g, dealiasMode);
        conv.computeDeterminant3x3Real(h1Level, *s3a[level]);
      }
    }

    // Free all 6 cached H^(1) multi-level fields immediately before materialising 3LPT and 2LPT displacements
    for (int c = 0; c < 6; ++c) {
      H1[c].clear();
    }

    // Restrict and form Fourier residuals for S_3a, S_3b, and S_3c[0..2]
    if (use3a) {
      restrictAndFormResidualsFourier(s3a);
    }
    if (use3b) {
      restrictAndFormResidualsFourier(s3b);
    }
    if (use3c) {
      for (int m = 0; m < 3; ++m) {
        restrictAndFormResidualsFourier(s3c[m]);
      }
    }

    // Combine 3a, 3b, 3c in Fourier space on each level (coarse -> fine) and prolong parent Psi_3 & Vel_3
    for (size_t level = 0; level < nlevels; ++level) {
      const auto &g = context.getGridForLevel(level);
      std::array<std::shared_ptr<TField>, 3> r3cLevel = {nullptr, nullptr, nullptr};
      if (use3c) {
        for (int m = 0; m < 3; ++m) {
          r3cLevel[m] = s3c[m][level];
        }
      }

      std::array<std::shared_ptr<TField>, 3> dPsi3;
      std::array<std::shared_ptr<TField>, 3> dVel3;
      fields::lpt::solve3LPTCombinedFourier(
        g,
        use3a ? s3a[level].get() : nullptr,
        use3b ? s3b[level].get() : nullptr,
        r3cLevel,
        growth,
        termMask,
        dPsi3,
        dVel3);

      // Free 3LPT residual sources on this level immediately
      if (use3a) s3a[level].reset();
      if (use3b) s3b[level].reset();
      if (use3c) {
        for (int m = 0; m < 3; ++m) {
          s3c[m][level].reset();
        }
      }

      if (level > 0) {
        for (int m = 0; m < 3; ++m) {
          auto &parentPsi3 = *out->psi3ByLevel[level - 1][m];
          auto &parentVel3 = *out->vel3ByLevel[level - 1][m];
          parentPsi3.toFourier();
          parentVel3.toFourier();
          dPsi3[m]->addFieldFromDifferentGridWithFilter(
            parentPsi3, filters.getLowPassFilterForLevel(level - 1));
          dVel3[m]->addFieldFromDifferentGridWithFilter(
            parentVel3, filters.getLowPassFilterForLevel(level - 1));
        }
      }

      out->psi3ByLevel[level] = dPsi3;
      out->vel3ByLevel[level] = dVel3;
    }

    // Materialise Psi_2 from R_2(k) and free R_2(k) after all 3LPT source buffers are freed
    solvePsi2FromResidualFourier(s2);

    for (size_t level = 0; level < nlevels; ++level) {
      for (int m = 0; m < 3; ++m) {
        out->psi3ByLevel[level][m]->toReal();
        out->vel3ByLevel[level][m]->toReal();
      }
    }

    return out;
  }

  //! Multi-level driver for 2LPT and 3LPT (single-grid and multi-level zooms)
  template<typename GridDataType, typename T>
  void initialiseParticleGeneratorBasedOnTemplate(
    MultiLevelParticleGenerator<GridDataType, LPTParticleGenerator<GridDataType>, T> &generator) {

    using LPTPG = LPTParticleGenerator<GridDataType, T>;

    const size_t nlevels = generator.context.getNumLevels();
    if (nlevels == 0) {
      throw std::runtime_error("Trying to apply LPT approximation, but no grids have been created");
    }

    const int lptOrder = generator.cosmoParams.lptOrder;
    assert(lptOrder == 2 || lptOrder == 3);
    const auto dealiasMode = static_cast<cosmology::DealiasMode>(generator.cosmoParams.lptDealias);
    const int termMask = generator.cosmoParams.lpt3TermMask;
    const auto growth = (generator.pPrecomputedHigherOrder != nullptr)
                          ? generator.pPrecomputedHigherOrder->growth
                          : cosmology::computeLPTGrowth(generator.cosmoParams);

    if (generator.pPrecomputedHigherOrder == nullptr) {
      logging::entry() << "Calculating " << lptOrder << "LPT particles from overdensity fields (dealiasing: "
                       << cosmology::dealiasModeName(dealiasMode) << ")..." << std::endl;
      logging::entry() << "  LPT 1st order: D1 = " << growth.D1 << ", f1 = " << growth.f1
                       << ", vfac1 = " << growth.vfac1 << std::endl;
      logging::entry() << "  LPT 2nd order: D2 = " << growth.D2 << ", D2/D1^2 = " << growth.g2
                       << ", f2 = " << growth.f2 << ", vfac2 = " << growth.vfac2 << std::endl;
      if (lptOrder == 3) {
        logging::entry() << "  LPT 3rd order: D3a/D1^3 = " << growth.g3a << " (f3a = " << growth.f3a << "), "
                         << "D3b/D1^3 = " << growth.g3b << " (f3b = " << growth.f3b << "), "
                         << "D3c/D1^3 = " << growth.g3c << " (f3c = " << growth.f3c << ")" << std::endl;
        if (termMask != 7) {
          logging::entry() << "  LPT 3rd order active term mask = " << termMask << std::endl;
        }
      }
    } else {
      logging::entry() << "Calculating species-specific 1LPT displacements ("
                       << generator.overdensityField.getTransferType()
                       << ") and sharing total-matter " << lptOrder << "LPT displacements..." << std::endl;
    }

    generator.overdensityField.toFourier();
    auto filters = generator.overdensityField.getFilters(true);

    // 1. Compute 1LPT displacements on each level and combine across levels
    for (size_t level = 0; level < nlevels; ++level) {
      generator.pGenerators.emplace_back(
        std::make_shared<LPTPG>(generator.overdensityField.getFieldForLevel(level), lptOrder, growth));
      generator.overdensityField.getFieldForLevel(level).toFourier();
    }

    if (nlevels >= 2) {
      for (size_t level = 1; level < nlevels; ++level) {
        for (int m = 0; m < 3; ++m) {
          auto &psiFine = *generator.pGenerators[level]->pPsi1[m];
          auto &psiCoarse = *generator.pGenerators[level - 1]->pPsi1[m];
          psiFine.toFourier();
          psiFine.applyFilter(filters.getHighPassFilterForLevel(level));
          psiCoarse.toFourier();
          psiFine.addFieldFromDifferentGridWithFilter(psiCoarse, filters.getLowPassFilterForLevel(level - 1));
        }
      }
    }
    for (size_t level = 0; level < nlevels; ++level) {
      for (int m = 0; m < 3; ++m) {
        generator.pGenerators[level]->pPsi1[m]->toReal();
      }
    }

    // 2. Either attach precomputed total-matter higher-order fields (baryon_tf_on) or compute from overdensityField
    std::shared_ptr<PrecomputedHigherOrderLPT<GridDataType, T>> hoFields = generator.pPrecomputedHigherOrder;
    if (hoFields != nullptr) {
      if (nlevels >= 2) {
        for (size_t level = 1; level < nlevels; ++level) {
          auto &dFine = generator.overdensityField.getFieldForLevel(level);
          auto &dCoarse = generator.overdensityField.getFieldForLevel(level - 1);
          dFine.toFourier();
          dFine.applyFilter(filters.getHighPassFilterForLevel(level));
          dCoarse.toFourier();
          dFine.addFieldFromDifferentGridWithFilter(dCoarse, filters.getLowPassFilterForLevel(level - 1));
        }
      }
    } else {
      hoFields = computeHigherOrderLPTFields<GridDataType, T>(
        generator.overdensityField, generator.cosmoParams, /*combineInputOverdensity=*/true,
        /*logHeader=*/false, &growth);
    }

    for (size_t level = 0; level < nlevels; ++level) {
      generator.pGenerators[level]->pPsi2 = hoFields->psi2ByLevel[level];
      if (lptOrder == 3) {
        generator.pGenerators[level]->pPsi3 = hoFields->psi3ByLevel[level];
        generator.pGenerators[level]->pVel3 = hoFields->vel3ByLevel[level];
      }
      generator.pGenerators[level]->toReal();
    }
  }

  //! Create LPTParticleEvaluator for a target grid
  template<typename GridDataType, typename T>
  std::shared_ptr<particle::ParticleEvaluator<GridDataType>> makeParticleEvaluatorBasedOnTemplate(
    MultiLevelParticleGenerator<GridDataType, LPTParticleGenerator<GridDataType>, T> &generator,
    const grids::Grid<T> &grid, T epsNorm) {

    auto fieldEvaluators = generator.getOutputFieldEvaluatorsForGrid(grid);
    const auto &gen0 = static_cast<const LPTParticleGenerator<GridDataType, T> &>(generator.getGeneratorForLevel(0));
    return std::make_shared<LPTParticleEvaluator<GridDataType, T>>(
      fieldEvaluators, gen0.lptOrder, grid, generator.cosmoParams, gen0.growth, epsNorm);
  }

} // namespace particle

#endif // IC_SIMULATION_PARTICLES_LPT_HPP
