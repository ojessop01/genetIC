#ifndef _IC_HPP_INCLUDED
#define _IC_HPP_INCLUDED

#include <string>
#include <tuple>
#include <cassert>
#include <functional>
#include <algorithm>
#include <memory>
#include <limits>
#include <iostream>
#include <list>
#include <cctype>
#include <stdexcept>
#include <sstream>

#include "tools/numerics/vectormath.hpp"
#include "tools/numerics/fourier.hpp"
#include "tools/filesystem.h"
#include "io/numpy.hpp"
#include "cosmology/parameters.hpp"
#include "cosmology/growth.hpp"
#include "cosmology/camb.hpp"
#include "simulation/window.hpp"
#include "simulation/particles/species.hpp"
#include "simulation/multilevelgrid/multilevelgrid.hpp"
#include "simulation/field/randomfieldgenerator.hpp"
#include "simulation/field/multilevelfield.hpp"
#include "simulation/field/evaluator.hpp"
#include "simulation/modifications/modificationmanager.hpp"
#include "simulation/modifications/splice.hpp"
#include "simulation/particles/multilevelgenerator.hpp"
#include "simulation/particles/lpt.hpp"
#include "simulation/particles/mapper/onelevelmapper.hpp"
#include "simulation/particles/mapper/twolevelmapper.hpp"
#include "simulation/particles/mapper/gasmapper.hpp"
#include "simulation/particles/mapper/graficmapper.hpp"
#include "simulation/particles/offsetgenerator.hpp"
#include "simulation/particles/relativemodes.hpp"
#include "tools/logging.hpp"
#include "dummyic.hpp"

using namespace std;


namespace dummyic {
  template<typename T>
  class DummyICGenerator;
}


/*!
   \class ICGenerator
   \brief Top level object responsible for coordinating the generation of initial conditions, including genetic modifications.

   This class exposes all methods accessible at user level through main.o

*/
template<typename GridDataType>
class ICGenerator {
public:
  using T = tools::datatypes::strip_complex<GridDataType>;
protected:

  using GridPtrType = std::shared_ptr<grids::Grid<T>>;

  friend class dummyic::DummyICGenerator<GridDataType>;

  cosmology::CosmologicalParameters<T> cosmology; //!< Cosmological parameters
  multilevelgrid::MultiLevelGrid<GridDataType> multiLevelContext; //!< Class to keep track of the multi-level context of the simulation

  //! Vector of output fields (defaults to just a single field)
  std::vector<std::shared_ptr<fields::OutputField<GridDataType>>> outputFields;
  bool useBaryonTransferFunction{false}; //!< True if gas particles should use a different transfer function
  modifications::ModificationManager<GridDataType> modificationManager; //!< Handles applying modificaitons to the various fields.
  std::unique_ptr<fields::RandomFieldGenerator<GridDataType>> randomFieldGenerator; //!< Generate white noise for the output fields
  std::unique_ptr<cosmology::PowerSpectrum<GridDataType>> spectrum; //!< Transfer function data

  //! Velocity offset to be added uniformly to output (default 0,0,0)
  Coordinate<GridDataType> velOffset;

  //! Gadget particle types to be generated on each level (default 1)
  std::vector<unsigned int> gadgetTypesForLevels;

  //! Note of which gadget particle types have already been assigned
  vector<bool> usedGadgetParticleTypes {false, false, false, false, false, false};

  //! The most recently used gadget particle type
  unsigned int mruGadgetType = 1;

  //! If true, at output time assign a different gadget particle type to the flagged particles on the finest known level
  bool flaggedParticlesHaveDifferentGadgetType;

  //! Gadget type of flagged particles.
  unsigned int flaggedGadgetParticleType;

  //! Number of gadget files (if in use)
  int nGadgetFiles = 1;

  //! DM supersampling to perform on deepest zoom grid
  int supersample = 1;

  //! Gas supersampling to perform on deepest zoom grid
  int supersampleGas = 1;

  //! Subsampling on base grid
  int subsample = 1;

  //! Normalisation used for cell softening scale:
  T epsNorm = 0.01075; // Default value arbitrary to coincide with normal UW resolution


  io::OutputFormat outputFormat = io::OutputFormat::unknown; //!< Output format used by the code for particle data.
  string outputFolder; //!< Name of folder for output files.
  string outputFilename; //!< Name of files for output.

  //! Track whether the random realisation has yet been made
  bool haveInitialisedRandomComponent;

  //! Enforce the exact power spectrum, as in Angulo & Pontzen 2016
  bool exactPowerSpectrum;

  /*! \brief True if stray particles are allowed.

   Stray" particles are high-res particles outside a high-res grid,
   constructed through interpolation of the surrounding low-res grid. Disabled by default.
   */
  bool allowStrayParticles;

  /*! \brief If true, the box are recentered on the last centered point in the parameter file

   Note the centre can be set either explicitly ('center' command) or implicitly (e.g. by loading a set of particles
   with 'IDfile' command)
  */
  bool centerOnTargetRegion = false;

  //! If true, then the code will generate baryons on all levels, rather than just the deepest level.
  bool baryonsOnAllLevels;


  /*! \brief If >0, the code will generate 'padding' regions around deep zooms.
   *
   * E.g. if you zoom by a factor of 4, a thin layer of particles will be added around just outside the zoom region,
   * which are zoomed by only a factor of 2. This helps mitigate against boundary effects. The value of autopad
   * specifies the number of cells to pad out by (at the intermediate resolution).
   */
  size_t autopad = 0;

  //! Zoom masks for each level.
  std::vector<std::vector<size_t>> zoomParticleArray;


  //! Coordinates of the cell of current interest
  T x0 = 0.0, y0 = 0.0, z0 = 0.0; // Have to initialise these to something, otherwise it could cause unpredictable errors at runtime.

  //! Value of passive variable for refinement masks if needed
  T pvarValue = 1.0;

  //! Baryon-CDM relative density mode (delta_bc in particle masses / grafic densities), off by default
  bool isocurvatureEnabled = false;

  //! Baryon-CDM relative velocity mode (v_bc added to velocities), off by default; implies isocurvatureEnabled
  bool streamingVelocityEnabled = false;

  //! grafic gas with relative modes: linear SPT (true) or monofonIC's PPT (false, default, as monofonIC grafic2)
  bool graficUseSPT = false;

  //! Reproduce monofonIC's conventions exactly (v_bc sign; PPT gas without v_bc / transport; SPT gas without delta_bc)
  bool relativeModesMonofonicLegacy = false;

  //! First-order finite-temperature modes (finite_temperature command): delta_bc, v_bc and delta_T at z_IC from the
  //! finite-temperature linear solve on CAMB inputs; implies streaming_velocity
  bool finiteTemperatureEnabled = false;
  //! Coherent patch baryon-CDM streaming velocity options (require finite_temperature)
  cosmology::StreamingPatchMode streamingPatchMode = cosmology::StreamingPatchMode::None;
  double streamingPatchValue = 0.0;
  std::array<double, 3> streamingPatchDirection{1.0, 0.0, 0.0};
  bool streamingPatchDirectionSet = false;
  Coordinate<T> coherentStreamingVelocityKms{0, 0, 0}; //!< V_bc(z_IC) in proper peculiar km/s
  //! White noise with the gas temperature transfer delta_T applied (only if finiteTemperatureEnabled)
  std::shared_ptr<fields::OutputField<GridDataType>> gasTemperatureField;
  //! ... combined across levels
  std::shared_ptr<particle::CombinedScalarField<GridDataType>> gasTemperature;

  //! White noise with the constant-mode delta_bc transfer (legacy PPT gas amplitude only)
  std::shared_ptr<fields::OutputField<GridDataType>> relativeDensityConstantField;
  //! ... combined across levels
  std::shared_ptr<particle::CombinedScalarField<GridDataType>> relativeDensityConstant;

  //! White noise with the delta_bc transfer applied (only if isocurvatureEnabled)
  std::shared_ptr<fields::OutputField<GridDataType>> relativeDensityField;
  //! White noise with the v_bc transfer applied (only if streamingVelocityEnabled)
  std::shared_ptr<fields::OutputField<GridDataType>> relativeVelocityField;
  //! delta_bc combined across levels, ready for evaluation on output grids
  std::shared_ptr<particle::CombinedScalarField<GridDataType>> relativeDensity;
  //! Zeldovich generator on relativeVelocityField; its particle velocities are v_bc
  std::shared_ptr<particle::AbstractMultiLevelParticleGenerator<GridDataType>> relativeVelocityGenerator;
  //! First-order total-matter velocity correction [R_{theta_m}(k,mu) - R_m(k,mu)] * delta_m(k,0) when V_bc > 0
  std::shared_ptr<fields::OutputField<GridDataType>> matterVelocityCorrectionField;
  std::shared_ptr<particle::AbstractMultiLevelParticleGenerator<GridDataType>> matterVelocityCorrectionGenerator;

  //! High-pass filtering scale defined for variance calculations
  T variance_filterscale = -1.0;

  //! Numerical parameters for the algorithm of the quadratic modifications
  // These two parameters are for the quadratic algorithm (Rey and Pontzen 2017):
  // initial_number_steps encodes the number of steps always performed by the algorithm (similar to a burn-in)
  // 10 is a good trade-off to reach acceptable precision while avoiding extra steps.
  // precision is the target precision at which the quadratic modification will be achieved. More precision requires
  // more steps. In practice, we are limited by other errors in the code (namely recombination of low and high ks for fields)
  // of order of 1%. precision=0.1% is therefore sufficient and carries an acceptable numerical cost.
  int initial_number_steps = 10; //!< Number of steps always used by quadratic modifications.
  T precision = 0.001; //!< Target precision required of quadratic modifications.

  //! Mapper that keep track of particles in the mulit-level context.
  shared_ptr<particle::mapper::ParticleMapper<GridDataType>> pMapper = nullptr;
  //! Input mapper, used to relate particles in a different simulation to particles in this one.
  shared_ptr<particle::mapper::ParticleMapper<GridDataType>> pInputMapper;
  //! Multi-level context of the input mapper.
  shared_ptr<multilevelgrid::MultiLevelGrid<GridDataType>> pInputMultiLevelContext;

  //! Particle generators for each particle species.
  particle::SpeciesToGeneratorMap<GridDataType> pParticleGenerator;

  //! Temporary total-matter (species::all) field and shared higher-order LPT fields when baryon_tf_on is active
  std::shared_ptr<fields::OutputField<GridDataType>> pTotalMatterFieldForLPT = nullptr;
  std::shared_ptr<particle::PrecomputedHigherOrderLPT<GridDataType, T>> pSharedHigherOrderLPT = nullptr;

  //! Parameter file lines recorded by runInterpreter (used to pre-evaluate post-done calculate covectors)
  std::vector<std::string> parameterFileLines;

  //! Tracks which zoom levels have already been checked against the 4-coarse-cell higher-order LPT edge zone
  std::vector<bool> zoomLevelHigherOrderEdgeChecked;

  struct CachedCovectorValue {
    std::string canonicalName;
    std::vector<size_t> flaggedCells;
    T filterScale;
    bool isQuadratic;
    T value;
  };

  //! Covector values evaluated in done() after applyModifications() and before write() combines levels
  std::vector<CachedCovectorValue> cachedPostDoneCovectors;
  bool doneHasCompleted = false;

  using FieldType = fields::Field<GridDataType>;


public:
  //! \brief Main constructor for this class.
  //! Requires a single interpreter to initialise, from which it will receive input commands.
  ICGenerator() :
    modificationManager(multiLevelContext, cosmology, nullptr) {

    // By default, we assume there is only one field - at first this will contain white noise:
    outputFields.push_back(
      std::make_shared<fields::OutputField<GridDataType>>(multiLevelContext, particle::species::whitenoise));

    // Link modifications to the white noise field
    modificationManager.bindToField(outputFields[0]);

    // Link random field generator to the white noise field
    randomFieldGenerator = std::make_unique<fields::RandomFieldGenerator<GridDataType>>(*outputFields[0]);

    velOffset = {0, 0, 0};

    // By default, no input mapper is used:
    pInputMapper = nullptr;
    pInputMultiLevelContext = nullptr;

    // Default cosmological paramters:
    cosmology.hubble = 0.701;   // old default
    cosmology.OmegaBaryons0 = 0.0;
    cosmology.ns = 0.96;      // old default
    cosmology.TCMB = 2.725;
    cosmology.scalefactorAtDecoupling = 1./150.; // NB - this is NOT photon decoupling, it's baryon decoupling
    cosmology.OmegaM0 = 0.3;
    setNumNeighbours(64);
    outputFolder = "./";

    // only an approximate value is needed to initialise a gas temperature
    
    haveInitialisedRandomComponent = false;

    // Default computational options:
    exactPowerSpectrum = false;
    allowStrayParticles = false;
    flaggedParticlesHaveDifferentGadgetType = false;
    flaggedGadgetParticleType = 1;
    this->baryonsOnAllLevels = false; // Baryons only output on the finest level by default.

  }

  //! Destructor
  ~ICGenerator() {
  }

  //!\brief Sets the matter density fraction to in.
  void setOmegaM0(T in) {
    cosmology.OmegaM0 = in;
  }

  //!\brief Sets the temperature of the CMB today to in.
  void setTCMB(T in) {
    cosmology.TCMB = in;
  }

  //!\brief Sets the baryon density fraction to in.
  void setOmegaB0(T in) {
    cosmology.OmegaBaryons0 = in;
    // Now that we have gas, mapper may have changed:
    updateParticleMapper();
  }

  //!\brief Sets the dark energy density fraction to in.
  void setOmegaLambda0(T in) {
    cosmology.OmegaLambda0 = in;
  }

  //!\brief sets the present-day Hubble rate
  //! \param in = Hubble rate dimensionless parameter, h, where H0 = 100h kms^{-1}Mpc^{-1}.
  void setHubble(T in) {
    cosmology.hubble = in;
  }

  //! Enables the use of stray particles
  void setStraysOn() {
    multiLevelContext.allowStrays = true;
    allowStrayParticles = true;
  }

//!\brief Enables the use of a baryon density field.
  //! If flagged on, the code will extract the transfer function for baryons from CAMB separately from
  //! the dark matter transfer. This causes twice as many fields to be stored and generated, but
  //! produces more accurate results for baryons than assuming they follow the same transfer function
  //! (which holds only at late times).
  void setUsingBaryons() {
    logging::entry(logging::level::warning)
      << "WARNING: Enabling separate baryon transfer function (baryon_tf_on). "
      << "Note that CAMB transfer columns are rescaled uniformly using single-fluid growth." << std::endl;
    this->useBaryonTransferFunction = true;
  }

  //! Records parameter file lines from runInterpreter so done() can pre-evaluate post-done calculate covectors
  void setParameterFileLines(const std::vector<std::string> &lines) {
    this->parameterFileLines = lines;
  }

  //! Enable autopad (i.e. generation of thin layers of intermediate resolution particles around zoom regions)
  void setAutopad(size_t nCells) {
    this->autopad = nCells;
    this->updateParticleMapper();
  }

  //! Parse an on/off style flag
  static bool parseOnOffFlag(std::string flag, const std::string &commandName) {
    std::transform(flag.begin(), flag.end(), flag.begin(), [](unsigned char c) { return std::tolower(c); });
    if (flag == "1" || flag == "true" || flag == "on")
      return true;
    if (flag == "0" || flag == "false" || flag == "off")
      return false;
    throw std::runtime_error(commandName + " flag must be on/off (or true/false, 1/0)");
  }

  //! Enable the baryon-CDM relative density mode delta_bc (monofonIC-style mass perturbations)
  void setIsocurvature(std::string flag) {
    this->isocurvatureEnabled = parseOnOffFlag(flag, "isocurvature");
    if (!this->isocurvatureEnabled && this->finiteTemperatureEnabled)
      throw std::runtime_error("finite_temperature is on, which needs isocurvature on");
    if (!this->isocurvatureEnabled && this->streamingVelocityEnabled)
      throw std::runtime_error("streaming_velocity is on, which needs isocurvature on");
    logging::entry() << "Baryon-CDM relative density (isocurvature) mode: "
                     << (this->isocurvatureEnabled ? "enabled" : "disabled") << endl;
  }

  //! Enable the baryon-CDM relative velocity mode v_bc. Also enables the relative density mode, since the
  //! decaying velocity mode feeds delta_bc (cf. monofonIC's DoBaryonVrel).
  void setStreamingVelocity(std::string flag) {
    this->streamingVelocityEnabled = parseOnOffFlag(flag, "streaming_velocity");
    if (!this->streamingVelocityEnabled && this->finiteTemperatureEnabled)
      throw std::runtime_error("finite_temperature is on, which needs streaming_velocity on");
    if (this->streamingVelocityEnabled)
      this->isocurvatureEnabled = true;
    // Fail early if the relative-mode table is already known to lack v_b-v_c (re-checked at output time)
    auto camb = dynamic_cast<cosmology::CAMB<GridDataType> *>(spectrum.get());
    // (only once camb_relative is known: a later camb_relative may still supply the column; checked again at output)
    if (this->streamingVelocityEnabled && camb != nullptr && camb->hasRelativeModeTable() &&
        !camb->relativeTableHasVelocity())
      throw std::runtime_error("Streaming velocity needs a 13-column (post-2015) CAMB table with v_b-v_c "
                               "(the camb table, or camb_relative if given)");
    logging::entry() << "Baryon-CDM relative velocity (streaming) mode: "
                     << (this->streamingVelocityEnabled ? "enabled (implies isocurvature on)" : "disabled") << endl;
  }

  //! grafic output with relative modes: gas density/velocity from linear SPT (on) or from PPT (off, the default)
  void setGraficUseSPT(std::string flag) {
    this->graficUseSPT = parseOnOffFlag(flag, "grafic_use_spt");
    logging::entry() << "grafic gas with relative modes: " << (graficUseSPT ? "linear SPT" : "PPT (monofonIC default)")
                     << endl;
  }

  //! Reproduce monofonIC's relative-mode conventions exactly, for comparisons with monofonIC output
  void setRelativeModesMonofonicLegacy(std::string flag) {
    this->relativeModesMonofonicLegacy = parseOnOffFlag(flag, "relative_modes_monofonic_legacy");
    if (this->relativeModesMonofonicLegacy && this->finiteTemperatureEnabled)
      throw std::runtime_error("relative_modes_monofonic_legacy cannot be combined with finite_temperature");
    logging::entry() << "monofonIC legacy relative-mode conventions: " << (relativeModesMonofonicLegacy ? "on" : "off")
                     << endl;
  }

  /*! \brief First-order finite-temperature baryon-CDM modes.

      Reads a CAMB input written by tools/camb_finite_temperature.py for the IC redshift and solves the linear gas +
      CDM equations with gas pressure from the perturbed temperature, Compton heating and cooling by the CMB and
      perturbed recombination (see cosmology/finitetemperature.hpp). delta_bc and v_bc then include this physics, and
      each gas particle gets T = T_b (1 + delta_T), with CAMB's mean T_b. Turns on isocurvature and
      streaming_velocity. Needs camb_relative at z_IC, and must come after the cosmological parameters.
  */
  void setFiniteTemperature(std::string inputPath) {
    auto camb = dynamic_cast<cosmology::CAMB<GridDataType> *>(spectrum.get());
    if (camb == nullptr)
      throw std::runtime_error("finite_temperature must come after the camb command");
    if (this->relativeModesMonofonicLegacy)
      throw std::runtime_error("finite_temperature cannot be combined with relative_modes_monofonic_legacy");
    camb->setFiniteTemperatureInput(inputPath, cosmology);
    this->finiteTemperatureEnabled = true;
    this->isocurvatureEnabled = true;
    this->streamingVelocityEnabled = true;
    logging::entry() << "First-order finite-temperature modes: enabled (implies isocurvature and streaming_velocity on)"
                     << endl;
  }

  //! Set coherent patch baryon-CDM streaming wind at z_IC in units of the barotropic 3D RMS sigma_vbc(z_IC)
  void setStreamingPatchSigma(T nSigma) {
    if (!(std::isfinite(double(nSigma)) && nSigma >= T(0)))
      throw std::runtime_error("streaming_patch_sigma must be finite and non-negative");
    if (streamingPatchMode == cosmology::StreamingPatchMode::Kms)
      throw std::runtime_error("Cannot combine streaming_patch_sigma and streaming_patch_kms");
    streamingPatchMode = cosmology::StreamingPatchMode::Sigma;
    streamingPatchValue = double(nSigma);
    logging::entry() << "Coherent patch baryon-CDM streaming velocity: " << nSigma << " sigma_vbc at z_IC" << endl;
  }

  //! Set coherent patch baryon-CDM streaming wind at z_IC directly in proper peculiar km/s
  void setStreamingPatchKms(T vKms) {
    if (!(std::isfinite(double(vKms)) && vKms >= T(0)))
      throw std::runtime_error("streaming_patch_kms must be finite and non-negative");
    if (streamingPatchMode == cosmology::StreamingPatchMode::Sigma)
      throw std::runtime_error("Cannot combine streaming_patch_sigma and streaming_patch_kms");
    streamingPatchMode = cosmology::StreamingPatchMode::Kms;
    streamingPatchValue = double(vKms);
    logging::entry() << "Coherent patch baryon-CDM streaming velocity: " << vKms << " km/s (peculiar) at z_IC" << endl;
  }

  //! Set the direction vector (normalised internally) of the coherent patch baryon-CDM streaming wind V_bc
  void setStreamingPatchDirection(T dx, T dy, T dz) {
    const double norm = std::sqrt(double(dx) * double(dx) + double(dy) * double(dy) + double(dz) * double(dz));
    if (!(std::isfinite(norm) && norm > 0.0))
      throw std::runtime_error("streaming_patch_direction must be a non-zero finite vector");
    streamingPatchDirection = {double(dx) / norm, double(dy) / norm, double(dz) / norm};
    streamingPatchDirectionSet = true;
    logging::entry() << "Coherent patch streaming direction (unit): (" << streamingPatchDirection[0] << ", "
                     << streamingPatchDirection[1] << ", " << streamingPatchDirection[2] << ")" << endl;
  }

  //! Use a separate CAMB transfer file, output at redshift z, for the baryon-CDM relative modes
  void setRelativeModeCamb(std::string cambFilePath, T z) {
    auto camb = dynamic_cast<cosmology::CAMB<GridDataType> *>(spectrum.get());
    if (camb == nullptr)
      throw std::runtime_error("camb_relative must come after the camb command");
    camb->setRelativeModeTable(cambFilePath, z);
  }

  //! Enables outputting baryons on all levels, rather than only the deepest level.
  void setBaryonsOnAllLevels() {
    this->baryonsOnAllLevels = true;
  }

  //! Sets a whole-box velocity offset in km/s -- e.g. for testing AMR sensitivity to movement relative to grid structure
  void setOffset(T vx, T vy, T vz) {
    // convert to km a^1/2 s^-1 (gadget units internally in code)
    T conversion = pow(cosmology.scalefactor, -0.5);
    velOffset = {vx * conversion, vy * conversion, vz * conversion};
  }

  //! Sets the Lagrangian Perturbation Theory order (1 = Zeldovich, 2 = 2LPT, 3 = 3LPT)
  void setLPTOrder(int order) {
    if (order < 1 || order > 3) {
      throw std::runtime_error("lpt_order must be 1, 2, or 3");
    }
    cosmology.lptOrder = order;
  }

  //! Sets the dealiasing mode for higher-order LPT convolutions (none, truncate, orszag)
  void setLPTDealias(std::string mode) {
    auto parsed = cosmology::parseDealiasMode(mode);
    cosmology.lptDealias = static_cast<int>(parsed);
  }

  //! Selects which 3LPT source terms are active (all, a/3a, b/3b, c/3c) -- primarily for testing
  void setLPT3Term(std::string term) {
    std::transform(term.begin(), term.end(), term.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (term == "all") {
      cosmology.lpt3TermMask = 7;
    } else if (term == "a" || term == "3a") {
      cosmology.lpt3TermMask = 1;
    } else if (term == "b" || term == "3b") {
      cosmology.lpt3TermMask = 2;
    } else if (term == "c" || term == "3c") {
      cosmology.lpt3TermMask = 4;
    } else {
      throw std::runtime_error("Unknown lpt_3lpt_term '" + term + "' (expected all, a, b, or c)");
    }
  }

  //! Enables uniform bulk-velocity correction so modified regions retain exact target mean velocity under 2LPT/3LPT
  void setLPTFixVelocity() {
    cosmology.lptFixVelocity = true;
  }

  //! Sets the sigma8 parameter.
  void setSigma8(T in) {
    cosmology.sigma8 = in;
  }

  //! Set the normalisation of the cell softening scale. Defaults to 0.01075
  void setEpsNorm(T in) {
    this->epsNorm = in;
  }

  //! Add a higher resolution grid to the stack by supersampling the finest grid.
  /*! The power spectrum will not be taken into account in this grid
   * \param factor Factor by which the resolution must be increased compared to the finest grid
   */
  void setSupersample(int factor) {
    if (factor <= 1) {
      throw std::runtime_error("Supersampling factor must be greater then one");
    }
    supersample = factor;
    updateParticleMapper();
  }

  //! Add a higher resolution grid to the stack by supersampling the finest grid.
  /*! The power spectrum will not be taken into account in this grid
   * \param factor Factor by which the resolution must be increased compared to the finest grid
   */
  void setSupersampleGas(int factor) {
    if (factor <= 1) {
      throw std::runtime_error("Supersampling factor must be greater then one");
    }
    supersampleGas = factor;
    updateParticleMapper();
  }

  //! Add a lower resolution grid to the stack by subsampling the coarsest grid.
  /*! The power spectrum will not be taken into account in this grid
   * \param factor Factor by which the resolution will be downgraded compared to the coarsest grid
   */
  void setSubsample(int factor) {
    if (factor <= 0) {
      throw std::runtime_error("Subsampling factor must be greater then zero");
    }

    subsample = factor;
    updateParticleMapper();
  }

  //! Defines the redshift at which initial conditions are generated.
  void setZ0(T z) {
    cosmology.redshift = z;
    cosmology.scalefactor = 1. / (cosmology.redshift + 1.);
  }

  //! If generating an extra IC file of a passive variable, sets its value.
  void setpvarValue(T value) {
    this->pvarValue = value;
  }

  //! Centres the grid on the currently selected region - used for grafic output.
  void setCenteringOnRegion() {
    this->centerOnTargetRegion = true;
    updateParticleMapper();
  }

  //! Sets the cutoff scale used in the variance filter
  void setVarianceFilteringScale(T filterscale) {
    this->variance_filterscale = filterscale;
  }

  //! Define the base (coarsest) grid
  /*!
   * \param boxSize Physical size of box in Mpc
   * \param n Number of cells in the grid
   */
  virtual void initBaseGrid(T boxSize, size_t n) {
    assert(boxSize > 0);

    if (multiLevelContext.getNumLevels() > 0)
      throw std::runtime_error("Cannot re-initialize the base grid");


    if (haveInitialisedRandomComponent) {
      throw (std::runtime_error("Trying to initialize a grid after the random field was already drawn"));
    }

    logging::entry() << "Initialized the base grid:" << endl;
    logging::entry() << "  Box length            = " << boxSize << " Mpc/h" << endl;
    logging::entry() << "  n                     = " << n << endl;
    logging::entry() << "  dx                    = " << boxSize/n << endl;

    addLevelToContext(boxSize, n);
    updateParticleMapper();

  }

  //! Sets ns, the scalar spectral index.
  void setns(T in) {
    cosmology.ns = in;
  }

  /*! \brief Define the zoomed grid encompassing all flagged cells/particles.

   * The zoom region is defined such that the flagged cells are roughly in the middle of it. Its physical size
   * must ensure that all flagged cells fit inside it.
   * \param zoomfac Ratio between the physical sizes of the base and zoom grid
   * \param n Number of cells in the zoom grid
   */
  void initZoomGrid(size_t zoomfac, size_t n) {
    if (haveInitialisedRandomComponent) {
      throw (std::runtime_error("Trying to initialize a grid after the random field was already drawn"));
    }


    if (multiLevelContext.getNumLevels() < 1)
      throw std::runtime_error("Cannot initialise a zoom grid before initialising the base grid");

    grids::Grid<T> &actualGridAbove = multiLevelContext.getGridForLevel(multiLevelContext.getNumLevels() - 1);
    grids::Grid<T> &outputGridAbove = multiLevelContext.getOutputGridForLevel(multiLevelContext.getNumLevels() - 1);

    // Note everything that follows assumes the previous level's output grid (relative to which we must specify the
    // cells to zoom) has the same resolution as the actual grid (relative to which we specify the new grid).
    assert(actualGridAbove.cellSize == outputGridAbove.cellSize);

    int nAbove = (int) actualGridAbove.size;

    storeCurrentCellFlagsAsZoomMask(multiLevelContext.getNumLevels());
    vector<size_t> &newLevelZoomParticleArray = zoomParticleArray.back();

    if (newLevelZoomParticleArray.size() == 0)
      throw std::runtime_error("Cannot initialise zoom without marking particles to be replaced");

    // find boundaries
    Window<int> zoomWindow(outputGridAbove.getEffectiveSimulationSize(),
                           outputGridAbove.getCoordinateFromIndex(newLevelZoomParticleArray[0]));

    for (auto cell_id : newLevelZoomParticleArray) {
      zoomWindow.expandToInclude(outputGridAbove.getCoordinateFromIndex(cell_id));
    }

    size_t n_required = zoomWindow.getMaximumDimension();

    // Now see if the zoom the user chose is OK
    size_t n_user = nAbove / zoomfac;
    if (n_required > n_user && !allowStrayParticles) {
      throw (std::runtime_error(
        "Zoom particles do not fit in specified sub-box. Decrease zoom, or choose different particles"));
    }

    if (n_required < n_user)
      zoomWindow.expandSymmetricallyToSize(n_user);

    // Now zoomWindow may lie partially outside actualGridAbove, due to the
    // expansion not taking into account the finite extent of actualGridAbove.
    // Note this is not a concern if actualGridAbove is the fundamental domain
    // grid, since there are then no edges

    Window<int> outputWindowAbove = outputGridAbove.getWindow().convertPointToCell(actualGridAbove.cellSize);
    // zoomWindow is currently expressed on a wrapping grid which is the size of the simulation, but
    // which has its origin at the origin of outputGridAbove.
    //
    // Express zoomWindow relative to origin of entire simulation
    zoomWindow+=outputWindowAbove.getLowerCornerInclusive();

    Window<int> actualWindowAbove = actualGridAbove.getWindow().convertPointToCell(actualGridAbove.cellSize);

    // Next, make sure zoomWindow is contained within actualWindowAbove:
    zoomWindow.moveInto( actualWindowAbove );

    // Now express zoomWindow relative to the origin of actualWindowAbove.
    zoomWindow-=actualWindowAbove.getLowerCornerInclusive();

    // The edges of zooms regions carry numerical errors due to interpolation between levels (see Stopyra+ 2020)
    // Do not use them unless you know what you are doing.
    int borderSafety = (cosmology.lptOrder >= 2) ? 4 : 3;
    const size_t newZoomLevel = multiLevelContext.getNumLevels();
    if (cosmology.lptOrder >= 2) {
      if (zoomLevelHigherOrderEdgeChecked.size() <= newZoomLevel) {
        zoomLevelHigherOrderEdgeChecked.resize(newZoomLevel + 1, false);
      }
      zoomLevelHigherOrderEdgeChecked[newZoomLevel] = true;
    }
    auto offsetBetweenOutputAndActualWindow = actualWindowAbove.getLowerCornerInclusive() - outputWindowAbove.getLowerCornerInclusive();
    for (auto cell_id : zoomParticleArray.back()) {
      auto coordinateOfCell = outputGridAbove.getCoordinateFromIndex(cell_id) - offsetBetweenOutputAndActualWindow;
      if (!zoomWindow.containsWithBorderSafety(coordinateOfCell, borderSafety)) {
        if (cosmology.lptOrder >= 2) {
          emitHigherOrderZoomEdgeWarning(borderSafety);
        } else {
          logging::entry(logging::level::warning) << "WARNING: Opening a zoom where flagged particles are within " << borderSafety <<
                    " pixels of the edge. This is prone to numerical errors." << std::endl;
        }
        break;
      }
    }

    auto LCIOffset = zoomWindow.getLowerCornerInclusive();

    initZoomGridWithLowLeftCornerAt(LCIOffset.x, LCIOffset.y, LCIOffset.z, zoomfac, n);

  }

  //! Gets the currently flagged cells on the specified level and converts them to a zoom mask.
  void storeCurrentCellFlagsAsZoomMask(size_t level) {
    assert(level > 0);

    if (zoomParticleArray.size() < level)
      zoomParticleArray.emplace_back();

    assert(zoomParticleArray.size() >= level);

    grids::Grid<T> &gridAbove = multiLevelContext.getOutputGridForLevel(level - 1);

    vector<size_t> &levelZoomParticleArray = zoomParticleArray[level - 1];
    levelZoomParticleArray.clear();
    gridAbove.getFlaggedCells(levelZoomParticleArray);
  }

  /*! \brief Define a zoomed grid with user defined coordinates
   * \param x0, y0, z0  Coordinates of the lower left corner in terms of the calculation grid from the level above
   * \param zoomfac The factor by which the zoom window is smaller than the level above
   * \param n The number of cells per side in the new zoom window
   */
  void initZoomGridWithLowLeftCornerAt(int x0, int y0, int z0, size_t zoomfac, size_t n) {
    grids::Grid<T> &calculationGridAbove = multiLevelContext.getGridForLevel(multiLevelContext.getNumLevels() - 1);
    grids::Grid<T> &outputGridAbove = multiLevelContext.getOutputGridForLevel(multiLevelContext.getNumLevels() - 1);

    int nAbove = int(calculationGridAbove.size);

    storeCurrentCellFlagsAsZoomMask(multiLevelContext.getNumLevels());

    vector<size_t> trimmedParticleArray;
    vector<size_t> &untrimmedParticleArray = zoomParticleArray.back();
    vector<size_t> zoomedParticleArray;

    int nCoarseCellsOfZoomGrid = nAbove / int(zoomfac);

    Coordinate<int> lowerCorner(x0, y0, z0);
    Coordinate<int> upperCornerExclusive = lowerCorner + nCoarseCellsOfZoomGrid;

    if (x0 < 0 || y0 < 0 || z0 < 0)
      throw std::runtime_error("The newly initialised zoom level is not fully contained within the previous level");

    if (calculationGridAbove.coversFullSimulation())
      upperCornerExclusive = calculationGridAbove.wrapCoordinate(upperCornerExclusive-1)+1; // wrap the last included cell
    else {
      if (upperCornerExclusive.x > nAbove || upperCornerExclusive.y > nAbove || upperCornerExclusive.z > nAbove)
        throw std::runtime_error("The newly initialised zoom level is not fully contained within the previous level");
      // Note even if "strays" are enabled, this is considered illegal since it doesn't make sense to be putting high resolution
      // information on top of interpolated information from >1 level above.
    }

    size_t missed_particle = 0;

    T EPSILON = calculationGridAbove.cellSize*1e-6;

    Window<T> zoomWindow = Window<T>(calculationGridAbove.periodicDomainSize,
                                     calculationGridAbove.getCentroidFromCoordinate(lowerCorner) - EPSILON,
                                     calculationGridAbove.getCentroidFromCoordinate(upperCornerExclusive-1) + EPSILON);


    // Make list of the particles, excluding those that fall outside the new high-res box. Alternatively,
    // if allowStrayParticles is true, keep even those outside the high-res box but report the number
    // in this category.
    for (size_t i = 0; i < untrimmedParticleArray.size(); i++) {
      bool include = true;
      auto coord = outputGridAbove.getCentroidFromIndex(untrimmedParticleArray[i]);
      if (!zoomWindow.contains(coord)) {
        missed_particle += 1;
        include = false;
      }

      if (include || allowStrayParticles) {
        trimmedParticleArray.push_back(untrimmedParticleArray[i]);
      }
    }

    if (missed_particle > 0) {
      logging::entry(logging::level::warning) << "WARNING: the requested zoom particles do not all fit in the requested zoom window" << endl;
      if (allowStrayParticles) {
        logging::entry() << "         of " << untrimmedParticleArray.size() << " particles, " << missed_particle
             << " will be interpolated from LR grid (stray particle mode)" << endl;
      } else {
        logging::entry() << "         of " << untrimmedParticleArray.size() << " particles, " << missed_particle
             << " have been omitted" << endl;
      }

      logging::entry() << "         to make a new zoom flag list of " << trimmedParticleArray.size() << endl;
    }

    zoomParticleArray.pop_back();
    zoomParticleArray.emplace_back(std::move(trimmedParticleArray));

    Coordinate<T> newOffsetLower =
      calculationGridAbove.offsetLower + Coordinate<T>(x0, y0, z0) * calculationGridAbove.cellSize;

    this->addLevelToContext(calculationGridAbove.thisGridSize / zoomfac, n, newOffsetLower);


    grids::Grid<T> &newGrid = multiLevelContext.getGridForLevel(multiLevelContext.getNumLevels() - 1);

    logging::entry() << "Initialized a zoom region:" << endl;
    logging::entry() << "  Subbox length         = " << newGrid.thisGridSize << " Mpc/h" << endl;
    logging::entry() << "  n                     = " << newGrid.size << endl;
    logging::entry() << "  dx                    = " << newGrid.cellSize << endl;
    logging::entry() << "  Zoom factor           = " << zoomfac << endl;
    logging::entry() << "  Num particles         = " << untrimmedParticleArray.size() << endl;
    logging::entry() << "  Low-left corner in parent grid = " << lowerCorner << endl;
    logging::entry() << "  Low-left corner (h**-1 Mpc)    = " << newGrid.offsetLower.x << ", " << newGrid.offsetLower.y << ", "
         << newGrid.offsetLower.z << endl;
    updateParticleMapper();

    logging::entry() << "  Total particles       = " << pMapper->size() << endl;

    // Flag all cells on the fine grid which were included in the zoom
    vector<size_t> transferredCells;
    calculationGridAbove.makeProxyGridToMatch(newGrid)->getFlaggedCells(transferredCells);
    newGrid.flagCells(transferredCells);

  }

  //!\brief Adds a level to the multi-level context.
  /*!
  * \param size - size of level in Mpc
  * \param nside - number of cells on one side of the level
  * \param offset - co-ordinate for the lower left hand corner of the grid.
  */
  virtual void
  addLevelToContext(T size, size_t nside, const Coordinate<T> &offset = {0, 0, 0}) {
    // This forwards to multiLevelContext but is required because it is overriden in DummyICGenerator,
    // which needs to ensure that grids are synchronised between two different contexts
    multiLevelContext.addLevel(size, nside, offset);
    this->gadgetTypesForLevels.push_back(this->mruGadgetType);
    if(this->gadgetTypesForLevels.size()>1)
      usedGadgetParticleTypes[this->mruGadgetType]=true; // previously selected type is now definitely reserved/in use
  }

  //! \brief Set up the random field generator to work in real space with a specified random seed
  /*!
  \param seed - seed to use
  */
  void setSeed(int seed) {
    randomFieldGenerator->seed(seed);
    randomFieldGenerator->setDrawInFourierSpace(false);
    randomFieldGenerator->setReverseRandomDrawOrder(false);
    randomFieldGenerator->setParallel(false);
    randomFieldGenerator->setDrawAllModes(false);
  }


  //! \brief Set up the random field generator to work in Fourier space
  /*!
  \param seed - seed to use
  */
  void setSeedFourier(int seed) {
    logging::entry(logging::level::warning)
      << "WARNING: random_seed_serial leaves some Fourier modes (those in each shell ks=max(|kx|,|ky|,|kz|) with two "
      << "or more components equal to ks, e.g. (1,1,0)) at zero. It is retained for backwards compatibility only; "
      << "use random_seed for new initial conditions." << std::endl;
    randomFieldGenerator->seed(seed);
    randomFieldGenerator->setDrawInFourierSpace(true);
    randomFieldGenerator->setReverseRandomDrawOrder(false);
    randomFieldGenerator->setParallel(false);
    randomFieldGenerator->setDrawAllModes(false);
  }


  //! \brief Set up the random field generator to work in Fourier space, using a parallel algorithm with a specified random seed
  /*!
  This is the default (paramfile command random_seed). Each cubic shell ks = max(|kx|,|ky|,|kz|) uses its own random
  stream, so that the field is the same whatever the grid resolution.

  Versions prior to 1.5.1 omitted, in each shell, the modes with two or three components equal to +ks (and their
  conjugates), e.g. (1,1,0) and (1,1,1), leaving them at zero. These are now drawn, after the other modes in the same
  shell, so all other modes are identical to those from the legacy algorithm (setSeedFourierParallelLegacy) for the
  same seed. Nyquist modes and the DC mode remain zero.
  \param seed - seed to use
  */
  void setSeedFourierParallel(int seed) {
    logging::entry(logging::level::warning)
      << "WARNING: versions of genetIC prior to 1.5.1 had a bug in random_seed that left some Fourier modes "
      << "(those in each shell ks=max(|kx|,|ky|,|kz|) with two or more components equal to ks, e.g. (1,1,0)) at zero. "
      << "This is now fixed. To reproduce initial conditions generated with earlier versions, use random_seed_legacy."
      << std::endl;
    setSeedFourierParallelLegacy(seed);
    randomFieldGenerator->setDrawAllModes(true);
  }

  //! \brief Parallel Fourier-space seeding exactly as in versions prior to 1.5.1, including the omitted modes.
  /*!
  Provided for backwards compatibility only (paramfile command random_seed_legacy); see setSeedFourierParallel.
  \param seed - seed to use
  */
  void setSeedFourierParallelLegacy(int seed) {
    randomFieldGenerator->seed(seed);
    randomFieldGenerator->setDrawInFourierSpace(true);
    randomFieldGenerator->setParallel(true);
    randomFieldGenerator->setReverseRandomDrawOrder(false);
    randomFieldGenerator->setDrawAllModes(false);
  }

  //!\brief Specifies the seed in fourier space, but with reversed order of draws between real and imaginary part of complex numbers.
  /*!
   * Provided for historical compatibility issues (where we discovered too late an initialization ambiguity in C++)
   * \param seed - seed to set.
   */
  void setSeedFourierReverseOrder(int seed) {
    std::cerr
      << "*** Warning: seed_field_fourier_reverse and seedfourier_reverse are deprecated commands and should be avoided.***"
      << std::endl;
    randomFieldGenerator->seed(seed);
    randomFieldGenerator->setDrawInFourierSpace(true);
    randomFieldGenerator->setReverseRandomDrawOrder(true);
    randomFieldGenerator->setParallel(false);
    randomFieldGenerator->setDrawAllModes(false);
  }

  //! Enables exact power spectrum enforcement.
  void setExactPowerSpectrumEnforcement() {
    exactPowerSpectrum = true;
  }

  //! Set the number of gadget files to output (only does anything for gadget)
  void setGadgetNumFiles(int nFiles) {
    this->nGadgetFiles = nFiles;
  }

protected:

  void checkWhetherGadgetTypeUsed(unsigned int type) {
    // With the current approach to mappers, and specifically beginGadgetType / endGadgetType, there is a built-in
    // assumption that particles of different types appear contiguously in the genetIC mapping
    if(usedGadgetParticleTypes[type]) {
      throw runtime_error("Cannot reuse a gadget particle type; this type was already used in a different section of the ICs");
    }
  }


public:
  //! Set the gadget particle type to be produced by the deepest level currently in the grid hierarchy
  void setGadgetParticleType(unsigned int type) {
    if (type >= 6)
      throw (std::runtime_error("Gadget particle type must be between 0 and 5"));
    if (type != mruGadgetType) {
      checkWhetherGadgetTypeUsed(type);
      mruGadgetType = type;
    }
    if (multiLevelContext.getNumLevels() == 0)
      throw (std::runtime_error("Can't set a gadget particle type until a level has been initialised to set it for"));
    this->gadgetTypesForLevels[multiLevelContext.getNumLevels() - 1] = type;
    this->updateParticleMapper();
  }

  //! Request that particles on the finest level are additionally split in gadget output such that
  //! flagged particles have a different particle type
  void setFlaggedGadgetParticleType(unsigned int type) {
    if (type >= 6)
      throw (std::runtime_error("Gadget particle type must be between 0 and 5"));
    checkWhetherGadgetTypeUsed(type);
    flaggedParticlesHaveDifferentGadgetType = true;
    flaggedGadgetParticleType = type;
    usedGadgetParticleTypes[type]=true;
    this->updateParticleMapper();
  }






  //! \brief Obtain power spectrum from a CAMB data file
  /*!
  * \param cambFieldPath - string of path to CAMB file
  */
  void setCambDat(std::string cambFilePath) {
    spectrum = std::make_unique<cosmology::CAMB<GridDataType>>(this->cosmology, cambFilePath);
    this->multiLevelContext.setPowerspectrumGenerator(*spectrum);
  }

  //! \brief Use a power law spectrum with specified amplitude
  void setPowerLawAmplitude(T amplitude) {
    spectrum = std::make_unique<cosmology::PowerLawPowerSpectrum<GridDataType>>(this->cosmology, amplitude);
    this->multiLevelContext.setPowerspectrumGenerator(*spectrum);
  }

  //! Set the ouput directory to the supplied string
  void setOutDir(std::string outputPath) {
    outputFolder = outputPath;
  }

  //! Sets prefix for the name of all output files.
  void setOutName(std::string outputFilename_) {
    outputFilename = outputFilename_;
  }

  //! Set formats from handled formats in io namespace
  void setOutputFormat(io::OutputFormat format) {
    outputFormat = format;
    updateParticleMapper();
  }

  //! Returns the directory currently used for output.
  string getOutputPath() {
    ostringstream fname_stream;
    if (outputFilename.size() == 0) {
      fname_stream << outputFolder << "/IC_" << tools::datatypes::floatinfo<T>::name << "_z" << cosmology.redshift
                   << "_" << multiLevelContext.getGridForLevel(0).size;
    } else {
      fname_stream << outputFolder << "/" << outputFilename;
    }
    return fname_stream.str();
  }

  //! Throw an error if the level specified does not exist.
  void checkLevelExists(size_t level, size_t nField) {
    if (level > outputFields[nField]->getNumLevels() - 1) {
      throw (std::runtime_error("Specified level does not exist."));
    }
  }

  //! Throw an error if the code attempts to apply operations to the baryon field without having created it.
  void checkFieldExists(size_t nField) {
    if (nField > outputFields.size() - 1) {
      throw (std::runtime_error(
        "Attempted to apply operations to field that has not been setup. Use baryon_tf_on to enable baryons."));
    }
  }

  //! Check if we have initialised the random component of all the fields - if we haven't, then initialise them.
  void initialiseRandomComponentIfUninitialised() {
    if (!haveInitialisedRandomComponent) {
      initialiseAllRandomComponents();
    }
  }

  //! Zeroes field values at a given level. Meant for debugging.
  virtual void zeroLevel(size_t level, size_t nField) {
    checkFieldExists(nField);
    logging::entry() << "*** Warning: your script calls zeroLevel(" << level << "). This is intended for testing purposes only!"
         << endl;

    checkLevelExists(level, nField);
    initialiseRandomComponentIfUninitialised();

    auto &fieldData = outputFields[nField]->getFieldForLevel(level).getDataVector();
    std::fill(fieldData.begin(), fieldData.end(), 0);
  }

  //! For backwards compatibility with scripts that don't use baryon transfer function
  virtual void zeroLevel(size_t level) {
    this->zeroLevel(level, 0);
  }

  //! \brief Imports overdensity field data for a given level from a supplied file.
  /*!
  * \param level - level on which to import the data
  * \param filename - string giving the path to the file to be imported.
  */
  virtual void importLevel(size_t level, std::string filename) {

    initialiseRandomComponentIfUninitialised();
    logging::entry() << "Importing random field on level " << level << " from " << filename << endl;
    checkLevelExists(level, 0);

    auto &levelField = outputFields[0]->getFieldForLevel(level);
    levelField.loadGridData(filename);
    levelField.setFourier(false);
    levelField.toFourier();
    outputFields[0]->applyTransferRatioOneLevel(particle::species::dm, particle::species::whitenoise, level); // transform back to whitenoise
    logging::entry() << "... success!" << endl;
  }


  //! Build the baryon-CDM relative fields from (copies of) the white noise, which already carries any modifications
  void prepareRelativeModeFields() {
    if (cosmology.OmegaBaryons0 <= 0)
      throw std::runtime_error("isocurvature / streaming_velocity need Ob > 0");
    if (useBaryonTransferFunction)
      throw std::runtime_error("isocurvature / streaming_velocity cannot be combined with baryon_tf_on: the relative "
                               "modes already carry the baryon-CDM difference, and both species must take the "
                               "total-matter displacement (Hahn, Rampf & Uhlemann 2021, Eq. 12)");
    auto camb = dynamic_cast<cosmology::CAMB<GridDataType> *>(spectrum.get());
    if (camb == nullptr)
      throw std::runtime_error("isocurvature / streaming_velocity need a CAMB transfer function (camb command)");

    double kMaxGrid = 0.0;
    for (size_t lvl = 0; lvl < multiLevelContext.getNumLevels(); ++lvl)
      kMaxGrid = std::max(kMaxGrid, double(multiLevelContext.getGridForLevel(lvl).getFourierKmax()));

    camb->setStreamingPatch(streamingPatchMode, streamingPatchValue, streamingPatchDirection,
                            streamingPatchDirectionSet);
    camb->prepareRelativeModes(cosmology, streamingVelocityEnabled, relativeModesMonofonicLegacy, kMaxGrid);
    coherentStreamingVelocityKms = camb->getCoherentStreamingVelocityKms();

    relativeDensityField = std::make_shared<fields::OutputField<GridDataType>>(*outputFields[0]);
    relativeDensityField->applyPowerSpectrumFor(particle::species::relative_density);
    if (streamingVelocityEnabled) {
      relativeVelocityField = std::make_shared<fields::OutputField<GridDataType>>(*outputFields[0]);
      relativeVelocityField->applyPowerSpectrumFor(particle::species::relative_velocity);
    }
    if (finiteTemperatureEnabled) {
      if (!camb->hasFiniteTemperature())
        throw std::runtime_error("finite_temperature table not loaded");
      gasTemperatureField = std::make_shared<fields::OutputField<GridDataType>>(*outputFields[0]);
      gasTemperatureField->applyPowerSpectrumFor(particle::species::gas_temperature);
      camb->writeFiniteTemperatureTable(getOutputPath() + "_finite_temperature.dat");
      cosmology.gasTemperatureAtIC = camb->getFiniteTemperatureMeanTemperature();
      cosmology.gasMeanMolecularWeight = camb->getFiniteTemperatureMeanMolecularWeight();
    }
    if (relativeModesMonofonicLegacy && streamingVelocityEnabled && !graficUseSPT &&
        outputFormat == io::OutputFormat::grafic) {
      relativeDensityConstantField = std::make_shared<fields::OutputField<GridDataType>>(*outputFields[0]);
      relativeDensityConstantField->applyPowerSpectrumFor(particle::species::relative_density_constant);
    }
  }

  //! Applies appropriate power spectrum to all fields.
  virtual void applyPowerSpec() {
    // This only makes sense if our output field so far is white noise
    assert(outputFields[0]->getTransferType() == particle::species::whitenoise);
    assert(outputFields.size()==1);

    if ((streamingPatchMode != cosmology::StreamingPatchMode::None || streamingPatchDirectionSet) &&
        !finiteTemperatureEnabled)
      throw std::runtime_error("streaming_patch_sigma / streaming_patch_kms / streaming_patch_direction require "
                               "the finite_temperature command");
    if (streamingPatchDirectionSet && streamingPatchMode == cosmology::StreamingPatchMode::None)
      throw std::runtime_error("streaming_patch_direction requires streaming_patch_sigma or streaming_patch_kms");

    if (isocurvatureEnabled)
      prepareRelativeModeFields();

    if(useBaryonTransferFunction) {
      if (cosmology.lptOrder >= 2) {
        pTotalMatterFieldForLPT = std::make_shared<fields::OutputField<GridDataType>>(*outputFields[0]);
        pTotalMatterFieldForLPT->applyPowerSpectrumFor(particle::species::all);
      }
      // make a copy of the white noise field:
      outputFields.emplace_back(std::make_shared<fields::OutputField<GridDataType>>(*outputFields[0]));
      outputFields[1]->applyPowerSpectrumFor(particle::species::baryon);
      outputFields[0]->applyPowerSpectrumFor(particle::species::dm);
    } else {
      outputFields[0]->applyPowerSpectrumFor(particle::species::all);
    }

    // Apply the anisotropic total-matter streaming multiplier R_m(k, mu) = delta_m^FT(k, mu) / delta_m^FT(k, 0)
    // and build the separate first-order total-matter velocity correction [R_{theta_m}(k, mu) - R_m(k, mu)] * delta_m
    // AFTER genetic modifications/constraints have acted on the linear white-noise field.
    if (finiteTemperatureEnabled) {
      auto camb = dynamic_cast<cosmology::CAMB<GridDataType> *>(spectrum.get());
      if (camb && camb->hasCoherentStreaming()) {
        matterVelocityCorrectionField = std::make_shared<fields::OutputField<GridDataType>>(*outputFields[0]);
        T velScaleRatio = T(1);
        if (cosmology.lptOrder >= 2) {
          const auto lptGrowth = cosmology::computeLPTGrowth(cosmology);
          velScaleRatio = lptGrowth.vfac1 / cosmology::zeldovichVelocityToOffsetRatio(cosmology);
        }
        camb->applyMatterStreamingToField(*outputFields[0], *matterVelocityCorrectionField, velScaleRatio);
      }
    }

    // Check everything has worked as expected (e.g. no accidental pointer copying)
    if(useBaryonTransferFunction)
      assert(outputFields[1]->getTransferType() == particle::species::baryon);

  }

  //! \brief Outputs data about a specified field to a file.
  /*!
  * \param level - level of multi-level context on which field is found.
  * \param TField - field to dump.
  * \param prefix - prefix to define filename of output files.
  */
  template<typename TField>
  void dumpGridData(size_t level, const TField &data, std::string prefix = "grid") {

    initialiseRandomComponentIfUninitialised();

    auto levelGrid = data.getGrid();

    // Output grid data:
    ostringstream filename;
    filename << outputFolder << "/" << prefix << "-" << level;
    filename << ".npy";

    data.dumpGridData(filename.str());


    // Output meta-data:
    filename.str("");
    // filename << outputFolder << "/" << prefix << "-" << level << ".txt";
    filename << outputFolder << "/" << prefix << "-info-" << level;
    if (data.isFourier()) {
      filename << "-fourier";
    }
    filename << ".txt";

    ofstream ifile;
    ifile.open(filename.str());

    ifile << levelGrid.offsetLower.x << " " << levelGrid.offsetLower.y << " "
          << levelGrid.offsetLower.z << " " << levelGrid.thisGridSize << endl;
    ifile << "The line above contains information about grid level " << level << endl;
    ifile << "It gives the x-offset, y-offset and z-offset of the low-left corner and also the box length" << endl;
    ifile.close();
  }


  //! Dumps overdensity of specified field in a tipsy format
  /*!
  \param fname - file-name to use for data.
  \param nField - field to dump. 0 = dark matter, 1 = baryons.
  */
  virtual void saveTipsyArray(string fname, size_t nField = 0) {
    checkFieldExists(nField);
    io::tipsy::saveFieldTipsyArray(fname, *pMapper, *pParticleGenerator[particle::dm], *(outputFields[nField]));
  }

  //! Dumps dark matter overdensity in tipsy format.
  virtual void saveTipsyArray(std::string fname) {
    this->saveTipsyArray(fname, 0);
  }

  //! Dumps overdensity field for a given species at a given level to file
  /*!
  * \param level - level in the grid hierarchy to dump
  * \param species - the field to dump
  */
  virtual void dumpGrid(size_t level, particle::species species ) {
    auto & field = this->getOutputFieldForSpecies(species);
    field.toReal();
    dumpGridData(level, field.getFieldForLevel(level));
  }

  //! Dumps dark matter overdensity field at a given level to file
  /*!
  * \param level - level in the grid hierarchy to dump
  */
  virtual void dumpGrid(size_t level) {
    dumpGrid(level, particle::species::dm);
  }

  virtual void dumpVelocityX(size_t level) {
    dumpGridData(level, *(this->pParticleGenerator[particle::species::dm]->getGeneratorForLevel(
      level).getGeneratedFields()[0]), "vx");
  }

  //! For backwards compatibility. Dumpts baryons to field at requested level to file named grid-level.
  virtual void dumpGridFourier(size_t level = 0) {
    this->dumpGridFourier(level, particle::species::dm);
  }

  //! Output the grid in Fourier space.
  virtual void dumpGridFourier(size_t level, particle::species species) {
    auto & field = this->getOutputFieldForSpecies(species);
    field.toFourier();
    fields::Field<complex<T>, T> fieldToWrite = tools::numerics::fourier::getComplexFourierField(field.getFieldForLevel(level));
    dumpGridData(level, fieldToWrite);
  }

  //! Dumps power spectrum generated from the field and the theory at a given level in a .ps file
  /*!
  \param level - level of multi-level context to dump
  \param species - the type of particle (in case of multiple transfer functions)
  */
  virtual void dumpPS(size_t level, particle::species species) {
    //int nField = static_cast<size_t>(species);
    //checkLevelExists(level, nField);

    auto &field = getOutputFieldForSpecies(species).getFieldForLevel(level);
    field.toFourier();
    std::string filename;
    if (species == particle::species::baryon) {
      filename = (getOutputPath() + "_" + ((char) (level + '0')) + "_baryons.ps");
    } else {
      filename = (getOutputPath() + "_" + ((char) (level + '0')) + ".ps");
    }

    if(!useBaryonTransferFunction)
      species = particle::species::all;

    cosmology::dumpPowerSpectrum(field,
                                 *multiLevelContext.getCovariance(level, species),
                                 filename.c_str());
  }

  //! For backwards compatibility. Dumps dark matter power spectrum on the requested level.
  virtual void dumpPS(size_t level) {
    this->dumpPS(level, particle::species::dm);
  }

  //! For backwards compatibility. Dumps dark matter power spectrum on level 0.
  virtual void dumpPS() {
    this->dumpPS(0, particle::species::dm);
  }

  //! Dumps mask information to numpy grid files
  virtual void dumpMask() {
    // this is ugly but it makes sure I can dump virtual grids if there are any.
    multilevelgrid::MultiLevelGrid<GridDataType> newcontext;
    if (this->centerOnTargetRegion) {
      this->multiLevelContext.copyContextWithCenteredIntermediate(newcontext, Coordinate<T>(x0, y0, z0), 2,
                                                                  subsample, supersample);
    } else {
      this->multiLevelContext.copyContextWithCenteredIntermediate(newcontext, this->getBoxCentre(), 2,
                                                                  subsample, supersample);
    }

    auto dumpingMask = multilevelgrid::GraficMask<GridDataType, T>(&newcontext, this->zoomParticleArray);
    dumpingMask.calculateMask();


    auto maskfield = dumpingMask.convertToField();
    for (size_t level = 0; level < newcontext.getNumLevels(); level++) {
      dumpGridData(level, maskfield->getFieldForLevel(level), "mask");
    }
  }


  //! Initialises the particle generator for a given species, connecting it to one of the output fields
  /*!
  * \param species - species of particle
  */
  virtual void initialiseParticleGenerator(particle::species species) {
    auto & outputField = getOutputFieldForSpecies(species);

    if(outputField.getTransferType()!=species) {
      // This species (probably baryons) actually just uses the output field for a different particle species
      // (probably DM).
      //
      // We don't want multiple particle generators based on the same output field -- that would be very wasteful!
      //      // So, just take a copy of the particle generator pointer.
      ensureParticleGeneratorInitialised(outputField.getTransferType());
      pParticleGenerator[species] = pParticleGenerator[outputField.getTransferType()];
    } else {

      initialiseParticleGeneratorUsingField(species, outputField);

    }
  }

  void emitHigherOrderZoomEdgeWarning(int borderSafety) const {
    logging::entry(logging::level::warning)
      << "WARNING: Opening a zoom where flagged particles are within " << borderSafety
      << " coarse cells of the zoom edge, inside the higher-order LPT edge zone "
      << "(~20-30% error in Psi_2 and Psi_3 within 1-2 coarse cells, falling to ~4% for 2LPT and ~8% for 3LPT beyond 3 coarse cells; "
      << "keep at least 4 coarse cells between flagged particles and the zoom edge)." << std::endl;
  }

  //! Ensures every zoom level is checked against the 4-coarse-cell higher-order LPT edge zone, even if lpt_order >= 2 was set after zoom_grid
  void checkHigherOrderZoomEdgeSafety() {
    if (cosmology.lptOrder < 2) return;
    const size_t nLevels = multiLevelContext.getNumLevels();
    if (nLevels < 2) return;
    if (zoomLevelHigherOrderEdgeChecked.size() < nLevels) {
      zoomLevelHigherOrderEdgeChecked.resize(nLevels, false);
    }
    const int borderSafety = 4;
    for (size_t level = 1; level < nLevels; ++level) {
      if (zoomLevelHigherOrderEdgeChecked[level]) continue;
      zoomLevelHigherOrderEdgeChecked[level] = true;
      if (level - 1 >= zoomParticleArray.size() || zoomParticleArray[level - 1].empty()) continue;

      const grids::Grid<T> &actualGridAbove = multiLevelContext.getGridForLevel(level - 1);
      const grids::Grid<T> &outputGridAbove = multiLevelContext.getOutputGridForLevel(level - 1);
      const grids::Grid<T> &fineGrid = multiLevelContext.getGridForLevel(level);

      Window<int> actualWindowAbove = actualGridAbove.getWindow().convertPointToCell(actualGridAbove.cellSize);
      Window<int> outputWindowAbove = outputGridAbove.getWindow().convertPointToCell(actualGridAbove.cellSize);
      Window<int> zoomWindow = fineGrid.getWindow().convertPointToCell(actualGridAbove.cellSize);
      zoomWindow -= actualWindowAbove.getLowerCornerInclusive();

      auto offsetBetweenOutputAndActualWindow =
        actualWindowAbove.getLowerCornerInclusive() - outputWindowAbove.getLowerCornerInclusive();
      for (auto cell_id : zoomParticleArray[level - 1]) {
        auto coordinateOfCell = outputGridAbove.getCoordinateFromIndex(cell_id) - offsetBetweenOutputAndActualWindow;
        if (!zoomWindow.containsWithBorderSafety(coordinateOfCell, borderSafety)) {
          emitHigherOrderZoomEdgeWarning(borderSafety);
          break;
        }
      }
    }
  }

  virtual void initialiseParticleGeneratorUsingField(particle::species species, fields::OutputField<GridDataType> & field) {
    using OffsetGeneratorType = particle::OffsetMultiLevelParticleGenerator<GridDataType>;

    if (cosmology.lptOrder <= 1) {
      using GridLevelGeneratorType = particle::ZeldovichParticleGenerator<GridDataType>;
      pParticleGenerator[species] = std::make_shared<
        particle::MultiLevelParticleGenerator<GridDataType, GridLevelGeneratorType>>(field, cosmology, epsNorm);
    } else {
      using GridLevelGeneratorType = particle::LPTParticleGenerator<GridDataType>;
      pParticleGenerator[species] = std::make_shared<
        particle::MultiLevelParticleGenerator<GridDataType, GridLevelGeneratorType>>(
          field, cosmology, epsNorm, pSharedHigherOrderLPT);
    }

    if (matterVelocityCorrectionField) {
      if (!matterVelocityCorrectionGenerator) {
        const bool wasCombined = multiLevelContext.getLevelsAreCombined();
        matterVelocityCorrectionGenerator = std::make_shared<
          particle::MultiLevelParticleGenerator<GridDataType, particle::ZeldovichParticleGenerator<GridDataType>>>(
          *matterVelocityCorrectionField, cosmology, epsNorm);
        multiLevelContext.setLevelsAreCombined(wasCombined);
      }
      pParticleGenerator[species] = std::make_shared<
        particle::VelocityCorrectionMultiLevelParticleGenerator<GridDataType>>(
        pParticleGenerator[species], matterVelocityCorrectionGenerator);
    }

    Coordinate<GridDataType> posOffset;

    if (this->centerOnTargetRegion) {
      posOffset = {-x0, -y0, -z0};
      posOffset += getBoxCentre();
      posOffset = getOutputGrid(0)->wrapPoint(posOffset);
    }

    Coordinate<GridDataType> effectiveVelOffset = velOffset;

    if (cosmology.lptOrder >= 2 && cosmology.lptFixVelocity &&
        !modificationManager.getAppliedVelocityTargets().empty()) {
      const auto &finestGrid = multiLevelContext.getGridForLevel(multiLevelContext.getNumLevels() - 1);
      auto eval = pParticleGenerator[species]->makeParticleEvaluatorForGrid(finestGrid);
      for (const auto &vt : modificationManager.getAppliedVelocityTargets()) {
        if (vt.flaggedCells.empty()) continue;
        T sumV = T(0);
        for (size_t id : vt.flaggedCells) {
          auto p = eval->getParticleNoOffset(id);
          sumV += tools::datatypes::real_part_if_complex(p.vel[vt.direction]) +
                  tools::datatypes::real_part_if_complex(velOffset[vt.direction]);
        }
        T actualMean = sumV / static_cast<T>(vt.flaggedCells.size());
        T shift = vt.target - actualMean;
        const char axisChar = (vt.direction == 0) ? 'x' : ((vt.direction == 1) ? 'y' : 'z');
        logging::entry() << "  LPT bulk-velocity correction (v" << axisChar
                         << ", using particle-mean velocity over flagged cells): target = " << vt.target
                         << ", uncorrected particle mean = " << actualMean
                         << ", applying uniform shift = " << shift << endl;
        effectiveVelOffset[vt.direction] += static_cast<GridDataType>(shift);
      }
    }

    const Coordinate<GridDataType> zeroCoord;

    if (posOffset != zeroCoord || effectiveVelOffset != zeroCoord) {
      pParticleGenerator[species] = std::make_shared<OffsetGeneratorType>(pParticleGenerator[species], posOffset,
                                                                          effectiveVelOffset);
    }
  }

  virtual void ensureParticleGeneratorInitialised(particle::species species) {
    if (pParticleGenerator.count(species)==0) {
      initialiseParticleGenerator(species);
    }
  }

  fields::OutputField<GridDataType> & getOutputFieldForSpecies(particle::species species) {
    if(!useBaryonTransferFunction)
      species = particle::species::all;

    for(auto outputField : this->outputFields) {
      if(outputField->getTransferType()==species)
        return *outputField;
    }
    throw(std::out_of_range("Cannot find an output field for species"));
  }


  //! Initialises the particle generators for all species, if not already done
  virtual void ensureParticleGeneratorInitialised() {
    assert(outputFields.size()>0);
    if (cosmology.lptOrder >= 2) {
      checkHigherOrderZoomEdgeSafety();
    }

    if (useBaryonTransferFunction && cosmology.lptOrder >= 2 &&
        (pParticleGenerator.count(particle::dm) == 0 || pParticleGenerator.count(particle::baryon) == 0)) {
      if (!pTotalMatterFieldForLPT) {
        pTotalMatterFieldForLPT = std::make_shared<fields::OutputField<GridDataType>>(*outputFields[0]);
        pTotalMatterFieldForLPT->applyTransferRatio(outputFields[0]->getTransferType(), particle::species::all);
      }
      pSharedHigherOrderLPT = particle::computeHigherOrderLPTFields<GridDataType, T>(
        *pTotalMatterFieldForLPT, cosmology, /*combineInputOverdensity=*/false, /*logHeader=*/true);
      pTotalMatterFieldForLPT.reset();
    }

    ensureParticleGeneratorInitialised(particle::dm);

    if (useBaryonTransferFunction && cosmology.lptOrder <= 1 &&
        multiLevelContext.getNumLevels() >= 2 && pParticleGenerator.count(particle::baryon) == 0) {
      // Ensure 1LPT baryon zoom generator also receives real multi-level filters before marking context combined
      multiLevelContext.setLevelsAreCombined(false);
      ensureParticleGeneratorInitialised(particle::baryon);
      multiLevelContext.setLevelsAreCombined(true);
    } else {
      // If there is an appropriate field available, we use it for baryon output. If not, the baryon particle generator
      // will just point back to the DM particle generator.
      ensureParticleGeneratorInitialised(particle::baryon);
    }

    if (useBaryonTransferFunction && cosmology.lptOrder >= 2) {
      if (multiLevelContext.getNumLevels() >= 2) {
        multiLevelContext.setLevelsAreCombined(true);
      }
      pSharedHigherOrderLPT.reset();
    }

    if(!useBaryonTransferFunction)
      assert(pParticleGenerator[particle::baryon]==pParticleGenerator[particle::dm]);

    // Baryon-CDM relative modes, combined across levels in the same way as the matter field
    if (relativeDensityField && !relativeDensity)
      relativeDensity = std::make_shared<particle::CombinedScalarField<GridDataType>>(*relativeDensityField);
    if (relativeDensityConstantField && !relativeDensityConstant)
      relativeDensityConstant =
        std::make_shared<particle::CombinedScalarField<GridDataType>>(*relativeDensityConstantField);
    if (gasTemperatureField && !gasTemperature)
      gasTemperature = std::make_shared<particle::CombinedScalarField<GridDataType>>(*gasTemperatureField);
    if (relativeVelocityField && !relativeVelocityGenerator)
      relativeVelocityGenerator = std::make_shared<
        particle::MultiLevelParticleGenerator<GridDataType, particle::ZeldovichParticleGenerator<GridDataType>>>(
        *relativeVelocityField, cosmology, epsNorm);
  }

  //! Generators handed to the particle-format writers. With relative modes on, gas and gas-paired CDM particles get
  //! m(1 + C delta_bc) and v + C v_bc (C = f_c for gas, -f_b for CDM); total-matter particles are unchanged.
  particle::SpeciesToGeneratorMap<GridDataType> getParticleGeneratorsForOutput() {
    if (!relativeDensity)
      return pParticleGenerator;
    using WrapperType = particle::RelativeModeMultiLevelParticleGenerator<GridDataType>;
    const T fBaryon = cosmology.OmegaBaryons0 / cosmology.OmegaM0;
    const Coordinate<T> bulkVelInternal = coherentStreamingVelocityKms * T(1.0 / std::sqrt(cosmology.scalefactor));
    auto generators = pParticleGenerator;
    generators[particle::dm] = std::make_shared<WrapperType>(pParticleGenerator[particle::dm], relativeDensity,
                                                             relativeVelocityGenerator, fBaryon, false,
                                                             nullptr, bulkVelInternal);
    generators[particle::baryon] = std::make_shared<WrapperType>(pParticleGenerator[particle::baryon], relativeDensity,
                                                                 relativeVelocityGenerator, fBaryon, true,
                                                                 gasTemperature, bulkVelInternal);
    return generators;
  }

  //! Runs commands of a given parameter file to set up the input mapper
  void setInputMapper(std::string fname) {
    if (multiLevelContext.getNumLevels() == 0)
      throw std::runtime_error("Mapper relative command cannot be used before a basegrid has been initialised.");

    logging::entry() << std::endl;
    logging::entry() << "+ Input mapper: computing geometry from " << fname << std::endl;
    dummyic::DummyICGenerator<GridDataType> dummyICGenerator(this);
    {
      logging::IndentWhileInScope temporaryIndent;
      logging::entry() << std::endl;
      runInterpreter<ICGenerator<GridDataType>>(dummyICGenerator, fname);
    }
    pInputMapper = dummyICGenerator.pMapper;
    pInputMultiLevelContext = std::make_shared<multilevelgrid::MultiLevelGrid<GridDataType>>
      (dummyICGenerator.multiLevelContext);
    logging::entry() << std::endl;
#ifdef DEBUG_INFO
    logging::entry() << std::endl;
    logging::entry() << "Input mapper retrieved:" << std::endl;
    logging::entry() << *pInputMapper;
    logging::entry() << std::endl;
#endif
  }

  //! Removes any input mapper that has been set up.
  void clearInputMapper() {
    pInputMapper.reset();
    pInputMultiLevelContext.reset();
  }

  /*! \brief Get the grid on which the output is defined for a particular level.
   *
   * This may differ from the grid on which the fields are defined either because there is an offset or
   * there are differences in the resolution between the output and the literal fields.
   */
  std::shared_ptr<grids::Grid<T>> getOutputGrid(int level = 0) {
    return multiLevelContext.getOutputGridForLevel(level).shared_from_this();
  }

  //!\brief Reconstructs the particle mapper after changes have been made.
  /*!
  * For example - if baryons have been added in, a gas mapper needs to be added, and if the output format has been set or
  * changed, this needs to be accounted for. It should be called whenever such a change has been made.
  */
  void updateParticleMapper() {
    // TODO: This routine contains too much format-dependent logic and should be refactored so that the knowledge
    // resides somewhere in the io namespace



    size_t nLevels = multiLevelContext.getNumLevels();

    if (nLevels == 0)
      return;

    if (outputFormat == io::OutputFormat::grafic) {
      // Grafic format just writes out the grids in turn. Grafic mapper only center when writing grids.
      // All internal calculations are done with center kept constant at boxsize/2.
      pMapper = std::make_shared<particle::mapper::GraficMapper<GridDataType>>(multiLevelContext,
                                                                               Coordinate<T>(x0, y0, z0),
                                                                               subsample, supersample);
      return;
    }

    // make a basic mapper for the coarsest grid
    auto baseLevelMapper = std::shared_ptr<particle::mapper::OneLevelParticleMapper<GridDataType>>(
      new particle::mapper::OneLevelParticleMapper<GridDataType>(
        getOutputGrid(0)
      ));

    baseLevelMapper->setGadgetParticleType(this->gadgetTypesForLevels[0]);

    pMapper = baseLevelMapper;


    if (nLevels >= 2) {

      for (size_t level = 1; level < nLevels; level++) {

        auto pOutputGridThisLevel = getOutputGrid(level);

        auto pFine = std::shared_ptr<particle::mapper::OneLevelParticleMapper<GridDataType>>(
          new particle::mapper::OneLevelParticleMapper<GridDataType>(pOutputGridThisLevel));

        pFine->setGadgetParticleType(this->gadgetTypesForLevels[level]);

        pMapper = std::shared_ptr<particle::mapper::ParticleMapper<GridDataType>>(
          new particle::mapper::TwoLevelParticleMapper<GridDataType>(pMapper, pFine, zoomParticleArray[level - 1]));
      }
    }

    if (flaggedParticlesHaveDifferentGadgetType) {
      auto pFlagged = std::shared_ptr<particle::mapper::OneLevelParticleMapper<GridDataType>>(
        new particle::mapper::OneLevelParticleMapper<GridDataType>(getOutputGrid(nLevels - 1)));

      pFlagged->setGadgetParticleType(flaggedGadgetParticleType);

      vector<size_t> flaggedCells;
      pMapper->getFinestGrid()->getFlaggedCells(flaggedCells);
      pMapper = std::shared_ptr<particle::mapper::ParticleMapper<GridDataType>>(
        new particle::mapper::TwoLevelParticleMapper<GridDataType>(pMapper, pFlagged, flaggedCells));
    }

    decltype(pMapper) gasMapper, dmMapper;

    if (cosmology.OmegaBaryons0 > 0) {
      decltype(multiLevelContext.getAllGrids()) gridsToAddBaryonsTo;

      if (this->baryonsOnAllLevels)
        gridsToAddBaryonsTo = multiLevelContext.getAllGrids();
      else
        gridsToAddBaryonsTo = {multiLevelContext.getGridForLevel(nLevels - 1).shared_from_this()};
      // Default - only add gas on the finest level

      std::tie(gasMapper, dmMapper) = pMapper->splitMass(cosmology.OmegaBaryons0 / (cosmology.OmegaM0),
                                                         gridsToAddBaryonsTo);

      gasMapper = superOrSubSample(gasMapper, supersampleGas, 1);
      dmMapper = superOrSubSample(dmMapper, supersample, subsample);

      bool gasFirst = outputFormat == io::OutputFormat::tipsy;

      // graft the gas particles onto the start (or end) of the map
      if (gasFirst)
        pMapper = std::make_shared<particle::mapper::AddGasMapper<GridDataType>>(
          gasMapper, dmMapper, true);
      else
        pMapper = std::make_shared<particle::mapper::AddGasMapper<GridDataType>>(
          dmMapper, gasMapper, false);

    } else {
      pMapper = superOrSubSample(pMapper, supersample, subsample);
    }

    if (autopad > 0) {
      pMapper = pMapper->insertIntermediateResolutionPadding(2, autopad);
    }

  }

  auto superOrSubSample(decltype(pMapper) pForSubmap, int supersample, int subsample) {
    if (supersample > 1)
      pForSubmap = pForSubmap->superOrSubSample(supersample,
                                                {multiLevelContext.getGridForLevel(
                                                  multiLevelContext.getNumLevels() - 1).shared_from_this()}, true);

    if (subsample > 1)
      pForSubmap = pForSubmap->superOrSubSample(subsample, {multiLevelContext.getGridForLevel(0).shared_from_this()},
                                                false);

    return pForSubmap;
  }

  //! \brief Clear flags on all cells on all grids
  void clearCellFlags() {
    pMapper->unflagAllParticles();

    if (pInputMapper != nullptr)
      pInputMapper->unflagAllParticles();

  }

  //! \brief Flag cells which correspond to the particle IDs given
  /*!
    If an input mapper has been specified, then we map the flags specified relative to that setup
    into flags specified in the current setup. This allows for flags defined in one simulation setup
    to be interpreted in another setup.
  */
  void flagCellsCorrespondingToParticles(const std::vector<size_t> & flaggedParticles) {
    if (pInputMapper != nullptr) {
      pInputMapper->flagParticles(flaggedParticles);
      pInputMapper->extendParticleListToUnreferencedGrids(multiLevelContext);
      pMapper->extendParticleListToUnreferencedGrids(*pInputMultiLevelContext);
    } else {
      pMapper->flagParticles(flaggedParticles);
    }
  }

  //! \brief Flag cells which are not explicitly referenced in the current mapper, but which are refinements of currently flagged cells
  void propagateFlagsToRefinedCells(multilevelgrid::MultiLevelGrid<GridDataType> & otherContext) {
    pMapper->extendParticleListToUnreferencedGrids(otherContext);
  }

  //! \brief Get the multi-level-grid context for this IC generator
  multilevelgrid::MultiLevelGrid<GridDataType> & getMultiLevelContext() {
    return multiLevelContext;
  }

  //! \brief Set the number of neighbours to use for smoothing
  /*!
    Note that this is only used for output smoothing length estimates, not by any calculations within
    genetIC itself.
  */
  void setNumNeighbours(unsigned int n) {
    // density of particles is 1, so we want (4 pi smoothMultiple^3/3) = n
    cosmology.smoothNorm = pow(3.0 * n / (4.0 * M_PI), 1.0 / 3.0);
  }


  //! Outputs the ICs in the defined format, creating appropriate particle generators if required
  virtual void write() {
    using namespace io;

    initialiseRandomComponentIfUninitialised();
    applyPowerSpec();
    ensureParticleGeneratorInitialised();

    logging::entry() << "Writing output; number dm particles=" << pMapper->size_dm()
         << ", number gas particles=" << pMapper->size_gas() << endl;
#ifdef DEBUG_INFO
    logging::entry() << (*pMapper);
#endif

    T boxlen = multiLevelContext.getGridForLevel(0).periodicDomainSize;
    Coordinate<T> centre;
    auto outputGenerators = getParticleGeneratorsForOutput();

    // Supersampled levels interpolate the coarser fields at every particle; the cache saves rebuilding the
    // interpolation stencil for neighbouring particles
    fields::cache::enableInterpolationCaches<GridDataType>();

    switch (outputFormat) {
      case OutputFormat::gadget2:
      case OutputFormat::gadget3:
        gadget::save<float>(getOutputPath() + ".gadget", boxlen, *pMapper,
                            outputGenerators,
                            cosmology, static_cast<int>(outputFormat),
                            nGadgetFiles);
        break;
      case OutputFormat::gadgethdf:
        gadgethdf::save<float>(getOutputPath(), boxlen, *pMapper, outputGenerators, cosmology,
                               nGadgetFiles);
        break;
      case OutputFormat::swift:
        swift::save<float>(getOutputPath(), boxlen, *pMapper, outputGenerators, cosmology,
                               nGadgetFiles);
        break;

      case OutputFormat::tipsy:
        tipsy::save(getOutputPath() + ".tipsy", boxlen, outputGenerators,
                    pMapper, cosmology);
        break;
      case OutputFormat::grafic:
        centre = this->getBoxCentre();

        if (this->centerOnTargetRegion) {
          // Unlike particle formats, for grafic we need to move the fields *on the grid* rather than just
          // at the point of particle generation.
          centre = Coordinate<T>(x0, y0, z0);
        }

        grafic::save(getOutputPath() + ".grafic",
                     pParticleGenerator, multiLevelContext, cosmology,
                     relativeDensity, relativeVelocityGenerator,
                     io::grafic::RelativeModeGasOptions<GridDataType>{graficUseSPT, relativeModesMonofonicLegacy,
                                                                      relativeDensityConstant},
                     pvarValue, centre,
                     subsample, supersample, zoomParticleArray, outputFields,
                     gasTemperature, coherentStreamingVelocityKms);
        break;
      default:
        throw std::runtime_error("Unknown output format");
    }

    fields::cache::disableInterpolationCaches<GridDataType>();

    logging::entry() << "Finished writing initial conditions" << endl;

  }

  //! Initialise random components for all the fields.
  virtual void initialiseAllRandomComponents() {
    if (haveInitialisedRandomComponent)
      throw (std::runtime_error("Trying to re-draw the random field after it was already initialised"));


    // Draw the white noise field (writes to outputFields[0])
    randomFieldGenerator->draw();

    // Enforce exact unit variance if requested
    if(exactPowerSpectrum)
      outputFields[0]->enforceUnitVariance();

    // Make copies of the field ready for additional transfer functions (such as baryons)
    for (size_t i = 1; i < outputFields.size(); i++) {
      outputFields[i]->copyData(*(outputFields[0]));
    }

    haveInitialisedRandomComponent = true;
  }


protected:

  //! Returns the level of the highest resolution grid with particles currently flagged.
  size_t deepestLevelWithParticlesSelected() {
    return multiLevelContext.deepestLevelwithFlaggedCells();
  }

  //! Returns the number of levels in the current multi-level context.
  size_t deepestLevel() {
    return multiLevelContext.getNumLevels();
  }

  //! Gets the difference between the arguments, wrapped using the periodicity scale.
  T get_wrapped_delta(T x0, T x1) {
    return multiLevelContext.getGridForLevel(0).getWrappedOffset(x0, x1);
  }


  //! Outputs the centre of the currently flagged region
  void getCentre() {
    x0 = 0;
    y0 = 0;
    z0 = 0;

    size_t level = deepestLevelWithParticlesSelected();
    Coordinate<T> centre = this->multiLevelContext.getGridForLevel(level).getFlaggedCellsCentre();
    x0 = centre.x;
    y0 = centre.y;
    z0 = centre.z;
    logging::entry() << "Centre of region is " << setprecision(12) << x0 << " " << y0 << " " << z0 << endl;
  }


  //! Loads flagged particles from a file, erases and duplicates, and then flags these particles.
  /*!
  * Note that this function does not erase existing flags - for that purpose, loadParticleIdFile should
  * be called instead.
  */
  void appendParticleIdFile(std::string filename) {
#ifdef DEBUG_INFO
    logging::entry() << "Loading " << filename << endl;
#endif
    std::vector<size_t> flaggedParticles;
    io::getBuffer(flaggedParticles, filename);
    tools::sortAndEraseDuplicate(flaggedParticles);

    flagCellsCorrespondingToParticles(flaggedParticles);
#ifdef DEBUG_INFO
    logging::entry() << "  -> total number of particle IDs loaded is " << flaggedParticles.size() << endl;
    flaggedParticles.clear();
    pMapper->getFlaggedParticles(flaggedParticles);
    logging::entry() << "     total number of accessible cells flagged is " << flaggedParticles.size() << endl;
#endif
  }

  //! Clears the currently flagged particles and then loads new flags from a file.
  void loadParticleIdFile(std::string filename) {
    clearCellFlags();
    appendParticleIdFile(filename);
  }


public:
  //! Load from a file new flagged particles
  void loadID(string fname) {
    loadParticleIdFile(fname);
    getCentre();
  }

  //! Append from a file new flagged particles
  void appendID(string fname) {
    appendParticleIdFile(fname);
    getCentre();
  }

  //! Output to a file the currently flagged particles
  virtual void dumpID(string fname) {
    std::vector<size_t> results;
#ifdef DEBUG_INFO
    logging::entry() << "dumpID using current mapper" << endl;
    logging::entry() << (*pMapper);
#endif
    pMapper->getFlaggedParticles(results);
    io::dumpBuffer(results, fname);
  }

  //! Defines the currently interesting coordinates using a particle ID
  void centreParticle(long id) {
    std::tie(x0, y0, z0) = multiLevelContext.getGridForLevel(0).getCentroidFromIndex(id);
  }

  //! Flag the nearest cell to the coordinates currently pointed at
  void selectNearest() {
    auto &grid = multiLevelContext.getGridForLevel(deepestLevel() - 1);
    pMapper->unflagAllParticles();
    size_t id = grid.getIndexFromPoint(Coordinate<T>(x0, y0, z0));
#ifdef DEBUG_INFO
    logging::entry() << "selectNearest " << x0 << " " << y0 << " " << z0 << " " << id << " " << endl;
#endif
    grid.flagCells({id});
  }

  //! Selects particles to flag according to a specified function of their co-ordinate.
  void select(std::function<bool(T, T, T)> inclusionFunction) {
    T delta_x, delta_y, delta_z;
    T xp, yp, zp;

    // unflag all grids first. This can't be in the loop below in case there are subtle
    // relationships between grids (in particular the ResolutionMatchingGrid which actually
    // points to two levels simultaneously).
    for (size_t level = 0; level < multiLevelContext.getNumLevels(); ++level) {
      getOutputGrid(level)->unflagAllCells();
    }

    for (size_t level = 0; level < multiLevelContext.getNumLevels(); ++level) {
      std::vector<size_t> particleArray;
      auto grid = getOutputGrid(level);
      size_t N = grid->size3;
      for (size_t i = 0; i < N; i++) {
        std::tie(xp, yp, zp) = grid->getCentroidFromIndex(i);
        delta_x = get_wrapped_delta(xp, x0);
        delta_y = get_wrapped_delta(yp, y0);
        delta_z = get_wrapped_delta(zp, z0);
        if (inclusionFunction(delta_x, delta_y, delta_z))
          particleArray.push_back(i);
      }
      grid->flagCells(particleArray);

    }
  }

  //! Flag all cells contained in the sphere centered at the coordinates currently pointed at
  /*!
   * \param radius in Mpc/h
   * */
  void selectSphere(float radius) {
    T r2 = radius * radius;
    select([r2](T delta_x, T delta_y, T delta_z) -> bool {
      T r2_i = delta_x * delta_x + delta_y * delta_y + delta_z * delta_z;
      return r2_i < r2;
    });

  }

  //! Flag all cells contained in the ellipsoid centered at the coordinates currently pointed at
  /*!
   * \param a, b, c in Mpc/h. Semi-axes in directions x, y and z.
   * */
  void selectEllipse(float a, float b, float c) {
    T a2, b2, c2;
    a2 = a * a;
    b2 = b * b;
    c2 = c * c;
    select([a2, b2, c2](T delta_x, T delta_y, T delta_z) -> bool {
      T r2_i = delta_x * delta_x / a2 + delta_y * delta_y / b2 + delta_z * delta_z / c2;
      return r2_i < 1.;
    });

  } 

  //! Flag all cells contained in the cube centered at the coordinates currently pointed at
  /*!
   * \param side in Mpc/h
   * */
  void selectCube(float side) {
    T side_by_2 = side / 2;
    select([side_by_2](T delta_x, T delta_y, T delta_z) -> bool {
      return abs(delta_x) < side_by_2 && abs(delta_y) < side_by_2 && abs(delta_z) < side_by_2;
    });
  }

  //! Expand the current flagged region by the specified number of cells
  void expandFlaggedRegion(size_t nCells) {
    if (multiLevelContext.getNumLevels() < 1) {
      throw std::runtime_error("No grid has yet been initialised");
    }
    logging::entry() << "Expand flagged region by " << nCells << " cells" << std::endl;
    for (size_t level = 0; level < multiLevelContext.getNumLevels(); ++level) {
      grids::Grid<T> &thisGrid = multiLevelContext.getGridForLevel(level);
      size_t initial_length = thisGrid.numFlaggedCells();
      thisGrid.expandFlaggedRegion(nCells);
      logging::entry() << "  - level " << level << " increased number of flagged cells by "
                << thisGrid.numFlaggedCells() - initial_length
                << " (now " << thisGrid.numFlaggedCells() << ")" << std::endl;
    }

  }

  //! On simulations with more than one zoom level, adapt the upper level zooms to fit snuggly around the lower levels
  /*! The actual position of the zoom box is never moved; this routine just re-selects the zoom cells
   *
   * \param nPadCells - the number of cells padding to incorporate
   */
  void adaptMask(size_t nPadCells) {
    if (multiLevelContext.getNumLevels() < 3) {
      throw std::runtime_error("Adapting the mask requires there to be more than one zoom level");
    }
    assert(this->zoomParticleArray.size() == multiLevelContext.getNumLevels() - 1);
    for (size_t level = multiLevelContext.getNumLevels() - 2; level > 0; --level) {
      auto &sourceArray = this->zoomParticleArray[level];
      auto thisLevelGrid = multiLevelContext.getOutputGridForLevel(level).withIndependentFlags();
      auto aboveLevelGrid = multiLevelContext.getOutputGridForLevel(level - 1).withIndependentFlags();

      // Create a minimal mask on the level above, consisting of all parent cells of the zoom cells on this level
      thisLevelGrid->unflagAllCells();
      thisLevelGrid->flagCells(sourceArray);
      auto proxyGrid = thisLevelGrid->makeProxyGridToMatch(*aboveLevelGrid);

      std::vector<size_t> zoomParticleArrayLevelAbove;
      proxyGrid->getFlaggedCells(zoomParticleArrayLevelAbove);

      // zoomParticleArrayLevelAbove now has the minimal mask.
      // Expand the minimal mask by nPadCells in each direction
      aboveLevelGrid->unflagAllCells();
      aboveLevelGrid->flagCells(zoomParticleArrayLevelAbove);
      aboveLevelGrid->expandFlaggedRegion(nPadCells);
      zoomParticleArrayLevelAbove.clear();
      aboveLevelGrid->getFlaggedCells(zoomParticleArrayLevelAbove);
      this->zoomParticleArray[level - 1] = zoomParticleArrayLevelAbove;
    }
    zoomLevelHigherOrderEdgeChecked.clear();
    updateParticleMapper();
  }

  //! Define cell currently pointed at by coordinates
  void setCentre(T xin, T yin, T zin) {
    x0 = xin;
    y0 = yin;
    z0 = zin;
  }

  //! Returns the coordinate of the centre of the lowest resolution grid
  Coordinate<T> getBoxCentre() {
    T boxsize = multiLevelContext.getGridForLevel(0).thisGridSize;
    return Coordinate<T>(boxsize / 2, boxsize / 2, boxsize / 2);
  }

  //! Calculates and prints chi^2 for the underlying field
  virtual void getFieldChi2() {
    initialiseRandomComponentIfUninitialised();
    T val = this->outputFields[0]->getChi2();
    size_t dof = this->multiLevelContext.getNumDof();
    logging::entry() << "Calculated chi^2 = " << std::setprecision(10) << val << " (dof = " << dof << ")" << std::endl;
  }

protected:
  static std::string canonicalModificationName(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
  }

  void upsertCachedCovector(const std::string &cname,
                            const std::vector<size_t> &flagged,
                            T fscale,
                            bool isQuad,
                            T val) {
    for (auto &entry : cachedPostDoneCovectors) {
      if (entry.canonicalName == cname && entry.isQuadratic == isQuad &&
          entry.flaggedCells == flagged && (!isQuad || entry.filterScale == fscale)) {
        entry.value = val;
        return;
      }
    }
    cachedPostDoneCovectors.push_back({cname, flagged, fscale, isQuad, val});
  }

  bool lookupCachedCovector(const std::string &cname,
                            const std::vector<size_t> &flagged,
                            T fscale,
                            bool isQuad,
                            T &outVal) const {
    for (const auto &entry : cachedPostDoneCovectors) {
      if (entry.canonicalName == cname && entry.isQuadratic == isQuad &&
          entry.flaggedCells == flagged && (!isQuad || entry.filterScale == fscale)) {
        outVal = entry.value;
        return true;
      }
    }
    return false;
  }

  //! Pre-evaluates and caches covector values of all applied linear modifications and any post-done calculate requests
  //! while outputFields[0] is still uncombined white noise (in done(), after applyModifications() and before write()).
  void cacheCovectorValuesBeforeWrite() {
    cachedPostDoneCovectors.clear();
    const bool streamingActive =
      finiteTemperatureEnabled && streamingPatchMode != cosmology::StreamingPatchMode::None;
    if ((cosmology.lptOrder <= 1 && !streamingActive) || multiLevelContext.getNumLevels() == 0) {
      return;
    }

    const auto &appliedLin = modificationManager.getAppliedLinearModifications();
    if (!appliedLin.empty()) {
      outputFields[0]->toFourier();
      for (const auto &alm : appliedLin) {
        T val = alm.modification->calculateCurrentValue(*outputFields[0]);
        upsertCachedCovector(alm.canonicalName, alm.modification->getFlaggedCellsFinestGrid(), T(-1), false, val);
      }
    }

    // Check whether the parameter file contains any `calculate` commands after `done`
    size_t doneLineIdx = parameterFileLines.size();
    bool hasPostDoneCalculate = false;
    for (size_t i = 0; i < parameterFileLines.size(); ++i) {
      std::istringstream iss(parameterFileLines[i]);
      std::string tok;
      if (!(iss >> tok) || tok[0] == '#' || tok[0] == '%') continue;
      tok = canonicalModificationName(tok);
      if (doneLineIdx == parameterFileLines.size()) {
        if (tok == "done") {
          doneLineIdx = i;
        }
      } else if (tok == "calculate") {
        hasPostDoneCalculate = true;
        break;
      }
    }

    if (!hasPostDoneCalculate) {
      return;
    }

    const size_t nLevels = multiLevelContext.getNumLevels();
    const T savedX0 = x0, savedY0 = y0, savedZ0 = z0;
    const T savedFilterScale = variance_filterscale;
    std::vector<std::vector<size_t>> savedFlags(nLevels);
    for (size_t lv = 0; lv < nLevels; ++lv) {
      getOutputGrid(static_cast<int>(lv))->getFlaggedCells(savedFlags[lv]);
    }

    auto stripInlineComment = [](std::string s) {
      for (size_t k = 0; k < s.size(); ++k) {
        if (s[k] == '#' || s[k] == '%') {
          return s.substr(0, k);
        }
      }
      return s;
    };

    for (size_t i = doneLineIdx + 1; i < parameterFileLines.size(); ++i) {
      std::istringstream iss(stripInlineComment(parameterFileLines[i]));
      std::string cmd;
      if (!(iss >> cmd)) continue;
      cmd = canonicalModificationName(cmd);

      if (cmd == "centre" || cmd == "center") {
        T cx, cy, cz;
        if (iss >> cx >> cy >> cz) setCentre(cx, cy, cz);
      } else if (cmd == "centre_on" || cmd == "center_on") {
        long pid;
        if (iss >> pid) centreParticle(pid);
      } else if (cmd == "select_sphere") {
        float r;
        if (iss >> r) selectSphere(r);
      } else if (cmd == "select_ellipse") {
        float a, b, c;
        if (iss >> a >> b >> c) selectEllipse(a, b, c);
      } else if (cmd == "select_cube") {
        float s;
        if (iss >> s) selectCube(s);
      } else if (cmd == "select_nearest") {
        selectNearest();
      } else if (cmd == "expand_flagged_region") {
        size_t nc;
        if (iss >> nc) {
          for (size_t lv = 0; lv < nLevels; ++lv) {
            multiLevelContext.getGridForLevel(lv).expandFlaggedRegion(nc);
          }
        }
      } else if (cmd == "id_file" || cmd == "idfile") {
        std::string fn;
        if (iss >> fn) {
          clearCellFlags();
          appendParticleIdFile(fn);
          size_t lv = deepestLevelWithParticlesSelected();
          Coordinate<T> c = multiLevelContext.getGridForLevel(lv).getFlaggedCellsCentre();
          x0 = c.x; y0 = c.y; z0 = c.z;
        }
      } else if (cmd == "merge_id_file" || cmd == "append_idfile") {
        std::string fn;
        if (iss >> fn) {
          appendParticleIdFile(fn);
          size_t lv = deepestLevelWithParticlesSelected();
          Coordinate<T> c = multiLevelContext.getGridForLevel(lv).getFlaggedCellsCentre();
          x0 = c.x; y0 = c.y; z0 = c.z;
        }
      } else if (cmd == "filtering_scale") {
        T fs;
        if (iss >> fs) variance_filterscale = fs;
      } else if (cmd == "calculate") {
        std::string reqName;
        if (iss >> reqName) {
          std::string cname = canonicalModificationName(reqName);
          bool isQuad = (cname == "variance");
          std::vector<size_t> curFlagged;
          if (!isQuad) {
            multiLevelContext.getGridForLevel(nLevels - 1).getFlaggedCells(curFlagged);
          }
          T dummyVal = T(0);
          if (!lookupCachedCovector(cname, curFlagged, isQuad ? variance_filterscale : T(-1), isQuad, dummyVal)) {
            T val = tools::datatypes::real_part_if_complex(
              modificationManager.calculateCurrentValueByName(reqName, variance_filterscale));
            upsertCachedCovector(cname, curFlagged, isQuad ? variance_filterscale : T(-1), isQuad, val);
          }
        }
      }
    }

    x0 = savedX0;
    y0 = savedY0;
    z0 = savedZ0;
    variance_filterscale = savedFilterScale;
    for (size_t lv = 0; lv < nLevels; ++lv) {
      auto g = getOutputGrid(static_cast<int>(lv));
      g->unflagAllCells();
      g->flagCells(savedFlags[lv]);
    }
  }

public:
  //! Calculate unmodified property for the dark matter field:
  virtual void calculate(std::string name) {
    initialiseRandomComponentIfUninitialised();

    if (cosmology.lptOrder <= 1) {
      if (doneHasCompleted && !cachedPostDoneCovectors.empty()) {
        const std::string cname = canonicalModificationName(name);
        const bool isQuad = (cname == "variance");
        std::vector<size_t> flagged;
        if (!isQuad && multiLevelContext.getNumLevels() > 0)
          multiLevelContext.getGridForLevel(multiLevelContext.getNumLevels() - 1).getFlaggedCells(flagged);
        T cachedVal = T(0);
        if (lookupCachedCovector(cname, flagged, isQuad ? this->variance_filterscale : T(-1), isQuad, cachedVal)) {
          logging::entry() << name << ": calculated value = " << cachedVal << endl;
          return;
        }
      }
      GridDataType val = modificationManager.calculateCurrentValueByName(name, this->variance_filterscale);
      logging::entry() << name << ": calculated value = " << val << endl;
      return;
    }

    const std::string cname = canonicalModificationName(name);
    const bool isQuad = (cname == "variance");
    int modDir = -1;
    bool isVelocityTarget = false;
    bool isAngMomTarget = false;
    if (cname == "vx") { modDir = 0; isVelocityTarget = true; }
    else if (cname == "vy") { modDir = 1; isVelocityTarget = true; }
    else if (cname == "vz") { modDir = 2; isVelocityTarget = true; }
    else if (cname == "lx") { modDir = 0; isAngMomTarget = true; }
    else if (cname == "ly") { modDir = 1; isAngMomTarget = true; }
    else if (cname == "lz") { modDir = 2; isAngMomTarget = true; }

    const auto &finestGrid = multiLevelContext.getGridForLevel(multiLevelContext.getNumLevels() - 1);
    std::vector<size_t> flagged;
    if (!isQuad) {
      finestGrid.getFlaggedCells(flagged);
      if (flagged.empty()) {
        throw std::runtime_error("Linear modifications use exclusively information from the highest resolution grid "
                                 "but no cells have been flagged on this grid.\n"
                                 "Change flagged cells selection to use linear modifications.");
      }
    }

    const bool wasCombined = multiLevelContext.getLevelsAreCombined();
    T linearCovectorVal = T(0);
    if (!doneHasCompleted && !wasCombined) {
      linearCovectorVal = tools::datatypes::real_part_if_complex(
        modificationManager.calculateCurrentValueByName(name, this->variance_filterscale));
    } else {
      if (!lookupCachedCovector(cname, flagged, isQuad ? this->variance_filterscale : T(-1), isQuad, linearCovectorVal)) {
        linearCovectorVal = tools::datatypes::real_part_if_complex(
          modificationManager.calculateCurrentValueByName(name, this->variance_filterscale));
      }
    }

    if (!isVelocityTarget && !isAngMomTarget) {
      logging::entry() << name << ": calculated value = " << linearCovectorVal << endl;
      return;
    }

    // Build or reuse particle generator to evaluate exact 1st-order (f1) and full higher-order LPT particle means
    std::shared_ptr<particle::AbstractMultiLevelParticleGenerator<GridDataType>> genToUse;
    std::shared_ptr<fields::OutputField<GridDataType>> tempOutputField;
    std::shared_ptr<particle::MultiLevelParticleGenerator<GridDataType, particle::LPTParticleGenerator<GridDataType>>> rawLPTGen;

    if (pParticleGenerator.count(particle::dm) > 0) {
      genToUse = pParticleGenerator[particle::dm];
    } else {
      tempOutputField = std::make_shared<fields::OutputField<GridDataType>>(*outputFields[0]);
      std::shared_ptr<particle::PrecomputedHigherOrderLPT<GridDataType, T>> tempSharedHO = nullptr;
      if (useBaryonTransferFunction) {
        auto tempAllField = std::make_shared<fields::OutputField<GridDataType>>(*outputFields[0]);
        if (tempAllField->getTransferType() == particle::species::whitenoise) {
          tempAllField->applyPowerSpectrumFor(particle::species::all);
        } else {
          tempAllField->applyTransferRatio(tempAllField->getTransferType(), particle::species::all);
        }
        tempSharedHO = particle::computeHigherOrderLPTFields<GridDataType, T>(
          *tempAllField, cosmology, /*combineInputOverdensity=*/false, /*logHeader=*/false);
        tempAllField.reset();
        if (tempOutputField->getTransferType() == particle::species::whitenoise) {
          tempOutputField->applyPowerSpectrumFor(particle::species::dm);
        }
      } else {
        if (tempOutputField->getTransferType() == particle::species::whitenoise) {
          tempOutputField->applyPowerSpectrumFor(particle::species::all);
        }
      }
      rawLPTGen = std::make_shared<
        particle::MultiLevelParticleGenerator<GridDataType, particle::LPTParticleGenerator<GridDataType>>>(
          *tempOutputField, cosmology, epsNorm, tempSharedHO);
      multiLevelContext.setLevelsAreCombined(wasCombined);
      genToUse = rawLPTGen;

      Coordinate<GridDataType> effectiveVelOffset = velOffset;
      const Coordinate<GridDataType> zeroCoord;
      if (effectiveVelOffset != zeroCoord) {
        genToUse = std::make_shared<particle::OffsetMultiLevelParticleGenerator<GridDataType>>(
          genToUse, zeroCoord, effectiveVelOffset);
      }
    }

    auto evalFull = genToUse->makeParticleEvaluatorForGrid(finestGrid);

    // Also build a direct LPTParticleEvaluator (without uniform offset) to read pure 1st-order (f1) component
    std::shared_ptr<particle::LPTParticleEvaluator<GridDataType, T>> evalLinLPT;
    if (rawLPTGen) {
      evalLinLPT = std::dynamic_pointer_cast<particle::LPTParticleEvaluator<GridDataType, T>>(
        rawLPTGen->makeParticleEvaluatorForGrid(finestGrid));
    } else {
      // Unwrap OffsetEvaluator if present by reconstructing directly from level-0..N generators
      std::vector<std::shared_ptr<fields::EvaluatorBase<GridDataType, T>>> fEvals;
      const size_t nGenFields = pParticleGenerator[particle::dm]->getGeneratorForLevel(0).getGeneratedFields().size();
      for (size_t fi = 0; fi < nGenFields; ++fi) {
        std::vector<std::shared_ptr<fields::Field<GridDataType>>> across;
        for (size_t lv = 0; lv < multiLevelContext.getNumLevels(); ++lv) {
          across.push_back(pParticleGenerator[particle::dm]->getGeneratorForLevel(lv).getGeneratedFields()[fi]);
        }
        auto mlf = std::make_shared<fields::MultiLevelField<GridDataType>>(multiLevelContext, across);
        fEvals.push_back(fields::makeEvaluator(*mlf, finestGrid));
      }
      const auto &gen0 = static_cast<const particle::LPTParticleGenerator<GridDataType, T> &>(
        pParticleGenerator[particle::dm]->getGeneratorForLevel(0));
      evalLinLPT = std::make_shared<particle::LPTParticleEvaluator<GridDataType, T>>(
        fEvals, gen0.lptOrder, finestGrid, cosmology, gen0.growth, epsNorm);
    }

    T fullVal = T(0);
    T linF1Val = T(0);
    const T invN = T(1) / static_cast<T>(flagged.size());

    if (isVelocityTarget) {
      for (size_t id : flagged) {
        auto pFull = evalFull->getParticleNoOffset(id);
        auto pLin = evalLinLPT->getLinearParticleNoOffset(id);
        fullVal += tools::datatypes::real_part_if_complex(pFull.vel[modDir]);
        linF1Val += tools::datatypes::real_part_if_complex(pLin.vel[modDir]) +
                    tools::datatypes::real_part_if_complex(velOffset[modDir]);
      }
      fullVal *= invN;
      linF1Val *= invN;
    } else {
      const Coordinate<T> qCenter = finestGrid.getCentreWrapped(flagged);
      const int d1 = (modDir + 1) % 3;
      const int d2 = (modDir + 2) % 3;
      for (size_t id : flagged) {
        const Coordinate<T> q = finestGrid.getCentroidFromIndex(id);
        // dq = q - qCenter (wrapped)
        const Coordinate<T> dq = finestGrid.getWrappedOffset(q, qCenter);
        auto pFull = evalFull->getParticleNoOffset(id);
        auto pLin = evalLinLPT->getLinearParticleNoOffset(id);
        const T vf1 = tools::datatypes::real_part_if_complex(pFull.vel[d1]);
        const T vf2 = tools::datatypes::real_part_if_complex(pFull.vel[d2]);
        const T vl1 = tools::datatypes::real_part_if_complex(pLin.vel[d1]) +
                      tools::datatypes::real_part_if_complex(velOffset[d1]);
        const T vl2 = tools::datatypes::real_part_if_complex(pLin.vel[d2]) +
                      tools::datatypes::real_part_if_complex(velOffset[d2]);
        fullVal += dq[d1] * vf2 - dq[d2] * vf1;
        linF1Val += dq[d1] * vl2 - dq[d2] * vl1;
      }
      fullVal *= invN;
      linF1Val *= invN;
    }

    logging::entry() << name << ": calculated value = " << linearCovectorVal << endl;
    logging::entry() << name << ": particle mean over flagged cells (" << cosmology.lptOrder
                     << "LPT, distinct from covector) = " << fullVal
                     << " (first-order = " << linF1Val
                     << ", higher-order shift = " << (fullVal - linF1Val) << ")" << endl;
  }

  //! Define a modification to be applied to the field
  /*!
   * \param name String with the name of the modification to be added.
   * @param type  Modification can be relative to existing value or absolute
   * @param target Absolute target or factor by which the existing will be multiplied
   */
  virtual void modify(string name, string type, float target) {
    initialiseRandomComponentIfUninitialised();
    // needed for relative modifications where a current value will be evaluated

    modificationManager.addModificationToList(name, type, target, this->initial_number_steps, this->precision,
                                              this->variance_filterscale);
  }

  //! Empty modification list
  void clearModifications() {
    modificationManager.clearModifications();
  }

  //! Apply the algorithm to produce the modified field
  virtual void applyModifications() {
    modificationManager.applyModifications(); // This handles propagating the modifications to the other fields too.
  }


  //! Apply the modifications, calculate the corresponding delta chi^2 and recombine low and high-ks between grids to write a particle output
  virtual void done() {

    //Should exit gracefully if no output format specified (will be checked later,
    //but since format variable is undefined if not specified, it might accidentally
    //produce something unpredictable):
    if (this->outputFormat == io::OutputFormat::unknown) {
      throw (std::runtime_error("No output format specified!"));
    }

    initialiseRandomComponentIfUninitialised();

    if (modificationManager.hasModifications())
      applyModifications();

    if (cosmology.lptOrder >= 2 ||
        (finiteTemperatureEnabled && streamingPatchMode != cosmology::StreamingPatchMode::None)) {
      cacheCovectorValuesBeforeWrite();
    }

    write();
    doneHasCompleted = true;
  }


  //! Reverses the sign of the field.
  virtual void reverse() {
    initialiseRandomComponentIfUninitialised();
    outputFields[0]->reverse();
    modificationManager.flipAppliedVelocityTargets();
    if (doneHasCompleted) {
      for (auto &entry : cachedPostDoneCovectors) {
        if (!entry.isQuadratic) {
          entry.value = -entry.value;
        }
      }
    }
  }

  //! Splicing: fixes the flagged region, while reinitialising the exterior from a new random field
  virtual void splice(size_t newSeed) {
    initialiseRandomComponentIfUninitialised();
    if(outputFields.size()>1)
      throw std::runtime_error("Splicing is not yet implemented for the case of multiple transfer functions");

    // This operation only makes sense while we are still working with the white noise
    if(outputFields[0]->getTransferType() != particle::species::whitenoise) {
      throw std::runtime_error("It is too late in the IC generation process to perform splicing; try moving the splice command earlier");
    }

    fields::OutputField<GridDataType> newField = fields::OutputField<GridDataType>(multiLevelContext, particle::species::whitenoise);
    auto newGenerator = fields::RandomFieldGenerator<GridDataType>(newField);

    if(multiLevelContext.getNumLevels()>1)
      logging::entry(logging::level::warning) << "Splicing operations on multiple levels work, but may have edge artefacts. Use experimentally/at your own risk!" << endl;

    logging::entry() << "Constructing new random field for exterior of splice" << endl;
    newGenerator.seed(newSeed);
    newGenerator.draw();
    logging::entry() << "Finished constructing new random field. Beginning splice operation." << endl;

    for(size_t level=0; level<multiLevelContext.getNumLevels(); ++level) {
      auto &originalFieldThisLevel = outputFields[0]->getFieldForLevel(level);
      auto &newFieldThisLevel = newField.getFieldForLevel(level);
      auto splicedFieldThisLevel = modifications::spliceOneLevel(newFieldThisLevel, originalFieldThisLevel,
                                                             *multiLevelContext.getCovariance(level, particle::species::all));
      splicedFieldThisLevel.toFourier();
      originalFieldThisLevel = std::move(splicedFieldThisLevel);
    }
  }

  //! Reverses the sign of the low-k modes.
  virtual void reverseSmallK(T kmax) {

    initialiseRandomComponentIfUninitialised();

    T k2max = kmax * kmax;

    for (size_t level = 0; level < multiLevelContext.getNumLevels(); ++level) {
      auto &field = outputFields[0]->getFieldForLevel(level);
      field.toFourier();

      field.forEachFourierCell([k2max](std::complex<T> val, T kx, T ky, T kz) {
        T k2 = kx * kx + ky * ky + kz * kz;
        if (k2 < k2max && k2 != 0) {
          val = -val;
        }
        return val;
      });
    }
  }

};

#endif
