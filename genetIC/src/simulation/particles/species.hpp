#ifndef _SPECIES_HPP
#define _SPECIES_HPP

#include <map>
#include <memory>
//#include "multilevelgenerator.hpp"

namespace particle {
  template<typename T>
  class AbstractMultiLevelParticleGenerator;

  enum species {
    dm = 0, baryon = 1, whitenoise = 2, unknown = 3, all = 4,
    //! Baryon-CDM relative density delta_bc = delta_b - delta_c (signed transfer function)
    relative_density = 5,
    //! Baryon-CDM relative velocity, encoded as the scalar X = -theta_bc/(a H) whose Zeldovich "velocity" is v_bc
    relative_velocity = 6,
    //! delta_bc held at its z_target value, without the transport by v_bc (monofonIC's PPT gas amplitude; legacy only)
    relative_density_constant = 7,
    gas_temperature = 8 //!< finite-temperature gas temperature fluctuation delta_T (finite_temperature command)
  };

  //! True for species whose transfer function can be negative. These are applied to white noise as a signed
  //! amplitude S(k) = sign(T) sqrt(P(k)) rather than via sqrt(P(k)).
  inline bool isSignedTransfer(species sp) {
    return sp == species::relative_density || sp == species::relative_velocity ||
           sp == species::relative_density_constant || sp == species::gas_temperature;
  }

  std::istream &operator>>(std::istream &inputStream, species &sp) {
    std::string s;
    inputStream >> s;
    try {
      int i = std::stoi(s);
      sp = static_cast<species>(i);
    } catch (std::invalid_argument e) {
      if (s == "dm") {
        sp = species::dm;
      } else if (s == "baryon" || s == "gas") {
        sp = species::baryon;
      } else {
        inputStream.setstate(std::ios::failbit);
      }
    }
    return inputStream;
  }


  std::ostream &operator<<(std::ostream &outputStream, const species &sp) {
    switch (sp) {
      case species::dm:
        outputStream << "dm";
        break;
      case species::baryon:
        outputStream << "baryon";
        break;
      case species::whitenoise:
        outputStream << "whitenoise";
        break;
      case species::relative_density:
        outputStream << "relative_density";
        break;
      case species::relative_velocity:
        outputStream << "relative_velocity";
        break;
      case species::relative_density_constant:
        outputStream << "relative_density_constant";
        break;
      case species::gas_temperature:
        outputStream << "gas_temperature";
        break;
      default:
        outputStream << "unknown";
    }
    return outputStream;
  }

  template<typename GridDataType>
  using SpeciesToGeneratorMap = std::map<species, std::shared_ptr<AbstractMultiLevelParticleGenerator<GridDataType>>>;

}

#endif