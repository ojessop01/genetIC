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
    relative_density = 5, //!< baryon-CDM relative density, delta_b - delta_c
    relative_velocity = 6 //!< field for which the Zeldovich velocity is the baryon-CDM relative velocity, v_b - v_c
  };

  //! Returns true for the baryon-CDM relative modes. Their transfer functions can be negative, so their "covariance"
  //! fields hold the signed amplitude by which the white noise is multiplied, instead of the power spectrum.
  inline bool isRelativeMode(species sp) {
    return sp == species::relative_density || sp == species::relative_velocity;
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
      default:
        outputStream << "unknown";
    }
    return outputStream;
  }

  template<typename GridDataType>
  using SpeciesToGeneratorMap = std::map<species, std::shared_ptr<AbstractMultiLevelParticleGenerator<GridDataType>>>;

}

#endif