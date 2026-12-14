#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FFTW_DIR=/cosma/local/fftw/gnu_14.1.0_ompi_5.0.3/3.3.10
GSL_DIR=/cosma/local/gsl/2.8
HDF5_DIR_LOCAL=/cosma/local/hdf5/gnu_14.1.0/1.14.4
GCC_LIB=/cosma/local/gcc/14.1.0/lib64
CF="-Wl,-rpath,${GCC_LIB} -Wall -g -lpthread -O3 -fopenmp -std=c++20 -I${HERE} -I${HERE}/HighFive/include -I${FFTW_DIR}/include -I${GSL_DIR}/include -I${HDF5_DIR_LOCAL}/include"
MAKEARGS=(-C "${HERE}" -j "${NJOBS:-32}" CXX=g++ CFLAGS="${CF}" CPATH="${FFTW_DIR}/include" LPATH="${FFTW_DIR}/lib" \
  FFTWLIB="-L${FFTW_DIR}/lib -lfftw3 -lfftw3f -lfftw3_threads -Wl,-rpath,${FFTW_DIR}/lib" \
  GSLFLAGS="-L${GSL_DIR}/lib -lgsl -lgslcblas -Wl,-rpath,${GSL_DIR}/lib" \
  HDFLIB="-L${HDF5_DIR_LOCAL}/lib -lhdf5 -Wl,-rpath,${HDF5_DIR_LOCAL}/lib")
if [ "$#" -eq 0 ]; then make "${MAKEARGS[@]}" clean >/dev/null; make "${MAKEARGS[@]}" genetIC; else make "${MAKEARGS[@]}" "$@"; fi
