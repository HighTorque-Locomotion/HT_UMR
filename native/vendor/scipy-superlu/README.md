SuperLU sources vendored from SciPy v1.17.1, path
scipy/sparse/linalg/_dsolve/SuperLU (SuperLU 6.0.1 with SciPy patches).
Upstream BSD license is retained in License.txt; SciPy license is in ../../reference.

Only scipy_slu_config.h is adapted: allocation/abort hooks use native C++ runtime
functions instead of Python extension hooks. blas_symbols.h remaps external BLAS
symbols to the exact LP64 scipy-openblas 0.3.30 dependency used by the reference.
The numerical source files are unmodified. sources.cmake reproduces SciPy's
meson.build source list. This does not claim equivalence before differential tests.
