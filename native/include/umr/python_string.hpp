#pragma once
#include "umr/pickle.hpp"
namespace umr {
std::string python_float_string(double);
std::string python_string_repr(const std::string &, bool bytes = false);
std::string pickle_string(const Pickle &, bool repr = false);
// np.asarray(...): scalar .item() for NPZ, first flattened numpy scalar for
// flat NPY.
std::string array_metadata_string(const Array &, bool first = false);
std::vector<std::string> array_item_strings(const Array &);
} // namespace umr
