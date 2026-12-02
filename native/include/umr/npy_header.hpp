#pragma once
#include <cstddef>
#include <string>
#include <vector>
namespace umr {
struct NpyHeader {
  std::string dtype;
  std::vector<size_t> shape;
  bool fortran;
  size_t itemsize;
};
NpyHeader parse_npy_header(const std::string &header);
std::vector<std::byte> make_npy_prefix(const std::string &dtype,
                                       const std::vector<size_t> &shape,
                                       bool fortran);
} // namespace umr
