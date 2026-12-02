#pragma once
#include <cstddef>
#include <filesystem>
#include <memory>
#include <set>
#include <string>
#include <vector>
namespace umr {
struct Array {
  std::string dtype;
  std::vector<size_t> shape;
  std::vector<ptrdiff_t> strides;
  bool fortran = false;
  bool writable = false;
  size_t itemsize = 0, nbytes = 0;
  std::shared_ptr<const void> owner;
  const std::byte *data = nullptr;
  // Original NPY prefix preserves the exact supported dtype/header semantics.
  std::vector<std::byte> prefix;
};
Array make_array(std::string dtype, std::vector<size_t> shape, bool fortran,
                 std::vector<std::byte> bytes);
void validate_array(const Array &array);
Array contiguous_array(const Array &array);
Array read_npy(const std::filesystem::path &path, bool writable = false);
Array allocate_npy(const std::filesystem::path &path, const std::string &dtype,
                   const std::vector<size_t> &shape);
void flush_array(const Array &array);
Array decode_npy(std::shared_ptr<const std::vector<std::byte>> bytes);
void write_npy(const std::filesystem::path &path, const Array &array);
using Cache = std::vector<std::pair<std::string, Array>>;
Cache load_cache(const std::filesystem::path &path);
Cache load_cache_fields(const std::filesystem::path &path,
                        const std::set<std::string> &fields);
void publish_result_npz(const std::filesystem::path &, const Cache &,
                        bool compressed);
void save_result_npz(const std::filesystem::path &, const Cache &,
                     bool compressed);
void save_cache(const std::filesystem::path &path, const Cache &arrays,
                bool compressed = false);
} // namespace umr
