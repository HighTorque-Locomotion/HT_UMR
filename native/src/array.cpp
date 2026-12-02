#include "umr/array.hpp"
#include "umr/npy_header.hpp"
#include "umr/pickle.hpp"
#include "umr/value.hpp"
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <regex>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
namespace umr {
namespace {
size_t product(size_t a, size_t b) {
  if (b && a > std::numeric_limits<size_t>::max() / b)
    throw Error("ValueError", "NPY shape overflows address space");
  return a * b;
}
Array parse(const std::byte *bytes, size_t size,
            std::shared_ptr<const void> owner) {
  if (size < 10 || std::memcmp(bytes, "\x93NUMPY", 6))
    throw Error("ValueError", "Invalid NPY magic");
  auto raw = reinterpret_cast<const unsigned char *>(bytes);
  int major = raw[6], minor = raw[7];
  if (minor != 0 || major < 1 || major > 3)
    throw Error("ValueError", "Unsupported NPY format version");
  size_t start = major == 1 ? 10 : 12;
  if (size < start)
    throw Error("ValueError", "Truncated NPY header");
  size_t length = 0;
  for (size_t i = 8; i < start; ++i)
    length |= size_t(raw[i]) << (8 * (i - 8));
  if (length > 10000 || length > size - start)
    throw Error("ValueError", "NPY header too large or truncated");
  std::string header(reinterpret_cast<const char *>(bytes + start), length);
  auto metadata = parse_npy_header(header);
  Array a;
  a.owner = std::move(owner);
  a.dtype = metadata.dtype;
  a.shape = metadata.shape;
  a.fortran = metadata.fortran;
  a.itemsize = metadata.itemsize;
  size_t count = 1;
  for (auto d : a.shape)
    count = product(count, d);
  a.nbytes = product(count, a.itemsize);
  size_t offset = start + length;
  if (a.dtype.find('O') != std::string::npos) {
    a.nbytes = size - offset;
    std::vector<std::byte> payload(bytes + offset, bytes + size);
    auto object = decode_pickle(payload);
    if (object->kind != PickleValue::Kind::Array ||
        object->object_shape != a.shape || object->object_fortran != a.fortran)
      throw Error("ValueError", "Object NPY metadata mismatch");
    if (object->items.size() != count)
      throw Error("ValueError", "Object NPY element count mismatch");
  }
  if (a.nbytes > size - offset)
    throw Error("ValueError", "Truncated NPY data");
  a.data = bytes + offset;
  a.prefix.assign(bytes, bytes + offset);
  a.strides.resize(a.shape.size());
  size_t stride = a.itemsize;
  for (size_t i = 0; i < a.shape.size(); ++i) {
    size_t axis = a.fortran ? i : a.shape.size() - 1 - i;
    if (stride > size_t(PTRDIFF_MAX))
      throw Error("ValueError", "NPY stride overflow");
    a.strides[axis] = static_cast<ptrdiff_t>(stride);
    stride = product(stride, a.shape[axis]);
  }
  return a;
}
} // namespace
Array read_npy(const std::filesystem::path &path, bool writable) {
  int fd = open(path.c_str(), writable ? O_RDWR : O_RDONLY);
  if (fd < 0)
    throw Error("FileNotFoundError", path.string());
  struct stat st{};
  if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size <= 0) {
    close(fd);
    throw Error("ValueError", "Not a nonempty regular NPY file");
  }
  size_t size = static_cast<size_t>(st.st_size);
  void *ptr = mmap(nullptr, size, writable ? PROT_READ | PROT_WRITE : PROT_READ,
                   writable ? MAP_SHARED : MAP_PRIVATE, fd, 0);
  close(fd);
  if (ptr == MAP_FAILED)
    throw Error("OSError", "Cannot mmap NPY file");
  std::shared_ptr<const void> owner(
      ptr, [size](const void *p) { munmap(const_cast<void *>(p), size); });
  auto array =
      parse(static_cast<const std::byte *>(ptr), size, std::move(owner));
  array.writable = writable;
  return array;
}
Array allocate_npy(const std::filesystem::path &path, const std::string &dtype,
                   const std::vector<size_t> &shape) {
  if (dtype.find('O') != std::string::npos)
    throw Error("ValueError", "Object arrays cannot be memory-mapped");
  auto prefix = make_npy_prefix(dtype, shape, false);
  auto meta = parse_npy_header(std::string(
      reinterpret_cast<const char *>(prefix.data() + 10), prefix.size() - 10));
  size_t bytes = meta.itemsize;
  for (auto d : shape)
    bytes = product(bytes, d);
  if (bytes > size_t(std::numeric_limits<off_t>::max()) - prefix.size())
    throw Error("ValueError", "NPY allocation overflow");
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  file.write(reinterpret_cast<const char *>(prefix.data()), prefix.size());
  file.close();
  if (!file)
    throw Error("OSError", "Cannot create NPY array");
  int fd = open(path.c_str(), O_RDWR);
  if (fd < 0)
    throw Error("OSError", "Cannot allocate NPY array");
  int result = ftruncate(fd, static_cast<off_t>(prefix.size() + bytes));
  close(fd);
  if (result)
    throw Error("OSError", "Cannot resize NPY array");
  return read_npy(path, true);
}
void flush_array(const Array &a) {
  if (!a.writable)
    throw Error("ValueError", "Array is not writable mmap storage");
  if (msync(const_cast<void *>(a.owner.get()), a.prefix.size() + a.nbytes,
            MS_SYNC))
    throw Error("OSError", "Cannot flush NPY mapping");
}
Array decode_npy(std::shared_ptr<const std::vector<std::byte>> bytes) {
  return parse(bytes->data(), bytes->size(), bytes);
}
Array make_array(std::string dtype, std::vector<size_t> shape, bool fortran,
                 std::vector<std::byte> bytes) {
  auto prefix = make_npy_prefix(dtype, shape, fortran);
  auto encoded = std::make_shared<std::vector<std::byte>>(std::move(prefix));
  encoded->insert(encoded->end(), bytes.begin(), bytes.end());
  auto a = decode_npy(encoded);
  if (a.nbytes != bytes.size())
    throw Error("ValueError", "Array buffer size does not match dtype/shape");
  return a;
}
void validate_array(const Array &a) {
  auto prefix = make_npy_prefix(a.dtype, a.shape, a.fortran);
  auto metadata = parse_npy_header(std::string(
      reinterpret_cast<const char *>(prefix.data() + 10), prefix.size() - 10));
  size_t bytes = metadata.itemsize;
  for (auto d : a.shape)
    bytes = product(bytes, d);
  if ((a.dtype.find('O') == std::string::npos && bytes != a.nbytes) ||
      a.itemsize != metadata.itemsize || (bytes && (!a.owner || !a.data)))
    throw Error("ValueError", "Invalid Array ownership or byte count");
  size_t stride = a.itemsize;
  if (a.strides.size() != a.shape.size())
    throw Error("ValueError", "Invalid Array strides");
  for (size_t i = 0; i < a.shape.size(); ++i) {
    size_t axis = a.fortran ? i : a.shape.size() - 1 - i;
    if (a.strides[axis] != static_cast<ptrdiff_t>(stride))
      throw Error("ValueError",
                  "Noncontiguous array writer not yet implemented");
    stride = product(stride, a.shape[axis]);
  }
  if (a.prefix.size() < 10)
    throw Error("ValueError", "Missing NPY prefix");
  size_t start = std::to_integer<unsigned>(a.prefix[6]) == 1 ? 10 : 12;
  if (a.prefix.size() < start)
    throw Error("ValueError", "Invalid NPY prefix");
  auto original = parse_npy_header(
      std::string(reinterpret_cast<const char *>(a.prefix.data() + start),
                  a.prefix.size() - start));
  if (original.dtype != a.dtype || original.shape != a.shape ||
      original.fortran != a.fortran)
    throw Error("ValueError", "Array metadata differs from NPY prefix");
}
Array contiguous_array(const Array &a) {
  if (a.strides.size() != a.shape.size())
    throw Error("ValueError", "Invalid Array strides");
  size_t stride = a.itemsize;
  bool contiguous = true;
  for (size_t i = 0; i < a.shape.size(); ++i) {
    size_t axis = a.fortran ? i : a.shape.size() - 1 - i;
    contiguous &= a.strides[axis] == static_cast<ptrdiff_t>(stride);
    stride = product(stride, a.shape[axis]);
  }
  if (contiguous) {
    validate_array(a);
    return a;
  }
  if (a.dtype.find('O') != std::string::npos)
    throw Error("ValueError", "Object pickle payload cannot be a strided view");
  if (stride != a.nbytes || (stride && (!a.owner || !a.data)))
    throw Error("ValueError", "Invalid Array ownership or byte count");
  std::vector<std::byte> bytes(stride);
  for (size_t i = 0; a.itemsize && i < stride / a.itemsize; ++i) {
    size_t rem = i;
    ptrdiff_t offset = 0;
    for (size_t j = 0; j < a.shape.size(); ++j) {
      size_t axis = a.fortran ? j : a.shape.size() - 1 - j;
      offset += static_cast<ptrdiff_t>(rem % a.shape[axis]) * a.strides[axis];
      rem /= a.shape[axis];
    }
    std::memcpy(bytes.data() + i * a.itemsize, a.data + offset, a.itemsize);
  }
  return make_array(a.dtype, a.shape, a.fortran, std::move(bytes));
}
void write_npy(const std::filesystem::path &path, const Array &input) {
  auto a = contiguous_array(input);
  validate_array(a);
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out)
    throw Error("OSError", "Cannot write NPY: " + path.string());
  out.write(reinterpret_cast<const char *>(a.prefix.data()), a.prefix.size());
  if (a.nbytes)
    out.write(reinterpret_cast<const char *>(a.data), a.nbytes);
  out.close();
  if (!out)
    throw Error("OSError", "NPY write failed: " + path.string());
}
} // namespace umr
