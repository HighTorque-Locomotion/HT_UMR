#pragma once
#include "umr/array.hpp"
#include <map>
#include <optional>
namespace umr {
struct PickleValue;
using Pickle = std::shared_ptr<PickleValue>;
struct PickleValue {
  enum class Kind {
    Null,
    Bool,
    Integer,
    BigInteger,
    Float,
    String,
    Bytes,
    List,
    Tuple,
    Dict,
    Global,
    Dtype,
    Array,
    Instance
  };
  Kind kind = Kind::Null;
  std::string text;
  int64_t integer = 0;
  double real = 0;
  bool boolean = false;
  std::vector<Pickle> items;
  std::vector<std::pair<Pickle, Pickle>> entries;
  std::optional<umr::Array> array;
  std::vector<size_t> object_shape;
  bool object_fortran = false;
  Pickle find(const std::string &) const;
};
Pickle decode_pickle(const std::vector<std::byte> &);
Pickle read_pickle(const std::filesystem::path &);
Array object_none_scalar();
Array object_string_array(const std::vector<std::string> &);
Cache pickle_array_fields(const Pickle &, const std::set<std::string> &);
} // namespace umr
