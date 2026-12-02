#pragma once
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
namespace umr {
struct Error : std::runtime_error {
  std::string category;
  Error(std::string type, std::string message)
      : std::runtime_error(std::move(message)), category(std::move(type)) {}
};
// Integers retain canonical decimal digits; conversion for a numeric consumer
// must be explicit and checked. Object entries retain Python dict order.
struct Value {
  enum class Kind { Null, Bool, Integer, Float, String, Array, Object, Binary };
  Kind kind = Kind::Null;
  std::string text;
  double real = 0;
  bool boolean = false;
  std::vector<Value> items;
  std::vector<std::pair<std::string, Value>> entries;
  static Value string(std::string s);
  static Value binary(std::string bytes);
  static Value integer(std::string digits);
  static Value floating(double x);
  static Value logical(bool x);
  static Value array();
  static Value object();
  bool truth() const;
  const Value *find(const std::string &key) const;
  Value *find(const std::string &key);
  void set(std::string key, Value value);
  std::string json() const;
};
Value parse_json(const std::string &text);
Value parse_yaml(const std::string &text);
} // namespace umr
