#include "umr/python_string.hpp"
#include "umr/unicode.hpp"
#include "umr/value.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstring>
#include <functional>
#include <set>
namespace umr {
namespace {
std::string array_repr(const Array &);
std::string array_format(const Array &, bool representation);
std::string render_scientific(std::string s, bool force_scientific = false) {
  auto e = s.find('e');
  int exponent = std::stoi(s.substr(e + 1));
  if (force_scientific || exponent < -4 || exponent >= 16)
    return s;
  bool negative = s[0] == '-';
  auto digits = s.substr(negative ? 1 : 0, e - (negative ? 1 : 0));
  digits.erase(std::remove(digits.begin(), digits.end(), '.'), digits.end());
  int point = exponent + 1;
  std::string out;
  if (point <= 0)
    out = "0." + std::string(-point, '0') + digits;
  else if (size_t(point) >= digits.size())
    out = digits + std::string(point - digits.size(), '0') + ".0";
  else
    out = digits.substr(0, point) + "." + digits.substr(point);
  return negative ? "-" + out : out;
}
template <class T> std::string shortest(T value) {
  if (std::isnan(value))
    return "nan";
  if (std::isinf(value))
    return value < 0 ? "-inf" : "inf";
  char buffer[128];
  auto r = std::to_chars(buffer, buffer + sizeof(buffer), value,
                         std::chars_format::scientific);
  return render_scientific(std::string(buffer, r.ptr),
                           sizeof(T) < 8 && value != 0 &&
                               std::abs(double(value)) < 1e-4);
}

template <class T> T read(const Array &a, const std::byte *p) {
  std::array<std::byte, sizeof(T)> b;
  std::copy_n(p, sizeof(T), b.begin());
  if ((a.dtype[0] == '>' && std::endian::native == std::endian::little) ||
      (a.dtype[0] == '<' && std::endian::native == std::endian::big))
    std::reverse(b.begin(), b.end());
  T value;
  std::memcpy(&value, b.data(), sizeof(T));
  return value;
}
size_t count(const Array &a) {
  size_t n = 1;
  for (auto d : a.shape)
    n *= d;
  return n;
}
const std::byte *element(const Array &a, size_t i) {
  ptrdiff_t offset = 0;
  for (size_t axis = a.shape.size(); axis-- > 0;) {
    offset += (i % a.shape[axis]) * a.strides[axis];
    i /= a.shape[axis];
  }
  return a.data + offset;
}
float half(uint16_t h) {
  auto sign = uint32_t(h & 0x8000) << 16, exp = uint32_t((h >> 10) & 31),
       f = uint32_t(h & 1023);
  if (exp == 31)
    return std::bit_cast<float>(sign | 0x7f800000u | (f << 13));
  if (!exp)
    return std::copysign(std::ldexp(float(f), -24), sign ? -1.f : 1.f);
  return std::bit_cast<float>(sign | ((exp + 112) << 23) | (f << 13));
}
uint16_t to_half(float value) {
  uint32_t bits = std::bit_cast<uint32_t>(value), sign = (bits >> 16) & 0x8000,
           m = bits & 0x7fffff;
  int e = int((bits >> 23) & 255) - 127 + 15;
  if (e >= 31)
    return uint16_t(sign | 0x7c00);
  if (e <= 0) {
    if (e < -10)
      return uint16_t(sign);
    m |= 0x800000;
    int shift = 14 - e;
    return uint16_t(
        sign | ((m + ((1u << (shift - 1)) - 1) + ((m >> shift) & 1)) >> shift));
  }
  m = (m + 0xfff + ((m >> 13) & 1)) >> 13;
  if (m == 1024) {
    m = 0;
    ++e;
  }
  return uint16_t(sign | (uint32_t(e) << 10) | m);
}
std::string half_scientific(float value) {
  if (!std::isfinite(value))
    return shortest(value);
  char buffer[64];
  for (int precision = 0; precision <= 4; ++precision) {
    auto r = std::to_chars(buffer, buffer + sizeof(buffer), value,
                           std::chars_format::scientific, precision);
    std::string s(buffer, r.ptr);
    if (to_half(std::strtof(s.c_str(), nullptr)) == to_half(value))
      return s;
    double unit =
        std::pow(10., std::stoi(s.substr(s.find('e') + 1)) - precision);
    for (double direction : {1., -1.}) {
      double adjacent = std::stod(s) + direction * unit;
      r = std::to_chars(buffer, buffer + sizeof(buffer), adjacent,
                        std::chars_format::scientific, precision);
      std::string candidate(buffer, r.ptr);
      if (to_half(std::strtof(candidate.c_str(), nullptr)) == to_half(value))
        return candidate;
    }
  }
  throw Error("RuntimeError", "float16 decimal roundtrip failed");
}
std::string half_shortest(float value) {
  if (!std::isfinite(value))
    return shortest(value);
  return render_scientific(half_scientific(value),
                           value != 0 && std::abs(double(value)) < 1e-4);
}
double real(const Array &a, const std::byte *p, size_t width = 0) {
  if (!width)
    width = a.itemsize;
  if (width == 2)
    return half(read<uint16_t>(a, p));
  if (width == 4)
    return read<float>(a, p);
  if (width == 8)
    return read<double>(a, p);
  throw Error("TypeError",
              "Unsupported floating dtype for string conversion: " + a.dtype);
}
std::string scalar(const Array &a, size_t i, bool numpy_scalar = false) {
  auto p = element(a, i);
  char k = a.dtype[1];
  if (k == 'U') {
    auto one = a;
    one.data = p;
    one.nbytes = a.itemsize;
    one.shape = {};
    one.strides = {};
    return unicode_scalar_text(one);
  }
  if (k == 'S') {
    std::string s(reinterpret_cast<const char *>(p), a.itemsize);
    while (!s.empty() && !s.back())
      s.pop_back();
    return python_string_repr(s, true);
  }
  if (k == 'b')
    return read<uint8_t>(a, p) ? "True" : "False";
  if (k == 'i') {
    if (a.itemsize == 1)
      return std::to_string(read<int8_t>(a, p));
    if (a.itemsize == 2)
      return std::to_string(read<int16_t>(a, p));
    if (a.itemsize == 4)
      return std::to_string(read<int32_t>(a, p));
    return std::to_string(read<int64_t>(a, p));
  }
  if (k == 'u') {
    if (a.itemsize == 1)
      return std::to_string(read<uint8_t>(a, p));
    if (a.itemsize == 2)
      return std::to_string(read<uint16_t>(a, p));
    if (a.itemsize == 4)
      return std::to_string(read<uint32_t>(a, p));
    return std::to_string(read<uint64_t>(a, p));
  }
  if (k == 'f' && numpy_scalar && a.itemsize == 2)
    return half_shortest(float(real(a, p)));
  if (k == 'f')
    return numpy_scalar && a.itemsize < 8 ? shortest(float(real(a, p)))
                                          : shortest(real(a, p));
  if (k == 'O')
    return pickle_string(
        decode_pickle({a.data, a.data + a.nbytes})->items.at(i));
  throw Error("TypeError", "Unsupported metadata dtype: " + a.dtype);
}
std::string object_text(const Pickle &v, bool repr,
                        std::set<const PickleValue *> &active) {
  using K = PickleValue::Kind;
  if (!v || v->kind == K::Null)
    return "None";
  if (v->kind == K::Bool)
    return v->boolean ? "True" : "False";
  if (v->kind == K::String)
    return repr ? python_string_repr(v->text) : v->text;
  if (v->kind == K::Bytes)
    return python_string_repr(v->text, true);
  if (v->kind == K::BigInteger)
    return v->text;
  if (v->kind == K::Integer)
    return v->text.empty() ? std::to_string(v->integer) : v->text;
  if (v->kind == K::Float)
    return shortest(v->real);
  if (v->kind == K::Array && v->array)
    return repr ? array_repr(*v->array)
                : array_metadata_string(*v->array, v->array->shape.empty());
  if (v->kind != K::List && v->kind != K::Tuple && v->kind != K::Dict)
    throw Error("TypeError", "Unsupported pickle object string conversion");
  std::string left = v->kind == K::List    ? "["
                     : v->kind == K::Tuple ? "("
                                           : "{",
              right = v->kind == K::List    ? "]"
                      : v->kind == K::Tuple ? ")"
                                            : "}";
  if (active.contains(v.get()))
    return left + "..." + right;
  active.insert(v.get());
  std::string out = left;
  if (v->kind == K::Dict)
    for (size_t i = 0; i < v->entries.size(); ++i) {
      if (i)
        out += ", ";
      out += object_text(v->entries[i].first, true, active) + ": " +
             object_text(v->entries[i].second, true, active);
    }
  else
    for (size_t i = 0; i < v->items.size(); ++i) {
      if (i)
        out += ", ";
      out += object_text(v->items[i], true, active);
    }
  if (v->kind == K::Tuple && v->items.size() == 1)
    out += ",";
  active.erase(v.get());
  return out + right;
}
size_t text_width(const std::string &s) {
  return std::count_if(s.begin(),s.end(),[](unsigned char c){return (c&0xc0)!=0x80;});
}
bool displayed(const Array &a, size_t i) {
  if (count(a) <= 1000)
    return true;
  for (size_t axis = a.shape.size(); axis-- > 0;) {
    size_t coordinate = i % a.shape[axis];
    i /= a.shape[axis];
    if (a.shape[axis] > 6 && coordinate >= 3 && coordinate < a.shape[axis] - 3)
      return false;
  }
  return true;
}
std::vector<std::string> float_items(const Array &a) {
  size_t n = count(a);
  double lo = INFINITY, hi = 0.;
  for (size_t i = 0; i < n; ++i) {
    if (!displayed(a, i))
      continue;
    auto x = std::abs(real(a, element(a, i)));
    if (std::isfinite(x) && x != 0.) {
      lo = std::min(lo, x);
      hi = std::max(hi, x);
    }
  }
  bool scientific = hi >= 1e8 || lo < 1e-4 || (lo != INFINITY && hi / lo > 1e3);
  std::vector<std::string> values;
  size_t before = 0, after = 0, nonfinite_width = 0;
  for (size_t i = 0; i < n; ++i) {
    if (!displayed(a, i)) {
      values.push_back("");
      continue;
    }
    double x = real(a, element(a, i));
    std::string text;
    if (!std::isfinite(x))
      text = shortest(x);
    else {
      char buf[768];
      auto format =
          scientific ? std::chars_format::scientific : std::chars_format::fixed;
      auto r = a.itemsize < 8
                   ? std::to_chars(buf, buf + sizeof(buf), float(x), format)
                   : std::to_chars(buf, buf + sizeof(buf), x, format);
      std::string unique(buf, r.ptr);
      if (a.itemsize == 2)
        unique =
            scientific ? half_scientific(float(x)) : half_shortest(float(x));
      auto dot = unique.find('.'), e = unique.find('e');
      size_t decimals =
          dot == std::string::npos
              ? 0
              : (e == std::string::npos ? unique.size() : e) - dot - 1;
      int precision = std::min<size_t>(8, decimals);
      r = a.itemsize < 8
              ? std::to_chars(buf, buf + sizeof(buf), float(x), format,
                              precision)
              : std::to_chars(buf, buf + sizeof(buf), x, format, precision);
      text.assign(buf, r.ptr);
      if (!scientific && text.find('.') != std::string::npos)
        while (text.back() == '0')
          text.pop_back();
      e = text.find('e');
      if (text.find('.') == std::string::npos)
        text.insert(e == std::string::npos ? text.size() : e, ".");
    }
    auto dot = text.find('.');
    if (dot != std::string::npos) {
      before = std::max(before, dot);
      auto e = text.find('e');
      after =
          std::max(after, (e == std::string::npos ? text.size() : e) - dot - 1);
    } else
      nonfinite_width = std::max(nonfinite_width, text.size());
    values.push_back(text);
  }
  if (scientific)
    for (size_t i = 0; i < n; ++i) {
      if (!displayed(a, i))
        continue;
      double x = real(a, element(a, i));
      if (!std::isfinite(x))
        continue;
      char buffer[128];
      auto r = a.itemsize < 8
                   ? std::to_chars(buffer, buffer + sizeof(buffer), float(x),
                                   std::chars_format::scientific, int(after))
                   : std::to_chars(buffer, buffer + sizeof(buffer), x,
                                   std::chars_format::scientific, int(after));
      values[i].assign(buffer, r.ptr);
      if (values[i].find('.') == std::string::npos)
        values[i].insert(values[i].find('e'), ".");
    }
  size_t exponent_width = scientific ? 4 : 0;
  if (scientific) {
    for (const auto &s : values)
      if (auto e = s.find('e'); e != std::string::npos)
        exponent_width = std::max(exponent_width, s.size() - e);
    for (auto &s : values)
      if (auto e = s.find('e'); e != std::string::npos)
        s.insert(e + 2, exponent_width - (s.size() - e), '0');
  }
  size_t tail = 1 + after + exponent_width;
  if (nonfinite_width > tail)
    before = std::max(before, nonfinite_width - tail);
  for (auto &s : values) {
    if (s.empty())
      continue;
    auto dot = s.find('.');
    if (dot == std::string::npos) {
      s = std::string(before + 1 + after + exponent_width - s.size(),
                      ' ') +
          s;
      continue;
    }
    auto e = s.find('e');
    size_t digits = (e == std::string::npos ? s.size() : e) - dot - 1;
    s.insert(e == std::string::npos ? s.size() : e, after - digits,
             scientific ? '0' : ' ');
    s = std::string(before - dot, ' ') + s;
  }
  return values;
}
} // namespace
std::string python_float_string(double x) { return shortest(x); }
std::string python_string_repr(const std::string &s, bool bytes) {
  static constexpr uint32_t printable[][2] = {
#include "umr/unicode_printable.inc"
  };
  char quote =
      s.find('\'') != std::string::npos && s.find('"') == std::string::npos
          ? '"'
          : '\'';
  std::string out = bytes ? "b" : "";
  out += quote;
  const char *hex = "0123456789abcdef";
  for (size_t i = 0; i < s.size();) {
    size_t begin = i;
    uint32_t c = static_cast<unsigned char>(s[i++]);
    if (!bytes && c >= 128) {
      int extra = c >= 240 ? 3 : c >= 224 ? 2 : 1;
      c &= extra == 3 ? 7 : extra == 2 ? 15 : 31;
      for (int j = 0; j < extra && i < s.size(); ++j)
        c = (c << 6) | (static_cast<unsigned char>(s[i++]) & 63);
    }
    if (c == uint32_t(quote) || c == '\\') {
      out += '\\';
      out += char(c);
    } else if (c == '\n')
      out += "\\n";
    else if (c == '\r')
      out += "\\r";
    else if (c == '\t')
      out += "\\t";
    else {
      auto range =
          std::lower_bound(std::begin(printable), std::end(printable), c,
                           [](const auto &r, uint32_t x) { return r[1] < x; });
      bool display = bytes ? c >= 32 && c < 127
                           : range != std::end(printable) && (*range)[0] <= c;
      if (display)
        out += s.substr(begin, i - begin);
      else {
        int digits = c <= 255 ? 2 : c <= 65535 ? 4 : 8;
        out += '\\';
        out += digits == 2 ? 'x' : digits == 4 ? 'u' : 'U';
        for (int shift = (digits - 1) * 4; shift >= 0; shift -= 4)
          out += hex[(c >> shift) & 15];
      }
    }
  }
  return out + quote;
}

std::string pickle_string(const Pickle &v, bool repr) {
  std::set<const PickleValue *> active;
  return object_text(v, repr, active);
}
std::vector<std::string> array_item_strings(const Array &a) {
  if (a.dtype[1] == 'O') {
    auto p = decode_pickle({a.data, a.data + a.nbytes});
    std::vector<std::string> out;
    for (auto &x : p->items)
      out.push_back(pickle_string(x));
    return out;
  }
  std::vector<std::string> out;
  for (size_t i = 0; i < count(a); ++i)
    out.push_back(scalar(a, i));
  return out;
}
namespace {
std::string array_format(const Array &a, bool representation) {
  size_t n = count(a);
  if (a.shape.empty()) {
    auto value = scalar(a, 0, true);
    return a.dtype[1] == 'U' ? python_string_repr(value) : value;
  }
  if (!n)
    return "[]";
  std::vector<std::string> items;
  if (a.dtype[1] == 'f')
    items = float_items(a);
  else if (a.dtype[1] == 'O') {
    auto p = decode_pickle({a.data, a.data + a.nbytes});
    for (auto &v : p->items)
      items.push_back(v->kind == PickleValue::Kind::List
                          ? "list(" + pickle_string(v, true) + ")"
                          : pickle_string(v, true));
  } else {
    items = array_item_strings(a);
    if (a.dtype[1] == 'U')
      for (auto &s : items)
        s = python_string_repr(s);
  }
  if (a.dtype[1] == 'i' || a.dtype[1] == 'u' || a.dtype[1] == 'b') {
    size_t width = 0;
    for (size_t i = 0; i < items.size(); ++i)
      if (displayed(a, i))
        width = std::max(width, items[i].size());
    for (size_t i = 0; i < items.size(); ++i)
      if (displayed(a, i))
        items[i] = std::string(width - items[i].size(), ' ') + items[i];
  }
  bool summarize = n > 1000;
  size_t prefix = representation ? 6 : 0;
  size_t column = prefix;
  std::function<std::string(size_t, size_t)> format = [&](size_t axis,
                                                          size_t base) {
    std::string out = "[";
    ++column;
    size_t stride = 1;
    for (size_t i = axis + 1; i < a.shape.size(); ++i)
      stride *= a.shape[i];
    bool leaf = axis + 1 == a.shape.size();
    size_t length = a.shape[axis];
    for (size_t i = 0; i < length; ++i) {
      bool ellipsis = summarize && length > 6 && i == 3;
      std::string value = ellipsis ? "..." : leaf ? items[base + i] : "";
      if (i) {
        if (representation) {
          out += ',';
          ++column;
        }
        if (!leaf) {
          out += std::string(a.shape.size() - axis - 1, '\n') +
                 std::string(prefix + axis + 1, ' ');
          column = prefix + axis + 1;
        } else if (column + 1 + text_width(value) + 1 + (representation ? 1 : 0) >
                   75) {
          while (!out.empty() && out.back() == ' ')
            out.pop_back();
          out += '\n';
          out += std::string(prefix + axis + 1, ' ');
          column = prefix + axis + 1;
        } else {
          out += ' ';
          ++column;
        }
      }
      if (!leaf && !ellipsis)
        value = format(axis + 1, base + i * stride);
      else
        column += text_width(value);
      out += value;
      if (ellipsis)
        i = length - 4;
    }
    out += ']';
    ++column;
    return out;
  };
  return format(0, 0);
}
std::string array_repr(const Array &a) {
  std::string out = "array(" + array_format(a, true);
  char k = a.dtype[1];
  if (!count(a) && a.shape.size() != 1) {
    out += ", shape=(";
    for (size_t i = 0; i < a.shape.size(); ++i) {
      if (i)
        out += ", ";
      out += std::to_string(a.shape[i]);
    }
    if (a.shape.size() == 1)
      out += ",";
    out += ")";
  }
  bool native = a.dtype[0] != '>';
  bool implicit = (k == 'i' && a.itemsize == 8 && native) ||
                  (k == 'f' && a.itemsize == 8 && native) || k == 'b';
  if (!implicit || !count(a)) {
    std::string dtype;
    if (k == 'U' || k == 'S' || !native)
      dtype = python_string_repr(a.dtype);
    else if (k == 'O')
      dtype = "object";
    else if (k == 'b')
      dtype = "bool";
    else
      dtype = std::string(k == 'f'   ? "float"
                          : k == 'u' ? "uint"
                                     : "int") +
              std::to_string(a.itemsize * 8);
    out += ", dtype=" + dtype;
  }
  return out + ")";
}
} // namespace
std::string array_metadata_string(const Array &a, bool first) {
  if (first && !count(a))
    throw Error("IndexError",
                "index 0 is out of bounds for axis 0 with size 0");
  if (first || a.shape.empty())
    return scalar(a, 0, first);
  return array_format(a, false);
}
} // namespace umr
