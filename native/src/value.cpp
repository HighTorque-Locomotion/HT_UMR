#include "umr/value.hpp"
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <limits>
namespace umr {
Value Value::string(std::string s) {
  Value v;
  v.kind = Kind::String;
  v.text = std::move(s);
  return v;
}
Value Value::binary(std::string bytes) {
  Value v;
  v.kind = Kind::Binary;
  v.text = std::move(bytes);
  return v;
}
Value Value::integer(std::string s) {
  Value v;
  v.kind = Kind::Integer;
  v.text = s == "-0" ? "0" : std::move(s);
  return v;
}
Value Value::floating(double x) {
  Value v;
  v.kind = Kind::Float;
  v.real = x;
  return v;
}
Value Value::logical(bool x) {
  Value v;
  v.kind = Kind::Bool;
  v.boolean = x;
  return v;
}
Value Value::array() {
  Value v;
  v.kind = Kind::Array;
  return v;
}
Value Value::object() {
  Value v;
  v.kind = Kind::Object;
  return v;
}
bool Value::truth() const {
  switch (kind) {
  case Kind::Null:
    return false;
  case Kind::Bool:
    return boolean;
  case Kind::Integer:
    return text != "0";
  case Kind::Float:
    return real != 0;
  case Kind::String:
  case Kind::Binary:
    return !text.empty();
  case Kind::Array:
    return !items.empty();
  case Kind::Object:
    return !entries.empty();
  }
  return false;
}
const Value *Value::find(const std::string &key) const {
  for (auto &[k, v] : entries)
    if (k == key)
      return &v;
  return nullptr;
}
Value *Value::find(const std::string &key) {
  for (auto &[k, v] : entries)
    if (k == key)
      return &v;
  return nullptr;
}
void Value::set(std::string k, Value v) {
  if (auto *old = find(k))
    *old = std::move(v);
  else
    entries.emplace_back(std::move(k), std::move(v));
}
namespace {
void utf8(std::string &s, unsigned c) {
  if (c < 128)
    s += char(c);
  else if (c < 2048) {
    s += char(192 | (c >> 6));
    s += char(128 | (c & 63));
  } else if (c < 65536) {
    s += char(224 | (c >> 12));
    s += char(128 | ((c >> 6) & 63));
    s += char(128 | (c & 63));
  } else {
    s += char(240 | (c >> 18));
    s += char(128 | ((c >> 12) & 63));
    s += char(128 | ((c >> 6) & 63));
    s += char(128 | (c & 63));
  }
}
std::string quote(const std::string &s) {
  std::string out = "\"";
  constexpr char hex[] = "0123456789abcdef";
  for (size_t i = 0; i < s.size(); ++i) {
    unsigned char c = s[i];
    if (c == '"' || c == '\\') {
      out += '\\';
      out += char(c);
    } else if (c < 32) {
      out += "\\u00";
      out += hex[c >> 4];
      out += hex[c & 15];
    } else if (c == 0xed && i + 2 < s.size() &&
               (static_cast<unsigned char>(s[i + 1]) & 0xe0) == 0xa0) {
      unsigned cp = ((c & 15) << 12) |
                    ((static_cast<unsigned char>(s[i + 1]) & 63) << 6) |
                    (static_cast<unsigned char>(s[i + 2]) & 63);
      out += "\\u";
      for (int j = 12; j >= 0; j -= 4)
        out += hex[(cp >> j) & 15];
      i += 2;
    } else
      out += char(c);
  }
  return out + '"';
}
struct Reader {
  const std::string &s;
  size_t p = 0;
  int depth = 0;
  [[noreturn]] void fail(const std::string &message) {
    throw Error("JSONDecodeError", message + " at offset " + std::to_string(p));
  }
  void ws() {
    while (p < s.size() &&
           (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r'))
      ++p;
  }
  bool take(char c) {
    ws();
    if (p < s.size() && s[p] == c) {
      ++p;
      return true;
    }
    return false;
  }
  unsigned code() {
    unsigned n = 0;
    for (int i = 0; i < 4; ++i) {
      if (p == s.size())
        fail("Incomplete escape");
      char c = s[p++];
      n *= 16;
      if (c >= '0' && c <= '9')
        n += c - '0';
      else if (c >= 'a' && c <= 'f')
        n += c - 'a' + 10;
      else if (c >= 'A' && c <= 'F')
        n += c - 'A' + 10;
      else
        fail("Invalid Unicode escape");
    }
    return n;
  }
  std::string string() {
    if (!take('"'))
      fail("Expected string");
    std::string out;
    while (p < s.size()) {
      unsigned char c = s[p++];
      if (c == '"')
        return out;
      if (c < 32)
        fail("Invalid control character");
      if (c != '\\') {
        out += char(c);
        continue;
      }
      if (p == s.size())
        fail("Incomplete escape");
      char e = s[p++];
      switch (e) {
      case '"':
      case '\\':
      case '/':
        out += e;
        break;
      case 'b':
        out += '\b';
        break;
      case 'f':
        out += '\f';
        break;
      case 'n':
        out += '\n';
        break;
      case 'r':
        out += '\r';
        break;
      case 't':
        out += '\t';
        break;
      case 'u': {
        unsigned cp = code();
        if (cp >= 0xd800 && cp <= 0xdbff && p + 6 <= s.size() && s[p] == '\\' &&
            s[p + 1] == 'u') {
          size_t before = p;
          p += 2;
          unsigned low = code();
          if (low >= 0xdc00 && low <= 0xdfff)
            cp = 65536 + ((cp - 0xd800) << 10) + (low - 0xdc00);
          else
            p = before;
        }
        utf8(out, cp);
        break;
      }
      default:
        fail("Invalid escape");
      }
    }
    fail("Unterminated string");
  }
  Value value() {
    ws();
    if (++depth > 990)
      throw Error("RecursionError",
                  "JSON nesting exceeds native recursion limit");
    auto result = body();
    --depth;
    return result;
  }
  Value body() {
    if (p == s.size())
      fail("Expected value");
    char c = s[p];
    if (c == '"')
      return Value::string(string());
    if (take('{')) {
      auto v = Value::object();
      if (take('}'))
        return v;
      do {
        auto k = string();
        if (!take(':'))
          fail("Expected colon");
        v.set(k, value());
        if (take('}'))
          return v;
      } while (take(','));
      fail("Expected object delimiter");
    }
    if (take('[')) {
      auto v = Value::array();
      if (take(']'))
        return v;
      do {
        v.items.push_back(value());
        if (take(']'))
          return v;
      } while (take(','));
      fail("Expected array delimiter");
    }
    for (auto literal :
         {"null", "true", "false", "NaN", "Infinity", "-Infinity"}) {
      std::string t(literal);
      if (s.compare(p, t.size(), t) == 0) {
        p += t.size();
        if (t == "null")
          return {};
        if (t == "true" || t == "false")
          return Value::logical(t == "true");
        return Value::floating(t == "NaN"
                                   ? std::numeric_limits<double>::quiet_NaN()
                                   : (t == "Infinity" ? INFINITY : -INFINITY));
      }
    }
    size_t start = p;
    if (s[p] == '-')
      ++p;
    if (p == s.size())
      fail("Expected number");
    if (s[p] == '0')
      ++p;
    else if (s[p] >= '1' && s[p] <= '9') {
      while (p < s.size() && s[p] >= '0' && s[p] <= '9')
        ++p;
    } else
      fail("Expected number");
    bool real = false;
    if (p < s.size() && s[p] == '.') {
      real = true;
      ++p;
      size_t b = p;
      while (p < s.size() && s[p] >= '0' && s[p] <= '9')
        ++p;
      if (b == p)
        fail("Missing fractional digits");
    }
    if (p < s.size() && (s[p] == 'e' || s[p] == 'E')) {
      real = true;
      ++p;
      if (p < s.size() && (s[p] == '+' || s[p] == '-'))
        ++p;
      size_t b = p;
      while (p < s.size() && s[p] >= '0' && s[p] <= '9')
        ++p;
      if (b == p)
        fail("Missing exponent");
    }
    auto token = s.substr(start, p - start);
    if (!real)
      return Value::integer(token);
    // strtod matches the C-locale binary64 conversion used by the baseline;
    // the native executable never changes its process locale.
    return Value::floating(std::strtod(token.c_str(), nullptr));
  }
};
} // namespace
std::string Value::json() const {
  switch (kind) {
  case Kind::Null:
    return "null";
  case Kind::Bool:
    return boolean ? "true" : "false";
  case Kind::Integer:
    return text;
  case Kind::String:
    return quote(text);
  case Kind::Binary:
    throw Error("TypeError", "Object of type bytes is not JSON serializable");
  case Kind::Float: {
    if (std::isnan(real))
      return "NaN";
    if (std::isinf(real))
      return real > 0 ? "Infinity" : "-Infinity";
    char b[64];
    auto r = std::to_chars(b, b + 64, real);
    std::string s(b, r.ptr);
    if (s.find_first_of(".eE") == std::string::npos)
      s += ".0";
    return s;
  }
  case Kind::Array: {
    std::string s = "[";
    for (auto &v : items) {
      if (s.size() > 1)
        s += ',';
      s += v.json();
    }
    return s + "]";
  }
  case Kind::Object: {
    std::string s = "{";
    for (auto &[k, v] : entries) {
      if (s.size() > 1)
        s += ',';
      s += quote(k) + ":" + v.json();
    }
    return s + "}";
  }
  }
  throw Error("RuntimeError", "Invalid value kind");
}
Value parse_json(const std::string &text) {
  Reader r{text};
  auto v = r.value();
  r.ws();
  if (r.p != text.size())
    r.fail("Extra data");
  return v;
}
} // namespace umr
