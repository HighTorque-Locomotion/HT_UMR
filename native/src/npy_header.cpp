#include "umr/npy_header.hpp"
#include "umr/value.hpp"
#include <limits>
#include <map>
#include <regex>
namespace umr {
namespace {
struct Literal {
  enum Kind { String, Integer, Bool, Tuple, List, Dict } kind;
  std::string text;
  bool boolean = false;
  std::vector<Literal> items;
  std::map<std::string, Literal> entries;
};
struct Parser {
  const std::string &s;
  size_t p = 0;
  [[noreturn]] void fail() {
    throw Error("ValueError", "Invalid NPY Python literal header");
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
  Literal node(int depth = 0) {
    ws();
    if (depth > 100 || p == s.size())
      fail();
    char c = s[p];
    if (c == '\'' || c == '"') {
      ++p;
      std::string out;
      while (p < s.size()) {
        char v = s[p++];
        if (v == c)
          return {Literal::String, out};
        if (v == '\\') {
          if (p == s.size())
            fail();
          v = s[p++];
          if (v == 'n')
            v = '\n';
          else if (v == 't')
            v = '\t';
          else if (v == 'r')
            v = '\r';
          else if (v != '\\' && v != '\'' && v != '"')
            fail();
        }
        out += v;
      }
      fail();
    }
    if (take('{')) {
      Literal out{Literal::Dict};
      if (take('}'))
        return out;
      do {
        auto key = node(depth + 1);
        if (key.kind != Literal::String || !take(':'))
          fail();
        out.entries.insert_or_assign(key.text, node(depth + 1));
        if (take('}'))
          return out;
        if (!take(','))
          fail();
        if (take('}'))
          return out;
      } while (true);
    }
    if (c == '(' || c == '[') {
      ++p;
      char end = c == '(' ? ')' : ']';
      Literal out{c == '(' ? Literal::Tuple : Literal::List};
      if (take(end))
        return out;
      out.items.push_back(node(depth + 1));
      if (take(end)) {
        if (c == '(')
          return out.items[0];
        return out;
      }
      if (!take(','))
        fail();
      if (take(end))
        return out;
      do {
        out.items.push_back(node(depth + 1));
        if (take(end))
          return out;
        if (!take(','))
          fail();
        if (take(end))
          return out;
      } while (true);
    }
    if (s.compare(p, 4, "True") == 0) {
      p += 4;
      Literal v{Literal::Bool};
      v.boolean = true;
      return v;
    }
    if (s.compare(p, 5, "False") == 0) {
      p += 5;
      Literal v{Literal::Bool};
      v.boolean = false;
      return v;
    }
    size_t start = p;
    if (s[p] == '-' || s[p] == '+')
      ++p;
    size_t digits = p;
    while (p < s.size() && s[p] >= '0' && s[p] <= '9')
      ++p;
    if (p == digits)
      fail();
    return {Literal::Integer, s.substr(start, p - start)};
  }
};
size_t itemsize(const std::string &dtype) {
  if(dtype=="|O"||dtype=="|O8"||dtype=="<O8")return 8;
  std::smatch m;
  static const std::regex r(
      R"(^[<>=|]([biufcSUVmM])([0-9]+)(\[([0-9]*)(Y|M|W|D|h|m|s|ms|us|ns|ps|fs|as)\])?$)");
  if (!std::regex_match(dtype, m, r))
    throw Error("ValueError",
                "Unsupported or invalid NPY scalar dtype: " + dtype);
  size_t size;
  try {
    size = std::stoull(m[2]);
  } catch (...) {
    throw Error("ValueError", "Invalid dtype width");
  }
  char kind = m[1].str()[0];
  bool valid = false;
  switch (kind) {
  case 'b':
    valid = size == 1;
    break;
  case 'i':
  case 'u':
    valid = size == 1 || size == 2 || size == 4 || size == 8;
    break;
  case 'f':
    valid = size == 2 || size == 4 || size == 8 || size == 16;
    break;
  case 'c':
    valid = size == 8 || size == 16 || size == 32;
    break;
  case 'S':
  case 'V':
    valid = true;
    break;
  case 'U':
    valid = size <= std::numeric_limits<size_t>::max() / 4;
    size *= valid ? 4 : 1;
    break;
  case 'm':
  case 'M':
    valid = size == 8;
    break;
  }
  if (m[3].matched && kind != 'm' && kind != 'M')
    valid = false;
  if (!valid)
    throw Error("ValueError", "Invalid NPY scalar dtype width: " + dtype);
  return size;
}
} // namespace
NpyHeader parse_npy_header(const std::string &text) {
  Parser p{text};
  auto root = p.node();
  p.ws();
  if (p.p != text.size() || root.kind != Literal::Dict ||
      root.entries.size() != 3 || !root.entries.contains("descr") ||
      !root.entries.contains("shape") ||
      !root.entries.contains("fortran_order"))
    throw Error("ValueError", "Invalid NPY header keys or syntax");
  auto &dtype = root.entries.at("descr");
  auto &shape = root.entries.at("shape");
  auto &order = root.entries.at("fortran_order");
  if (dtype.kind != Literal::String)
    throw Error("ValueError", "Structured NPY dtype not yet implemented");
  if (shape.kind != Literal::Tuple || order.kind != Literal::Bool)
    throw Error("ValueError", "Invalid NPY shape/order types");
  NpyHeader out{dtype.text, {}, order.boolean, itemsize(dtype.text)};
  for (auto &d : shape.items) {
    if (d.kind == Literal::Bool) {
      out.shape.push_back(d.boolean ? 1 : 0);
      continue;
    }
    if (d.kind != Literal::Integer || d.text[0] == '-')
      throw Error("ValueError", "Invalid NPY shape dimension");
    try {
      out.shape.push_back(std::stoull(d.text));
    } catch (...) {
      throw Error("ValueError", "NPY dimension overflow");
    }
  }
  return out;
}
std::vector<std::byte> make_npy_prefix(const std::string &dtype,
                                       const std::vector<size_t> &shape,
                                       bool fortran) {
  std::string header = "{'descr': '" + dtype +
                       "', 'fortran_order': " + (fortran ? "True" : "False") +
                       ", 'shape': (";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i)
      header += ", ";
    header += std::to_string(shape[i]);
  }
  if (shape.size() == 1)
    header += ',';
  header += "), }";
  parse_npy_header(header);
  size_t pad = 64 - ((10 + header.size() + 1) % 64);
  header.append(pad, ' ');
  header += '\n';
  if (header.size() > 65535)
    throw Error("ValueError", "NPY v1 header too large");
  std::vector<std::byte> out;
  for (unsigned char c : std::string("\x93NUMPY", 6))
    out.push_back(std::byte(c));
  out.push_back(std::byte{1});
  out.push_back(std::byte{0});
  out.push_back(std::byte(header.size() & 255));
  out.push_back(std::byte((header.size() >> 8) & 255));
  for (unsigned char c : header)
    out.push_back(std::byte(c));
  return out;
}
} // namespace umr
