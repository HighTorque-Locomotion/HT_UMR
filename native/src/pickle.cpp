#include "umr/pickle.hpp"
#include "umr/joblib_compression.hpp"
#include "umr/npy_header.hpp"
#include "umr/value.hpp"
#include <algorithm>
#include <bit>
#include <cstring>
#include <fstream>
#include <limits>
namespace umr {
Pickle PickleValue::find(const std::string &key) const {
  for (auto &[k, v] : entries)
    if (k->text == key)
      return v;
  return {};
}
namespace {
using K = PickleValue::Kind;
Pickle node(K kind = K::Null, std::string text = {}) {
  auto n = std::make_shared<PickleValue>();
  n->kind = kind;
  n->text = std::move(text);
  return n;
}
Pickle integer(int64_t v) {
  auto n = node(K::Integer);
  n->integer = v;
  return n;
}
Pickle decimal_integer(std::string s) {
  size_t pos = 0;
  bool negative = false;
  if (!s.empty() && (s[0] == '+' || s[0] == '-')) {
    negative = s[0] == '-';
    pos = 1;
  }
  if (pos == s.size() ||
      s.find_first_not_of("0123456789", pos) != std::string::npos)
    throw Error("ValueError", "invalid literal for int()");
  auto first = s.find_first_not_of('0', pos);
  s = first == std::string::npos ? "0"
                                 : (negative ? "-" : "") + s.substr(first);
  try {
    return integer(std::stoll(s));
  } catch (const std::out_of_range &) {
    return node(K::BigInteger, s);
  }
}
Pickle binary_integer(std::string bytes) {
  bool negative =
      !bytes.empty() && (static_cast<unsigned char>(bytes.back()) & 128);
  if (negative) {
    unsigned carry = 1;
    for (char &c : bytes) {
      unsigned x = (255 - static_cast<unsigned char>(c)) + carry;
      c = char(x & 255);
      carry = x >> 8;
    }
  }
  std::string decimal = "0";
  for (size_t i = bytes.size(); i-- > 0;) {
    unsigned carry = static_cast<unsigned char>(bytes[i]);
    for (char &digit : decimal) {
      unsigned x = unsigned(digit - '0') * 256 + carry;
      digit = char('0' + x % 10);
      carry = x / 10;
    }
    while (carry) {
      decimal += char('0' + carry % 10);
      carry /= 10;
    }
  }
  while (decimal.size() > 1 && decimal.back() == '0')
    decimal.pop_back();
  std::reverse(decimal.begin(), decimal.end());
  return decimal_integer(negative ? "-" + decimal : decimal);
}
void utf8(std::string &out, uint32_t c) {
  if (c < 128)
    out += char(c);
  else if (c < 2048) {
    out += char(192 | (c >> 6));
    out += char(128 | (c & 63));
  } else if (c < 65536) {
    out += char(224 | (c >> 12));
    out += char(128 | ((c >> 6) & 63));
    out += char(128 | (c & 63));
  } else {
    out += char(240 | (c >> 18));
    out += char(128 | ((c >> 12) & 63));
    out += char(128 | ((c >> 6) & 63));
    out += char(128 | (c & 63));
  }
}
std::string escapes(std::string s, bool unicode = false) {
  std::string out;
  for (size_t i = 0; i < s.size(); ++i) {
    char c = s[i];
    if (c != '\\') {
      if (unicode)
        utf8(out, static_cast<unsigned char>(c));
      else
        out += c;
      continue;
    }
    if (++i == s.size())
      throw Error("ValueError", "truncated pickle escape");
    c = s[i];
    if (c == 'x' || (unicode && (c == 'u' || c == 'U'))) {
      size_t digits = c == 'x' ? 2 : c == 'u' ? 4 : 8;
      if (digits > s.size() - i - 1)
        throw Error("ValueError", "truncated pickle hex escape");
      auto cp = std::stoul(s.substr(i + 1, digits), nullptr, 16);
      i += digits;
      if (c == 'x')
        out += char(cp);
      else
        utf8(out, cp);
    } else if (c >= '0' && c <= '7') {
      unsigned v = c - '0';
      for (int j = 0;
           j < 2 && i + 1 < s.size() && s[i + 1] >= '0' && s[i + 1] <= '7'; ++j)
        v = v * 8 + s[++i] - '0';
      out += char(v);
    } else if (c == 'n')
      out += '\n';
    else if (c == 'r')
      out += '\r';
    else if (c == 't')
      out += '\t';
    else if (c == 'b')
      out += '\b';
    else if (c == 'f')
      out += '\f';
    else if (c == 'v')
      out += '\v';
    else if (c == 'a')
      out += '\a';
    else if (c == '\\' || c == '\'' || c == '"')
      out += c;
    else {
      out += '\\';
      out += c;
    }
  }
  return out;
}
class Reader {
  const std::vector<std::byte> &bytes;
  size_t pos = 0;
  std::vector<Pickle> stack;
  std::map<size_t, Pickle> memo;
  uint8_t byte() {
    if (pos == bytes.size())
      throw Error("EOFError", "truncated pickle");
    return std::to_integer<uint8_t>(bytes[pos++]);
  }
  uint64_t little(size_t n) {
    uint64_t v = 0;
    for (size_t i = 0; i < n; ++i)
      v |= uint64_t(byte()) << (8 * i);
    return v;
  }
  std::string raw(size_t n) {
    if (n > bytes.size() - pos)
      throw Error("EOFError", "truncated pickle payload");
    std::string s(reinterpret_cast<const char *>(bytes.data() + pos), n);
    pos += n;
    return s;
  }
  std::string line() {
    size_t begin = pos;
    while (pos < bytes.size() && bytes[pos] != std::byte{'\n'})
      ++pos;
    if (pos == bytes.size())
      throw Error("EOFError", "truncated pickle line");
    auto n = pos - begin;
    pos = begin;
    auto s = raw(n);
    ++pos;
    return s;
  }
  Pickle pop() {
    if (stack.empty())
      throw Error("ValueError", "pickle stack underflow");
    auto v = stack.back();
    stack.pop_back();
    return v;
  }
  Pickle top() {
    if (stack.empty() || !stack.back())
      throw Error("ValueError", "invalid pickle stack");
    return stack.back();
  }
  std::vector<Pickle> marked() {
    std::vector<Pickle> out;
    while (!stack.empty() && stack.back())
      out.push_back(pop());
    if (stack.empty())
      throw Error("ValueError", "missing pickle mark");
    pop();
    std::reverse(out.begin(), out.end());
    return out;
  }
  void set(Pickle dict, Pickle key, Pickle value) {
    if (dict->kind != K::Dict)
      throw Error("ValueError", "pickle setitem target is not a dict");
    for (auto &[k, v] : dict->entries)
      if (k->kind == key->kind && k->text == key->text &&
          k->integer == key->integer) {
        v = value;
        return;
      }
    dict->entries.emplace_back(key, value);
  }
  std::vector<size_t> shape(Pickle tuple) {
    std::vector<size_t> out;
    for (auto &v : tuple->items) {
      if (v->kind == K::BigInteger)
        throw Error("OverflowError",
                    "Python int too large to convert to C long");
      if (v->integer < 0)
        throw Error("ValueError", "negative pickle array dimension");
      out.push_back(v->integer);
    }
    return out;
  }
  std::string dtype(Pickle d) {
    std::string s = d->text;
    if (s.empty())
      throw Error("ValueError", "empty pickle dtype");
    if (s[0] != '<' && s[0] != '>' && s[0] != '|' && s[0] != '=')
      s = (s == "b1" || s == "u1" || s == "i1" || s[0] == 'S' ? "|" : "<") + s;
    if (s[0] == '=')
      s[0] = '<';
    return s;
  }
  void build(Pickle target, Pickle state) {
    if (target->kind == K::Dtype) {
      if (state->items.size() > 1 && !state->items[1]->text.empty()) {
        auto d = dtype(target);
        d[0] = state->items[1]->text[0];
        if (d[0] == '=')
          d[0] = '<';
        target->text = d;
      }
      return;
    }
    if (target->kind == K::Array) {
      if (state->items.size() != 5)
        throw Error("ValueError", "unsupported ndarray pickle state");
      auto &s = state->items;
      auto d = dtype(s[2]);
      if (d.find('O') != std::string::npos) {
        target->items = s[4]->items;
        target->text = d;
        target->object_shape = shape(s[1]);
        target->object_fortran = s[3]->boolean || s[3]->kind==K::BigInteger || s[3]->integer != 0;
        return;
      }
      std::vector<std::byte> data(s[4]->text.size());
      std::memcpy(data.data(), s[4]->text.data(), data.size());
      target->array = make_array(
          d, shape(s[1]), s[3]->boolean || s[3]->kind==K::BigInteger || s[3]->integer != 0, std::move(data));
      return;
    }
    if (target->kind == K::Instance) {
      if (target->text == "joblib.numpy_pickle.NumpyArrayWrapper") {
        auto dt = state->find("dtype"), sh = state->find("shape"),
             order = state->find("order");
        if (!dt || !sh || !order)
          throw Error("ValueError", "incomplete joblib array wrapper");
        auto d = dtype(dt);
        if (d.find('O') != std::string::npos) {
          // Object payloads have an independent pickle memo and stack.
          Reader nested(bytes);
          nested.pos = pos;
          auto value = nested.run();
          pos = nested.pos;
          stack.back() = value;
          return;
        }
        auto dims = shape(sh);
        auto meta = parse_npy_header("{'descr': '" + d +
                                     "', 'shape': (), 'fortran_order': False}");
        size_t size = meta.itemsize;
        for (size_t dim : dims) {
          if (dim && size > std::numeric_limits<size_t>::max() / dim)
            throw Error("ValueError", "joblib array size overflow");
          size *= dim;
        }
        auto alignment = state->find("numpy_array_alignment_bytes");
        if (alignment && alignment->kind != K::Null)
          raw(byte());
        auto payload = raw(size);
        std::vector<std::byte> data(size);
        std::memcpy(data.data(), payload.data(), size);
        if (d[0] == '>') {
          // joblib.load defaults to ensure_native_byte_order=True. Complex
          // numbers swap each component, Unicode swaps each UCS-4 codepoint.
          size_t unit = d[1] == 'U'   ? 4
                        : d[1] == 'c' ? meta.itemsize / 2
                                      : meta.itemsize;
          for (size_t i = 0; i < size; i += unit)
            std::reverse(data.begin() + i, data.begin() + i + unit);
          d[0] = '<';
        }
        auto value = node(K::Array);
        value->array = make_array(d, dims, order->text == "F", std::move(data));
        // Like joblib, replace the stack entry without changing the wrapper
        // held in the pickle memo.
        stack.back() = value;
        return;
      }
      target->items.push_back(state);
      return;
    }
    throw Error("ValueError", "unsupported pickle BUILD target");
  }
  Pickle reduce(Pickle function, Pickle args) {
    const auto &name = function->text;
    auto &a = args->items;
    if (name == "numpy.core.multiarray._reconstruct" ||
        name == "numpy._core.multiarray._reconstruct")
      return node(K::Array);
    if (name == "numpy.dtype") {
      if (a.empty())
        throw Error("ValueError", "empty dtype arguments");
      return node(K::Dtype, a[0]->text);
    }
    if (name == "numpy.core.numeric._frombuffer" ||
        name == "numpy._core.numeric._frombuffer") {
      if (a.size() != 4)
        throw Error("ValueError", "invalid numpy frombuffer arguments");
      auto n = node(K::Array);
      std::vector<std::byte> data(a[0]->text.size());
      std::memcpy(data.data(), a[0]->text.data(), data.size());
      n->array = make_array(dtype(a[1]), shape(a[2]), a[3]->text == "F",
                            std::move(data));
      return n;
    }
    if (name == "numpy.core.multiarray.scalar" ||
        name == "numpy._core.multiarray.scalar") {
      auto n = node(K::Array);
      std::vector<std::byte> data(a.at(1)->text.size());
      std::memcpy(data.data(), a[1]->text.data(), data.size());
      n->array = make_array(dtype(a.at(0)), {}, false, std::move(data));
      return n;
    }
    if (name == "_codecs.encode") {
      if (a.size() < 2 || a[1]->text != "latin1")
        throw Error("ValueError", "unsupported pickle byte encoding");
      std::string out;
      auto &s = a[0]->text;
      for (size_t i = 0; i < s.size(); ++i) {
        unsigned char c = s[i];
        if (c < 128)
          out += char(c);
        else if ((c == 0xc2 || c == 0xc3) && i + 1 < s.size()) {
          out +=
              char(((c & 31) << 6) | (static_cast<unsigned char>(s[++i]) & 63));
        } else
          throw Error("ValueError", "non latin1 pickle data");
      }
      return node(K::Bytes, out);
    }
    if (name == "__builtin__.bytes" || name == "builtins.bytes") {
      if (a.empty())
        return node(K::Bytes);
      if (a.size() == 1 && a[0]->kind == K::Bytes)
        return a[0];
      throw Error("ValueError", "unsupported bytes constructor arguments");
    }
    if (name == "copy_reg._reconstructor" || name == "copyreg._reconstructor") {
      if (a.size() != 3 || a[0]->kind != K::Global ||
          (a[1]->text != "__builtin__.object" &&
           a[1]->text != "builtins.object"))
        throw Error("ValueError", "unsupported pickle reconstructor base");
      auto n = node(K::Instance, a[0]->text);
      n->items.push_back(args);
      return n;
    }
    if (name == "collections.OrderedDict") {
      auto n = node(K::Dict);
      if (!a.empty())
        for (auto &p : a[0]->items)
          set(n, p->items.at(0), p->items.at(1));
      return n;
    }
    if (name == "builtins.set" || name == "__builtin__.set" ||
        name == "builtins.frozenset") {
      auto n = node(K::List);
      if (!a.empty())
        n->items = a[0]->items;
      return n;
    }
    throw Error("ValueError", "unsupported native pickle constructor: " + name);
  }

public:
  explicit Reader(const std::vector<std::byte> &input) : bytes(input) {}
  Pickle run() {
    while (pos < bytes.size()) {
      unsigned op = byte();
      switch (op) {
      case '.':
        return pop();
      case 0x80:
        if (byte() > 5)
          throw Error("ValueError", "unsupported pickle protocol");
        break;
      case 0x95: {
        auto size = little(8);
        if (size > bytes.size() - pos)
          throw Error("EOFError", "truncated pickle frame");
        break;
      }
      case '(':
        stack.push_back({});
        break;
      case '0':
        pop();
        break;
      case '1':
        marked();
        break;
      case '2':
        stack.push_back(top());
        break;
      case 'N':
        stack.push_back(node());
        break;
      case 0x88:
      case 0x89: {
        auto n = node(K::Bool);
        n->boolean = op == 0x88;
        stack.push_back(n);
        break;
      }
      case 'I': {
        auto s = line();
        if (s == "00" || s == "01") {
          auto n = node(K::Bool);
          n->boolean = s == "01";
          stack.push_back(n);
        } else
          stack.push_back(decimal_integer(s));
        break;
      }
      case 'L': {
        auto s = line();
        if (s.ends_with('L'))
          s.pop_back();
        stack.push_back(decimal_integer(s));
        break;
      }
      case 'J':
        stack.push_back(integer(static_cast<int32_t>(little(4))));
        break;
      case 'K':
        stack.push_back(integer(byte()));
        break;
      case 'M':
        stack.push_back(integer(little(2)));
        break;
      case 0x8a:
      case 0x8b: {
        size_t n = op == 0x8a ? byte() : little(4);
        if (n > 8) {
          stack.push_back(binary_integer(raw(n)));
          break;
        }
        uint64_t value = little(n);
        if (n && n < 8 && (value & (uint64_t(1) << (n * 8 - 1))))
          value |= (~uint64_t(0)) << (n * 8);
        stack.push_back(integer(std::bit_cast<int64_t>(value)));
        break;
      }
      case 'F': {
        auto n = node(K::Float);
        n->real = std::stod(line());
        stack.push_back(n);
        break;
      }
      case 'G': {
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i)
          v = (v << 8) | byte();
        auto n = node(K::Float);
        n->real = std::bit_cast<double>(v);
        stack.push_back(n);
        break;
      }
      case 'S': {
        auto s = line();
        if (s.size() < 2 || s.front() != s.back())
          throw Error("ValueError", "invalid pickle STRING");
        stack.push_back(node(K::String, escapes(s.substr(1, s.size() - 2))));
        break;
      }
      case 'V':
        stack.push_back(node(K::String, escapes(line(), true)));
        break;
      case 'U':
      case 'T':
      case 'X':
      case 0x8c:
      case 0x8d:
      case 'B':
      case 'C':
      case 0x8e:
      case 0x96: {
        size_t n = op == 'U' || op == 'C' || op == 0x8c     ? byte()
                   : op == 0x8d || op == 0x8e || op == 0x96 ? little(8)
                                                            : little(4);
        stack.push_back(node(op == 'B' || op == 'C' || op == 0x8e || op == 0x96
                                 ? K::Bytes
                                 : K::String,
                             raw(n)));
        break;
      }
      case ']':
        stack.push_back(node(K::List));
        break;
      case ')':
        stack.push_back(node(K::Tuple));
        break;
      case '}':
        stack.push_back(node(K::Dict));
        break;
      case 'l':
      case 't': {
        auto items = marked();
        auto n = node(op == 'l' ? K::List : K::Tuple);
        n->items = std::move(items);
        stack.push_back(n);
        break;
      }
      case 'd': {
        auto items = marked();
        if (items.size() % 2)
          throw Error("ValueError", "odd pickle dict entries");
        auto n = node(K::Dict);
        for (size_t i = 0; i < items.size(); i += 2)
          set(n, items[i], items[i + 1]);
        stack.push_back(n);
        break;
      }
      case 0x85:
      case 0x86:
      case 0x87: {
        size_t count = op - 0x84;
        auto n = node(K::Tuple);
        n->items.resize(count);
        while (count)
          n->items[--count] = pop();
        stack.push_back(n);
        break;
      }
      case 'a': {
        auto v = pop();
        top()->items.push_back(v);
        break;
      }
      case 'e': {
        auto items = marked();
        auto t = top();
        t->items.insert(t->items.end(), items.begin(), items.end());
        break;
      }
      case 's': {
        auto v = pop(), k = pop();
        set(top(), k, v);
        break;
      }
      case 'u': {
        auto items = marked();
        if (items.size() % 2)
          throw Error("ValueError", "odd pickle dict entries");
        for (size_t i = 0; i < items.size(); i += 2)
          set(top(), items[i], items[i + 1]);
        break;
      }
      case 'p':
        memo[std::stoull(line())] = top();
        break;
      case 'q': {
        auto i = byte();
        memo[i] = top();
        break;
      }
      case 'r': {
        auto i = little(4);
        memo[i] = top();
        break;
      }
      case 0x94:
        memo[memo.size()] = top();
        break;
      case 'g':
        stack.push_back(memo.at(std::stoull(line())));
        break;
      case 'h':
        stack.push_back(memo.at(byte()));
        break;
      case 'j':
        stack.push_back(memo.at(little(4)));
        break;
      case 'c': {
        auto module = line(), name = line();
        stack.push_back(node(K::Global, module + "." + name));
        break;
      }
      case 0x93: {
        auto name = pop(), module = pop();
        stack.push_back(node(K::Global, module->text + "." + name->text));
        break;
      }
      case 'R': {
        auto args = pop(), function = pop();
        stack.push_back(reduce(function, args));
        break;
      }
      case 'b': {
        auto state = pop();
        build(top(), state);
        break;
      }
      case 0x81: {
        auto args = pop(), type = pop();
        auto n = node(K::Instance, type->text);
        n->items.push_back(args);
        stack.push_back(n);
        break;
      }
      default:
        throw Error("ValueError",
                    "unsupported pickle opcode " + std::to_string(op));
      }
    }
    throw Error("EOFError", "pickle STOP missing");
  }
};
} // namespace
Pickle decode_pickle(const std::vector<std::byte> &bytes) {
  return Reader(bytes).run();
}
Pickle read_pickle(const std::filesystem::path &path) {
  std::ifstream file(path, std::ios::binary);
  if (!file)
    throw Error("FileNotFoundError", path.string());
  std::vector<char> bytes{std::istreambuf_iterator<char>(file), {}};
  std::vector<std::byte> data(bytes.size());
  std::memcpy(data.data(), bytes.data(), bytes.size());
  return decode_pickle(decompress_joblib(std::move(data)));
}
Cache pickle_array_fields(const Pickle &root,
                          const std::set<std::string> &fields) {
  Cache out;
  if (root->kind != PickleValue::Kind::Dict)
    throw Error("ValueError", "pickle root is not a dictionary");
  for (auto &[k, v] : root->entries)
    if (fields.empty() || fields.contains(k->text)) {
      if (!v->array)
        throw Error("ValueError",
                    "pickle field is not a numeric ndarray: " + k->text);
      out.emplace_back(k->text, *v->array);
    }
  return out;
}
} // namespace umr
namespace umr {
namespace {
Array object_array(const std::vector<std::string> &strings, bool none) {
  std::vector<std::byte> data;
  auto byte = [&](unsigned v) { data.push_back(std::byte(v)); };
  auto raw = [&](const std::string &s) {
    for (unsigned char c : s)
      byte(c);
  };
  auto little = [&](uint64_t v, int n) {
    for (int i = 0; i < n; ++i)
      byte((v >> (8 * i)) & 255);
  };
  auto integer = [&](int64_t v) {
    if (v >= 0 && v < 256) {
      byte('K');
      byte(v);
    } else if (v >= 0 && v < 65536) {
      byte('M');
      little(v, 2);
    } else {
      byte('J');
      little(v, 4);
    }
  };
  auto unicode = [&](const std::string &s) {
    byte('X');
    little(s.size(), 4);
    raw(s);
  };
  auto global = [&](const std::string &module, const std::string &name) {
    byte('c');
    raw(module);
    byte('\n');
    raw(name);
    byte('\n');
  };
  byte(0x80);
  byte(3);
  global("numpy.core.multiarray", "_reconstruct");
  global("numpy", "ndarray");
  integer(0);
  byte(0x85);
  byte('C');
  byte(1);
  byte('b');
  byte(0x87);
  byte('R');
  byte('(');
  integer(1);
  if (none)
    byte(')');
  else {
    integer(strings.size());
    byte(0x85);
  }
  global("numpy", "dtype");
  unicode("O8");
  byte(0x89);
  byte(0x88);
  byte(0x87);
  byte('R');
  byte('(');
  integer(3);
  unicode("|");
  byte('N');
  byte('N');
  byte('N');
  integer(-1);
  integer(-1);
  integer(63);
  byte('t');
  byte('b');
  byte(0x89);
  byte(']');
  if (none) {
    byte('N');
    byte('a');
  } else if (!strings.empty()) {
    byte('(');
    for (auto &s : strings)
      unicode(s);
    byte('e');
  }
  byte('t');
  byte('b');
  byte('.');
  return make_array(
      "|O", none ? std::vector<size_t>{} : std::vector<size_t>{strings.size()},
      false, std::move(data));
}
} // namespace
Array object_string_array(const std::vector<std::string> &strings) {
  return object_array(strings, false);
}
Array object_none_scalar() { return object_array({}, true); }
} // namespace umr
