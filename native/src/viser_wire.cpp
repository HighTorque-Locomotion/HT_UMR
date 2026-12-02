#include "umr/viser_wire.hpp"
#include <bit>
#include <cstring>
#include <limits>
#include <zstd.h>
namespace umr {
namespace {
void byte(WireBytes &out, unsigned x) { out.push_back(std::byte(x)); }
void big(WireBytes &out, uint64_t x, int n) {
  for (int i = n - 1; i >= 0; --i)
    byte(out, x >> (8 * i));
}
void length(WireBytes &out, size_t n, int fixed, int limit, int medium,
            int large) {
  if (n < size_t(limit)) {
    byte(out, fixed | n);
    return;
  }
  if (n <= 65535) {
    byte(out, medium);
    big(out, n, 2);
    return;
  }
  if (n > UINT32_MAX)
    throw Error("OverflowError", "Messagepack container too large");
  byte(out, large);
  big(out, n, 4);
}
void pack(WireBytes &out, const Value &v, size_t depth) {
  if (depth > 128)
    throw Error("ValueError", "Messagepack nesting exceeds limit");
  switch (v.kind) {
  case Value::Kind::Null:
    byte(out, 0xc0);
    break;
  case Value::Kind::Bool:
    byte(out, v.boolean ? 0xc3 : 0xc2);
    break;
  case Value::Kind::Float:
    byte(out, 0xcb);
    big(out, std::bit_cast<uint64_t>(v.real), 8);
    break;
  case Value::Kind::Integer: {
    if (v.text.starts_with('-')) {
      int64_t x;
      try {
        x = std::stoll(v.text);
      } catch (...) {
        throw Error("OverflowError", "Messagepack integer outside int64");
      }
      if (x >= -32)
        byte(out, uint8_t(x));
      else if (x >= INT8_MIN) {
        byte(out, 0xd0);
        big(out, x, 1);
      } else if (x >= INT16_MIN) {
        byte(out, 0xd1);
        big(out, x, 2);
      } else if (x >= INT32_MIN) {
        byte(out, 0xd2);
        big(out, x, 4);
      } else {
        byte(out, 0xd3);
        big(out, x, 8);
      }
    } else {
      uint64_t x;
      try {
        x = std::stoull(v.text);
      } catch (...) {
        throw Error("OverflowError", "Messagepack integer outside uint64");
      }
      if (x <= 127)
        byte(out, x);
      else if (x <= 255) {
        byte(out, 0xcc);
        big(out, x, 1);
      } else if (x <= 65535) {
        byte(out, 0xcd);
        big(out, x, 2);
      } else if (x <= UINT32_MAX) {
        byte(out, 0xce);
        big(out, x, 4);
      } else {
        byte(out, 0xcf);
        big(out, x, 8);
      }
    }
    break;
  }
  case Value::Kind::Binary: {
    auto n = v.text.size();
    if (n <= 255) {
      byte(out, 0xc4);
      big(out, n, 1);
    } else if (n <= 65535) {
      byte(out, 0xc5);
      big(out, n, 2);
    } else {
      if (n > UINT32_MAX)
        throw Error("OverflowError", "Messagepack binary too large");
      byte(out, 0xc6);
      big(out, n, 4);
    }
    for (unsigned char c : v.text)
      byte(out, c);
    break;
  }
  case Value::Kind::String: {
    auto n = v.text.size();
    if (n < 32)
      byte(out, 0xa0 | n);
    else if (n <= 255) {
      byte(out, 0xd9);
      big(out, n, 1);
    } else
      length(out, n, 0, 0, 0xda, 0xdb);
    for (unsigned char c : v.text)
      byte(out, c);
    break;
  }
  case Value::Kind::Array:
    length(out, v.items.size(), 0x90, 16, 0xdc, 0xdd);
    for (auto &x : v.items)
      pack(out, x, depth + 1);
    break;
  case Value::Kind::Object:
    length(out, v.entries.size(), 0x80, 16, 0xde, 0xdf);
    for (auto &[k, x] : v.entries) {
      pack(out, Value::string(k), depth + 1);
      pack(out, x, depth + 1);
    }
    break;
  }
}
struct Reader {
  std::span<const std::byte> input;
  size_t pos = 0;
  std::vector<WireBytes> &buffers;
  uint64_t take(int n) {
    if (size_t(n) > input.size() - pos)
      throw Error("ValueError", "Truncated Messagepack value");
    uint64_t x = 0;
    while (n--)
      x = (x << 8) | std::to_integer<unsigned char>(input[pos++]);
    return x;
  }
  Value text(size_t n) {
    if (n > input.size() - pos)
      throw Error("ValueError", "Truncated Messagepack string");
    for (size_t i = 0; i < n;) {
      auto c = std::to_integer<unsigned char>(input[pos + i++]);
      if (c < 128)
        continue;
      int extra = c >= 0xc2 && c <= 0xdf   ? 1
                  : c >= 0xe0 && c <= 0xef ? 2
                  : c >= 0xf0 && c <= 0xf4 ? 3
                                           : -1;
      if (extra < 0 || size_t(extra) > n - i)
        throw Error("UnicodeDecodeError", "Invalid Messagepack UTF-8");
      uint32_t code = c & ((1u << (6 - extra)) - 1);
      for (int j = 0; j < extra; ++j) {
        auto next = std::to_integer<unsigned char>(input[pos + i++]);
        if ((next & 0xc0) != 0x80)
          throw Error("UnicodeDecodeError", "Invalid Messagepack UTF-8");
        code = (code << 6) | (next & 63);
      }
      if ((extra == 2 && code < 0x800) || (extra == 3 && code < 0x10000) ||
          (code >= 0xd800 && code <= 0xdfff) || code > 0x10ffff)
        throw Error("UnicodeDecodeError", "Invalid Messagepack UTF-8");
    }
    auto v = Value::string(
        std::string(reinterpret_cast<const char *>(input.data() + pos), n));
    pos += n;
    return v;
  }
  Value array(size_t n, size_t depth) {
    if (n > input.size() - pos)
      throw Error("ValueError", "Truncated Messagepack array");
    auto v = Value::array();
    v.items.reserve(n);
    while (n--)
      v.items.push_back(read(depth + 1));
    return v;
  }
  Value map(size_t n, size_t depth) {
    if (n > (input.size() - pos) / 2)
      throw Error("ValueError", "Truncated Messagepack map");
    auto v = Value::object();
    while (n--) {
      auto key = read(depth + 1);
      if (key.kind != Value::Kind::String)
        throw Error("ValueError", "Viewer message map key must be text");
      v.set(key.text, read(depth + 1));
    }
    return v;
  }
  Value read(size_t depth = 0) {
    if (depth > 128)
      throw Error("ValueError", "Messagepack nesting exceeds limit");
    unsigned tag = take(1);
    if (tag <= 127)
      return Value::integer(std::to_string(tag));
    if (tag >= 224)
      return Value::integer(std::to_string(int(tag) - 256));
    if ((tag & 0xe0) == 0xa0)
      return text(tag & 31);
    if ((tag & 0xf0) == 0x90)
      return array(tag & 15, depth);
    if ((tag & 0xf0) == 0x80)
      return map(tag & 15, depth);
    switch (tag) {
    case 0xc0:
      return {};
    case 0xc2:
    case 0xc3:
      return Value::logical(tag == 0xc3);
    case 0xca:
      return Value::floating(std::bit_cast<float>(uint32_t(take(4))));
    case 0xcb:
      return Value::floating(std::bit_cast<double>(take(8)));
    case 0xcc:
    case 0xcd:
    case 0xce:
    case 0xcf:
      return Value::integer(std::to_string(take(1 << (tag - 0xcc))));
    case 0xd0:
    case 0xd1:
    case 0xd2:
    case 0xd3: {
      int n = 1 << (tag - 0xd0);
      auto x = take(n);
      if (n < 8 && (x & (uint64_t(1) << (n * 8 - 1))))
        x |= ~uint64_t(0) << (n * 8);
      return Value::integer(std::to_string(std::bit_cast<int64_t>(x)));
    }
    case 0xd9:
    case 0xda:
    case 0xdb:
      return text(take(1 << (tag - 0xd9)));
    case 0xdc:
    case 0xdd:
      return array(take(tag == 0xdc ? 2 : 4), depth);
    case 0xde:
    case 0xdf:
      return map(take(tag == 0xde ? 2 : 4), depth);
    case 0xc4:
    case 0xc5:
    case 0xc6: {
      size_t n = take(1 << (tag - 0xc4));
      if (n > input.size() - pos)
        throw Error("ValueError", "Truncated Messagepack binary");
      auto v = Value::object();
      v.set("__binary_index", Value::integer(std::to_string(buffers.size())));
      v.set("dtype", Value::string("|u1"));
      buffers.emplace_back(input.begin() + pos, input.begin() + pos + n);
      pos += n;
      return v;
    }
    default:
      throw Error("ValueError", "Unsupported viewer Messagepack tag");
    }
  }
};
} // namespace
WireBytes encode_viser_metadata(const Value &value) {
  WireBytes out;
  pack(out, value, 0);
  return out;
}
Value decode_viser_message(std::span<const std::byte> bytes,
                           std::vector<WireBytes> &buffers) {
  Reader reader{bytes, 0, buffers};
  auto v = reader.read();
  if (reader.pos != bytes.size())
    throw Error("ValueError", "Trailing Messagepack data");
  return v;
}
WireBytes encode_viser_window(const Value &messages, double timestamp,
                              const std::vector<WireBytes> &buffers) {
  Value root = Value::object();
  root.set("messages", messages);
  root.set("timestampSec", Value::floating(timestamp));
  auto lengths = Value::array();
  for (auto &b : buffers)
    lengths.items.push_back(Value::integer(std::to_string(b.size())));
  root.set("binaryBufferLengths", lengths);
  auto inner = encode_viser_metadata(root);
  WireBytes compressed(ZSTD_compressBound(inner.size()));
  auto n = ZSTD_compress(compressed.data(), compressed.size(), inner.data(),
                         inner.size(), 1);
  if (ZSTD_isError(n))
    throw Error("RuntimeError", ZSTD_getErrorName(n));
  compressed.resize(n);
  WireBytes out;
  for (auto size : {inner.size(), compressed.size()})
    for (int i = 0; i < 8; ++i)
      byte(out, size >> (8 * i));
  out.insert(out.end(), compressed.begin(), compressed.end());
  for (auto &b : buffers) {
    while (out.size() % 8)
      byte(out, 0);
    out.insert(out.end(), b.begin(), b.end());
  }
  return out;
}
} // namespace umr
