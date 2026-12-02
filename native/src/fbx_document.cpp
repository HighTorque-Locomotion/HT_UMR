#include "umr/fbx_document.hpp"
#include <cstring>
#include <fstream>
#include <limits>
#include <zlib.h>
namespace umr {
const FbxNode *FbxNode::find(const std::string &name) const {
  for (auto &n : children)
    if (n.name == name)
      return &n;
  return nullptr;
}
const FbxNode *FbxDocument::find(const std::string &name) const {
  for (auto &n : nodes)
    if (n.name == name)
      return &n;
  return nullptr;
}
namespace {
struct TextReader {
  std::string text;
  size_t pos = 0;
  struct Token {
    std::string value;
    bool quoted = false;
  };
  Token current;
  size_t token_start = 0;
  void next() {
    while (pos < text.size()) {
      char c = text[pos];
      if (c == ' ' || c == '\t' || c == '\r') {
        ++pos;
        continue;
      }
      if (c == ';') {
        while (pos < text.size() && text[pos] != '\n')
          ++pos;
        continue;
      }
      break;
    }
    token_start = pos;
    current = {};
    if (pos == text.size())
      return;
    char c = text[pos++];
    if (c == '"') {
      current.quoted = true;
      while (pos < text.size()) {
        char x = text[pos++];
        if (x == '"')
          return;
        if (x == '\\' && pos < text.size() && text[pos] == '"')
          x = text[pos++];
        current.value += x;
      }
      throw Error("ValueError", "Unterminated ASCII FBX string");
    }
    if (std::string(":{},*\n").find(c) != std::string::npos) {
      current.value = c;
      return;
    }
    current.value = c;
    while (pos < text.size() &&
           std::string(" \t\r\n:;{},*").find(text[pos]) == std::string::npos)
      current.value += text[pos++];
  }
  bool is(const char *s) const { return !current.quoted && current.value == s; }
  void require(const char *s) {
    if (!is(s))
      throw Error("ValueError", std::string("Expected ASCII FBX token ") + s);
    next();
  }
  FbxProperty property() {
    FbxProperty p;
    if (current.quoted) {
      p.type = 'S';
      p.text = current.value;
    } else {
      size_t consumed = 0;
      try {
        if (current.value.find_first_of(".eE") != std::string::npos) {
          p.type = 'D';
          p.real = std::stod(current.value, &consumed);
        } else {
          p.type = 'L';
          p.integer = std::stoll(current.value, &consumed);
        }
      } catch (const std::exception &) {
        consumed = 0;
      }
      if (consumed != current.value.size() || !consumed) {
        p.type = 'S';
        p.text = current.value;
      }
    }
    next();
    return p;
  }
  FbxNode node() {
    FbxNode n;
    n.name = current.value;
    next();
    require(":");
    size_t property_start = token_start;
    bool array = false;
    size_t count = 0;
    if (is("*")) {
      array = true;
      next();
      count = std::stoull(current.value);
      next();
    }
    while ((!current.value.empty() || current.quoted) && !is("\n") &&
           !is("{") && !is("}")) {
      if (is(",")) {
        next();
        while (is("\n"))
          next();
        continue;
      }
      n.properties.push_back(property());
    }
    if (is("{")) {
      next();
      while (!is("}")) {
        if (current.value.empty() && !current.quoted)
          throw Error("ValueError", "Unclosed ASCII FBX node");
        if (is("\n")) {
          next();
          continue;
        }
        n.children.push_back(node());
      }
      next();
    }
    if (array) {
      auto child = n.find("a");
      if (!child || child->properties.size() != count)
        throw Error("ValueError", "ASCII FBX array count mismatch");
      FbxProperty a;
      bool integer = n.name == "PolygonVertexIndex" || n.name == "Indexes" ||
                     n.name.ends_with("Index") || n.name.ends_with("Indices");
      a.type = integer ? 'i' : 'd';
      for (auto &p : child->properties) {
        double v = p.type == 'D' ? p.real : double(p.integer);
        if (integer)
          a.integers.push_back(p.type == 'L' ? p.integer : int64_t(v));
        else
          a.numbers.push_back(v);
      }
      n.properties = {std::move(a)};
      n.children.clear();
    }
    // Preserve the pinned TextParser's Properties70 numeric conversion,
    // including its first-whitespace-to-underscore behavior in vector values.
    if (n.name == "P" && n.properties.size() >= 5 &&
        n.properties[1].type == 'S') {
      auto type = n.properties[1].text;
      bool vector = type == "Color" || type == "ColorRGB" ||
                    type == "Vector3D" || type == "Lcl Translation" ||
                    type == "Lcl Rotation" || type == "Lcl Scaling";
      bool scalar = type == "int" || type == "enum" || type == "bool" ||
                    type == "ULongLong" || type == "double" ||
                    type == "Number" || type == "FieldOfView";
      if (vector || scalar) {
        auto raw = text.substr(property_start, token_start - property_start);
        size_t begin = 0;
        for (int i = 0; i < 4; ++i) {
          auto delimiter = raw.find("\",", begin);
          if (delimiter == raw.npos) {
            begin = raw.size();
            break;
          }
          begin = delimiter + 2;
        }
        raw = raw.substr(begin);
        auto first = raw.find_first_not_of(" \t\r\n"),
             last = raw.find_last_not_of(" \t\r\n");
        raw = first == raw.npos ? "" : raw.substr(first, last - first + 1);
        auto space = raw.find_first_of(" \t\r\n");
        if (space != raw.npos)
          raw[space] = '_';
        std::vector<FbxProperty> values;
        size_t start = 0;
        do {
          auto end = vector ? raw.find(',', start) : raw.npos;
          auto token = raw.substr(start, end == raw.npos ? raw.size() - start
                                                         : end - start);
          FbxProperty value;
          value.type = 'D';
          try {
            value.real = std::stod(token);
          } catch (const std::exception &) {
            value.real = std::numeric_limits<double>::quiet_NaN();
          }
          values.push_back(value);
          if (end == raw.npos)
            break;
          start = end + 1;
        } while (true);
        n.properties.resize(4);
        n.properties.insert(n.properties.end(), values.begin(), values.end());
      }
    }
    if (n.properties.size() > 1 && n.properties[1].type == 'S') {
      auto &name = n.properties[1].text;
      auto sep = name.find("::");
      if (sep != name.npos && name.substr(0, sep).find_first_not_of(
                                  "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQR"
                                  "STUVWXYZ0123456789_") == name.npos)
        name = name.substr(sep + 2);
    }
    return n;
  }
  FbxDocument parse() {
    FbxDocument d;
    next();
    while (!current.value.empty() || current.quoted) {
      if (is("\n")) {
        next();
        continue;
      }
      d.nodes.push_back(node());
    }
    auto header = d.find("FBXHeaderExtension");
    auto v = header ? header->find("FBXVersion") : nullptr;
    if (!v || v->properties.empty())
      throw Error("ValueError", "Missing ASCII FBX version");
    d.version = v->properties[0].integer;
    if (d.version < 7000)
      throw Error("ValueError", "FBX version not supported");
    return d;
  }
};
struct Reader {
  std::vector<char> bytes;
  size_t offset = 0;
  uint32_t version = 0;
  void require(size_t n) const {
    if (n > bytes.size() - offset)
      throw Error("ValueError", "Truncated FBX binary");
  }
  template <class T> T get() {
    require(sizeof(T));
    T v;
    std::memcpy(&v, bytes.data() + offset, sizeof(T));
    offset += sizeof(T);
    return v;
  }
  std::string string(size_t n) {
    require(n);
    std::string s(bytes.data() + offset, n);
    offset += n;
    return s;
  }
  FbxProperty property() {
    FbxProperty p;
    p.type = get<char>();
    switch (p.type) {
    case 'Y':
      p.integer = get<int16_t>();
      break;
    case 'C':
      p.integer = get<uint8_t>() & 1;
      break;
    case 'I':
      p.integer = get<int32_t>();
      break;
    case 'L':
      p.integer = get<int64_t>();
      break;
    case 'F':
      p.real = get<float>();
      break;
    case 'D':
      p.real = get<double>();
      break;
    case 'S':
    case 'R': {
      auto n = get<uint32_t>();
      p.text = string(n);
      break;
    }
    case 'f':
    case 'd':
    case 'i':
    case 'l':
    case 'b':
    case 'c': {
      auto n = get<uint32_t>(), encoding = get<uint32_t>(),
           compressed = get<uint32_t>();
      size_t width = p.type == 'd' || p.type == 'l'   ? 8
                     : p.type == 'f' || p.type == 'i' ? 4
                                                      : 1;
      std::vector<char> raw(size_t(n) * width);
      if (encoding == 0) {
        require(raw.size());
        std::memcpy(raw.data(), bytes.data() + offset, raw.size());
        offset += raw.size();
      } else if (encoding == 1) {
        require(compressed);
        uLongf length = raw.size();
        auto result = uncompress(
            reinterpret_cast<Bytef *>(raw.data()), &length,
            reinterpret_cast<const Bytef *>(bytes.data() + offset), compressed);
        if (result != Z_OK || length != raw.size())
          throw Error("ValueError", "Invalid compressed FBX array");
        offset += compressed;
      } else
        throw Error("ValueError", "Unsupported FBX array encoding");
      for (size_t i = 0; i < n; ++i) {
        auto data = raw.data() + i * width;
        if (p.type == 'd') {
          double v;
          std::memcpy(&v, data, 8);
          p.numbers.push_back(v);
        } else if (p.type == 'f') {
          float v;
          std::memcpy(&v, data, 4);
          p.numbers.push_back(v);
        } else if (p.type == 'l') {
          int64_t v;
          std::memcpy(&v, data, 8);
          p.integers.push_back(v);
        } else if (p.type == 'i') {
          int32_t v;
          std::memcpy(&v, data, 4);
          p.integers.push_back(v);
        } else
          p.integers.push_back(uint8_t(*data) & 1);
      }
      break;
    }
    default:
      throw Error("ValueError", "Unknown FBX property type");
    }
    return p;
  }
  bool node(FbxNode &out) {
    uint64_t end, count, length;
    if (version >= 7500) {
      end = get<uint64_t>();
      count = get<uint64_t>();
      length = get<uint64_t>();
    } else {
      end = get<uint32_t>();
      count = get<uint32_t>();
      length = get<uint32_t>();
    }
    auto name_size = get<uint8_t>();
    if (end == 0)
      return false;
    if (end > bytes.size() || end < offset)
      throw Error("ValueError", "Invalid FBX node end offset");
    out.name = string(name_size);
    size_t begin = offset;
    for (uint64_t i = 0; i < count; ++i)
      out.properties.push_back(property());
    if (offset - begin != length)
      throw Error("ValueError", "FBX property byte length mismatch");
    while (offset < end) {
      FbxNode child;
      if (!node(child))
        break;
      out.children.push_back(std::move(child));
    }
    if (offset != end)
      throw Error("ValueError", "FBX child node extent mismatch");
    return true;
  }
};
} // namespace
FbxDocument read_fbx_document(const std::filesystem::path &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f)
    throw Error("FileNotFoundError", path.string());
  Reader r;
  r.bytes = {std::istreambuf_iterator<char>(f), {}};
  static const char magic[] = "Kaydara FBX Binary  \x00\x1a\x00";
  if (r.bytes.size() < 23 || std::memcmp(r.bytes.data(), magic, 23))
    return TextReader{std::string(r.bytes.begin(), r.bytes.end())}.parse();
  r.require(27);
  r.offset = 23;
  r.version = r.get<uint32_t>();
  FbxDocument d;
  d.version = r.version;
  while (r.offset + (r.version >= 7500 ? 25 : 13) <= r.bytes.size()) {
    FbxNode n;
    if (!r.node(n))
      break;
    d.nodes.push_back(std::move(n));
  }
  return d;
}
} // namespace umr
