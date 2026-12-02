#include "umr/value.hpp"
#include <algorithm>
#include <boost/multiprecision/cpp_int.hpp>
#include <cmath>
#include <map>
#include <regex>
#include <yaml.h>
namespace umr {
namespace {
std::string text(const yaml_char_t *p) {
  return p ? reinterpret_cast<const char *>(p) : "";
}
Value integer(std::string s) {
  s.erase(std::remove(s.begin(), s.end(), '_'), s.end());
  bool negative = false;
  if (!s.empty() && (s[0] == '-' || s[0] == '+')) {
    negative = s[0] == '-';
    s.erase(0, 1);
  }
  boost::multiprecision::cpp_int n = 0;
  if (s.find(':') != std::string::npos) {
    size_t start = 0;
    while (start < s.size()) {
      size_t end = s.find(':', start);
      if (end == std::string::npos)
        end = s.size();
      n = n * 60 + std::stoi(s.substr(start, end - start));
      start = end + 1;
    }
  } else {
    int base = 10;
    size_t pos = 0;
    if (s.starts_with("0x")) {
      base = 16;
      pos = 2;
    } else if (s.starts_with("0b")) {
      base = 2;
      pos = 2;
    } else if (s.size() > 1 && s[0] == '0') {
      base = 8;
      pos = 1;
    }
    for (; pos < s.size(); ++pos) {
      char c = s[pos];
      int d = c >= '0' && c <= '9'   ? c - '0'
              : c >= 'a' && c <= 'f' ? c - 'a' + 10
              : c >= 'A' && c <= 'F' ? c - 'A' + 10
                                     : -1;
      if (d < 0 || d >= base)
        throw Error("ValueError", "Invalid YAML integer");
      n *= base;
      n += d;
    }
  }
  if (negative)
    n = -n;
  return Value::integer(n.convert_to<std::string>());
}
Value scalar(std::string s, const std::string &tag, bool implicit) {
  static const std::regex boolean("^(yes|Yes|YES|no|No|NO|true|True|TRUE|false|"
                                  "False|FALSE|on|On|ON|off|Off|OFF)$");
  static const std::regex ints(
      "^([-+]?0b[0-1_]+|[-+]?0[0-7_]+|[-+]?(0|[1-9][0-9_]*)|[-+]?0x[0-9a-fA-F_]"
      "+|[-+]?[1-9][0-9_]*(:[0-5]?[0-9])+)$");
  static const std::regex floats(
      "^([-+]?([0-9][0-9_]*)\\.[0-9_]*([eE][-+][0-9]+)?|\\.[0-9][0-9_]*([eE][-+"
      "][0-9]+)?|[-+]?[0-9][0-9_]*(:[0-5]?[0-9])+\\.[0-9_]*|[-+]?\\.(inf|Inf|"
      "INF)|\\.(nan|NaN|NAN))$");
  std::string kind = tag;
  if (implicit) {
    if (s.empty() || s == "~" || s == "null" || s == "Null" || s == "NULL")
      kind = "tag:yaml.org,2002:null";
    else if (std::regex_match(s, boolean))
      kind = "tag:yaml.org,2002:bool";
    else if (std::regex_match(s, ints))
      kind = "tag:yaml.org,2002:int";
    else if (std::regex_match(s, floats))
      kind = "tag:yaml.org,2002:float";
    else
      kind = "tag:yaml.org,2002:str";
  }
  if (kind.empty() || kind == "!" || kind == "tag:yaml.org,2002:str")
    return Value::string(s);
  if (kind == "tag:yaml.org,2002:null")
    return {};
  if (kind == "tag:yaml.org,2002:bool") {
    std::transform(s.begin(), s.end(), s.begin(), ::tolower);
    if (s != "true" && s != "yes" && s != "on" && s != "false" && s != "no" &&
        s != "off")
      throw Error("KeyError", "Invalid YAML boolean");
    return Value::logical(s == "true" || s == "yes" || s == "on");
  }
  if (kind == "tag:yaml.org,2002:int")
    return integer(s);
  if (kind == "tag:yaml.org,2002:float") {
    s.erase(std::remove(s.begin(), s.end(), '_'), s.end());
    std::transform(s.begin(), s.end(), s.begin(), ::tolower);
    if (s == ".nan")
      return Value::floating(NAN);
    if (s == ".inf" || s == "+.inf")
      return Value::floating(INFINITY);
    if (s == "-.inf")
      return Value::floating(-INFINITY);
    if (s.find(':') != std::string::npos) {
      bool neg = s[0] == '-';
      if (s[0] == '-' || s[0] == '+')
        s.erase(0, 1);
      double n = 0;
      size_t start = 0;
      while (start < s.size()) {
        size_t end = s.find(':', start);
        if (end == std::string::npos)
          end = s.size();
        n = n * 60 + std::strtod(s.substr(start, end - start).c_str(), nullptr);
        start = end + 1;
      }
      return Value::floating(neg ? -n : n);
    }
    char *end = nullptr;
    double number = std::strtod(s.c_str(), &end);
    if (end == s.c_str() || *end)
      throw Error("ValueError", "Invalid YAML float");
    return Value::floating(number);
  }
  throw Error("ConstructorError", "YAML tag is not yet implemented: " + kind);
}
class Reader {
  yaml_parser_t parser{};
  yaml_event_t event{};
  bool live = false;
  std::map<std::string, Value> anchors;
  void next() {
    if (live)
      yaml_event_delete(&event);
    live = false;
    if (!yaml_parser_parse(&parser, &event))
      throw Error("ParserError",
                  parser.problem ? parser.problem : "Invalid YAML");
    live = true;
  }
  Value node(int depth) {
    if (depth > 990)
      throw Error("RecursionError", "YAML nesting exceeds recursion limit");
    if (event.type == YAML_ALIAS_EVENT) {
      auto name = text(event.data.alias.anchor);
      auto it = anchors.find(name);
      if (it == anchors.end())
        throw Error("ConstructorError",
                    "Undefined or recursive YAML alias: " + name);
      auto v = it->second;
      next();
      return v;
    }
    Value value;
    std::string anchor;
    if (event.type == YAML_SCALAR_EVENT) {
      anchor = text(event.data.scalar.anchor);
      value =
          scalar(std::string(reinterpret_cast<char *>(event.data.scalar.value),
                             event.data.scalar.length),
                 text(event.data.scalar.tag), event.data.scalar.plain_implicit);
      next();
    } else if (event.type == YAML_SEQUENCE_START_EVENT) {
      anchor = text(event.data.sequence_start.anchor);
      value = Value::array();
      next();
      while (event.type != YAML_SEQUENCE_END_EVENT)
        value.items.push_back(node(depth + 1));
      next();
    } else if (event.type == YAML_MAPPING_START_EVENT) {
      anchor = text(event.data.mapping_start.anchor);
      value = Value::object();
      Value own = Value::object();
      next();
      while (event.type != YAML_MAPPING_END_EVENT) {
        bool merge = event.type == YAML_SCALAR_EVENT &&
                     event.data.scalar.plain_implicit &&
                     text(event.data.scalar.value) == "<<";
        auto key = node(depth + 1);
        auto v = node(depth + 1);
        if (merge) {
          auto add = [&](const Value &source) {
            if (source.kind != Value::Kind::Object)
              throw Error("ConstructorError", "Expected merge mapping");
            for (auto &[k, x] : source.entries)
              value.set(k, x);
          };
          if (v.kind == Value::Kind::Array) {
            for (auto it = v.items.rbegin(); it != v.items.rend(); ++it)
              add(*it);
          } else
            add(v);
        } else {
          if (key.kind != Value::Kind::String)
            throw Error("ConstructorError",
                        "Non-string YAML config keys are not yet implemented");
          own.set(key.text, std::move(v));
        }
      }
      for (auto &[k, v] : own.entries)
        value.set(k, v);
      next();
    } else
      throw Error("ParserError", "Expected YAML node");
    if (!anchor.empty()) {
      if (anchors.contains(anchor))
        throw Error("ComposerError", "Duplicate YAML anchor");
      anchors.emplace(anchor, value);
    }
    return value;
  }

public:
  explicit Reader(const std::string &input) {
    if (!yaml_parser_initialize(&parser))
      throw std::bad_alloc();
    yaml_parser_set_input_string(
        &parser, reinterpret_cast<const unsigned char *>(input.data()),
        input.size());
  }
  ~Reader() {
    if (live)
      yaml_event_delete(&event);
    yaml_parser_delete(&parser);
  }
  Value read() {
    next();
    if (event.type != YAML_STREAM_START_EVENT)
      throw Error("ParserError", "Expected stream");
    next();
    if (event.type == YAML_STREAM_END_EVENT)
      return {};
    if (event.type != YAML_DOCUMENT_START_EVENT)
      throw Error("ParserError", "Expected document");
    next();
    auto result = node(0);
    if (event.type != YAML_DOCUMENT_END_EVENT)
      throw Error("ParserError", "Expected document end");
    next();
    if (event.type != YAML_STREAM_END_EVENT)
      throw Error("ComposerError", "Expected a single YAML document");
    return result;
  }
};
} // namespace
Value parse_yaml(const std::string &text) { return Reader(text).read(); }
} // namespace umr
