#include "umr/config.hpp"
#include <algorithm>
#include <cctype>
#include <fstream>
#include <set>
#include <sstream>
namespace umr {
namespace fs = std::filesystem;
namespace {
Value merge(Value base, const Value &child) {
  for (auto &[k, v] : child.entries) {
    if (k == "extends" || k == "_config_path" || k == "_config_dir")
      continue;
    auto *current = base.find(k);
    base.set(k, current && current->kind == Value::Kind::Object &&
                        v.kind == Value::Kind::Object
                    ? merge(*current, v)
                    : v);
  }
  return base;
}
fs::path resolve(const fs::path &p) {
  return fs::weakly_canonical(fs::absolute(p));
}
bool legacy(const std::string &s) {
  return s == "humanoid_retarget_defaults.json" ||
         s == "configs/humanoid_retarget_defaults.json" ||
         s == "robot_configs/humanoid_retarget_defaults.json";
}
fs::path config_path(const fs::path &p, const fs::path &root) {
  if (fs::exists(p))
    return resolve(p);
  fs::path relative;
  if (p.is_absolute()) {
    relative = p.lexically_relative(root / "configs");
    if (relative.empty() || *relative.begin() == "..")
      return resolve(p);
  } else {
    auto i = p.begin();
    if (i == p.end() || *i != "configs")
      return resolve(p);
    for (++i; i != p.end(); ++i)
      relative /= *i;
  }
  auto candidate = root / "robot_configs" / relative;
  return resolve(fs::exists(candidate) ? candidate : p);
}
Value read(const fs::path &p) {
  if (fs::is_directory(p))
    throw Error("IsADirectoryError", p.string());
  std::ifstream file(p);
  if (!file)
    throw Error(fs::exists(p) ? "PermissionError" : "FileNotFoundError",
                p.string());
  std::ostringstream text;
  text << file.rdbuf();
  auto suffix = p.extension().string();
  std::transform(suffix.begin(), suffix.end(), suffix.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  auto result = suffix == ".yaml" || suffix == ".yml" ? parse_yaml(text.str())
                                                      : parse_json(text.str());
  if (result.kind != Value::Kind::Object)
    throw Error("ValueError", "Config must be an object: " + p.string());
  return result;
}
Value load(const fs::path &raw, const fs::path &root, bool defaults,
           std::set<fs::path> &active) {
  auto path = config_path(raw, root);
  if (!active.insert(path).second)
    throw Error("RecursionError",
                "Recursive config inheritance: " + path.string());
  auto data = read(path);
  auto def = root / "humanoid_retarget_defaults.json";
  auto ptr = data.find("extends");
  Value ext = ptr ? *ptr : Value{};
  if (!ext.truth() && defaults && path != def && fs::exists(def))
    ext = Value::string(def.string());
  if (ext.truth()) {
    auto merged = Value::object();
    auto parents =
        ext.kind == Value::Kind::Array ? ext.items : std::vector<Value>{ext};
    for (auto &parent_value : parents) {
      if (parent_value.kind != Value::Kind::String)
        throw Error("ValueError",
                    "Config extends entries must be paths: " + path.string());
      auto value = parent_value.text;
      fs::path parent(value);
      if (!parent.is_absolute()) {
        if (legacy(parent.generic_string()) && fs::exists(def))
          parent = def;
        else {
          auto candidate = path.parent_path() / parent;
          parent = (fs::exists(candidate) || value.starts_with('.'))
                       ? candidate
                       : root / parent;
        }
      }
      merged = merge(merged, load(resolve(parent), root, false, active));
    }
    data = merge(merged, data);
  }
  data.set("_config_path", Value::string(path.string()));
  data.set("_config_dir", Value::string(path.parent_path().string()));
  active.erase(path);
  return data;
}
} // namespace
Value load_config(const fs::path &path, const fs::path &root, bool defaults) {
  std::set<fs::path> active;
  return load(path, resolve(root), defaults, active);
}
Value config_section(const Value &config, const std::string &name) {
  auto *v = config.find(name);
  if (!v || v->kind == Value::Kind::Null)
    return Value::object();
  if (v->kind != Value::Kind::Object)
    throw Error("ValueError", "Config section must be an object: " + name);
  return *v;
}
Value robot_config(const Value &config) {
  auto robot = config_section(config, "robot");
  auto has = [&](const char *key) {
    auto *v = robot.find(key);
    return v && v->truth();
  };
  for (auto key : {"name", "xml"})
    if (!has(key))
      throw Error("ValueError", std::string("Config requires robot.") + key);
  if (!has("point_cloud_center")) {
    if (has("root_body"))
      robot.set("point_cloud_center", *robot.find("root_body"));
    else
      throw Error("ValueError", "Config requires robot.point_cloud_center");
  }
  if (!has("sample_point_cloud_center") && has("sample_root_body"))
    robot.set("sample_point_cloud_center", *robot.find("sample_root_body"));
  return robot;
}
fs::path resolve_path(const std::string &value, const Value &config,
                      const fs::path &root) {
  fs::path p(value);
  if (p.is_absolute())
    return resolve(p);
  auto *dir = config.find("_config_dir");
  auto base = dir ? fs::path(dir->text) : root;
  auto candidate = resolve(base) / p;
  return resolve(fs::exists(candidate) || value.starts_with('.') ? candidate
                                                                 : root / p);
}
std::vector<std::string> list_of_args(const Value &obj) {
  std::vector<std::string> args;
  auto string = [](const Value &v) {
    if (v.kind == Value::Kind::String)
      return v.text;
    if (v.kind == Value::Kind::Bool)
      return std::string(v.boolean ? "True" : "False");
    if (v.kind == Value::Kind::Null)
      return std::string("None");
    return v.json();
  };
  for (auto &[k, v] : obj.entries) {
    auto flag = "--" + k;
    std::replace(flag.begin(), flag.end(), '_', '-');
    if (v.kind == Value::Kind::Null)
      continue;
    if (v.kind == Value::Kind::Bool) {
      if (v.boolean)
        args.push_back(flag);
      continue;
    }
    args.push_back(flag);
    if (v.kind == Value::Kind::Array) {
      for (auto &x : v.items)
        args.push_back(string(x));
    } else
      args.push_back(string(v));
  }
  return args;
}
} // namespace umr
