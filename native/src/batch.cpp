#include "umr/batch.hpp"
#include "umr/batch_log.hpp"
#include <iomanip>
#include <sstream>
#include "umr/arguments.hpp"
#include "umr/correspondence_dataset.hpp"
#include "umr/motion.hpp"
#include "umr/pipeline.hpp"
#include "umr/process.hpp"
#include "umr/source_setup.hpp"
#include <algorithm>
#include <cmath>
#include <fnmatch.h>
#include <fstream>
#include <regex>
#include <set>
#include <thread>
namespace umr {
namespace fs = std::filesystem;
namespace {
Value get(const Value &v, const std::string &k, Value fallback = {}) {
  auto *p = v.find(k);
  return p ? *p : fallback;
}
std::string str(const Value &v) {
  if (v.kind == Value::Kind::String)
    return v.text;
  if (v.kind == Value::Kind::Null)
    return "None";
  if (v.kind == Value::Kind::Bool)
    return v.boolean ? "True" : "False";
  return v.json();
}
std::string text(const Value &v, const char *k, std::string fallback = {}) {
  return str(get(v, k, Value::string(fallback)));
}
int64_t integer(const Value &v) {
  if (v.kind == Value::Kind::Bool)
    return v.boolean;
  if (v.kind == Value::Kind::Float)
    return int64_t(v.real);
  return std::stoll(v.text);
}
Value clean(Value v) {
  if (v.kind == Value::Kind::Object) {
    std::erase_if(v.entries, [](auto &p) { return p.first.starts_with('_'); });
    for (auto &[k, x] : v.entries)
      x = clean(x);
  } else if (v.kind == Value::Kind::Array)
    for (auto &x : v.items)
      x = clean(x);
  return v;
}
Value merge(Value base, const Value &override) {
  for (auto &[key, value] : override.entries) {
    auto *p = base.find(key);
    base.set(key, p && p->kind == Value::Kind::Object &&
                          value.kind == Value::Kind::Object
                      ? merge(*p, value)
                      : value);
  }
  return base;
}
Value &section(Value &v, const std::string &key) {
  if (!v.find(key))
    v.set(key, Value::object());
  auto *p = v.find(key);
  if (p->kind != Value::Kind::Object)
    throw Error("TypeError", "Expected configuration object: " + key);
  return *p;
}
std::string lower(std::string s) {
  for (char &c : s)
    c = std::tolower(static_cast<unsigned char>(c));
  return s;
}
std::string trim(std::string s) {
  auto a = s.find_first_not_of(" \n\r\t"), b = s.find_last_not_of(" \n\r\t");
  return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}
std::string pattern_list_repr(const std::vector<std::string> &patterns) {
  std::string out = "[";
  for (size_t i = 0; i < patterns.size(); ++i) {
    if (i)
      out += ", ";
    const auto &p = patterns[i];
    char quote =
        p.find('\'') != std::string::npos && p.find('"') == std::string::npos
            ? '"'
            : '\'';
    out += quote;
    for (unsigned char c : p) {
      if (c == quote || c == '\\') {
        out += '\\';
        out += c;
      } else if (c == '\n')
        out += "\\n";
      else if (c == '\r')
        out += "\\r";
      else if (c == '\t')
        out += "\\t";
      else if (c < 32 || c == 127) {
        const char *hex = "0123456789abcdef";
        out += "\\x";
        out += hex[c >> 4];
        out += hex[c & 15];
      } else
        out += c;
    }
    out += quote;
  }
  return out + "]";
}
std::string boneseed_variant(const fs::path &path) {
  std::set<std::string> names;
  for (auto p = path;; p = p.parent_path()) {
    names.insert(p.filename().string());
    if (p == p.parent_path())
      break;
  }
  if (names.contains("motions_uniform"))
    return "uniform";
  if (names.contains("motions_proportional") || names.contains("motions"))
    return "proportional";
  return {};
}
std::string fast_boneseed_name(const fs::path &path) {
  if (lower(path.extension().string()) != ".bvh")
    return {};
  auto variant = boneseed_variant(path);
  if (variant == "uniform")
    return "soma_uniform";
  if (variant.empty())
    return {};
  std::smatch match;
  auto name = path.filename().string();
  if (!std::regex_search(
          name, match,
          std::regex("__(A[0-9]+)(?:_M)?\\.bvh$", std::regex::icase)))
    throw Error(
        "ValueError",
        "BONES-SEED proportional BVH filename has no '__Axxx' actor ID: " +
            path.string());
  auto actor = match[1].str();
  for (char &c : actor)
    c = std::toupper(static_cast<unsigned char>(c));
  return "soma_" + actor;
}
Value strings(const std::vector<std::string> &values) {
  auto v = Value::array();
  for (auto &s : values)
    v.items.push_back(Value::string(s));
  return v;
}
fs::path resolved_path(const fs::path &p) {
  return fs::weakly_canonical(fs::absolute(p));
}
Value read_json(const fs::path &file) {
  std::ifstream in(file);
  if (!in)
    return Value::object();
  auto value = parse_json({std::istreambuf_iterator<char>(in), {}});
  if (value.kind != Value::Kind::Object)
    throw Error("ValueError",
                "Batch config must be an object: " + file.string());
  return value;
}
fs::path batch_path(const Value &raw, const Value &fallback,
                    const fs::path &config, const fs::path &root) {
  auto p = fs::path(str(raw.kind == Value::Kind::Null ? fallback : raw));
  if (p.is_absolute())
    return resolved_path(p);
  auto candidate = resolved_path(config).parent_path() / p;
  return resolved_path(fs::exists(candidate) || p.string().starts_with('.')
                           ? candidate
                           : root / p);
}
bool flat(const fs::path &p) {
  return fs::is_directory(p) &&
         (fs::exists(p / "smpl_pose_axis_angle.npy") ||
          fs::exists(p / "pose_aa.npy")) &&
         (fs::exists(p / "transl.npy") || fs::exists(p / "trans.npy"));
}
// pathlib glob matches one path component at a time. ** is recursive and may
// consume zero components; hidden files remain eligible (unlike shell glob).
bool matches(const std::vector<std::string> &parts, size_t i,
             const std::vector<std::string> &pattern, size_t j) {
  if (j == pattern.size())
    return i == parts.size();
  if (pattern[j] == "**") {
    if (matches(parts, i, pattern, j + 1))
      return true;
    return i < parts.size() && matches(parts, i + 1, pattern, j);
  }
  return i < parts.size() &&
         fnmatch(pattern[j].c_str(), parts[i].c_str(), 0) == 0 &&
         matches(parts, i + 1, pattern, j + 1);
}
std::vector<std::string> components(const fs::path &p) {
  std::vector<std::string> v;
  for (auto &x : p)
    if (x != ".")
      v.push_back(x.string());
  return v;
}
Value absolute_config(const Value &original, const fs::path &root) {
  auto result = clean(original);
  if (get(result, "smplx_model_dir").kind != Value::Kind::Null)
    result.set("smplx_model_dir",
               Value::string(resolve_path(str(*result.find("smplx_model_dir")),
                                          original, root)
                                 .string()));
  auto robot = robot_config(result);
  robot.set("xml",
            Value::string(resolve_path(str(*robot_config(original).find("xml")),
                                       original, root)
                              .string()));
  result.set("robot", robot);
  return result;
}
std::vector<std::string> gpu_ids(Value v) {
  auto s = lower(trim(v.truth() ? str(v) : "auto"));
  if (s.empty() || s == "none" || s == "cpu" || s == "off")
    return {};
  std::vector<std::string> ids;
  if (s == "auto") {
    try {
      ChildProcess child(
          {"nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"});
      child.close_input();
      std::string line;
      while (child.read_line(line))
        if (!trim(line).empty())
          ids.push_back(trim(line));
      if (child.wait())
        return {};
    } catch (...) {
      return {};
    }
    return ids;
  }
  size_t start = 0;
  for (;;) {
    auto end = s.find(',', start);
    auto item = trim(s.substr(start, end - start));
    if (!item.empty())
      ids.push_back(item);
    if (end == std::string::npos)
      break;
    start = end + 1;
  }
  return ids;
}
} // namespace
Value parse_batch_arguments(const std::vector<std::string> &argv,
                            const fs::path &root) {
  const char *schema =
#include "umr/batch_argument_schema.inc"
      ;
  auto spec = parse_json(schema);
  for (auto &flag : spec.find("flags")->items)
    if (text(flag, "dest") == "batch_config")
      flag.set("default",
               Value::string(
                   (root / "humanoid_retarget_defaults_batch.json").string()));
  return parse_schema_arguments(argv, spec);
}
std::vector<fs::path>
discover_batch_motions(const fs::path &folder,
                       const std::vector<std::string> &patterns, bool recursive,
                       bool include_flat) {
  std::vector<std::vector<std::string>> compiled;
  bool deep = recursive;
  for (auto &pattern : patterns) {
    fs::path p(pattern);
    if (p.is_absolute())
      throw Error("NotImplementedError",
                  "Non-relative patterns are unsupported");
    auto parts = components(p);
    for (auto &part : parts)
      if (part.find("**") != std::string::npos && part != "**")
        throw Error(
            "ValueError",
            "Invalid pattern: '**' can only be an entire path component");
    if (recursive)
      parts.insert(parts.begin(), "**");
    deep = deep || parts.size() > 1;
    compiled.push_back(std::move(parts));
  }
  std::set<fs::path> found;
  auto visit = [&](const fs::directory_entry &e) {
    auto rel = e.path().lexically_relative(folder);
    auto parts = components(rel);
    if (e.is_regular_file())
      for (auto &pattern : compiled)
        if (matches(parts, 0, pattern, 0)) {
          found.insert(resolved_path(e.path()));
          break;
        }
    if (include_flat && flat(e.path()) && (recursive || parts.size() == 1))
      found.insert(resolved_path(e.path()));
  };
  if (deep) {
    for (auto &e : fs::recursive_directory_iterator(
             folder, fs::directory_options::skip_permission_denied))
      visit(e);
  } else
    for (auto &e : fs::directory_iterator(folder))
      visit(e);
  return {found.begin(), found.end()};
}
std::string batch_motion_stem(const fs::path &p, const fs::path &folder) {
  auto rel = p.lexically_relative(folder);
  if (rel.empty() || *rel.begin() == "..")
    rel = p.filename();
  rel.replace_extension();
  auto s = rel.generic_string();
  std::string replaced;
  for (char c : s)
    replaced += c == '/' ? "__" : std::string(1, c);
  return std::regex_replace(replaced, std::regex("[^A-Za-z0-9_.-]+"), "_");
}
Value batch_template_config(const Value &base, const fs::path &motion,
                            const Value &overrides, const fs::path &root) {
  auto config = absolute_config(base, root);
  auto &m = section(config, "motion");
  m = merge(m, overrides);
  m.set("data", Value::string(motion.string()));
  m.set("seq_key", Value::string(motion.stem().string()));
  m.set("seq_index", Value::integer("0"));
  auto t = config_section(config, "smpl_template");
  if (lower(motion.extension().string()) == ".npz" &&
      lower(text(t, "source", "motion")) == "motion") {
    auto arrays =
        load_cache_fields(motion, {"betas", "beta", "gender", "model_type"});
    auto find = [&](const char *k) -> const Array * {
      for (auto &[name, a] : arrays)
        if (name == k)
          return &a;
      return nullptr;
    };
    auto *beta = find("betas");
    if (!beta)
      beta = find("beta");
    std::vector<float> betas(10);
    if (beta) {
      auto v = array_tensor(*beta).to(at::kFloat).contiguous().reshape({-1});
      for (int64_t i = 0; i < std::min<int64_t>(10, v.numel()); ++i)
        betas[i] = v.data_ptr<float>()[i];
    }
    auto scalar = [&](const char *k, const std::string &fallback) {
      auto *a = find(k);
      if (!a)
        return fallback;
      auto copy = *a;
      copy.shape.clear();
      copy.strides.clear();
      copy.nbytes = copy.itemsize;
      return unicode_scalar_text(copy);
    };
    t.set("source", Value::string("manual"));
    t.set("type",
          Value::string(lower(scalar("model_type", text(t, "type", "smplx")))));
    if (get(t, "use_gender", Value::logical(true)).truth())
      t.set("gender", Value::string(lower(
                          scalar("gender", text(t, "gender", "neutral")))));
    bool zero = std::all_of(betas.begin(), betas.end(),
                            [](float x) { return std::abs(x) <= 1e-8; });
    if (get(t, "use_betas", Value::logical(true)).truth() && !zero) {
      auto b = Value::array();
      for (auto x : betas)
        b.items.push_back(Value::floating(x));
      t.set("betas", b);
    } else {
      t.set("use_betas", Value::logical(false));
      std::erase_if(t.entries, [](auto &kv) {
        return kv.first == "betas" || kv.first == "beta";
      });
    }
    config.set("smpl_template", t);
  }
  return config;
}
Value boneseed_template_configs(const Value &base, const fs::path &folder,
                                const Value &batch, const fs::path &root) {
  auto enabled = get(batch, "boneseed_preload_templates", Value::logical(true));
  if (enabled.kind == Value::Kind::Bool && !enabled.boolean)
    return Value::object();
  auto resolve = [&](Value value) {
    if (value.kind != Value::Kind::String)
      throw Error("TypeError", "expected path string");
    std::string s = value.text;
    if ((s == "~" || s.starts_with("~/")) && getenv("HOME"))
      s = std::string(getenv("HOME")) + s.substr(1);
    fs::path p = s;
    return resolved_path(p.is_absolute() ? p : root / p);
  };
  fs::path shape, boneseed;
  std::string variant;
  if (get(batch, "correspondence_shape_root").truth()) {
    shape = resolve(*batch.find("correspondence_shape_root"));
    variant = shape.filename().string().find("uniform") != std::string::npos
                  ? "uniform"
                  : "proportional";
    boneseed = shape.parent_path().parent_path();
  } else {
    variant = boneseed_variant(folder);
    if (variant.empty())
      return Value::object();
    for (auto p = resolved_path(folder);; p = p.parent_path()) {
      if (fs::is_directory(p / "shapes")) {
        boneseed = p;
        break;
      }
      if (p == p.parent_path())
        break;
    }
    if (boneseed.empty())
      throw Error(
          "FileNotFoundError",
          "Could not find the BONES-SEED root containing shapes/ above " +
              folder.string());
    shape = boneseed / "shapes" /
            (variant == "uniform" ? "soma_uniform_fit_mhr_params"
                                  : "soma_proportion_fit_mhr_params");
  }
  auto assets_override = get(batch, "correspondence_soma_assets");
  if (!assets_override.truth() && getenv("UMR_SOMA_ASSETS_PATH"))
    assets_override = Value::string(getenv("UMR_SOMA_ASSETS_PATH"));
  auto assets = assets_override.truth() ? resolve(assets_override)
                                        : boneseed / "soma_assets";
  if (!fs::is_directory(shape))
    throw Error("FileNotFoundError",
                "BONES-SEED shape directory not found: " + shape.string());
  if (!fs::is_directory(assets))
    throw Error(
        "FileNotFoundError",
        "BONES-SEED SOMA asset directory not found: " + assets.string() +
            ". See sample_data/bones-seed/README.md.");
  std::vector<fs::path> paths;
  if (variant == "uniform")
    paths.push_back(shape / "soma_base_fit_mhr_params.npz");
  else {
    for (auto &entry : fs::directory_iterator(shape))
      if (entry.path().filename().string().starts_with("A") &&
          entry.path().extension() == ".npz")
        paths.push_back(entry.path());
    std::sort(paths.begin(), paths.end());
  }
  auto configs = Value::object();
  for (auto &p : paths) {
    if (!fs::is_regular_file(p))
      continue;
    std::string actor = variant == "uniform" ? "" : p.stem().string();
    for (char &c : actor)
      c = std::toupper(static_cast<unsigned char>(c));
    auto name = variant == "uniform" ? "soma_uniform" : "soma_" + actor;
    auto cfg = absolute_config(base, root),
         t = config_section(cfg, "smpl_template");
    t.set("source", Value::string("shape"));
    t.set("type", Value::string("soma"));
    t.set("name", Value::string(name));
    t.set("soma_actor_id", Value::string(actor));
    t.set("soma_shape_params_path", Value::string(resolved_path(p).string()));
    t.set("soma_assets_path", Value::string(resolved_path(assets).string()));
    t.set("soma_lod", get(t, "soma_lod", Value::string("mid")));
    t.set("soma_shape_variant", Value::string(variant));
    t.set("use_betas", Value::logical(false));
    t.set("use_gender", Value::logical(false));
    cfg.set("smpl_template", t);
    section(section(cfg, "correspondence"), "train")
        .set("template_name", Value::string(name));
    section(cfg, "motion")
        .set("seq_key", Value::string(actor.empty() ? name : actor));
    section(cfg, "motion").set("seq_index", Value::integer("0"));
    configs.set(name, cfg);
  }
  if (configs.entries.empty())
    throw Error("FileNotFoundError", "No BONES-SEED " + variant +
                                         " shape files (" +
                                         (variant == "uniform"
                                              ? "soma_base_fit_mhr_params.npz"
                                              : "A*.npz") +
                                         ") found in " +
                                         shape.string());
  return configs;
}
Value describe_batch(const Value &args, const fs::path &root) {
  auto base = load_config(text(args, "config"), root);
  fs::path batch_file = text(args, "batch_config");
  auto batch_config = read_json(batch_file), shared = clean(batch_config);
  std::erase_if(shared.entries, [](auto &kv) {
    return kv.first == "batch" || kv.first == "motion";
  });
  base = merge(base, shared);
  auto batch = config_section(batch_config, "batch"),
       motion_overrides = config_section(batch_config, "motion"),
       retarget = config_section(batch_config, "retarget");
  auto folder = batch_path(
      get(args, "motion_folder"),
      get(batch, "motion_folder", Value::string("sample_data/lafan1_smplx")),
      batch_file, root);
  if (!fs::exists(folder))
    throw Error("FileNotFoundError",
                "Motion folder not found: " + folder.string());
  auto pattern = get(args, "pattern");
  if (!pattern.truth())
    pattern = get(batch, "patterns");
  std::vector<std::string> patterns;
  if (pattern.kind == Value::Kind::Null)
    patterns = {"*.npz", "*.bvh"};
  else if (pattern.kind == Value::Kind::String)
    patterns = {pattern.text};
  else if (pattern.kind == Value::Kind::Array)
    for (auto &v : pattern.items)
      patterns.push_back(str(v));
  else
    throw Error("ValueError",
                "batch.patterns must be a string or list of strings.");
  auto recursive = get(args, "recursive");
  bool recurse = recursive.kind != Value::Kind::Null
                     ? recursive.truth()
                     : get(batch, "recursive", Value::logical(false)).truth();
  auto workers = get(args, "workers");
  if (!workers.truth())
    workers = get(batch, "workers",
                  Value::integer(std::to_string(std::max(
                      1u, std::min(4u, std::thread::hardware_concurrency())))));
  auto choose = [&](const char *key, Value fallback) {
    auto v = get(args, key);
    return v.kind == Value::Kind::Null ? get(batch, key, fallback) : v;
  };
  auto corr_workers = choose("correspondence_workers",
                             Value::integer(std::to_string(std::max<int64_t>(
                                 1, std::min<int64_t>(2, integer(workers))))));
  auto threads = choose("retarget_cpu_threads", Value::integer("1"));
  auto gpus = gpu_ids(choose("retarget_gpus", Value::string("auto")));
  auto out = batch_path(
      get(args, "output_root"),
      get(batch, "output_root", Value::string("output/batch_retarget")),
      batch_file, root);
  auto temp = get(args, "temp_config_root");
  if (temp.kind == Value::Kind::Null)
    temp = get(batch, "temp_config_root");
  bool keep = get(args, "keep_temp_configs").truth() ||
              get(batch, "keep_temp_configs").truth() || temp.truth();
  // Caller allocates the same temporary-directory lifetime as the Python main.
  auto temp_root =
      temp.kind != Value::Kind::Null ? batch_path(temp, temp, batch_file, root)
      : keep ? batch_path({}, Value::string("output/batch_retarget_configs"),
                          batch_file, root)
             : fs::path();
  bool summary_inventory =
      get(args, "inventory_summary").kind != Value::Kind::Null;
  bool full_inventory = get(args, "motion_inventory").kind != Value::Kind::Null;
  if (summary_inventory && full_inventory)
    throw Error(
        "ValueError",
        "--inventory-summary and --motion-inventory are mutually exclusive");
  auto expand = [](std::string path) {
    if (path == "~" || path.starts_with("~/")) {
      auto *home = getenv("HOME");
      if (home)
        path = std::string(home) + path.substr(1);
    }
    return resolved_path(path);
  };
  std::vector<fs::path> motions;
  auto preloaded = (!summary_inventory && !full_inventory)
                       ? boneseed_template_configs(base, folder, batch, root)
                       : Value::object();
  Value inventory_templates = Value::object();
  std::map<std::string, std::string> inventory_names;
  if (summary_inventory || full_inventory) {
    auto file = expand(text(args, summary_inventory ? "inventory_summary"
                                                    : "motion_inventory"));
    if (!fs::exists(file))
      throw Error("FileNotFoundError", file.string());
    auto inventory = read_json(file);
    auto records = get(inventory, "templates", Value::object());
    if (records.kind != Value::Kind::Object || records.entries.empty())
      throw Error("ValueError", "Inventory has no templates: " + file.string());
    if (summary_inventory) {
      for (auto &[name, item] : records.entries)
        motions.push_back(expand(text(item, "example_motion")));
    } else {
      auto items = get(inventory, "motion_templates", Value::array());
      if (items.kind != Value::Kind::Array || items.items.empty())
        throw Error("ValueError", "Motion inventory has no motion_templates: " +
                                      file.string());
      for (auto &item : items.items) {
        auto path = expand(text(item, "motion"));
        motions.push_back(path);
        inventory_names[path.string()] = text(item, "template");
      }
      inventory_templates = records;
    }
  } else if (preloaded.entries.empty())
    motions =
        discover_batch_motions(folder, patterns, recurse,
                               get(batch, "include_flat_smplx_dirs").truth());
  auto limit = integer(get(args, "limit", Value::integer("0")));
  if (limit > 0 && size_t(limit) < motions.size())
    motions.resize(limit);
  if (motions.empty() && preloaded.entries.empty())
    throw Error("FileNotFoundError",
                "No motion files found in " + folder.string());
  for (auto key : {"start", "end", "stride", "max_frames"})
    if (get(args, key).kind != Value::Kind::Null)
      motion_overrides.set(key, *args.find(key));
  auto robot = robot_config(base);
  auto robot_name = text(robot, "name");
  auto result_root = out / robot_name,
       config_root = temp_root.empty() ? fs::path() : temp_root / robot_name;
  auto entries = Value::array(), templates = preloaded,
       inventory_configs = Value::object();
  for (auto &[expected, item] : inventory_templates.entries) {
    auto cfg = batch_template_config(base, expand(text(item, "example_motion")),
                                     motion_overrides, root);
    auto computed = correspondence_template_config(cfg, root).name;
    if (computed != expected)
      throw Error("ValueError", "Inventory template mismatch: expected=" +
                                    expected + " computed=" + computed);
    inventory_configs.set(expected, cfg);
  }
  for (size_t i = 0; i < motions.size(); ++i) {
    auto &motion = motions[i];
    auto stem = batch_motion_stem(motion, folder);
    auto output = result_root / (stem + "_" + robot_name + ".npz");
    auto found = inventory_names.find(motion.string());
    std::string name = found == inventory_names.end() ? "" : found->second;
    auto *existing = inventory_configs.find(name);
    auto cfg =
        existing ? *existing
                 : batch_template_config(base, motion, motion_overrides, root);
    if (found == inventory_names.end()) {
      name = fast_boneseed_name(motion);
      if (name.empty())
        name = correspondence_template_config(cfg, root).name;
    }
    if (!templates.find(name))
      templates.set(name, cfg);
    auto entry = Value::object();
    entry.set("index", Value::integer(std::to_string(i + 1)));
    entry.set("motion_file", Value::string(motion.string()));
    entry.set("stem", Value::string(stem));
    entry.set("out_path", Value::string(output.string()));
    entry.set(
        "temp_config_path",
        config_root.empty()
            ? Value{}
            : Value::string((config_root / (stem + "_" + robot_name + ".json"))
                                .string()));
    entry.set("template_name", Value::string(name));
    entries.items.push_back(entry);
  }
  auto result = Value::object();
  result.set("base_config", base);
  result.set("batch_config", batch_config);
  result.set("motion_folder", Value::string(folder.string()));
  result.set("patterns", strings(patterns));
  result.set("workers", workers);
  result.set("correspondence_workers", corr_workers);
  result.set("retarget_cpu_threads", threads);
  result.set("retarget_gpus", strings(gpus));
  result.set("output_root", Value::string(result_root.string()));
  result.set("temp_config_root", config_root.empty()
                                     ? Value{}
                                     : Value::string(config_root.string()));
  result.set("keep_temp_configs", Value::logical(keep));
  result.set("motion_overrides", motion_overrides);
  result.set("templates", templates);
  result.set("entries", entries);
  if (!preloaded.entries.empty()) {
    result.set("deferred_boneseed_discovery", Value::logical(true));
    result.set("recursive", Value::logical(recurse));
  }
  return result;
}
} // namespace umr

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <deque>
#include <fcntl.h>
#include <functional>
#include <iostream>
#include <mutex>
#include <sys/random.h>
#include <unistd.h>
namespace umr {
namespace {
using Clock = std::chrono::steady_clock;
std::atomic<bool> interrupted{false};
static_assert(std::atomic<bool>::is_always_lock_free);
void mark_interrupted(int) {
  interrupted.store(true, std::memory_order_relaxed);
}
struct InterruptScope {
  struct sigaction previous{};
  InterruptScope() {
    interrupted = 0;
    struct sigaction action{};
    action.sa_handler = mark_interrupted;
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGINT, &action, &previous))
      throw Error("OSError", "Cannot install batch interrupt handler");
  }
  ~InterruptScope() { sigaction(SIGINT, &previous, nullptr); }
};
void check_interrupted() {
  if (interrupted)
    throw Error("KeyboardInterrupt", "");
}

struct ScopeExit {
  std::function<void()> action;
  ~ScopeExit() {
    try {
      action();
    } catch (...) {
    }
  }
};
double seconds(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}
std::string run_id() {
  unsigned char bytes[16];
  size_t offset = 0;
  while (offset < sizeof(bytes)) {
    auto n = getrandom(bytes + offset, sizeof(bytes) - offset, 0);
    if (n < 0) {
      if (errno == EINTR)
        continue;
      throw Error("OSError", "Cannot allocate batch run ID");
    }
    offset += n;
  }
  static const char *h = "0123456789abcdef";
  std::string s;
  for (auto b : bytes) {
    s += h[b >> 4];
    s += h[b & 15];
  }
  return s;
}
void write_json(const fs::path &path, const Value &value, bool atomic = false) {
  fs::create_directories(path.parent_path());
  auto destination =
      atomic ? path.parent_path() /
                   ("." + path.filename().string() + "." + run_id() + ".tmp")
             : path;
  try {
    std::ofstream out(destination);
    if (!out)
      throw Error("OSError", "Cannot write " + destination.string());
    out << value.json() << '\n';
    out.close();
    if (!out)
      throw Error("OSError", "Cannot finish " + destination.string());
    if (atomic)
      fs::rename(destination, path);
  } catch (...) {
    if (atomic) {
      std::error_code ec;
      fs::remove(destination, ec);
    }
    throw;
  }
}
struct TemporaryDirectory {
  fs::path path;
  ~TemporaryDirectory() {
    if (!path.empty()) {
      std::error_code e;
      fs::remove_all(path, e);
    }
  }
};
fs::path temporary_directory(const char *prefix) {
  std::string pattern = std::string("/tmp/") + prefix + "XXXXXX";
  std::vector<char> chars(pattern.begin(), pattern.end());
  chars.push_back(0);
  auto *p = mkdtemp(chars.data());
  if (!p)
    throw Error("OSError", "Cannot create batch temporary directory");
  return p;
}
Value clip_config(const Value &base, const Value &entry, const Value &motion,
                  const std::string &name, const fs::path &root) {
  auto cfg = absolute_config(base, root);
  auto &m = section(cfg, "motion");
  m = merge(m, motion);
  m.set("data", *entry.find("motion_file"));
  m.set("seq_key",
        Value::string(fs::path(text(entry, "motion_file")).stem().string()));
  m.set("seq_index", Value::integer("0"));
  section(cfg, "correspondence").set("smpl_name", Value::string(name));
  section(cfg, "retarget").set("out", *entry.find("out_path"));
  cfg.set("_config_path", *entry.find("temp_config_path"));
  cfg.set(
      "_config_dir",
      Value::string(
          fs::path(text(entry, "temp_config_path")).parent_path().string()));
  return cfg;
}
std::map<std::string, std::string>
worker_environment(int threads, const std::string &device) {
  std::map<std::string, std::string> env{{"CUDA_VISIBLE_DEVICES", device}};
  for (auto key : {"OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                   "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                   "BLIS_NUM_THREADS", "NUMBA_NUM_THREADS"})
    env[key] = std::to_string(std::max(1, threads));
  return env;
}
void remove_source_cache(const fs::path &path, bool temporary = false) {
  if (path.empty())
    return;
  if (path.extension() == ".npycache" && fs::is_directory(path) &&
      !fs::is_symlink(path))
    fs::remove_all(path);
  else
    fs::remove(path);
  if (temporary && fs::exists(path.parent_path())) {
    auto prefix = "." + path.filename().string() + ".";
    for (auto &e : fs::directory_iterator(path.parent_path()))
      if (e.path().filename().string().starts_with(prefix)) {
        if (e.is_directory() && !e.is_symlink())
          fs::remove_all(e.path());
        else
          fs::remove(e.path());
      }
  }
}
uintmax_t cache_size(const fs::path &path) {
  if (!fs::is_directory(path))
    return fs::file_size(path);
  uintmax_t size = 0;
  for (auto &e : fs::recursive_directory_iterator(path))
    if (e.is_regular_file())
      size += e.file_size();
  return size;
}
struct BatchTask {
  Value entry;
  std::vector<std::string> argv;
  fs::path cache;
  std::string device;
  Clock::time_point ready;
  uintmax_t bytes = 0;
  Value source_profile;
};
struct WorkerSession {
  std::unique_ptr<ChildProcess> child;
  std::string device;
};
int request_worker(ChildProcess &child, size_t id,
                   const std::vector<std::string> &argv, std::ostream &log,
                   Value &profile, BatchChildLog *output = nullptr) {
  auto request = Value::object();
  request.set("id", Value::integer(std::to_string(id)));
  request.set("argv", strings(argv));
  child.write_line(request.json());
  std::string line;
  while (child.read_line(line)) {
    if (line.starts_with("__UMR_WORKER_DONE__")) {
      auto reply = parse_json(line.substr(19));
      if (get(reply, "id").json() != request.find("id")->json())
        throw Error("RuntimeError",
                    "Persistent worker returned a mismatched task id");
      if (auto *error = reply.find("error"))
        throw Error(text(*error, "category"), text(*error, "message"));
      return integer(get(reply, "code"));
    }
    if (line.starts_with("__UMR_STAGE_PROFILE__"))
      profile = parse_json(line.substr(21));
    else {
      log << line << '\n';
      if (output)
        output->line(line);
    }
  }
  throw Error("RuntimeError", "Native worker exited before task completion: " +
                                  std::to_string(child.wait()));
}
} // namespace
int run_batch(Value args, const fs::path &root) {
  InterruptScope interrupts;
  TemporaryDirectory config_tmp, cache_tmp;
  auto plan = describe_batch(args, root);
  if (get(plan, "temp_config_root").kind == Value::Kind::Null) {
    config_tmp.path = temporary_directory("humanoid_batch_configs_");
    args.set("temp_config_root", Value::string(config_tmp.path.string()));
    plan = describe_batch(args, root);
  }
  auto base = *plan.find("base_config"),
       batch_config = *plan.find("batch_config"),
       batch = config_section(batch_config, "batch"),
       retarget = config_section(batch_config, "retarget"),
       motion = *plan.find("motion_overrides");
  auto robot = robot_config(base);
  auto robot_name = text(robot, "name");
  fs::path result_root = text(plan, "output_root"),
           config_root = text(plan, "temp_config_root");
  fs::create_directories(result_root);
  fs::create_directories(config_root);
  bool dry = get(args, "dry_run").truth(),
       skip = get(batch, "skip_existing", Value::logical(true)).truth() &&
              !get(args, "no_skip_existing").truth() &&
              !get(args, "force_retarget").truth();
  bool compact_log = get(batch, "compact_log", Value::logical(true)).truth();
  auto tail_lines = integer(get(batch, "tail_lines_on_error", Value::integer("80")));
  bool deferred = get(plan, "deferred_boneseed_discovery").truth();
  Value entries = Value::array(),
        templates = deferred ? *plan.find("templates") : Value::object();
  for (auto &entry : plan.find("entries")->items) {
    auto name = text(entry, "template_name");
    auto cfg = clip_config(base, entry, motion, name, root);
    if (skip && fs::exists(text(entry, "out_path")) &&
        pipeline_result_compatible(text(entry, "out_path"), cfg, root))
      continue;
    entries.items.push_back(entry);
    if (!templates.find(name))
      templates.set(name, *plan.find("templates")->find(name));
  }
  std::vector<std::string> corr_devices = gpu_ids(
      get(args, "correspondence_devices").kind != Value::Kind::Null
          ? get(args, "correspondence_devices")
          : get(batch, "correspondence_devices", Value::string("none")));
  size_t ti = 0;
  for (auto &[name, cfg] : templates.entries) {
    if (!corr_devices.empty()) {
      auto device = corr_devices[ti % corr_devices.size()];
      section(section(cfg, "correspondence"), "train")
          .set("device",
               Value::string(device.starts_with("cuda") ? device
                                                        : "cuda:" + device));
    }
    ++ti;
  }
  auto slots_by_template = Value::object(), smpl_by_template = Value::object();
  std::map<std::string, std::string> correspondence_environment;
  auto build_device = trim(text(batch, "correspondence_build_device"));
  if (!build_device.empty())
    correspondence_environment["UMR_SOMA_DEVICE"] = build_device;
  std::mutex logs_mutex;
  check_interrupted();
  auto prepare = [&](size_t index) {
    auto &[name, cfg] = templates.entries[index];
    auto description = describe_pipeline(cfg, root, false);
    fs::path slots = text(description, "slots");
    bool needed = get(args, "force_build").truth() ||
                  get(args, "force_train").truth() ||
                  !pipeline_cache_compatible(slots, cfg, root, true);
    if (needed && !dry) {
      auto child_cfg = cfg;
      auto &corr = section(child_cfg, "correspondence");
      corr.set("slots", Value::string(slots.string()));
      section(corr, "dataset").set("out", *description.find("dataset"));
      section(corr, "train").set("out_dir", *description.find("train_dir"));
      auto file = config_root / ("template_" + std::to_string(index) + ".json");
      write_json(file, clean(child_cfg));
      std::vector<std::string> cmd = {
          native_executable(), "pipeline",    "--root",  root.string(),
          "--config",          file.string(), "--stage", "train"};
      for (auto flag : {"force_build", "force_train"})
        if (get(args, flag).truth()) {
          std::string f = flag;
          std::replace(f.begin(), f.end(), '_', '-');
          cmd.push_back("--" + f);
        }
      ChildProcess child(cmd, correspondence_environment, root);
      child.close_input();
      std::ofstream log(config_root /
                        ("template_" + std::to_string(index) + ".log"));
      std::string line;
      Value child_error;
      while (child.read_line(line)) {
        log << line << '\n';
        if (line.starts_with("{")) {
          try {
            auto value = parse_json(line);
            if (get(value, "error").kind == Value::Kind::String &&
                get(value, "message").kind == Value::Kind::String)
              child_error = value;
          } catch (const std::exception &) {
          }
        }
      }
      if (child.wait()) {
        if (child_error.kind == Value::Kind::Object)
          throw Error(text(child_error, "error"), text(child_error, "message"));
        throw Error("RuntimeError", "Native correspondence failed: " + name);
      }
    }
    std::lock_guard guard(logs_mutex);
    slots_by_template.set(name, Value::string(slots.string()));
    smpl_by_template.set(name, *description.find("expected_human_name"));
  };
  size_t corr_count = templates.entries.size(),
         corr_workers = std::max<int64_t>(
             1, std::min<int64_t>(integer(*plan.find("correspondence_workers")),
                                  corr_count));
  std::atomic<size_t> next_template{0};
  std::exception_ptr prepare_error;
  std::vector<std::jthread> correspondence;
  for (size_t i = 0; i < corr_workers; ++i)
    correspondence.emplace_back([&] {
      for (;;) {
        // Original serial preparation stops admitting templates on SIGINT;
        // its ThreadPoolExecutor variant has already submitted every template.
        if (corr_workers == 1 && interrupted)
          break;
        size_t task = next_template++;
        if (task >= corr_count)
          break;
        try {
          prepare(task);
        } catch (...) {
          std::lock_guard guard(logs_mutex);
          if (!prepare_error)
            prepare_error = std::current_exception();
          if (corr_workers == 1)
            break;
        }
      }
    });
  for (auto &t : correspondence)
    t.join();
  if (prepare_error)
    std::rethrow_exception(prepare_error);
  check_interrupted();
  if (deferred) {
    std::vector<std::string> patterns;
    for (auto &v : plan.find("patterns")->items)
      patterns.push_back(v.text);
    auto folder = fs::path(text(plan, "motion_folder"));
    auto motions =
        discover_batch_motions(folder, patterns, get(plan, "recursive").truth(),
                               get(batch, "include_flat_smplx_dirs").truth());
    auto limit = integer(get(args, "limit", Value::integer("0")));
    if (limit > 0 && size_t(limit) < motions.size())
      motions.resize(limit);
    if (motions.empty())
      throw Error("FileNotFoundError",
                  "No motion files found in " + folder.string() +
                      " for patterns=" + pattern_list_repr(patterns));
    for (size_t i = 0; i < motions.size(); ++i) {
      auto name = fast_boneseed_name(motions[i]);
      if (name.empty())
        name = correspondence_template_config(
                   batch_template_config(base, motions[i], motion, root), root)
                   .name;
      if (!slots_by_template.find(name))
        throw Error(
            "KeyError",
            "No correspondence was prepared for " + name +
                "; motion=" + motions[i].string() +
                ". Check the matching BONES-SEED shape file under shapes/.");
      auto stem = batch_motion_stem(motions[i], folder);
      auto entry = Value::object();
      entry.set("index", Value::integer(std::to_string(i + 1)));
      entry.set("motion_file", Value::string(motions[i].string()));
      entry.set("stem", Value::string(stem));
      entry.set(
          "out_path",
          Value::string(
              (result_root / (stem + "_" + robot_name + ".npz")).string()));
      entry.set(
          "temp_config_path",
          Value::string(
              (config_root / (stem + "_" + robot_name + ".json")).string()));
      entry.set("template_name", Value::string(name));
      plan.find("entries")->items.push_back(entry);
      auto cfg = clip_config(base, entry, motion, name, root);
      if (skip && fs::exists(text(entry, "out_path")) &&
          pipeline_result_compatible(text(entry, "out_path"), cfg, root))
        continue;
      entries.items.push_back(entry);
    }
  }
  if (get(args, "correspondence_only").truth()) {
    auto summary = Value::object(), assignment = Value::array(),
         records = Value::object();
    std::vector<std::string> names;
    for (auto &[name, v] : slots_by_template.entries)
      names.push_back(name);
    std::sort(names.begin(), names.end());
    for (auto &entry : entries.items) {
      auto item = Value::object();
      item.set("motion", *entry.find("motion_file"));
      item.set("template", *entry.find("template_name"));
      assignment.items.push_back(item);
    }
    for (auto &name : names) {
      int count = 0;
      Value example;
      for (auto &entry : entries.items)
        if (text(entry, "template_name") == name) {
          ++count;
          if (example.kind == Value::Kind::Null)
            example = *entry.find("motion_file");
        }
      auto item = Value::object();
      item.set("motion_count", Value::integer(std::to_string(count)));
      item.set("example_motion", example);
      item.set("slots", *slots_by_template.find(name));
      item.set("smpl_name", *smpl_by_template.find(name));
      records.set(name, item);
    }
    summary.set("robot", Value::string(robot_name));
    summary.set("motion_folder", *plan.find("motion_folder"));
    summary.set("patterns", *plan.find("patterns"));
    summary.set("motion_count", Value::integer(std::to_string(
                                    plan.find("entries")->items.size())));
    summary.set("unique_template_count",
                Value::integer(std::to_string(names.size())));
    summary.set("templates", records);
    summary.set("motion_templates", assignment);
    write_json(result_root / "correspondence_summary.json", summary, true);
    return 0;
  }
  bool decoupled = get(retarget, "decoupled_source_preprocess").truth(),
       persistent = get(batch, "persistent_workers").truth();
  if (persistent && !decoupled)
    throw Error("ValueError",
                "persistent_workers requires decoupled_source_preprocess=true "
                "(CPU-only consumers)");
  auto format = get(args, "source_feature_cache_format").truth()
                    ? text(args, "source_feature_cache_format")
                    : text(retarget, "source_feature_cache_format", "npz");
  if (format != "npz" && format != "npy")
    throw Error("ValueError", "source_feature_cache_format must be npz or npy");
  if (format == "npy" && !decoupled)
    throw Error("ValueError",
                "NPY source cache requires decoupled_source_preprocess=true");
  std::vector<std::string> gpus;
  for (auto &v : plan.find("retarget_gpus")->items)
    gpus.push_back(v.text);
  if (decoupled && gpus.empty())
    throw Error("ValueError", "decoupled_source_preprocess=true requires at "
                              "least one --retarget-gpus device");
  int per_gpu = std::max<int64_t>(
      1, integer(get(retarget, "source_feature_workers_per_gpu",
                     Value::integer("2"))));
  std::vector<std::string> feeder_devices;
  for (auto &device : gpus)
    for (int i = 0; i < per_gpu; ++i)
      feeder_devices.push_back(device);
  fs::path cache_root;
  if (decoupled) {
    auto configured = get(retarget, "source_feature_cache_root");
    if (configured.truth()) {
      cache_root = batch_path({}, configured, text(args, "batch_config"), root);
      fs::create_directories(cache_root);
    } else {
      cache_tmp.path = temporary_directory("umr_source_features_");
      cache_root = cache_tmp.path;
    }
  }
  std::set<fs::path> unique_outputs;
  for (auto &entry : entries.items)
    if (!unique_outputs.insert(resolved_path(text(entry, "out_path"))).second)
      throw Error("ValueError",
                  "Batch output collision: " + text(entry, "out_path"));
  std::vector<BatchTask> tasks;
  auto uuid = run_id();
  int threads = integer(*plan.find("retarget_cpu_threads"));
  for (auto &entry : entries.items) {
    auto template_name = text(entry, "template_name");
    auto cfg = clip_config(base, entry, motion,
                           str(*smpl_by_template.find(template_name)), root);
    write_json(text(entry, "temp_config_path"), clean(cfg));
    auto &args_motion = *cfg.find("motion");
    std::vector<std::string> cli = {
        "--config",    text(entry, "temp_config_path"),
        "--data",      text(entry, "motion_file"),
        "--seq-key",   fs::path(text(entry, "motion_file")).stem().string(),
        "--seq-index", "0"};
    for (auto key : {"start", "end", "stride", "max_frames"}) {
      std::string flag = key;
      std::replace(flag.begin(), flag.end(), '_', '-');
      cli.push_back("--" + flag);
      cli.push_back(
          str(get(motion, key,
                  Value::integer(std::string(key) == "end"      ? "-1"
                                 : std::string(key) == "stride" ? "1"
                                                                : "0"))));
    }
    cli.insert(cli.end(),
               {"--slots", str(*slots_by_template.find(template_name)), "--out",
                text(entry, "out_path")});
    auto chunk =
        integer(get(retarget, "stream_chunk_frames", Value::integer("0")));
    if (chunk > 0)
      cli.insert(cli.end(), {"--stream-chunk-frames", std::to_string(chunk)});
    auto corr = config_section(base, "correspondence");
    if (get(corr, "slots_field").truth())
      cli.insert(cli.end(), {"--slots-field", text(corr, "slots_field")});
    BatchTask task;
    task.entry = entry;
    task.argv = std::move(cli);
    size_t index = integer(*entry.find("index"));
    if (decoupled) {
      task.cache = cache_root /
                   (text(entry, "stem") + "_" + robot_name + "." + uuid + "." +
                    std::to_string(index) +
                    (format == "npy" ? ".npycache" : ".source_features.npz"));
      task.argv.insert(task.argv.end(),
                       {"--source-feature-cache", task.cache.string()});
    } else if (!gpus.empty())
      task.device = gpus[(index - 1) % gpus.size()];
    tasks.push_back(std::move(task));
  }
  size_t worker_count = std::max<int64_t>(
      1, std::min<int64_t>(integer(*plan.find("workers")),
                           std::max<size_t>(1, tasks.size())));
  int64_t budget =
              integer(get(batch, "cache_budget_bytes", Value::integer("0"))),
          reservation = integer(
              get(batch, "cache_reservation_bytes", Value::integer("0")));
  size_t limit = worker_count;
  bool admission = decoupled && !dry;
  if (admission) {
    auto requested = integer(get(
        batch, "max_inflight_tasks",
        Value::integer(std::to_string(worker_count + feeder_devices.size()))));
    if (requested < 1 || budget < 0 || reservation < 0)
      throw Error("ValueError", "Admission limits must be positive (or zero "
                                "for disabled byte budget)");
    if (budget && (!reservation || reservation > budget))
      throw Error("ValueError", "Cache byte budget requires a positive "
                                "per-task reservation <= budget");
    limit =
        budget ? std::min<int64_t>(requested, budget / reservation) : requested;
  }
  auto journal = result_root / ("batch_events." + run_id() + ".jsonl");
  std::mutex mutex;
  std::condition_variable changed;
  std::deque<size_t> ready;
  Value results = Value::array();
  size_t inflight = 0, next_task = 0;
  bool production_done = false;
  auto record = [&](Value result) {
    std::lock_guard guard(mutex);
    std::ofstream out(journal, std::ios::app);
    if (out) {
      out << result.json() << '\n';
      out.close();
    }
    if (!out) {
      result.set("status", Value::string("failed"));
      result.set("journal_error", Value::string("Cannot append batch journal"));
    }
    results.items.push_back(std::move(result));
  };
  auto base_result = [&](const BatchTask &task) {
    auto value = Value::object();
    value.set("motion", *task.entry.find("motion_file"));
    value.set("out", *task.entry.find("out_path"));
    return value;
  };
  ScopeExit cache_cleanup{[&] {
    for (auto &task : tasks)
      try {
        remove_source_cache(task.cache, true);
      } catch (const std::exception &e) {
        std::cerr << "[BatchRetarget] cache cleanup failed: " << e.what()
                  << '\n';
      }
  }};
  std::vector<std::jthread> consumers;
  ScopeExit stop_consumers{[&] {
    {
      std::lock_guard guard(mutex);
      production_done = true;
    }
    changed.notify_all();
  }};
  for (size_t worker = 0; worker < worker_count; ++worker)
    consumers.emplace_back([&, worker] {
      WorkerSession session;
      for (;;) {
        size_t index;
        {
          std::unique_lock lock(mutex);
          changed.wait(lock, [&] { return production_done || !ready.empty(); });
          if (ready.empty())
            break;
          index = ready.front();
          ready.pop_front();
          changed.notify_all();
        }
        auto &task = tasks[index];
        double queue =
            task.ready == Clock::time_point{} ? 0. : seconds(task.ready);
        auto result = base_result(task);
        std::ostringstream prefix_stream;
        prefix_stream << "[BatchRetarget][W" << std::setfill('0') << std::setw(2)
                      << worker + 1 << "][" << std::setw(4)
                      << integer(*task.entry.find("index")) << "/"
                      << std::setw(4) << tasks.size() << "]";
        auto prefix = prefix_stream.str();
        auto emit = [&](const std::string &line) {
          std::lock_guard guard(logs_mutex);
          std::cout << line << std::endl;
        };
        BatchChildLog child_log(compact_log, tail_lines, prefix, emit);
        emit(prefix + " loading " +
             fs::path(text(task.entry, "motion_file")).filename().string());
        auto start = Clock::now();
        Value profile;
        try {
          int code = 0;
          if (!dry) {
            std::ofstream log(config_root /
                              (text(task.entry, "stem") + ".worker.log"));
            if (persistent) {
              if (!session.child || !session.child->running() ||
                  session.device != task.device) {
                session.child.reset();
                session.child = std::make_unique<ChildProcess>(
                    std::vector<std::string>{native_executable(), "cpu-worker",
                                             "--root", root.string()},
                    worker_environment(threads, task.device), root);
                session.device = task.device;
              }
              code = request_worker(*session.child,
                                    integer(*task.entry.find("index")),
                                    task.argv, log, profile, &child_log);
            } else {
              std::vector<std::string> cmd = {native_executable(),
                                              "retarget-batch", "--root",
                                              root.string()};
              cmd.insert(cmd.end(), task.argv.begin(), task.argv.end());
              ChildProcess child(cmd, worker_environment(threads, task.device),
                                 root);
              child.close_input();
              std::string line;
              while (child.read_line(line)) {
                if (line.starts_with("__UMR_STAGE_PROFILE__"))
                  profile = parse_json(line.substr(21));
                else {
                  log << line << '\n';
                  child_log.line(line);
                }
              }
              code = child.wait();
            }
          }
          result.set("status", Value::string(dry    ? "dry_run"
                                             : code ? "failed"
                                                    : "ok"));
          if (!dry) {
            if (code)
              result.set("code", Value::integer(std::to_string(code)));
            result.set("wall_seconds", Value::floating(seconds(start)));
            result.set("profile", profile);
            result.set("source_profile", task.source_profile);
            result.set("cache_bytes",
                       task.cache.empty()
                           ? Value{}
                           : Value::integer(std::to_string(task.bytes)));
          }
        } catch (const std::exception &e) {
          session.child.reset();
          result.set("status", Value::string("failed"));
          result.set("code", Value::integer("-1"));
          result.set("error", Value::string(e.what()));
        }
        if (!dry) {
          if (text(result, "status") == "failed") {
            if (auto *error = result.find("error"))
              child_log.line("RuntimeError: " + error->text);
            child_log.finished(integer(get(result, "code", Value::integer("-1"))),
                               text(task.entry, "temp_config_path"));
          } else
            emit(prefix + " done " + text(task.entry, "out_path"));
        }
        try {
          remove_source_cache(task.cache);
        } catch (const std::exception &e) {
          result.set("status", Value::string("failed"));
          result.set("cleanup_error", Value::string(e.what()));
        }
        result.set("queue_seconds", Value::floating(queue));
        record(std::move(result));
        {
          std::lock_guard guard(mutex);
          if (admission)
            --inflight;
        }
        changed.notify_all();
      }
    });
  auto failed_source = [&](BatchTask &task, const std::string &message) {
    auto failure = base_result(task);
    failure.set("status", Value::string("failed"));
    failure.set("code", Value::integer("-2"));
    failure.set("stage", Value::string("source_feature_preprocess"));
    failure.set("error", Value::string(message));
    try {
      remove_source_cache(task.cache, true);
    } catch (const std::exception &e) {
      failure.set("cleanup_error", Value::string(e.what()));
    }
    record(std::move(failure));
  };
  if (admission) {
    bool stop_producers = false;
    std::vector<std::jthread> producers;
    ScopeExit stop_feeders{[&] {
      {
        std::lock_guard guard(mutex);
        stop_producers = true;
      }
      changed.notify_all();
    }};
    for (size_t feeder = 0; feeder < feeder_devices.size(); ++feeder)
      producers.emplace_back([&, feeder] {
        std::unique_ptr<ChildProcess> child;
        for (;;) {
          size_t index;
          {
            std::unique_lock lock(mutex);
            changed.wait_for(lock, std::chrono::milliseconds(50), [&] {
              return interrupted || stop_producers ||
                     next_task >= tasks.size() || inflight < limit;
            });
            if (interrupted || stop_producers || next_task >= tasks.size())
              break;
            if (inflight >= limit)
              continue;
            index = next_task++;
            ++inflight;
          }
          auto &task = tasks[index];
          bool healthy = true;
          try {
            if (!child)
              child = std::make_unique<ChildProcess>(
                  std::vector<std::string>{native_executable(), "source-worker",
                                           "--root", root.string()},
                  worker_environment(1, feeder_devices[feeder]), root);
            auto cli = task.argv;
            cli.insert(cli.end(), {"--prepare-source-cache-only",
                                   "--smplx-device", "cuda"});
            std::ofstream log(config_root /
                              (text(task.entry, "stem") + ".source.log"));
            int code =
                request_worker(*child, integer(*task.entry.find("index")), cli,
                               log, task.source_profile);
            if (code)
              throw Error("RuntimeError",
                          "Source preprocessing failed with code " +
                              std::to_string(code));
            if (interrupted) {
              remove_source_cache(task.cache, true);
              {
                std::lock_guard guard(mutex);
                --inflight;
              }
              changed.notify_all();
              break;
            }
            task.bytes = cache_size(task.cache);
            if (budget && task.bytes > uintmax_t(reservation))
              throw Error("ValueError",
                          "Published cache exceeds per-task reservation");
            task.ready = Clock::now();
            {
              std::lock_guard guard(mutex);
              ready.push_back(index);
            }
            changed.notify_all();
            continue;
          } catch (const std::exception &e) {
            try {
              healthy = child && child->running();
            } catch (...) {
              healthy = false;
            }
            failed_source(task, (dynamic_cast<const Error *>(&e)
                                     ? dynamic_cast<const Error *>(&e)->category
                                     : "RuntimeError") +
                                    std::string("(") +
                                    Value::string(e.what()).json() + ")");
            {
              std::lock_guard guard(mutex);
              --inflight;
            }
            changed.notify_all();
          }
          if (!healthy)
            break;
        }
      });
    for (auto &t : producers)
      t.join();
    while (!interrupted && next_task < tasks.size())
      failed_source(tasks[next_task++], "No healthy source feeder remains");
  } else {
    for (size_t i = 0; i < tasks.size(); ++i) {
      std::unique_lock lock(mutex);
      while (!interrupted && ready.size() >= worker_count)
        changed.wait_for(lock, std::chrono::milliseconds(50));
      if (interrupted)
        break;
      ready.push_back(i);
      changed.notify_all();
    }
  }
  {
    std::lock_guard guard(mutex);
    production_done = true;
  }
  changed.notify_all();
  for (auto &t : consumers)
    t.join();
  for (auto &task : tasks)
    try {
      remove_source_cache(task.cache, true);
    } catch (const std::exception &e) {
      std::cerr << "[BatchRetarget] cache cleanup failed: " << e.what() << '\n';
    }
  check_interrupted();
  std::sort(results.items.begin(), results.items.end(), [](auto &a, auto &b) {
    return text(a, "motion") < text(b, "motion");
  });
  auto summary = Value::object();
  summary.set("robot", Value::string(robot_name));
  summary.set("motion_folder", *plan.find("motion_folder"));
  summary.set("patterns", *plan.find("patterns"));
  summary.set("workers", *plan.find("workers"));
  summary.set("persistent_workers", Value::logical(persistent));
  summary.set("retarget_cpu_threads", *plan.find("retarget_cpu_threads"));
  summary.set("retarget_gpus", *plan.find("retarget_gpus"));
  summary.set("decoupled_source_preprocess", Value::logical(decoupled));
  summary.set(
      "source_feature_feeders",
      Value::integer(std::to_string(decoupled ? feeder_devices.size() : 0)));
  summary.set("source_feature_workers_per_gpu",
              Value::integer(std::to_string(per_gpu)));
  summary.set("source_feature_cache_format", Value::string(format));
  summary.set("stream_chunk_frames",
              get(retarget, "stream_chunk_frames", Value::integer("0")));
  summary.set("max_inflight_tasks",
              admission ? Value::integer(std::to_string(limit)) : Value{});
  summary.set("cache_budget_bytes", Value::integer(std::to_string(budget)));
  summary.set("cache_reservation_bytes",
              Value::integer(std::to_string(reservation)));
  summary.set("event_log", Value::string(journal.string()));
  summary.set("results", results);
  write_json(result_root / "batch_summary.json", summary, true);
  size_t failed = 0;
  for (auto &result : results.items)
    if (text(result, "status") == "failed")
      ++failed;
  std::cout << "[BatchRetarget] summary="
            << (result_root / "batch_summary.json") << " tasks=" << tasks.size()
            << " failed=" << failed << std::endl;
  return failed ? 1 : 0;
}
} // namespace umr
