#ifdef UMR_VIEW_RENDER
#include "umr/view_workflow.hpp"
#endif
#include "umr/adapt_prepare.hpp"
#include "umr/adapt_viewer.hpp"
#include "umr/arguments.hpp"
#include "umr/correspondence_dataset.hpp"
#include "umr/motion.hpp"
#include "umr/pickle.hpp"
#include "umr/pipeline.hpp"
#include "umr/profile.hpp"
#include "umr/python_string.hpp"
#include "umr/retarget.hpp"
#include "umr/source_setup.hpp"
#include "umr/training_workflow.hpp"
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <unistd.h>
namespace umr {
namespace {
namespace fs = std::filesystem;
std::string str(const Value &v) {
  if (v.kind == Value::Kind::String)
    return v.text;
  if (v.kind == Value::Kind::Null)
    return "None";
  if (v.kind == Value::Kind::Bool)
    return v.boolean ? "True" : "False";
  return v.json();
}
Value get(const Value &v, const char *k, Value fallback = {}) {
  auto *p = v.find(k);
  return p ? *p : fallback;
}
std::string text(const Value &v, const char *k, std::string fallback = {}) {
  auto *p = v.find(k);
  return p ? str(*p) : fallback;
}
double number(const Value &v) {
  return v.kind == Value::Kind::Float  ? v.real
         : v.kind == Value::Kind::Bool ? v.boolean
                                       : std::stod(v.text);
}
bool boolean(Value v, bool fallback) {
  return v.kind == Value::Kind::Null ? fallback : v.truth();
}
std::string safe(const std::string &s) {
  static const std::pair<uint32_t, uint32_t> ranges[] = {
#include "umr/unicode_alnum.inc"
  };
  std::string out;
  for (size_t i = 0; i < s.size();) {
    size_t start = i;
    unsigned char c = s[i++];
    uint32_t code = c;
    int extra = 0;
    if (c >= 240) {
      code = c & 7;
      extra = 3;
    } else if (c >= 224) {
      code = c & 15;
      extra = 2;
    } else if (c >= 192) {
      code = c & 31;
      extra = 1;
    }
    for (int j = 0; j < extra; ++j) {
      if (i == s.size())
        throw Error("UnicodeError", "Truncated UTF8 path");
      code = (code << 6) | (static_cast<unsigned char>(s[i++]) & 63);
    }
    auto it =
        std::lower_bound(std::begin(ranges), std::end(ranges), code,
                         [](auto &r, uint32_t x) { return r.second < x; });
    bool alnum = it != std::end(ranges) && it->first <= code;
    if (alnum || code == '.' || code == '_' || code == '-')
      out += s.substr(start, i - start);
    else
      out += '_';
  }
  return out;
}
fs::path path(const Value &section, const char *key, const fs::path &fallback,
              const Value &config, const fs::path &root) {
  auto *p = section.find(key);
  if (!p || p->kind == Value::Kind::Null)
    return resolve_path(fallback.string(), config, root);
  if (p->kind != Value::Kind::String)
    throw Error("TypeError", "expected str, bytes or os.PathLike object");
  return resolve_path(p->text, config, root);
}
Value strings(const std::vector<std::string> &v) {
  auto out = Value::array();
  for (auto &s : v)
    out.items.push_back(Value::string(s));
  return out;
}
std::vector<std::string> argv(const Value &v) {
  std::vector<std::string> out;
  for (auto &x : v.items)
    out.push_back(x.text);
  return out;
}
struct MotionInfo {
  std::string key, format;
};
MotionInfo motion_info(const Value &config, const fs::path &root) {
  auto motion = config_section(config, "motion");
  auto file = path(motion, "data", {}, config, root);
  if (get(motion, "data").kind == Value::Kind::Null || !fs::exists(file))
    return {};
  auto result =
      select_smpl_motion(file, text(motion, "seq_key"),
                         number(get(motion, "seq_index", Value::integer("0"))));
  return {result.first, result.second.source_format};
}
std::vector<std::string> array_names(const Array &a) {
  return array_item_strings(a);
}

const Array &field(const Cache &cache, const std::string &key) {
  for (auto &[name, a] : cache)
    if (name == key)
      return a;
  throw Error("KeyError", key);
}
bool compatible(const fs::path &file, const Value &config,
                const Value &description, bool slots) {
  if (!fs::exists(file))
    return false;
  try {
    auto data = load_cache_fields(file, {"names", "training_mode"});
    auto names = array_names(field(data, "names"));
    auto robot = robot_config(config);
    auto contains = [&](const std::string &name) {
      return std::find(names.begin(), names.end(), name) != names.end();
    };
    if (!contains(text(description, "expected_human_name")) ||
        (!contains(text(robot, "slot_name", text(robot, "name"))) &&
         !contains(text(robot, "name"))))
      return false;
    if (slots) {
      auto mode = text(description, "expected_training_mode");
      for (auto &[key, a] : data)
        if (key == "training_mode")
          return !array_names(a).empty() && array_names(a)[0] == mode;
      return mode != "robot2smpl_only";
    }
    return true;
  } catch (const std::exception &e) {
    std::cout << "[HumanoidPipeline][WARN] cannot reuse " << file << ": "
              << e.what() << "\n";
    return false;
  }
}
bool compatible_result(const fs::path &file, const Value &config,
                       const fs::path &root) {
  if (!fs::exists(file))
    return false;
  auto motion = config_section(config, "motion");
  auto expected = path(motion, "data", {}, config, root);
  auto info = motion_info(config, root);
  auto robot = robot_config(config);
  static const std::set<std::string> allowed = {"qpos",
                                                "fps",
                                                "frame_ids",
                                                "robot_xml",
                                                "robot_name",
                                                "robot_joint_names",
                                                "source_data",
                                                "source_sequence_key",
                                                "source_format",
                                                "smpl_scale",
                                                "ground_z",
                                                "zero_source_finger_pose",
                                                "source_object_dir",
                                                "noitom_output_up",
                                                "noitom_convert_y_up",
                                                "noitom_ground_align",
                                                "noitom_floor_y",
                                                "noitom_ground_offset"};
  try {
    auto data = load_cache(file);
    for (auto &[key, a] : data)
      if (!allowed.contains(key))
        return false;
    for (auto key : {"qpos", "fps", "frame_ids", "robot_xml", "source_data",
                     "source_sequence_key", "source_format"})
      (void)field(data, key);
    auto &q = field(data, "qpos");
    if (q.shape.size() != 2 || !q.shape[0] ||
        field(data, "frame_ids").nbytes / field(data, "frame_ids").itemsize !=
            q.shape[0])
      return false;
    auto source = unicode_scalar_text(field(data, "source_data"));
    if (source.empty() || !get(motion, "data").truth() ||
        fs::weakly_canonical(fs::absolute(source)) !=
            fs::weakly_canonical(expected))
      return false;
    if (unicode_scalar_text(field(data, "source_sequence_key")) != info.key)
      return false;
    if (!info.format.empty() &&
        unicode_scalar_text(field(data, "source_format")) != info.format)
      return false;
    auto wanted = text(robot, "slot_name", text(robot, "name"));
    for (auto &[key, a] : data)
      if (key == "robot_name") {
        auto saved = unicode_scalar_text(a);
        if (!wanted.empty() && !saved.empty() && saved != wanted)
          return false;
      }
    return true;
  } catch (const std::exception &e) {
    std::cout << "[HumanoidPipeline][WARN] cannot reuse result " << file << ": "
              << e.what() << "\n";
    return false;
  }
}
} // namespace
namespace {
Value clean(Value v, bool sorted = false) {
  if (v.kind == Value::Kind::Array)
    for (auto &x : v.items)
      x = clean(x, sorted);
  if (v.kind == Value::Kind::Object) {
    std::erase_if(v.entries,
                  [](auto &item) { return item.first.starts_with('_'); });
    for (auto &[key, x] : v.entries)
      x = clean(x, sorted);
    if (sorted)
      std::sort(v.entries.begin(), v.entries.end(),
                [](auto &a, auto &b) { return a.first < b.first; });
  }
  return v;
}
Value merge_pipeline(Value base, const Value &override) {
  for (auto &[key, value] : override.entries) {
    if (key == "extends" || key == "_config_path" || key == "_config_dir")
      continue;
    auto *p = base.find(key);
    base.set(key, p && p->kind == Value::Kind::Object &&
                          value.kind == Value::Kind::Object
                      ? merge_pipeline(*p, value)
                      : value);
  }
  return base;
}
const Value *nested(const Value &v, const std::vector<std::string> &keys) {
  auto *p = &v;
  for (auto &key : keys) {
    p = p->find(key);
    if (!p)
      return nullptr;
  }
  return p;
}
void set_nested(Value &v, const std::vector<std::string> &keys, Value value) {
  auto *p = &v;
  for (size_t i = 0; i + 1 < keys.size(); ++i) {
    if (!p->find(keys[i]))
      p->set(keys[i], Value::object());
    p = p->find(keys[i]);
  }
  p->set(keys.back(), value);
}
} // namespace
Value load_pipeline_config(const fs::path &file, const fs::path &root,
                           const Value &defaults_path) {
  if (defaults_path.kind == Value::Kind::Null)
    return load_config(file, root);
  auto defaults = load_config(str(defaults_path), root, false),
       override = load_config(file, root, false);
  auto merged = merge_pipeline(clean(defaults), clean(override));
  for (auto keys : std::vector<std::vector<std::string>>{
           {"smplx_model_dir"},
           {"soma_usd_path"},
           {"smpl_template", "soma_usd_path"},
           {"motion", "data"},
           {"correspondence", "slots"},
           {"correspondence", "dataset", "out"},
           {"correspondence", "train", "out_dir"},
           {"retarget", "out"},
           {"robot", "xml"}}) {
    auto *raw = nested(merged, keys);
    if (!raw || raw->kind == Value::Kind::Null)
      continue;
    auto &owner = nested(override, keys) ? override : defaults;
    auto resolved = resolve_path(str(*raw), owner, root);
    set_nested(merged, keys, Value::string(resolved.string()));
  }
  std::vector<std::string> keys = {"correspondence", "dataset", "smpl_models"};
  auto *specs = nested(merged, keys);
  if (specs && specs->kind == Value::Kind::Array) {
    auto copy = *specs;
    auto &owner = nested(override, keys) ? override : defaults;
    for (auto &spec : copy.items) {
      auto *dir = spec.find("dir");
      if (dir && dir->kind != Value::Kind::Null)
        spec.set("dir",
                 Value::string(resolve_path(str(*dir), owner, root).string()));
    }
    set_nested(merged, keys, copy);
  }
  merged.set("_source_config_path", *override.find("_config_path"));
  merged.set("_defaults_config_path", *defaults.find("_config_path"));
  merged.set("_config_path", *override.find("_config_path"));
  merged.set("_config_dir", *override.find("_config_dir"));
  return merged;
}
std::string safe_pipeline_component(const std::string &value) {
  return safe(value);
}
void execute_pipeline(const Value &options, const fs::path &root) {
  auto defaults = get(options, "defaults");
  auto config = load_pipeline_config(text(options, "config"), root, defaults);
  if (defaults.kind == Value::Kind::Null) {
    run_pipeline(config, options, root);
    return;
  }
  char pattern[] = "/tmp/umr_main_config_XXXXXX";
  char *created = mkdtemp(pattern);
  if (!created)
    throw Error("OSError",
                "Cannot create pipeline runtime configuration directory");
  struct Temporary {
    fs::path path;
    ~Temporary() {
      std::error_code error;
      fs::remove_all(path, error);
    }
  } temporary{created};
  auto file = temporary.path / "humanoid_retarget_runtime_config.json";
  {
    std::ofstream output(file);
    if (!output)
      throw Error("OSError", "Cannot write runtime config");
    output << clean(config, true).json();
    output.close();
    if (!output)
      throw Error("OSError", "Cannot finish runtime config");
  }
  config.set("_config_path", Value::string(file.string()));
  config.set("_config_dir", Value::string(temporary.path.string()));
  run_pipeline(config, options, root);
}
std::filesystem::path pipeline_correspondence_path(const Value &config,
                                                   const fs::path &root,
                                                   bool slots_path) {
  auto corr_early = config_section(config, "correspondence");
  if (slots_path && get(corr_early, "slots").truth())
    return path(corr_early, "slots", {}, config, root);
  auto t = correspondence_template_config(config, root);
  auto robot = robot_config(config),
       corr = config_section(config, "correspondence"),
       dataset = config_section(corr, "dataset");
  auto pose = t.type == "soma" ? "tpose" : text(robot, "sample_pose", "tpose");
  auto pose_suffix = pose.empty() || pose == "tpose" ? "" : "_" + safe(pose);
  auto center = text(dataset, "smpl_center", "spine1");
  std::string center_suffix;
  if (center == "bbox_ratio") {
    std::ostringstream value;
    value << std::fixed << std::setprecision(6)
          << number(get(dataset, "bbox_center_ratio", Value::floating(.45)));
    center_suffix = "_bboxcenter_" + safe(value.str());
  } else if (center != "spine1")
    center_suffix = "_smplcenter_" + safe(center);
  auto suffix =
      !t.betas.defined() && t.name == "smplx_neutral" && pose_suffix.empty()
          ? center_suffix
          : "_" + safe(t.name) + pose_suffix + center_suffix;
  if (!slots_path)
    return path(
        dataset, "out",
        root / ("data/correspondence_" + text(robot, "name") + suffix + ".npz"),
        config, root);
  return path(config_section(corr,"train"), "out_dir",
              root / ("output/correspondence_" + text(robot, "name") + suffix),
              config, root) /
         "correspondence_slots_final.npz";
}
Value describe_pipeline(const Value &config, const fs::path &root,
                        bool include_retarget) {
  auto t = correspondence_template_config(config, root);
  auto robot = robot_config(config),
       corr = config_section(config, "correspondence"),
       dataset = config_section(corr, "dataset"),
       train = config_section(corr, "train"),
       motion = config_section(config, "motion"),
       retarget = config_section(config, "retarget");
  auto pose = t.type == "soma" ? "tpose" : text(robot, "sample_pose", "tpose");
  auto pose_suffix = pose.empty() || pose == "tpose" ? "" : "_" + safe(pose);
  auto center = text(dataset, "smpl_center", "spine1");
  std::string center_suffix;
  if (center == "bbox_ratio") {
    std::ostringstream value;
    value << std::fixed << std::setprecision(6)
          << number(get(dataset, "bbox_center_ratio", Value::floating(.45)));
    center_suffix = "_bboxcenter_" + safe(value.str());
  } else if (center != "spine1")
    center_suffix = "_smplcenter_" + safe(center);
  auto suffix =
      !t.betas.defined() && t.name == "smplx_neutral" && pose_suffix.empty()
          ? center_suffix
          : "_" + safe(t.name) + pose_suffix + center_suffix;
  auto dataset_file = path(
      dataset, "out",
      root / ("data/correspondence_" + text(robot, "name") + suffix + ".npz"),
      config, root);
  auto train_dir =
      path(train, "out_dir",
           root / ("output/correspondence_" + text(robot, "name") + suffix),
           config, root);
  auto slots = get(corr, "slots").truth()
                   ? path(corr, "slots", {}, config, root)
                   : train_dir / "correspondence_slots_final.npz";
  auto info = include_retarget ? motion_info(config, root) : MotionInfo{};
  auto seq = info.key;
  if (seq.empty()) {
    seq = text(motion, "seq_key");
    auto a = seq.find_first_not_of(" \r\n\t"),
         b = seq.find_last_not_of(" \r\n\t");
    seq = a == std::string::npos ? "" : seq.substr(a, b - a + 1);
  }
  if (seq.empty() && get(motion, "data").truth())
    seq = fs::path(text(motion, "data")).stem().string();
  if (seq.empty())
    seq = "sequence_" + text(motion, "seq_index", "0");
  auto source = t.type == "smpl" ? "smpl" : "smplx";
  if (t.type == "soma" || info.format.starts_with("soma"))
    source = "soma";
  else if (t.type == "nr_fbx" || info.format.starts_with("nr_fbx"))
    source = "nr";
  auto robot_name = safe(text(robot, "name"));
  auto result = path(retarget, "out",
                     root / "output" / (robot_name + "_retarget") /
                         (safe(seq) + "_" + source + "_" + robot_name + ".npz"),
                     config, root);
  auto train_args = parse_json(
      R"({"template_sort":"y_z_x","num_points":4096,"normalize":"per_sample_height","epochs":1000,"batch_size":16,"fixed_template":false,"lr":0.001,"lr_scheduler":"cosine","min_lr":0.00001,"chamfer_weight":1.0,"repulsion_weight":0.002,"repulsion_k":8,"repulsion_radius":0.035,"residual_weight":0.0,"edge_weight":0.4,"edge_graph":"geodesic","edge_k":32,"noise_std":0.002,"dropout_ratio":0.0,"resample_every":0,"log_every":100,"save_every":1000,"seed":0,"device":"auto"})");
  for (auto &[key, value] : train_args.entries)
    if (auto *p = train.find(key))
      value = *p;
  train_args.set("num_points",
                 get(dataset, "num_points", Value::integer("4096")));
  train_args.set("fixed_template",
                 Value::logical(boolean(get(train, "fixed_template"), false)));
  Value ordered = Value::object();
  ordered.set("data", Value::string(dataset_file.string()));
  ordered.set("out_dir", Value::string(train_dir.string()));
  auto template_name = text(train, "template_name", "auto");
  ordered.set("template_name",
              Value::string(template_name == "auto" ? t.name : template_name));
  for (auto &[key, value] : train_args.entries)
    ordered.set(key, value);
  auto extra = get(train, "extra_args");
  if (extra.kind == Value::Kind::Object)
    for (auto &[key, value] : extra.entries)
      ordered.set(key, value);
  Value motion_args = Value::object();
  motion_args.set(
      "data", Value::string(path(motion, "data",
                                 root / "sample_data/smpl_motion_sample.pkl",
                                 config, root)
                                .string()));
  for (auto key : {"seq_index", "start", "end", "stride", "max_frames"})
    motion_args.set(key,
                    get(motion, key,
                        Value::integer(std::string(key) == "end"      ? "-1"
                                       : std::string(key) == "stride" ? "1"
                                                                      : "0")));
  if (get(motion, "seq_key").truth())
    motion_args.set("seq_key", *motion.find("seq_key"));
  auto solver = config_section(config, "solver");
  Value retarget_args = Value::object();
  for (auto key : {
#include "umr/pipeline_solver_keys.inc"
       })
    if (auto *p = solver.find(key))
      retarget_args.set(key, *p);
  auto rextra = get(retarget, "extra_args");
  if (rextra.kind == Value::Kind::Object)
    for (auto &[key, value] : rextra.entries)
      retarget_args.set(key, value);
  std::vector<std::string> cli = {"--config", text(config, "_config_path")};
  for (auto &part : {list_of_args(motion_args), list_of_args(retarget_args)})
    cli.insert(cli.end(), part.begin(), part.end());
  cli.insert(cli.end(), {"--slots", slots.string(), "--out", result.string()});
  auto chunk = std::max<int64_t>(
      0, number(get(retarget, "stream_chunk_frames", Value::integer("0"))));
  if (chunk > 0)
    cli.insert(cli.end(), {"--stream-chunk-frames", std::to_string(chunk)});
  if (get(corr, "slots_field").truth())
    cli.insert(cli.end(), {"--slots-field", text(corr, "slots_field")});
  Value description = Value::object();
  description.set("dataset", Value::string(dataset_file.string()));
  description.set("train_dir", Value::string(train_dir.string()));
  description.set("slots", Value::string(slots.string()));
  description.set("result", Value::string(result.string()));
  description.set("template_name", Value::string(t.name));
  auto expected = text(corr, "smpl_name", "auto");
  description.set("expected_human_name",
                  Value::string(expected == "auto" ? t.name : expected));
  description.set("expected_training_mode",
                  Value::string(boolean(get(train, "fixed_template"), false) ||
                                        number(get(train, "batch_size",
                                                   Value::integer("16"))) == 1
                                    ? "robot2smpl_only"
                                    : "all_samples"));
  description.set("train_argv", strings(list_of_args(ordered)));
  description.set("retarget_argv", strings(cli));
  description.set("retarget_batch", Value::logical(chunk > 0));
  return description;
}
bool pipeline_cache_compatible(const fs::path &file, const Value &config,
                               const fs::path &root, bool slots) {
  return compatible(file, config, describe_pipeline(config, root, false),
                    slots);
}
bool pipeline_result_compatible(const fs::path &file, const Value &config,
                                const fs::path &root) {
  return compatible_result(file, config, root);
}
Value parse_pipeline_arguments(const std::vector<std::string> &cli, bool adapt,
                               bool character) {
  Value schema = Value::object(), flags = Value::array();
  for (auto key : {"config", "defaults", "stage", "force_build", "force_train",
                   "force_retarget", "force_prepare", "skip_view", "dry_run"}) {
    if (((adapt || character) && std::string(key) == "defaults") ||
        (!adapt && std::string(key) == "force_prepare"))
      continue;
    auto spec = Value::object(), names = Value::array();
    std::string flag = key;
    std::replace(flag.begin(), flag.end(), '_', '-');
    names.items.push_back(Value::string("--" + flag));
    bool boolean_flag = std::string(key).starts_with("force_") ||
                        std::string(key) == "skip_view" ||
                        std::string(key) == "dry_run";
    spec.set("flags", names);
    spec.set("dest", Value::string(key));
    spec.set("type", Value::string("str"));
    spec.set("action", Value::string(boolean_flag ? "store_true" : "store"));
    spec.set("default", boolean_flag                  ? Value::logical(false)
                        : std::string(key) == "stage" ? Value::string("all")
                                                      : Value{});
    spec.set("required", Value::logical(std::string(key) == "config"));
    spec.set(
        "choices",
        std::string(key) == "stage"
            ? (adapt ? strings({"all", "prepare", "build", "train", "retarget",
                                "view", "correspondence-viewer"})
                     : strings({"all", "build", "train", "retarget", "view"}))
            : Value{});
    flags.items.push_back(spec);
  }
  schema.set("flags", flags);
  return parse_schema_arguments(cli, schema);
}
void run_pipeline(const Value &config, const Value &options,
                  const fs::path &root) {
  bool adapt = get(options, "native_adapt").truth();
  bool dry = get(options, "dry_run").truth();
  auto stage = text(options, "stage", "all");
  if (adapt && (stage == "all" || stage == "prepare" || stage == "build" ||
                stage == "train" || stage == "retarget"))
    prepare_adapt_inputs(config, root, get(options, "force_prepare").truth(),
                         dry);
  if (adapt && stage == "prepare")
    return;
  auto d = describe_pipeline(config, root);
  fs::path dataset = text(d, "dataset"), slots = text(d, "slots"),
           result = text(d, "result");
  auto build = [&] {
    if (fs::exists(dataset) && !get(options, "force_build").truth() &&
        (adapt || compatible(dataset, config, d, false))) {
      std::cout << "[HumanoidPipeline] reuse correspondence dataset: "
                << dataset << "\n";
      return;
    }
    if (dry) {
      std::cout << "[HumanoidPipeline] would build correspondence dataset: "
                << dataset << "\n";
      return;
    }
    if (adapt)
      build_adapt_correspondence_dataset(config, root, dataset);
    else
      build_correspondence_dataset(config, root, dataset);
  };
  auto train = [&] {
    if (fs::exists(slots) && !get(options, "force_train").truth() &&
        compatible(slots, config, d, true)) {
      std::cout << "[HumanoidPipeline] reuse correspondence slots: " << slots
                << "\n";
      return;
    }
    if (!dry && !compatible(dataset, config, d, false))
      throw Error("ValueError",
                  "Correspondence dataset is missing or incompatible: " +
                      dataset.string());
    auto cli = argv(*d.find("train_argv"));
    if (dry) {
      std::cout << "[HumanoidPipeline] native train "
                << d.find("train_argv")->json() << "\n";
      return;
    }
    train_correspondence(parse_training_arguments(cli));
  };
  auto retarget = [&] {
    if (fs::exists(result) && !get(options, "force_retarget").truth() &&
        compatible_result(result, config, root)) {
      std::cout << "[HumanoidPipeline] reuse retarget result: " << result
                << "\n";
      return;
    }
    if (!dry && !compatible(slots, config, d, true))
      throw Error("ValueError",
                  "Correspondence slots are missing or incompatible: " +
                      slots.string());
    if (dry) {
      std::cout << "[HumanoidPipeline] native retarget "
                << d.find("retarget_argv")->json() << "\n";
      return;
    }
    ProfileRun profile;
    auto args = parse_retarget_arguments(argv(*d.find("retarget_argv")), root);
    args.set("native_batch_source", *d.find("retarget_batch"));
    retarget_smpl_cached(std::move(args), root);
  };
  if (stage == "all" || stage == "build")
    build();
  if (stage == "all" || stage == "train") {
    if (!dry && (!get(options, "native_nr").truth() || !fs::exists(dataset)))
      build();
    train();
  }
  if (stage == "all" || stage == "retarget") {
    if (!dry && (!fs::exists(slots) || !compatible(slots, config, d, true))) {
      if (!get(options, "native_nr").truth() || !fs::exists(dataset))
        build();
      train();
    }
    retarget();
  }
  if (adapt && !dry && (stage == "all" || stage == "correspondence-viewer"))
    export_adapt_viewer(config, root, dataset, slots);
  if (stage == "view" ||
      (stage == "all" && !get(options, "skip_view").truth())) {
    visualize_pipeline_result(config, result, root, dry);
  }
}
void train_pipeline_correspondence(const Value &config, const fs::path &dataset,
                                   const fs::path &root, bool force, bool dry) {
  auto d = describe_pipeline(config, root, false);
  fs::path slots = text(d, "slots");
  if (fs::exists(slots) && !force && compatible(slots, config, d, true)) {
    std::cout << "[HumanoidPipeline] reuse correspondence slots: " << slots
              << "\n";
    return;
  }
  if (!dry && !compatible(dataset, config, d, false))
    throw Error("ValueError",
                "Correspondence dataset is missing or incompatible: " +
                    dataset.string());
  auto cli = argv(*d.find("train_argv"));
  // The imported Python helper receives dataset_path independently of config.
  auto data = std::find(cli.begin(), cli.end(), "--data");
  if (data != cli.end() && data + 1 != cli.end())
    *(data + 1) = dataset.string();
  if (dry) {
    std::cout << "[HumanoidPipeline] native train "
              << d.find("train_argv")->json() << "\n";
    return;
  }
  train_correspondence(parse_training_arguments(cli));
}
void visualize_pipeline_result(const Value &config, const fs::path &result,
                               const fs::path &root, bool dry) {
  auto view = config_section(config, "view");
  auto enabled = get(view, "enabled", Value::logical(true));
  if (enabled.kind == Value::Kind::Bool && !enabled.boolean) {
    std::cout << "[HumanoidPipeline] view disabled by config.\n";
    return;
  }
  if (dry) {
    std::cout << "[HumanoidPipeline] would visualize " << result << "\n";
    return;
  }
#ifdef UMR_VIEW_RENDER
  Value view_args = Value::object();
  view_args.set("result", Value::string(result.string()));
  view_args.set("play", Value::logical(boolean(get(view, "play"), true)));
  view_args.set("rate_limit",
                Value::logical(boolean(get(view, "rate_limit"), true)));
  view_args.set("viewer_backend", Value::string("glfw-ui"));
  if (get(view, "dry_run").truth())
    view_args.set("dry_run", Value::logical(true));
  for (auto &[key, value] : config_section(view, "extra_args").entries)
    view_args.set(key, value);
  auto cli = list_of_args(view_args);
  for (const char *key :
       {"show_source_slots", "show_source_object_points", "show_source_objects",
        "show_robot_slots", "show_robot_object_points", "show_robot_objects",
        "show_ground_contact_map", "show_contact_links"}) {
    auto p = view_args.find(key);
    if (p && p->kind == Value::Kind::Bool && !p->boolean) {
      std::string flag = "--no-" + std::string(key);
      std::replace(flag.begin(), flag.end(), '_', '-');
      cli.push_back(flag);
    }
  }
  run_view_workflow(parse_view_arguments(cli, root), root);
#else
  throw Error("RuntimeError",
              "Native visualization requires the MuJoCo/EGL build");
#endif
}
} // namespace umr
