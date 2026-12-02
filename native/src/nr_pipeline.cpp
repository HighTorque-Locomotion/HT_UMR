#include "umr/nr_pipeline.hpp"
#include "umr/arguments.hpp"
#include "umr/hsi_config.hpp"
#include "umr/motion.hpp"
#include "umr/pipeline.hpp"
#include "umr/unicode.hpp"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <set>
#include <unistd.h>
namespace umr {
namespace fs = std::filesystem;
namespace {
Value get(const Value &v, const char *k, Value fallback = {}) {
  auto p = v.find(k);
  return p ? *p : fallback;
}
std::string str(const Value &v) {
  return v.kind == Value::Kind::String ? v.text
         : v.kind == Value::Kind::Null ? "None"
         : v.kind == Value::Kind::Bool ? (v.boolean ? "True" : "False")
                                       : v.json();
}
std::string text(const Value &v, const char *k, std::string fallback = {}) {
  auto p = v.find(k);
  return p ? str(*p) : fallback;
}
Value &section(Value &v, const char *k) {
  if (!v.find(k))
    v.set(k, Value::object());
  return *v.find(k);
}
Value clean(Value v) {
  if (v.kind == Value::Kind::Object) {
    std::erase_if(v.entries, [](auto &e) { return e.first.starts_with('_'); });
    for (auto &[k, x] : v.entries)
      x = clean(x);
  } else if (v.kind == Value::Kind::Array)
    for (auto &x : v.items)
      x = clean(x);
  return v;
}
Value sorted(Value v) {
  if (v.kind == Value::Kind::Object) {
    for (auto &[k, x] : v.entries)
      x = sorted(x);
    std::sort(v.entries.begin(), v.entries.end(),
              [](auto &a, auto &b) { return a.first < b.first; });
  } else if (v.kind == Value::Kind::Array)
    for (auto &x : v.items)
      x = sorted(x);
  return v;
}
std::string trim(std::string s) {
  auto a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
  return a == s.npos ? "" : s.substr(a, b - a + 1);
}
void patch(const fs::path &path, const Value &config, bool dry) {
  if (dry) {
    std::cout << "[NRPipeline] would patch NR metadata: " << path << "\n";
    return;
  }
  static const std::set<std::string> allowed{
      "qpos",          "fps",
      "frame_ids",     "robot_xml",
      "robot_name",    "robot_joint_names",
      "source_data",   "source_sequence_key",
      "source_format", "smpl_scale",
      "ground_z",      "zero_source_finger_pose"};
  auto data = load_cache(path);
  std::erase_if(data, [](auto &e) { return !allowed.contains(e.first); });
  auto motion = config_section(config, "motion");
  for (auto pair : {std::pair{"source_data", text(motion, "data")},
                    std::pair{"source_sequence_key", text(motion, "seq_key")},
                    std::pair{"source_format", std::string("nr_fbx_bvh")}}) {
    bool found = false;
    for (auto &[k, v] : data)
      if (k == pair.first) {
        v = unicode_scalar(pair.second);
        found = true;
        break;
      }
    if (!found)
      data.emplace_back(pair.first, unicode_scalar(pair.second));
  }
  save_result_npz(path, data, true);
}
} // namespace
Value parse_nr_pipeline_arguments(const std::vector<std::string> &cli,
                                  const fs::path &root) {
  auto schema = Value::object(), flags = Value::array();
  for (auto key : {"config", "defaults", "stage", "data", "seq_key", "out",
                   "start", "end", "stride", "max_frames", "force_build",
                   "force_train", "force_retarget", "skip_view", "dry_run"}) {
    std::string name = key, flag = "--" + name;
    std::replace(flag.begin(), flag.end(), '_', '-');
    bool boolean =
        name.starts_with("force_") || name == "skip_view" || name == "dry_run";
    bool integer = name == "start" || name == "end" || name == "stride" ||
                   name == "max_frames";
    auto spec = Value::object(), names = Value::array();
    names.items.push_back(Value::string(flag));
    spec.set("flags", names);
    spec.set("dest", Value::string(name));
    spec.set("type", Value::string(integer ? "int" : "str"));
    spec.set("action", Value::string(boolean ? "store_true" : "store"));
    spec.set("required", Value::logical(false));
    Value def = boolean ? Value::logical(false) : Value{};
    if (name == "stage")
      def = Value::string("all");
    if (name == "config")
      def = Value::string(
          (root / "robot_configs/humanoid_retarget_unitree_g1_example.json")
              .string());
    if (name == "defaults")
      def =
          Value::string((root / "humanoid_retarget_defaults_nr.json").string());
    spec.set("default", def);
    Value choices;
    if (name == "stage") {
      choices = Value::array();
      for (auto stage :
           {"all", "build", "train", "retarget", "view", "prepare"})
        choices.items.push_back(Value::string(stage));
    }
    spec.set("choices", choices);
    flags.items.push_back(spec);
  }
  schema.set("flags", flags);
  return parse_schema_arguments(cli, schema);
}
Value nr_runtime_config(const Value &base, const Value &options,
                        const fs::path &runtime, const fs::path &root) {
  auto motion = config_section(base, "motion");
  auto raw = get(options, "data").kind != Value::Kind::Null
                 ? fs::weakly_canonical(fs::absolute(text(options, "data")))
                 : resolve_path(text(motion, "data"), base, root);
  bool valid = fs::is_directory(raw) &&
               fs::is_directory(raw / "motion_actor_retarget_205_with_ids"),
       fbx = false;
  if (valid)
    for (auto &e : fs::directory_iterator(raw))
      if (e.path().extension() == ".fbx")
        fbx = true;
  if (!valid || !fbx)
    throw Error("ValueError", "Not an NR FBX/BVH root: " + raw.string());
  raw = fs::canonical(raw);
  auto key = get(options, "seq_key").truth() ? text(options, "seq_key")
                                             : text(motion, "seq_key");
  if (key.ends_with(".bvh"))
    key.resize(key.size() - 4);
  std::pair<std::string, SmplMotion> chosen;
  try {
    chosen = select_smpl_motion(raw, key, 0);
  } catch (const Error &error) {
    if (error.category != "KeyError")
      throw;
    std::vector<fs::path> files;
    for (auto &entry :
         fs::directory_iterator(raw / "motion_actor_retarget_205_with_ids"))
      if (entry.path().extension() == ".bvh")
        files.push_back(entry.path());
    std::sort(files.begin(), files.end());
    std::string sample;
    size_t count = 0;
    for (auto &file : files)
      for (auto name : {file.stem().string(), file.filename().string()}) {
        if (count++ >= 12)
          break;
        if (!sample.empty())
          sample += ", ";
        sample += name;
      }
    throw Error("KeyError",
                "NR sequence '" + key + "' not found. First keys: " + sample);
  }
  key = chosen.first;
  auto config = clean(base);
  std::erase_if(config.entries, [](auto &e) {
    return e.first == "nr" || e.first == "hsi_hoi";
  });
  auto &m = section(config, "motion");
  m.set("data", Value::string(raw.string()));
  m.set("seq_key", Value::string(key));
  m.set("seq_index", Value::integer("0"));
  for (auto k : {"start", "end", "stride", "max_frames"})
    if (get(options, k).kind != Value::Kind::Null)
      m.set(k, get(options, k));
  std::string name = "nr_" + hsi_safe_name(raw.filename().string());
  auto &t = section(config, "smpl_template");
  t.set("source", Value::string("motion"));
  t.set("type", Value::string("nr_fbx"));
  t.set("use_betas", Value::logical(false));
  t.set("use_gender", Value::logical(false));
  t.set("name", Value::string(name));
  t.set("betas", Value{});
  auto robot = hsi_safe_name(text(robot_config(config), "name"));
  auto &corr = section(config, "correspondence");
  corr.set("smpl_name", Value::string("auto"));
  auto tag = hsi_safe_name(trim(text(corr, "cache_tag")));
  std::string suffix = tag.empty() ? "" : "_" + tag;
  section(corr, "dataset")
      .set("out", Value::string("data/correspondence_" + robot + "_" + name +
                                "_nr_v3" + suffix + ".npz"));
  auto &train = section(corr, "train");
  train.set("template_name", Value::string(name));
  train.set("out_dir", Value::string("output/correspondence_" + robot + "_" +
                                     name + "_nr_v3" + suffix));
  train.set("fixed_template", Value::logical(false));
  auto &solver = section(config, "solver");
  section(solver, "body_segment")
      .set("module", Value::string("retarget_body_segment_surface_hoi_hsi"));
  std::erase_if(solver.entries, [](auto &e) {
    return e.first.starts_with("object_") ||
           e.first.starts_with("robot_object_") ||
           e.first == "retarget_object_size";
  });
  auto output = get(options, "out").kind != Value::Kind::Null
                    ? fs::weakly_canonical(fs::absolute(text(options, "out")))
                    : root / "output" / (robot + "_retarget") /
                          (hsi_safe_name(key) + "_nr_" + robot + ".npz");
  section(config, "retarget").set("out", Value::string(output.string()));
  auto path = runtime / (hsi_safe_name(key) + "_runtime_config.json");
  config.set("_config_path", Value::string(path.string()));
  config.set("_config_dir", Value::string(path.parent_path().string()));
  if (!get(options, "dry_run").truth()) {
    fs::create_directories(path.parent_path());
    std::ofstream f(path);
    if (!f)
      throw Error("OSError", "Cannot write NR runtime config");
    f << sorted(clean(config)).json() << "\n";
  }
  return config;
}
void execute_nr_pipeline(const Value &options, const fs::path &root) {
  char name[] = "/tmp/umr_nr_config_XXXXXX";
  if (!mkdtemp(name))
    throw Error("OSError", "Cannot create NR runtime directory");
  struct Cleanup {
    fs::path path;
    ~Cleanup() {
      std::error_code error;
      fs::remove_all(path, error);
    }
  } cleanup{name};
  auto base =
      load_hsi_config(text(options, "config"), text(options, "defaults"), root);
  auto config = nr_runtime_config(base, options, name, root);
  auto stage = text(options, "stage", "all");
  if (stage == "prepare")
    return;
  auto run = options;
  run.set("skip_view", Value::logical(true));
  run.set("native_nr", Value::logical(true));
  auto result = fs::path(text(config_section(config, "retarget"), "out"));
  if (stage != "view")
    run_pipeline(config, run, root);
  if (stage == "retarget" || stage == "all" || stage == "view")
    patch(result, config, get(options, "dry_run").truth());
  if (stage == "view" ||
      (stage == "all" && !get(options, "skip_view").truth())) {
    run.set("stage", Value::string("view"));
    run_pipeline(config, run, root);
  }
}
} // namespace umr
