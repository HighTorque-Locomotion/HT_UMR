#include "umr/character_pipeline.hpp"
#include "umr/character_retarget.hpp"
#include "umr/correspondence_dataset.hpp"
#include "umr/motion.hpp"
#include "umr/pipeline.hpp"
#include "umr/profile.hpp"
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
  auto &out = *v.find(k);
  if (out.kind != Value::Kind::Object)
    throw Error("TypeError", "path parent must be an object");
  return out;
}
Value merge(Value base, const Value &override) {
  for (auto &[k, v] : override.entries) {
    if (k == "extends" || k == "_config_path" || k == "_config_dir")
      continue;
    auto p = base.find(k);
    base.set(k, p && p->kind == Value::Kind::Object &&
                        v.kind == Value::Kind::Object
                    ? merge(*p, v)
                    : v);
  }
  return base;
}
std::string trim(std::string s) {
  auto a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
  return a == s.npos ? "" : s.substr(a, b - a + 1);
}
fs::path path(const Value &v, const char *key, const fs::path &fallback,
              const Value &config, const fs::path &root) {
  auto p = v.find(key);
  auto raw = p && p->kind != Value::Kind::Null ? str(*p) : fallback.string();
  if (raw.empty())
    return {};
  auto out = resolve_path(raw, config, root);
  if (!fs::exists(out) && !fs::path(raw).is_absolute() &&
      fs::exists(root / raw))
    return fs::weakly_canonical(root / raw);
  return out;
}
Value absolute_config(Value config, const fs::path &root) {
  auto d = describe_character_pipeline(config, root);
  auto robot = robot_config(config),
       source = config_section(config, "source_character"),
       motion = config_section(config, "motion");
  auto set = [&](const char *s, const char *k, const fs::path &p) {
    if (!p.empty())
      section(config, s).set(k, Value::string(p.string()));
  };
  set("robot", "xml", path(robot, "xml", {}, config, root));
  set("source_character", "xml",
      path(source, "xml", text(robot, "xml"), config, root));
  set("motion", "data", path(motion, "data", {}, config, root));
  section(section(config, "correspondence"), "dataset")
      .set("out", *d.find("dataset"));
  section(section(config, "correspondence"), "train")
      .set("out_dir", *d.find("train_dir"));
  auto corr = config_section(config, "correspondence");
  if (get(corr, "slots").truth())
    section(config, "correspondence").set("slots", *d.find("slots"));
  section(config, "retarget").set("out", *d.find("result"));
  return config;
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
bool result_compatible(const fs::path &file) {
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
  static const std::set<std::string> required = {
      "qpos",         "fps",         "frame_ids",
      "robot_xml",    "source_data", "source_sequence_key",
      "source_format"};
  try {
    auto c = load_cache(file);
    std::set<std::string> keys;
    for (auto &[k, a] : c) {
      if (!allowed.contains(k))
        return false;
      keys.insert(k);
    }
    for (auto &k : required)
      if (!keys.contains(k))
        return false;
    auto field = [&](const char *name) -> const Array & {
      for (auto &[k, a] : c)
        if (k == name)
          return a;
      throw Error("KeyError", name);
    };
    auto &q = field("qpos"), &ids = field("frame_ids");
    size_t n = 1;
    for (auto s : ids.shape)
      n *= s;
    return q.shape.size() == 2 && q.shape[0] > 0 && q.shape[0] == n;
  } catch (const Error &e) {
    if (e.category == "OSError" || e.category == "TypeError" ||
        e.category == "ValueError" || e.category == "KeyError")
      return false;
    throw;
  }
}
} // namespace
Value load_character_pipeline_config(const fs::path &file,
                                     const fs::path &root) {
  auto defaults = load_config(
           root / "humanoid_retarget_defaults_humanoid_character.json", root,
           false),
       override = load_config(file, root, false);
  auto c = merge(defaults, override);
  for (auto key : {"_config_path", "_config_dir"})
    c.set(key, *override.find(key));
  c.set("_source_config_path",
        Value::string(fs::weakly_canonical(fs::absolute(file)).string()));
  return c;
}
Value describe_character_pipeline(Value config, const fs::path &root) {
  auto corr = config_section(config, "correspondence"),
       source = config_section(config, "source_character"),
       robot = robot_config(config), motion = config_section(config, "motion");
  auto pair = text(source, "name", text(corr, "source_name", "character")) +
              "_to_" + text(robot, "name");
  auto frame = trim(text(corr, "frame_name"));
  if (!frame.empty())
    pair += "_" + frame;
  auto dataset =
      path(config_section(corr, "dataset"), "out",
           root / ("data/correspondence_" + pair + ".npz"), config, root);
  auto train = path(config_section(corr, "train"), "out_dir",
                    root / ("output/correspondence_" + pair), config, root);
  auto slots = get(corr, "slots").truth()
                   ? path(corr, "slots", {}, config, root)
                   : train / "correspondence_slots_final.npz";
  auto seq = trim(text(motion, "seq_key"));
  if (seq.empty() && get(motion, "data").truth())
    seq = fs::path(text(motion, "data")).stem().string();
  if (seq.empty())
    seq = "sequence_" + text(motion, "seq_index", "0");
  auto rn = safe_pipeline_component(text(robot, "name"));
  auto result =
      path(config_section(config, "retarget"), "out",
           root / "output" / (rn + "_retarget") /
               (safe_pipeline_component(seq) + "_character_" + rn + ".npz"),
           config, root);
  Value out = Value::object();
  for (auto &[k, v] :
       std::vector<std::pair<std::string, fs::path>>{{"dataset", dataset},
                                                     {"train_dir", train},
                                                     {"slots", slots},
                                                     {"result", result}})
    out.set(k, Value::string(v.string()));
  return out;
}
void execute_character_pipeline(const Value &options, const fs::path &root) {
  auto config = absolute_config(
      load_character_pipeline_config(text(options, "config"), root), root);
  char pattern[] = "/tmp/umr_character_config_XXXXXX";
  auto *created = mkdtemp(pattern);
  if (!created)
    throw Error("OSError", "Cannot create runtime configuration directory");
  struct Temporary {
    fs::path path;
    ~Temporary() {
      std::error_code e;
      fs::remove_all(path, e);
    }
  } temporary{created};
  auto runtime = temporary.path / (text(robot_config(config), "name") +
                                   "_character_runtime_config.json");
  auto copy = absolute_config(config, root);
  copy.set("_config_path", Value::string(runtime.string()));
  copy.set("_config_dir", Value::string(temporary.path.string()));
  {
    std::ofstream out(runtime);
    out << sorted(copy).json() << '\n';
    out.close();
    if (!out)
      throw Error("OSError", "Cannot write runtime config");
  }
  auto d = describe_character_pipeline(config, root);
  fs::path dataset = text(d, "dataset"), slots = text(d, "slots"),
           result = text(d, "result");
  bool dry = get(options, "dry_run").truth();
  auto stage = text(options, "stage", "all");
  auto build = [&] {
    if (fs::exists(dataset) && !get(options, "force_build").truth()) {
      std::cout << "[CharacterPipeline] reuse correspondence dataset: "
                << dataset << '\n';
      return;
    }
    if (dry) {
      std::cout << "[CharacterPipeline] would build correspondence dataset: "
                << dataset << '\n';
      return;
    }
    build_character_correspondence_dataset(config, root, dataset);
  };
  auto train = [&] {
    train_pipeline_correspondence(config, dataset, root,
                                  get(options, "force_train").truth(), dry);
    // The original imported helper returns its own slots_out, including
    // explicit overrides.
    slots = text(describe_pipeline(config, root, false), "slots");
  };
  if (stage == "all" || stage == "build")
    build();
  if (stage == "all" || stage == "train") {
    if (!dry && !fs::exists(dataset))
      build();
    train();
  }
  if (stage == "all" || stage == "retarget") {
    if (!dry && !fs::exists(slots)) {
      if (!fs::exists(dataset))
        build();
      train();
    }
    if (fs::exists(result) && !get(options, "force_retarget").truth() &&
        result_compatible(result))
      std::cout << "[CharacterPipeline] reuse retarget result: " << result
                << '\n';
    else {
      auto motion = config_section(config, "motion"),
           corr = config_section(config, "correspondence");
      Value args = Value::object();
      args.set("data", get(motion, "data"));
      for (auto k : {"seq_index", "start", "end", "stride", "max_frames"})
        args.set(k, get(motion, k,
                        Value::integer(std::string(k) == "end"      ? "-1"
                                       : std::string(k) == "stride" ? "1"
                                                                    : "0")));
      if (get(motion, "seq_key").truth())
        args.set("seq_key", *motion.find("seq_key"));
      auto cli = std::vector<std::string>{"--config", runtime.string()};
      auto tail = list_of_args(args);
      cli.insert(cli.end(), tail.begin(), tail.end());
      cli.insert(cli.end(),
                 {"--slots", slots.string(), "--out", result.string()});
      if (get(corr, "slots_field").truth())
        cli.insert(cli.end(), {"--slots-field", text(corr, "slots_field")});
      if (dry)
        std::cout << "[CharacterPipeline] would retarget: " << result << '\n';
      else {
        ProfileRun profile;
        retarget_character(parse_character_arguments(cli, root), root);
      }
    }
  }
  if (stage == "view" || (stage == "all" && !get(options, "skip_view").truth()))
    visualize_pipeline_result(config, result, root, dry);
}
} // namespace umr
