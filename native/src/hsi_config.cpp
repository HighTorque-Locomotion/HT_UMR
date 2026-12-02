#include "umr/hsi_config.hpp"
#include "umr/hsi_motion.hpp"
#include "umr/hsi_source.hpp"
#include <algorithm>
#include <fstream>
#include <openssl/sha.h>
#include <regex>
namespace umr {
namespace fs = std::filesystem;
namespace {
Value get(const Value &v, const char *k, Value fallback = {}) {
  auto p = v.find(k);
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
  auto p = v.find(k);
  return p ? str(*p) : fallback;
}
std::string lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return s;
}
Value clean(Value v) {
  if (v.kind == Value::Kind::Object) {
    std::erase_if(v.entries, [](auto &e) { return e.first.starts_with("_"); });
    for (auto &[k, x] : v.entries)
      x = clean(x);
  } else if (v.kind == Value::Kind::Array)
    for (auto &x : v.items)
      x = clean(x);
  return v;
}
Value merge(Value base, const Value &over) {
  for (auto &[k, v] : over.entries) {
    if (k == "extends" || k == "_config_path" || k == "_config_dir")
      continue;
    auto old = base.find(k);
    base.set(k, old && old->kind == Value::Kind::Object &&
                        v.kind == Value::Kind::Object
                    ? merge(*old, v)
                    : v);
  }
  return base;
}
Value &section(Value &v, const char *key) {
  if (!v.find(key))
    v.set(key, Value::object());
  auto &out = *v.find(key);
  if (out.kind != Value::Kind::Object)
    throw Error("TypeError", "expected configuration dictionary");
  return out;
}
bool sequence_dir(const fs::path &p) {
  return fs::is_directory(p) &&
         (fs::is_regular_file(p / "motion_actor_smplx.npz") ||
          ((fs::exists(p / "poses.npy") ||
            fs::exists(p / "smpl_pose_axis_angle.npy")) &&
           (fs::exists(p / "trans.npy") || fs::exists(p / "transl.npy")) &&
           fs::exists(p / "betas.npy")));
}
Value read_json(const fs::path &p) {
  std::ifstream f(p);
  if (!f)
    throw Error("FileNotFoundError", p.string());
  return parse_json(std::string(std::istreambuf_iterator<char>(f), {}));
}
} // namespace
std::string hsi_safe_name(const std::string &value) {
  auto name = std::regex_replace(value, std::regex("[^A-Za-z0-9_.-]+"), "_");
  auto first = name.find_first_not_of('_');
  name = first == std::string::npos
             ? "sequence"
             : name.substr(first, name.find_last_not_of('_') - first + 1);
  if (name.size() <= 180)
    return name;
  unsigned char digest[SHA256_DIGEST_LENGTH];
  SHA256(reinterpret_cast<const unsigned char *>(name.data()), name.size(),
         digest);
  std::string hex;
  for (auto c : digest) {
    hex += "0123456789abcdef"[c >> 4];
    hex += "0123456789abcdef"[c & 15];
  }
  return name.substr(0, 160) + "_" + hex.substr(0, 12);
}
Value load_hsi_config(const fs::path &path, const fs::path &defaults,
                      const fs::path &root) {
  auto def = load_config(defaults, root, false),
       user = load_config(path, root, false);
  auto result = merge(clean(def), clean(user));
  auto robot = config_section(user, "robot");
  if (get(robot, "xml").truth())
    section(result, "robot")
        .set("xml", Value::string(
                        resolve_path(text(robot, "xml"), user, root).string()));
  for (auto key : {"_config_path", "_config_dir"})
    result.set(key, get(user, key));
  return result;
}
std::pair<std::string, fs::path> resolve_hsi_sequence(const Value &config,
                                                      const Value &options,
                                                      const fs::path &root) {
  auto motion = config_section(config, "motion");
  bool data_override = get(options, "data").kind != Value::Kind::Null;
  auto data = data_override
                  ? get(options, "data")
                  : get(motion, "data",
                        Value::string(
                            "sample_data/omnicontact/soccer/case3_kick_right"));
  if (data.kind == Value::Kind::Null)
    throw Error("ValueError", "motion.data must point to a sequence source");
  auto path = resolve_path(str(data), config, root);
  auto key = get(options, "seq_key").kind != Value::Kind::Null
                 ? get(options, "seq_key")
                 : get(motion, "seq_key", Value::string(""));
  auto selected = [&](std::string fallback) {
    auto override = get(options, "seq_key");
    return override.truth() ? str(override)
           : data_override  ? fallback
           : key.truth()    ? str(key)
                            : fallback;
  };
  if (is_grail_sequence(path))
    return {selected(path.stem().string()), fs::weakly_canonical(path)};
  if (sequence_dir(path))
    return {selected(path.filename().string()), fs::weakly_canonical(path)};
  if (!key.truth())
    throw Error("ValueError",
                "Set motion.seq_key or --seq-key for a sequence root");
  if (fs::is_directory(path / "recon") &&
      fs::is_directory(path / "object_usd")) {
    auto file = path / "recon" / (str(key) + ".pkl");
    if (is_grail_sequence(file))
      return {str(key), fs::weakly_canonical(file)};
    throw Error("FileNotFoundError",
                "GRAIL sequence not found: " + file.string());
  }
  std::vector<fs::path> candidates{
      path / str(key), path / "train_and_test" / str(key),
      path / "train" / str(key), path / "test" / str(key)};
  if (fs::exists(path / "manifest.json"))
    try {
      auto manifest = read_json(path / "manifest.json");
      auto records = manifest.kind == Value::Kind::Array
                         ? manifest
                         : get(manifest, "sequences", Value::array());
      for (auto &record : records.items)
        if (record.kind == Value::Kind::Object &&
            text(record, "seq_name") == str(key) &&
            !text(record, "data_dir").empty())
          candidates.push_back(path / text(record, "data_dir"));
    } catch (const std::exception &) {
    }
  for (auto &candidate : candidates)
    if (sequence_dir(candidate))
      return {str(key), fs::weakly_canonical(candidate)};
  throw Error("FileNotFoundError", "HSI-HOI sequence not found: " + str(key));
}
Value hsi_runtime_config(const Value &base, const std::string &key,
                         const fs::path &source, const fs::path &motion_npz,
                         const fs::path &work, const Value &options,
                         const fs::path &root, const fs::path &object_dir) {
  Value config = clean(base);
  auto &motion = section(config, "motion");
  motion.set("data", Value::string(motion_npz.string()));
  motion.set("seq_key", Value::string(motion_npz.stem().string()));
  motion.set("seq_index", Value::integer("0"));
  for (auto name : {"start", "end", "stride", "max_frames"})
    if (auto p = options.find(name); p && p->kind != Value::Kind::Null)
      motion.set(name, *p);
  auto source_motion = load_hsi_motion(source);
  auto &corr = section(config, "correspondence");
  section(corr, "dataset");
  section(corr, "train");
  auto model_dir = get(config, "smplx_model_dir", Value::string("smpl"));
  auto templ = config_section(config, "smpl_template");
  if (get(corr, "reuse_across_smplx_betas").truth()) {
    auto shared = config_section(corr, "shared_smplx_template");
    if (lower(text(templ, "type", "smplx")) != "smplx")
      throw Error("ValueError", "Shared correspondence supports SMPL-X only");
    if (lower(text(templ, "source", "motion")) != "motion")
      throw Error(
          "ValueError",
          "Shared SMPL-X correspondence requires motion template source");
    if (!get(corr, "slots").truth())
      throw Error("ValueError", "Shared correspondence requires slots");
    if (text(shared, "name").empty() ||
        text(corr, "smpl_name", "auto") != text(shared, "name"))
      throw Error("ValueError", "Shared correspondence slot/template mismatch");
    if (get(shared, "betas").kind == Value::Kind::Null)
      throw Error("ValueError", "Shared correspondence requires betas");
  } else {
    Value model = Value::object(), genders = Value::array(),
          models = Value::array();
    model.set("type", Value::string(source_motion.model_type));
    model.set("dir", model_dir);
    genders.items.push_back(Value::string(source_motion.gender));
    model.set("genders", genders);
    auto name = text(templ, "name", "auto");
    if (!name.empty() && name != "auto")
      model.set("name", Value::string(name));
    models.items.push_back(model);
    auto stem = hsi_safe_name(text(robot_config(config), "name")) + "_" +
                hsi_safe_name(key) + "_hsi_hoi";
    section(corr, "dataset").set("smpl_models", models);
    section(corr, "dataset")
        .set("out", Value::string("data/correspondence_" + stem + ".npz"));
    section(corr, "train")
        .set("out_dir", Value::string("output/correspondence_" + stem));
  }
  auto &solver = section(config, "solver");
  if (text(solver, "trajectory_warm_start_mode", "sequential") == "forward")
    solver.set("trajectory_warm_start_mode", Value::string("sequential"));
  auto objects = discover_hsi_objects(object_dir.empty() ? source : object_dir);
  if (hsi_dataset_kind(source) == "hiphi" && objects.items.empty())
    config = merge(config, config_section(config_section(config, "hiphi"),
                                          "non_interaction_overrides"));
  auto &hsi = section(config, "hsi_hoi");
  section(hsi, "object")
      .set("output_up", Value::string(source_motion.output_up));
  hsi.set("source_objects", objects);
  auto &retarget = section(config, "retarget");
  if (auto p = options.find("stream_chunk_frames");
      p && p->kind != Value::Kind::Null) {
    if (std::stoll(p->text) < 0)
      throw Error("ValueError", "--stream-chunk-frames must be non-negative");
    retarget.set("stream_chunk_frames", *p);
  }
  if (get(options, "out").kind != Value::Kind::Null)
    retarget.set("out", get(options, "out"));
  else if (!get(retarget, "out").truth()) {
    auto robot = text(robot_config(config), "name");
    retarget.set("out", Value::string((root / "output" / (robot + "_retarget") /
                                       (hsi_safe_name(key) + "_hsi_hoi_" +
                                        robot + ".npz"))
                                          .string()));
  }
  auto temp = work / "configs" / (hsi_safe_name(key) + "_runtime_config.json");
  config.set("_config_path", Value::string(temp.string()));
  config.set("_config_dir", Value::string(temp.parent_path().string()));
  auto &final_hsi = section(config, "hsi_hoi");
  final_hsi.set(
      "source_sequence_dir",
      Value::string((object_dir.empty() ? source : object_dir).string()));
  final_hsi.set("source_sequence_key", Value::string(key));
  if (is_grail_sequence(source)) {
    auto &obj = section(final_hsi, "object");
    obj.set("output_up", Value::string("z"));
    obj.set("convert_y_up", Value::logical(false));
    obj.set("object_scale", Value::floating(1.));
    section(section(config, "view"), "extra_args")
        .set("source_object_scale", Value::floating(1.));
  }
  return config;
}
} // namespace umr
