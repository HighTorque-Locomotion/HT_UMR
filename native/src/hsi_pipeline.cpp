#include "umr/hsi_pipeline.hpp"
#ifdef UMR_GRAIL_ASSETS
#include "umr/grail_assets.hpp"
#endif
#include "umr/arguments.hpp"
#include "umr/collision_assets.hpp"
#include "umr/hsi_config.hpp"
#include "umr/hsi_result.hpp"
#include "umr/hsi_source.hpp"
#include "umr/pipeline.hpp"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <unistd.h>
namespace umr {
namespace fs = std::filesystem;
namespace {
Value get(const Value &v, const char *k, Value d = {}) {
  auto p = v.find(k);
  return p ? *p : d;
}
std::string text(const Value &v, const char *k, std::string d = {}) {
  auto p = v.find(k);
  return p && p->kind != Value::Kind::Null ? p->text : d;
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
void validate_objects(const Value &config, const fs::path &source, bool dry) {
  auto hsi = config_section(config, "hsi_hoi"),
       solver = config_section(config, "solver");
  auto objects = get(hsi, "source_objects", Value::array());
  auto cost =
      get(solver, "robot_object_penetration_soft_cost", Value::floating(0));
  bool collision =
      get(solver, "robot_object_hard_constraint").truth() ||
      (cost.kind == Value::Kind::Float ? cost.real : std::stod(cost.text)) > 0;
  for (auto &item : objects.items) {
    fs::path obj = text(item, "obj"), xml = text(item, "xml"),
             prop = text(item, "prop");
    if (!fs::is_regular_file(obj) && !fs::is_regular_file(xml))
      throw Error("FileNotFoundError",
                  "HiPHI object mesh not found: " + obj.string());
    if (!fs::is_regular_file(prop))
      throw Error("FileNotFoundError",
                  "HiPHI object trajectory not found: " + prop.string());
    if (hsi_dataset_kind(source) == "hiphi" && collision) {
      bool ready = fs::is_regular_file(xml) && fs::file_size(xml) > 0,
           part = false;
      auto directory = xml.parent_path() / "object_collision" / obj.stem();
      if (fs::is_directory(directory))
        for (auto &e : fs::directory_iterator(directory))
          if (e.path().filename().string().starts_with("collision_") &&
              e.path().extension() == ".obj" && e.is_regular_file() &&
              e.file_size() > 0)
            part = true;
      if (!(ready && part) && !dry)
        prepare_hiphi_object(item);
    }
  }
}
} // namespace
Value parse_hsi_arguments(const std::vector<std::string> &cli,
                          const fs::path &root, bool hiphi) {
  auto schema = Value::object(), flags = Value::array();
  for (auto key : {"config", "defaults", "stage", "data", "seq_key", "out",
                   "start", "end", "stride", "max_frames",
                   "stream_chunk_frames", "work_dir", "force_build",
                   "force_train", "force_retarget", "skip_view", "dry_run"}) {
    std::string k = key, flag = k;
    std::replace(flag.begin(), flag.end(), '_', '-');
    bool boolean =
             k.starts_with("force_") || k == "skip_view" || k == "dry_run",
         integer = k == "start" || k == "end" || k == "stride" ||
                   k == "max_frames" || k == "stream_chunk_frames";
    auto spec = Value::object(), names = Value::array();
    names.items.push_back(Value::string("--" + flag));
    spec.set("flags", names);
    spec.set("dest", Value::string(k));
    spec.set("type", Value::string(integer ? "int" : "str"));
    spec.set("action", Value::string(boolean ? "store_true" : "store"));
    spec.set("required", Value::logical(false));
    Value fallback;
    if (boolean)
      fallback = Value::logical(false);
    else if (k == "stage")
      fallback = Value::string("all");
    else if (k == "config")
      fallback = Value::string(
          (root / "robot_configs/humanoid_retarget_unitree_g1_example.json")
              .string());
    else if (k == "defaults")
      fallback = Value::string(
          (root / (hiphi ? "humanoid_retarget_defaults_hiphi.json"
                         : "humanoid_retarget_defaults_hsi_hoi_standard.json"))
              .string());
    spec.set("default", fallback);
    Value choices;
    if (k == "stage") {
      choices = Value::array();
      for (auto s : {"all", "build", "train", "retarget", "view", "prepare"})
        choices.items.push_back(Value::string(s));
    }
    spec.set("choices", choices);
    flags.items.push_back(spec);
  }
  schema.set("flags", flags);
  return parse_schema_arguments(cli, schema);
}
void execute_hsi_pipeline(const Value &options, const fs::path &root) {
  bool dry = get(options, "dry_run").truth();
  fs::path work;
  bool temporary = text(options, "work_dir").empty();
  if (temporary) {
    char name[] = "/tmp/umr_hsi_hoi_XXXXXX";
    if (!mkdtemp(name))
      throw Error("OSError", "Cannot create HSI work directory");
    work = name;
  } else {
    work = fs::absolute(text(options, "work_dir"));
    if (!dry)
      fs::create_directories(work);
  }
  struct Cleanup {
    fs::path p;
    bool remove;
    ~Cleanup() {
      if (remove) {
        std::error_code e;
        fs::remove_all(p, e);
      }
    }
  } cleanup{work, temporary};
  auto base =
      load_hsi_config(text(options, "config"), text(options, "defaults"), root);
  auto [key, source] = resolve_hsi_sequence(base, options, root);
  fs::path object_dir = source;
  if (is_grail_sequence(source)) {
#ifdef UMR_GRAIL_ASSETS
    object_dir = prepare_grail_assets(key, source, base,
                                      get(options, "force_retarget").truth(),
                                      dry, work, root);
#else
    throw Error("RuntimeError",
                "Native GRAIL assets require the Python-free OpenUSD build");
#endif
  }
  auto motion = work / "motion" / (hsi_safe_name(key) + ".npz");
  auto data = hsi_standard_motion(key, source, object_dir);
  if (!dry) {
    fs::create_directories(motion.parent_path());
    save_result_npz(motion, data, true);
  }
  auto config = hsi_runtime_config(base, key, source, motion, work, options,
                                   root, object_dir);
  validate_objects(config, source, dry);
  fs::path config_file = text(config, "_config_path");
  if (!dry) {
    fs::create_directories(config_file.parent_path());
    std::ofstream(config_file) << clean(config).json() << "\n";
  }
  auto stage = text(options, "stage", "all");
  if (stage == "prepare")
    return;
  auto corr = config_section(config, "correspondence");
  bool shared = get(corr, "reuse_across_smplx_betas").truth();
  if (shared && (stage == "build" || stage == "train"))
    throw Error("ValueError",
                "HiPHI shared correspondence mode does not train per sequence");
  auto description = describe_pipeline(config, root);
  fs::path slots = text(description, "slots"),
           result = text(description, "result");
  auto run = [&](const Value &c, std::string s, Value opts) {
    opts.set("stage", Value::string(s));
    opts.set("skip_view", Value::logical(true));
    run_pipeline(c, opts, root);
  };
  if (!shared && (stage == "all" || stage == "build"))
    run(config, "build", options);
  if (!shared && (stage == "all" || stage == "train"))
    run(config, "train", options);
  if (stage == "all" || stage == "retarget") {
    bool compatible = pipeline_cache_compatible(slots, config, root, true);
    if (shared && (get(options, "force_build").truth() ||
                   get(options, "force_train").truth() || !compatible)) {
      auto shared_path = text(corr, "shared_config");
      if (shared_path.empty())
        throw Error("ValueError", "HiPHI shared correspondence is missing "
                                  "correspondence.shared_config");
      auto training =
          load_config(resolve_path(shared_path, config, root), root);
      auto d = describe_pipeline(training, root, false);
      if (fs::weakly_canonical(text(d, "slots")) != fs::weakly_canonical(slots))
        throw Error("ValueError",
                    "Shared correspondence config targets different slots");
      run(training, "build", options);
      auto training_options = options;
      training_options.set("force_train",
                           Value::logical(get(options, "force_train").truth() ||
                                          (fs::exists(slots) && !compatible)));
      run(training, "train", training_options);
      if (!dry && !pipeline_cache_compatible(slots, config, root, true))
        throw Error(
            "RuntimeError",
            "Shared correspondence remains incompatible after training");
    } else if (!compatible && !dry) {
      // The original prepares correspondence before deciding whether the
      // existing retarget result can be reused, even when no solve is needed.
      // The train-stage dispatcher already performs the preceding build.
      run(config, "train", options);
    }
    if (get(options, "force_retarget").truth() ||
        !hsi_result_compatible(result, config, motion, key, source)) {
      auto opts = options;
      opts.set("force_retarget", Value::logical(true));
      run(config, "retarget", opts);
    } else
      std::cout << "[HSIHOI] reuse retarget result: " << result << "\n";
    if (!dry)
      patch_hsi_result(result, config, key, source, object_dir);
  }
  if (stage == "view" ||
      (stage == "all" && !get(options, "skip_view").truth())) {
    if (stage == "view" && !dry)
      patch_hsi_result(result, config, key, source, object_dir);
    run(config, "view", options);
  }
}
} // namespace umr
