#include "umr/hiphi_batch.hpp"
#include "umr/arguments.hpp"
#include "umr/hsi_config.hpp"
#include "umr/hsi_result.hpp"
#include "umr/hsi_source.hpp"
#include "umr/pipeline.hpp"
#include "umr/process.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <deque>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <unistd.h>
namespace umr {
namespace fs = std::filesystem;
namespace {
Value get(const Value &v, const std::string &k, Value fallback = {}) {
  auto p = v.find(k);
  return p ? *p : fallback;
}
std::string text(const Value &v, const std::string &k,
                 std::string fallback = {}) {
  auto p = v.find(k);
  return p && p->kind != Value::Kind::Null ? p->text : fallback;
}
int integer(const Value &v) {
  return v.kind == Value::Kind::Float  ? int(v.real)
         : v.kind == Value::Kind::Bool ? v.boolean
                                       : std::stoi(v.text);
}
std::string scalar(const Value &v) {
  return v.kind == Value::Kind::String ? v.text : v.json();
}
Value json_file(const fs::path &p) {
  std::ifstream in(p);
  if (!in)
    throw Error("FileNotFoundError", p.string());
  return parse_json(std::string(std::istreambuf_iterator<char>(in), {}));
}
Value strings(const std::vector<std::string> &s) {
  auto v = Value::array();
  for (auto &x : s)
    v.items.push_back(Value::string(x));
  return v;
}
std::string safe(std::string s) {
  std::string out;
  bool bad = false;
  for (unsigned char c : s) {
    bool valid = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                 (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-';
    if (valid) {
      out += c;
      bad = false;
    } else if (!bad) {
      out += '_';
      bad = true;
    }
  }
  auto a = out.find_first_not_of('_'), b = out.find_last_not_of('_');
  return a == std::string::npos ? "sequence" : out.substr(a, b - a + 1);
}
Value schema(const fs::path &root) {
  auto flags = Value::array();
  for (auto key : {"config",
                   "defaults",
                   "batch_config",
                   "data_root",
                   "sequence",
                   "output_root",
                   "workers",
                   "object_workers",
                   "object_cpu_threads",
                   "retarget_cpu_threads",
                   "retarget_gpus",
                   "limit",
                   "start",
                   "end",
                   "stride",
                   "max_frames",
                   "stream_chunk_frames",
                   "force_object_preprocess",
                   "force_build",
                   "force_train",
                   "force_retarget",
                   "no_skip_existing",
                   "object_only",
                   "correspondence_only",
                   "dry_run"}) {
    std::string k = key, flag = k;
    std::replace(flag.begin(), flag.end(), '_', '-');
    bool boolean = k.starts_with("force_") || k == "no_skip_existing" ||
                   k == "object_only" || k == "correspondence_only" ||
                   k == "dry_run";
    bool number = k == "workers" || k == "object_workers" ||
                  k == "object_cpu_threads" || k == "retarget_cpu_threads" ||
                  k == "limit" || k == "start" || k == "end" || k == "stride" ||
                  k == "max_frames" || k == "stream_chunk_frames";
    Value fallback;
    if (boolean)
      fallback = Value::logical(false);
    else if (k == "limit")
      fallback = Value::integer("0");
    else if (k == "config")
      fallback = Value::string(
          (root / "robot_configs/humanoid_retarget_unitree_g1_example.json")
              .string());
    else if (k == "defaults")
      fallback = Value::string(
          (root / "humanoid_retarget_defaults_hiphi.json").string());
    else if (k == "batch_config")
      fallback = Value::string(
          (root / "humanoid_retarget_defaults_batch_hiphi.json").string());
    auto spec = Value::object();
    spec.set("flags", strings({"--" + flag}));
    spec.set("dest", Value::string(k));
    spec.set("default", fallback);
    spec.set("type", Value::string(number ? "int" : "str"));
    spec.set("action", Value::string(boolean           ? "store_true"
                                     : k == "sequence" ? "append"
                                                       : "store"));
    spec.set("required", Value::logical(false));
    spec.set("choices", {});
    flags.items.push_back(spec);
  }
  auto v = Value::object();
  v.set("flags", flags);
  return v;
}
fs::path batch_path(Value raw, Value fallback, const fs::path &config,
                    const fs::path &root) {
  fs::path p = scalar(raw.kind == Value::Kind::Null ? fallback : raw);
  if (p.is_absolute())
    return fs::weakly_canonical(p);
  auto candidate = config.parent_path() / p;
  return fs::weakly_canonical(
      fs::exists(candidate) || p.string().starts_with('.') ? candidate
                                                           : root / p);
}
std::string trim(std::string s) {
  auto a = s.find_first_not_of(" \r\n\t"), b = s.find_last_not_of(" \r\n\t");
  return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}
std::vector<std::string> gpus(Value v) {
  auto s = trim(v.truth() ? scalar(v) : "auto");
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  if (s.empty() || s == "none" || s == "off" || s == "cpu")
    return {};
  std::vector<std::string> out;
  if (s == "auto") {
    try {
      ChildProcess child(
          {"nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"});
      child.close_input();
      std::string line;
      while (child.read_line(line))
        if (!trim(line).empty())
          out.push_back(trim(line));
      if (child.wait())
        return {};
    } catch (...) {
      return {};
    }
    return out;
  }
  size_t i = 0;
  for (;;) {
    auto j = s.find(',', i);
    auto item = trim(s.substr(i, j - i));
    if (!item.empty())
      out.push_back(item);
    if (j == std::string::npos)
      break;
    i = j + 1;
  }
  return out;
}
std::map<std::string, std::string> environment(int threads,
                                               const std::string &device) {
  std::map<std::string, std::string> env{{"CUDA_VISIBLE_DEVICES", device}};
  for (auto k : {"OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "BLIS_NUM_THREADS", "NUMBA_NUM_THREADS"})
    env[k] = std::to_string(std::max(1, threads));
  return env;
}
std::vector<fs::path> discover(const fs::path &root, const Value &requested,
                               int limit) {
  auto search = fs::is_directory(root / "data") ? root / "data" : root;
  std::vector<fs::path> paths, metadata;
  if (fs::is_directory(search))
    for (auto &e : fs::recursive_directory_iterator(search))
      if (e.path().filename() == "metadata.json")
        metadata.push_back(e.path());
  std::sort(metadata.begin(), metadata.end());
  for (auto &file : metadata) {
    Value m;
    try {
      m = json_file(file);
    } catch (const Error &e) {
      if (e.category == "ValueError" || e.category == "FileNotFoundError" ||
          e.category == "JSONDecodeError")
        continue;
      throw;
    }
    auto d = text(m, "dataset");
    std::transform(d.begin(), d.end(), d.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    if (d != "hiphi")
      continue;
    auto path = fs::weakly_canonical(file.parent_path());
    if (!fs::is_regular_file(path / "motion_actor_smplx.npz"))
      throw Error("FileNotFoundError",
                  "HiPHI SMPL-X motion not found: " +
                      (path / "motion_actor_smplx.npz").string());
    paths.push_back(path);
  }
  std::sort(paths.begin(), paths.end());
  paths.erase(std::unique(paths.begin(), paths.end()), paths.end());
  if (requested.truth()) {
    std::set<std::string> names, found;
    for (auto &v : requested.items)
      names.insert(v.text);
    std::erase_if(paths, [&](auto &p) {
      bool keep = false;
      for (auto &v : names)
        if (p.filename() == v ||
            p.lexically_relative(search).generic_string() == v) {
          found.insert(v);
          keep = true;
        }
      return !keep;
    });
    if (found != names)
      throw Error("FileNotFoundError",
                  "HiPHI motion ids not found under " + search.string());
  }
  if (limit > 0 && paths.size() > size_t(limit))
    paths.resize(limit);
  if (paths.empty())
    throw Error("FileNotFoundError",
                "No converted HiPHI sequences found under " + search.string());
  return paths;
}
std::vector<fs::path> existing_parts(const Value &item) {
  fs::path xml = text(item, "xml"), obj = text(item, "obj");
  std::vector<fs::path> parts;
  if (!fs::is_regular_file(xml) || fs::file_size(xml) == 0)
    return parts;
  auto dir = xml.parent_path() / "object_collision" / obj.stem();
  if (fs::is_directory(dir))
    for (auto &e : fs::directory_iterator(dir))
      if (e.path().filename().string().starts_with("collision_") &&
          e.path().extension() == ".obj" && e.is_regular_file() &&
          e.file_size() > 0)
        parts.push_back(e.path());
  std::sort(parts.begin(), parts.end());
  return parts;
}
std::pair<int, std::string>
run_child(const std::vector<std::string> &cmd, const fs::path &root,
          const std::map<std::string, std::string> &env = {},
          bool echo = false) {
  ChildProcess child(cmd, env, root);
  child.close_input();
  std::string line, output;
  while (child.read_line(line)) {
    output += line + "\n";
    if (echo)
      std::cout << line << "\n";
  }
  return {child.wait(), trim(output)};
}
struct RetargetChildResult {
  int code;
  Value profile;
  std::deque<std::string> tail;
};
RetargetChildResult
run_retarget_child(const std::vector<std::string> &cmd, const fs::path &root,
                   const std::map<std::string, std::string> &env,
                   int tail_lines, bool compact, std::mutex &mutex,
                   const std::string &prefix, bool progress) {
  ChildProcess child(cmd, env, root);
  child.close_input();
  RetargetChildResult result;
  std::string line;
  while (child.read_line(line)) {
    if (line.starts_with("__HUMANOID_BATCH_PROGRESS__")) {
      if (progress) {
        std::lock_guard lock(mutex);
        std::cout << prefix << " progress=" << trim(line.substr(27))
                  << std::endl;
      }
      continue;
    }
    if (line.starts_with("__UMR_STAGE_PROFILE__")) {
      result.profile = parse_json(line.substr(21));
      continue;
    }
    result.tail.push_back(line);
    if (result.tail.size() > size_t(std::max(0, tail_lines)))
      result.tail.pop_front();
    std::string filtered = trim(line);
    auto cr = filtered.rfind('\r');
    if (cr != std::string::npos)
      filtered = trim(filtered.substr(cr + 1));
    bool keep = !compact;
    for (auto marker :
         {"source=", "retarget:", "saved ", "Traceback", "Error", "Exception",
          "FileNotFoundError", "ValueError", "RuntimeError"})
      if (filtered.find(marker) != std::string::npos)
        keep = true;
    if (keep && !filtered.empty()) {
      std::lock_guard lock(mutex);
      std::cout << prefix << " " << filtered << "\n";
    }
  }
  result.code = child.wait();
  return result;
}
std::string command_text(const std::vector<std::string> &cmd) {
  std::string out;
  for (auto &arg : cmd) {
    if (!out.empty())
      out += ' ';
    out += "'";
    for (char c : arg)
      out += c == '\'' ? "'\"'\"'" : std::string(1, c);
    out += "'";
  }
  return out;
}
void parallel(size_t count, int workers,
              const std::function<void(size_t, size_t)> &fn) {
  std::atomic<size_t> next{0};
  std::vector<std::thread> pool;
  for (size_t i = 0; i < std::min(count, size_t(workers)); ++i)
    pool.emplace_back([&, i] {
      for (;;) {
        auto task = next.fetch_add(1);
        if (task >= count)
          break;
        fn(task, i);
      }
    });
  for (auto &t : pool)
    t.join();
}
} // namespace
int run_hiphi_batch(const std::vector<std::string> &cli, const fs::path &root) {
  auto args = parse_schema_arguments(cli, schema(root));
  for (auto key : {"config", "defaults", "batch_config"}) {
    fs::path p = text(args, key);
    args.set(
        key,
        Value::string(
            fs::weakly_canonical(p.is_absolute() ? p : root / p).string()));
  }
  auto batch_config = json_file(text(args, "batch_config")),
       batch = config_section(batch_config, "batch"),
       retarget = config_section(batch_config, "retarget");
  auto choose = [&](const char *k, Value fallback) {
    auto v = get(args, k);
    return v.kind == Value::Kind::Null ? get(batch, k, fallback) : v;
  };
  auto data = batch_path(
           get(args, "data_root"),
           get(batch, "data_root", Value::string("sample_data/hiphi")),
           text(args, "batch_config"), root),
       output = batch_path(get(args, "output_root"),
                           get(batch, "output_root",
                               Value::string("output/batch_retarget_hiphi")),
                           text(args, "batch_config"), root);
  int workers = integer(choose("workers", Value::integer("1"))),
      object_workers = integer(choose("object_workers", Value::integer("1"))),
      object_threads =
          integer(choose("object_cpu_threads", Value::integer("1"))),
      threads = integer(choose("retarget_cpu_threads", Value::integer("1"))),
      chunk = integer(
          get(args, "stream_chunk_frames").kind == Value::Kind::Null
              ? get(retarget, "stream_chunk_frames", Value::integer("300"))
              : get(args, "stream_chunk_frames"));
  if (workers < 1 || object_workers < 1 || object_threads < 1 || threads < 1)
    throw Error("ValueError",
                "Worker and CPU thread counts must be at least 1");
  if (chunk < 1)
    throw Error(
        "ValueError",
        "stream_chunk_frames must be at least 1 for HiPHI batch retargeting");
  auto devices = gpus(choose("retarget_gpus", Value::string("none")));
  bool dry = get(args, "dry_run").truth(),
       skip = get(batch, "skip_existing", Value::logical(true)).truth() &&
              !get(args, "no_skip_existing").truth();
  bool progress =
      get(batch, "progress_bars", Value::logical(true)).truth() && !dry;
  auto sequences =
      discover(data, get(args, "sequence"), integer(get(args, "limit")));
  auto config = load_config(text(args, "config"), root);
  auto robot = safe(text(config_section(config, "robot"), "name"));
  auto result_root = output / robot,
       summary_path = result_root / "batch_summary.json";
  struct Object {
    Value item;
    fs::path sequence;
  };
  std::map<std::string, Object> objects;
  for (auto &seq : sequences)
    for (auto &item : resolve_hiphi_objects(seq).items)
      objects.try_emplace(text(item, "obj"), Object{item, seq});
  Value settings = Value::object();
  settings.set("threshold", Value::floating(.03));
  settings.set("max_convex_hull", Value::integer("32"));
  settings.set("mcts_iterations", Value::integer("200"));
  settings.set("resolution", Value::integer("2000"));
  settings.set("mesh_scale", Value::floating(.01));
  settings.set("validate", Value::logical(true));
  for (auto &[k, v] : config_section(batch_config, "object_preprocess").entries)
    settings.set(k, v);
  auto object_results = Value::array();
  std::vector<Object> pending;
  for (auto &[mesh, record] : objects) {
    auto parts = get(args, "force_object_preprocess").truth()
                     ? std::vector<fs::path>{}
                     : existing_parts(record.item);
    if (parts.empty())
      pending.push_back(record);
    else {
      auto r = Value::object();
      r.set("status", Value::string("reused"));
      r.set("object", get(record.item, "name"));
      r.set("mesh", get(record.item, "obj"));
      r.set("xml", get(record.item, "xml"));
      r.set("collision_parts", Value::integer(std::to_string(parts.size())));
      object_results.items.push_back(r);
    }
  }
  std::mutex mutex;
  parallel(pending.size(), object_workers, [&](size_t i, size_t worker) {
    auto &record = pending[i];
    std::string prefix = "[HiPHIBatch][object][W" + std::to_string(worker) +
                         "][" + std::to_string(i + 1) + "/" +
                         std::to_string(pending.size()) + "]";
    {
      std::lock_guard lock(mutex);
      std::cout << prefix << " decomposing " << text(record.item, "obj")
                << std::endl;
    }
    auto r = Value::object();
    r.set("object", get(record.item, "name"));
    r.set("mesh", get(record.item, "obj"));
    std::vector<std::string> cmd{native_executable(),
                                 "prepare-hiphi-object",
                                 "--root",
                                 root.string(),
                                 "--data",
                                 record.sequence.string(),
                                 "--object-id",
                                 text(record.item, "name")};
    for (auto k : {"threshold", "max_convex_hull", "mcts_iterations",
                   "resolution", "mesh_scale"}) {
      std::string flag = k;
      std::replace(flag.begin(), flag.end(), '_', '-');
      cmd.push_back("--" + flag);
      cmd.push_back(scalar(get(settings, k)));
    }
    if (get(args, "force_object_preprocess").truth())
      cmd.push_back("--overwrite");
    if (!get(settings, "validate").truth())
      cmd.push_back("--no-validate");
    try {
      if (dry) {
        r.set("status", Value::string("dry_run"));
        r.set("command", Value::string(command_text(cmd)));
      } else {
        auto [code, log] =
            run_child(cmd, root, environment(object_threads, ""));
        r.set("status", Value::string(code ? "failed" : "prepared"));
        if (code) {
          r.set("code", Value::integer(std::to_string(code)));
          r.set("error", Value::string(log));
        } else {
          auto pos = log.rfind('\n');
          r.set("log",
                Value::string(pos == std::string::npos ? log
                                                       : log.substr(pos + 1)));
        }
      }
    } catch (const std::exception &e) {
      r.set("status", Value::string("failed"));
      r.set("code", Value::integer("-1"));
      r.set("error", Value::string(e.what()));
    }
    std::lock_guard lock(mutex);
    std::cout << prefix << " " << text(r, "status") << " " << text(r, "object")
              << std::endl;
    object_results.items.push_back(r);
  });
  if (!pending.empty())
    std::sort(object_results.items.begin(), object_results.items.end(),
              [](auto &a, auto &b) {
                return std::pair{text(a, "mesh"), text(a, "object")} <
                       std::pair{text(b, "mesh"), text(b, "object")};
              });
  auto summary = Value::object();
  summary.set("robot", Value::string(robot));
  summary.set("data_root", Value::string(data.string()));
  summary.set("sequence_count",
              Value::integer(std::to_string(sequences.size())));
  std::vector<std::string> paths;
  for (auto &p : sequences)
    paths.push_back(p.string());
  summary.set("sequences", strings(paths));
  summary.set("object_workers", Value::integer(std::to_string(object_workers)));
  summary.set("retarget_workers", Value::integer(std::to_string(workers)));
  summary.set("retarget_cpu_threads", Value::integer(std::to_string(threads)));
  summary.set("retarget_gpus", strings(devices));
  summary.set("stream_chunk_frames", Value::integer(std::to_string(chunk)));
  summary.set("objects", object_results);
  auto save = [&] {
    if (dry) {
      std::cout << "[HiPHIBatch] would write summary=" << summary_path << "\n";
      return;
    }
    fs::create_directories(result_root);
    std::ofstream out(summary_path);
    out << summary.json() << "\n";
    if (!out)
      throw Error("OSError", "Cannot write HiPHI batch summary");
  };
  bool object_failed =
      std::any_of(object_results.items.begin(), object_results.items.end(),
                  [](auto &v) { return text(v, "status") == "failed"; });
  if (object_failed || get(args, "object_only").truth()) {
    summary.set("results", Value::array());
    save();
    return object_failed ? 1 : 0;
  }
  auto compatibility =
      load_hsi_config(text(args, "config"), text(args, "defaults"), root);
  auto shared =
      get(config_section(compatibility, "correspondence"), "shared_config");
  if (!shared.truth())
    throw Error("ValueError",
                "HiPHI batch config requires correspondence.shared_config");
  auto shared_path = resolve_path(shared.text, compatibility, root);
  if (!fs::is_regular_file(shared_path))
    throw Error("FileNotFoundError",
                "HiPHI shared-correspondence config not found: " +
                    shared_path.string());
  auto training = load_config(shared_path, root);
  auto description = describe_pipeline(training, root, false);
  fs::path slots = text(description, "slots");
  bool reuse = !get(args, "force_build").truth() &&
               !get(args, "force_train").truth() &&
               fs::is_regular_file(slots) &&
               pipeline_cache_compatible(slots, training, root, true);
  auto corr = Value::object();
  corr.set("slots", Value::string(slots.string()));
  if (reuse)
    corr.set("status", Value::string("reused"));
  else {
    std::vector<std::string> cmd{
        native_executable(),  "pipeline", "--root", root.string(), "--config",
        shared_path.string(), "--stage",  "train",  "--skip-view"};
    for (auto k : {"force_build", "force_train"})
      if (get(args, k).truth()) {
        std::string flag = k;
        std::replace(flag.begin(), flag.end(), '_', '-');
        cmd.push_back("--" + flag);
      }
    if (dry) {
      corr.set("status", Value::string("dry_run"));
      corr.set("command", Value::string(command_text(cmd)));
    } else {
      auto [code, log] = run_child(cmd, root, {}, true);
      if (code)
        throw Error("RuntimeError",
                    "Shared correspondence preparation failed with exit code " +
                        std::to_string(code));
      if (!fs::is_regular_file(slots) ||
          !pipeline_cache_compatible(slots, training, root, true))
        throw Error(
            "RuntimeError",
            "Shared correspondence was not produced or is incompatible: " +
                slots.string());
      corr.set("status", Value::string("prepared"));
    }
  }
  summary.set("correspondence", corr);
  if (get(args, "correspondence_only").truth()) {
    summary.set("results", Value::array());
    save();
    return 0;
  }
  auto motion = config_section(compatibility, "motion");
  for (auto k : {"start", "end", "stride", "max_frames"})
    if (get(args, k).kind != Value::Kind::Null)
      motion.set(k, get(args, k));
  compatibility.set("motion", motion);
  fs::path runtime = "/tmp/umr_hiphi_batch_dry_run";
  if (!dry) {
    char name[] = "/tmp/umr_hiphi_batch_XXXXXX";
    if (!mkdtemp(name))
      throw Error("OSError", "Cannot create HiPHI batch temporary directory");
    runtime = name;
  }
  struct Cleanup {
    fs::path p;
    bool active;
    ~Cleanup() {
      if (active) {
        std::error_code ec;
        fs::remove_all(p, ec);
      }
    }
  } cleanup{runtime, !dry};
  struct Task {
    fs::path motion, out, work;
    size_t index;
  };
  std::vector<Task> tasks;
  auto results = Value::array();
  for (size_t i = 0; i < sequences.size(); ++i) {
    auto &seq = sequences[i];
    auto out = result_root /
               (safe(seq.filename().string()) + "_hsi_hoi_" + robot + ".npz");
    if (skip && hsi_result_compatible(out, compatibility,
                                      seq / "motion_actor_smplx.npz",
                                      seq.filename().string(), seq)) {
      auto r = Value::object();
      r.set("status", Value::string("skipped"));
      r.set("motion", Value::string(seq.string()));
      r.set("out", Value::string(out.string()));
      std::cout << "[HiPHIBatch][skip] " << out << std::endl;
      results.items.push_back(r);
    } else {
      std::string index = std::to_string(i + 1);
      if (index.size() < 4)
        index = std::string(4 - index.size(), '0') + index;
      tasks.push_back({seq, out,
                       runtime / (index + "_" + safe(seq.filename().string())),
                       i});
    }
  }
  parallel(tasks.size(), workers, [&](size_t i, size_t worker) {
    auto &t = tasks[i];
    std::string prefix = "[HiPHIBatch][W" + std::to_string(worker) + "][" +
                         std::to_string(t.index + 1) + "/" +
                         std::to_string(sequences.size()) + "][" +
                         t.motion.filename().string() + "]";
    {
      std::lock_guard lock(mutex);
      std::cout << prefix << " loading " << t.motion << std::endl;
    }
    auto r = Value::object();
    r.set("motion", Value::string(t.motion.string()));
    r.set("out", Value::string(t.out.string()));
    std::vector<std::string> cmd{native_executable(),
                                 "hiphi-pipeline",
                                 "--root",
                                 root.string(),
                                 "--config",
                                 text(args, "config"),
                                 "--defaults",
                                 text(args, "defaults"),
                                 "--data",
                                 t.motion.string(),
                                 "--stage",
                                 "all",
                                 "--out",
                                 t.out.string(),
                                 "--stream-chunk-frames",
                                 std::to_string(chunk),
                                 "--work-dir",
                                 t.work.string(),
                                 "--skip-view"};
    for (auto k : {"start", "end", "stride", "max_frames"})
      if (get(args, k).kind != Value::Kind::Null) {
        std::string flag = k;
        std::replace(flag.begin(), flag.end(), '_', '-');
        cmd.push_back("--" + flag);
        cmd.push_back(scalar(get(args, k)));
      }
    if (get(args, "force_retarget").truth() || !skip)
      cmd.push_back("--force-retarget");
    try {
      if (dry) {
        r.set("status", Value::string("dry_run"));
        std::lock_guard lock(mutex);
        std::cout << prefix << " dry-run " << command_text(cmd) << std::endl;
      } else {
        auto started = std::chrono::steady_clock::now();
        auto env = environment(
            threads, devices.empty() ? "" : devices[t.index % devices.size()]);
        if (progress)
          env["HUMANOID_BATCH_PROGRESS"] = "1";
        auto child_result = run_retarget_child(
            cmd, root, env,
            integer(get(batch, "tail_lines_on_error", Value::integer("80"))),
            get(batch, "compact_log", Value::logical(true)).truth(), mutex,
            prefix, progress);
        int code = child_result.code;
        r.set("status", Value::string(code ? "failed" : "ok"));
        if (code) {
          r.set("code", Value::integer(std::to_string(code)));
          std::lock_guard lock(mutex);
          for (auto &line : child_result.tail)
            std::cerr << prefix << " tail> " << line << "\n";
        }
        r.set("wall_seconds",
              Value::floating(std::chrono::duration<double>(
                                  std::chrono::steady_clock::now() - started)
                                  .count()));
        r.set("profile", child_result.profile);
        r.set("source_profile", {});
        r.set("cache_bytes", {});
      }
    } catch (const std::exception &e) {
      r.set("status", Value::string("failed"));
      r.set("code", Value::integer("-1"));
      r.set("error", Value::string(e.what()));
    }
    r.set("queue_seconds", Value::floating(0.));
    std::lock_guard lock(mutex);
    std::cout << prefix << " " << text(r, "status") << " " << t.out
              << std::endl;
    results.items.push_back(r);
  });
  std::sort(results.items.begin(), results.items.end(), [](auto &a, auto &b) {
    return text(a, "motion") < text(b, "motion");
  });
  summary.set("results", results);
  save();
  return std::any_of(results.items.begin(), results.items.end(),
                     [](auto &v) { return text(v, "status") == "failed"; })
             ? 1
             : 0;
}
} // namespace umr
