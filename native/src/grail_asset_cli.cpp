#include "umr/grail_asset_cli.hpp"
#include "umr/arguments.hpp"
#include "umr/grail_assets.hpp"
#include "umr/hsi_config.hpp"
#include "umr/process.hpp"
#include <algorithm>
#include <atomic>
#include <fstream>
#include <iostream>
#include <mutex>
#include <optional>
#include <set>
#include <thread>
namespace umr {
namespace fs = std::filesystem;
namespace {
Value get(const Value &v, const std::string &key, Value fallback = {}) {
  auto p = v.find(key);
  return p ? *p : fallback;
}
Value schema(const fs::path &root) {
  auto flags = Value::array();
  auto add = [&](std::string name, std::string type, Value fallback,
                 std::string action = "store", std::string dest = "") {
    auto spec = Value::object(), names = Value::array();
    names.items.push_back(Value::string("--" + name));
    if (dest.empty()) {
      dest = name;
      std::replace(dest.begin(), dest.end(), '-', '_');
    }
    spec.set("flags", names);
    spec.set("dest", Value::string(dest));
    spec.set("type", Value::string(type));
    spec.set("default", fallback);
    spec.set("action", Value::string(action));
    spec.set("required", Value::logical(false));
    spec.set("choices", {});
    flags.items.push_back(spec);
  };
  add("data-root", "str",
      Value::string((root / "sample_data/grail/stair_p1").string()));
  add("output-dir", "str", {});
  add("seq-key", "str", {}, "append");
  for (auto [k, v] :
       std::vector<std::pair<std::string, int>>{{"limit", 0},
                                                {"max-convex-hull", 32},
                                                {"mcts-iterations", 200},
                                                {"resolution", 2000},
                                                {"progress-every", 25},
                                                {"workers", 1}})
    add(k, "int", Value::integer(std::to_string(v)));
  add("threshold", "float", Value::floating(.03));
  add("overwrite", "str", Value::logical(false), "store_true");
  add("fail-fast", "str", Value::logical(false), "store_true");
  add("no-validate", "str", Value::logical(true), "store_false", "validate");
  auto out = Value::object();
  out.set("flags", flags);
  return out;
}
Value convert(const Value &r) {
  auto &args = *r.find("args");
  CoacdOptions options;
  options.threshold = args.find("threshold")->real;
  options.max_convex_hull = std::stoi(args.find("max_convex_hull")->text);
  options.mcts_iterations = std::stoi(args.find("mcts_iterations")->text);
  options.resolution = std::stoi(args.find("resolution")->text);
  return convert_grail_sequence(
      r.find("path")->text, args.find("data_root")->text,
      args.find("output_dir")->text, options, args.find("overwrite")->truth(),
      args.find("validate")->truth());
}
Value execute(const Value &r) {
  auto out = Value::object();
  try {
    out.set("metadata", convert(r));
  } catch (const Error &e) {
    out.set("error", Value::string(e.what()));
    out.set("category", Value::string(e.category));
  } catch (const std::exception &e) {
    out.set("error", Value::string(e.what()));
    out.set("category", Value::string("RuntimeError"));
  }
  return out;
}
} // namespace
void run_grail_asset_worker() {
  std::string line;
  while (std::getline(std::cin, line)) {
    auto result = execute(parse_json(line));
    std::cout << "UMR_GRAIL_RESULT " << result.json() << std::endl;
  }
}
int run_grail_asset_cli(const std::vector<std::string> &cli,
                        const fs::path &root) {
  auto args = parse_schema_arguments(cli, schema(root));
  int workers = std::stoi(args.find("workers")->text);
  if (workers < 1)
    throw Error("ArgumentError", "--workers must be at least 1");
  fs::path data = fs::weakly_canonical(args.find("data_root")->text),
           output = args.find("output_dir")->truth()
                        ? fs::path(args.find("output_dir")->text)
                        : data / "object_mjcf";
  output = fs::weakly_canonical(output);
  args.set("data_root", Value::string(data.string()));
  args.set("output_dir", Value::string(output.string()));
  std::vector<fs::path> paths;
  if (fs::is_directory(data / "recon"))
    for (auto &e : fs::directory_iterator(data / "recon"))
      if (e.path().extension() == ".pkl")
        paths.push_back(e.path());
  std::sort(paths.begin(), paths.end());
  if (args.find("seq_key")->truth()) {
    std::set<std::string> requested, found;
    for (auto &v : args.find("seq_key")->items)
      requested.insert(v.text);
    std::erase_if(paths, [&](auto &p) {
      if (requested.contains(p.stem().string())) {
        found.insert(p.stem().string());
        return false;
      }
      return true;
    });
    if (found != requested) {
      auto missing = Value::array();
      for (auto &key : requested)
        if (!found.contains(key))
          missing.items.push_back(Value::string(key));
      throw Error("FileNotFoundError",
                  "GRAIL recon sequences not found: " + missing.json());
    }
  }
  int limit = std::stoi(args.find("limit")->text);
  if (limit > 0 && paths.size() > size_t(limit))
    paths.resize(limit);
  fs::create_directories(output);
  auto manifest_file = output / "manifest.json";
  Value previous = Value::object();
  try {
    std::ifstream in(manifest_file);
    if (in)
      previous =
          parse_json(std::string(std::istreambuf_iterator<char>(in), {}));
  } catch (const std::exception &) {
  }
  auto sequences = get(previous, "sequences", Value::object()),
       failures = Value::object();
  for (auto &v : get(previous, "failures", Value::array()).items)
    if (v.kind == Value::Kind::Object && get(v, "sequence_key").truth())
      failures.set(get(v, "sequence_key").text, v);
  std::mutex mutex;
  size_t next = 0, completed = 0;
  bool stop = false;
  Value first_failure;
  std::string broken_pool;
  std::set<ChildProcess *> children;
  auto record_failure = [&](const std::string &key,
                            const std::string &message) {
    auto failure = Value::object();
    failure.set("sequence_key", Value::string(key));
    failure.set("error", Value::string(message));
    failures.set(key, failure);
    std::cerr << "[GRAILMJCF][ERROR] " << key << ": " << message << "\n";
  };
  auto worker = [&](bool child) {
    std::unique_ptr<ChildProcess> process;
    std::optional<size_t> active;
    try {
      if (child) {
        process = std::make_unique<ChildProcess>(std::vector<std::string>{
            native_executable(), "grail-asset-worker"});
        std::lock_guard lock(mutex);
        children.insert(process.get());
        if (!broken_pool.empty())
          process->terminate();
      }
      while (true) {
        size_t index;
        {
          std::lock_guard lock(mutex);
          if (stop || next == paths.size())
            break;
          index = next++;
          active = index;
        }
        auto request = Value::object();
        request.set("args", args);
        request.set("path", Value::string(paths[index].string()));
        Value result;
        if (process) {
          process->write_line(request.json());
          std::string line;
          bool received = false;
          while (process->read_line(line)) {
            if (line.starts_with("UMR_GRAIL_RESULT ")) {
              result = parse_json(line.substr(17));
              received = true;
              break;
            }
            std::lock_guard lock(mutex);
            std::cout << line << "\n";
          }
          if (!received)
            throw Error("RuntimeError", "GRAIL worker exited before a result");
        } else
          result = execute(request);
        std::lock_guard lock(mutex);
        ++completed;
        active.reset();
        auto key = paths[index].stem().string();
        if (!broken_pool.empty()) {
          record_failure(key, broken_pool);
          continue;
        }
        if (auto error = result.find("error")) {
          auto failure = Value::object();
          failure.set("sequence_key", Value::string(key));
          failure.set("error", *error);
          failures.set(key, failure);
          std::cerr << "[GRAILMJCF][ERROR] " << key << ": " << error->text
                    << "\n";
          if (args.find("fail_fast")->truth()) {
            stop = true;
            if (first_failure.kind == Value::Kind::Null)
              first_failure = result;
          }
        } else {
          sequences.set(key, Value::string(hsi_safe_name(key)));
          std::erase_if(failures.entries,
                        [&](auto &e) { return e.first == key; });
          auto &m = *result.find("metadata");
          int every = std::max(1, std::stoi(args.find("progress_every")->text));
          if (completed == 1 || completed % every == 0 ||
              completed == paths.size())
            std::cout << "[GRAILMJCF] " << completed << "/" << paths.size()
                      << " " << m.find("status")->text << " " << key
                      << " method=" << m.find("decomposition_method")->text
                      << " parts=" << m.find("collision_parts")->text
                      << std::endl;
        }
      }
      if (process) {
        {
          std::lock_guard lock(mutex);
          children.erase(process.get());
        }
        process->close_input();
        if (process->wait() != 0)
          throw Error("RuntimeError", "GRAIL worker failed");
      }
    } catch (const std::exception &e) {
      std::lock_guard lock(mutex);
      stop = true;
      broken_pool = "A process in the process pool was terminated abruptly "
                    "while the future was running or pending.";
      children.erase(process.get());
      // Match ProcessPoolExecutor: a broken pool terminates all live children.
      // Registry and wait() removal share this mutex; pid ownership stays with
      // each worker thread and read_line() wakes when the child closes its
      // pipe.
      for (auto *other : children)
        other->terminate();
      if (active)
        record_failure(paths[*active].stem().string(), broken_pool);
      if (args.find("fail_fast")->truth() &&
          first_failure.kind == Value::Kind::Null) {
        first_failure = Value::object();
        first_failure.set("error", Value::string(broken_pool));
        first_failure.set("category", Value::string("BrokenProcessPool"));
      }
    }
  };
  if (workers == 1)
    worker(false);
  else {
    std::vector<std::thread> pool;
    for (size_t i = 0; i < std::min(size_t(workers), paths.size()); ++i)
      pool.emplace_back(worker, true);
    for (auto &t : pool)
      t.join();
  }
  if (!broken_pool.empty()) {
    for (size_t index = next; index < paths.size(); ++index)
      record_failure(paths[index].stem().string(), broken_pool);
  }
  if (first_failure.truth())
    throw Error(
        get(first_failure, "category", Value::string("RuntimeError")).text,
        first_failure.find("error")->text);
  auto manifest = Value::object(), failed = Value::array();
  for (auto &[key, value] : failures.entries)
    failed.items.push_back(value);
  manifest.set("asset_version", Value::integer("3"));
  manifest.set("sequences", sequences);
  manifest.set("failures", failed);
  std::ofstream out(manifest_file);
  out << manifest.json() << "\n";
  if (!out)
    throw Error("OSError", "Cannot write GRAIL manifest");
  std::cout << "[GRAILMJCF] complete indexed=" << sequences.entries.size()
            << " failed=" << failed.items.size()
            << " output=" << output.string() << "\n";
  return failed.items.empty() ? 0 : 1;
}
} // namespace umr
