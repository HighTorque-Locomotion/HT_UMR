#include "umr/object_asset_cli.hpp"
#include "umr/arguments.hpp"
#include "umr/collision_assets.hpp"
#include "umr/hsi_source.hpp"
#include <algorithm>
#include <iostream>
namespace umr {
namespace {
Value schema() {
  auto flags = Value::array();
  auto add = [&](std::string flag, std::string dest, std::string type,
                 Value fallback, std::string action = "store",
                 bool required = false) {
    auto spec = Value::object(), names = Value::array();
    names.items.push_back(Value::string(flag));
    spec.set("flags", names);
    spec.set("dest", Value::string(dest));
    spec.set("type", Value::string(type));
    spec.set("default", fallback);
    spec.set("action", Value::string(action));
    spec.set("required", Value::logical(required));
    spec.set("choices", {});
    flags.items.push_back(spec);
  };
  add("--data", "data", "str", {}, "store", true);
  add("--object-id", "object_id", "str", {});
  add("--threshold", "threshold", "float", Value::floating(.03));
  add("--max-convex-hull", "max_convex_hull", "int", Value::integer("32"));
  add("--mcts-iterations", "mcts_iterations", "int", Value::integer("200"));
  add("--resolution", "resolution", "int", Value::integer("2000"));
  add("--mesh-scale", "mesh_scale", "float", Value::floating(.01));
  add("--overwrite", "overwrite", "str", Value::logical(false), "store_true");
  add("--no-validate", "validate", "str", Value::logical(true), "store_false");
  auto out = Value::object();
  out.set("flags", flags);
  return out;
}
} // namespace
void run_hiphi_asset_cli(const std::vector<std::string> &cli,
                         const std::filesystem::path &) {
  auto args = parse_schema_arguments(cli, schema());
  double scale = args.find("mesh_scale")->real;
  if (scale <= 0)
    throw Error("ArgumentError", "--mesh-scale must be positive");
  auto source = std::filesystem::weakly_canonical(args.find("data")->text);
  auto objects = resolve_hiphi_objects(source);
  if (objects.items.empty())
    throw Error("ValueError",
                "HiPHI sequence has no object entries: " + source.string());
  auto id = args.find("object_id");
  std::vector<Value> selected;
  std::string names;
  for (auto &item : objects.items) {
    auto name = item.find("name")->text, mesh = item.find("mesh_id")->text;
    if (!names.empty())
      names += ", ";
    names += name + " (mesh=" + mesh + ")";
    if (id->kind == Value::Kind::Null || id->text == name || id->text == mesh)
      selected.push_back(item);
  }
  if (selected.size() != 1)
    throw Error(
        "ValueError",
        id->kind == Value::Kind::Null
            ? "Sequence has multiple objects; pass --object-id. Available: " +
                  names
            : "Object '" + id->text +
                  "' not found uniquely. Available: " + names);
  CoacdOptions options;
  options.threshold = args.find("threshold")->real;
  options.max_convex_hull = std::stoi(args.find("max_convex_hull")->text);
  options.mcts_iterations = std::stoi(args.find("mcts_iterations")->text);
  options.resolution = std::stoi(args.find("resolution")->text);
  prepare_hiphi_object(selected[0], scale, args.find("overwrite")->truth(),
                       args.find("validate")->truth(), &options);
  std::cout << "[HiPHIMJCF] object=" << selected[0].find("name")->text
            << " xml=" << selected[0].find("xml")->text << "\n";
}
} // namespace umr
