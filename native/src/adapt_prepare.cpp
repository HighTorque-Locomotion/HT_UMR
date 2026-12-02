#include "umr/adapt_prepare.hpp"
#include "umr/arguments.hpp"
#include "umr/array.hpp"
#include "umr/pickle.hpp"
#include "umr/smplx.hpp"
#include "umr/unicode.hpp"
#include <algorithm>
#include <iostream>
namespace umr {
namespace fs = std::filesystem;
namespace {
const Array *find(const Cache &v, const std::string &k) {
  for (auto &[name, a] : v)
    if (name == k)
      return &a;
  return nullptr;
}
const Array &required(const Cache &v, const std::string &k) {
  auto p = find(v, k);
  if (!p)
    throw Error("KeyError", k);
  return *p;
}
Value get(const Value &v, const char *k, Value fallback = {}) {
  auto p = v.find(k);
  return p ? *p : fallback;
}
double number(const Value &v) {
  return v.kind == Value::Kind::Float  ? v.real
         : v.kind == Value::Kind::Bool ? v.boolean
                                       : std::stod(v.text);
}
void set(Cache &v, const std::string &key, Array a) {
  for (auto &[k, b] : v)
    if (k == key) {
      b = std::move(a);
      return;
    }
  v.emplace_back(key, std::move(a));
}
Array scalar_item_array(const Array &a) {
  if (!a.shape.empty())
    return a;
  char kind = a.dtype.at(1);
  if (kind == 'O') {
    auto decoded =
        decode_pickle(std::vector<std::byte>(a.data, a.data + a.nbytes));
    if (decoded->items.size() != 1)
      throw Error("ValueError", "Invalid scalar object array");
    auto value = decoded->items[0];
    switch (value->kind) {
    case PickleValue::Kind::String:
      return unicode_scalar(value->text);
    case PickleValue::Kind::Null:
      return object_none_scalar();
    case PickleValue::Kind::Bool:
      return tensor_array(at::scalar_tensor(value->boolean, at::kBool));
    case PickleValue::Kind::Integer:
      return tensor_array(at::scalar_tensor(value->integer, at::kLong));
    case PickleValue::Kind::Float:
      return tensor_array(at::scalar_tensor(value->real, at::kDouble));
    default:
      throw Error("ValueError", "Unsupported AdaPT scalar object item");
    }
  }
  if (kind == 'i' || kind == 'u')
    return tensor_array(array_tensor(a).to(at::kLong));
  if (kind == 'f' && a.itemsize <= 8)
    return tensor_array(array_tensor(a).to(at::kDouble));
  return a;
}
fs::path path(const Value &config, const Value &adapt, const char *key,
              const fs::path &root, bool input) {
  auto value = adapt.find(key);
  if (!value || value->kind == Value::Kind::Null)
    throw Error(input ? "FileNotFoundError" : "ValueError",
                std::string("AdaPT config requires adapt.") + key);
  auto p = resolve_path(value->text, config, root);
  if (input && !fs::exists(p))
    throw Error("FileNotFoundError", "AdaPT input not found: " + p.string());
  return p;
}
} // namespace
std::pair<fs::path, fs::path> prepare_adapt_inputs(const Value &config,
                                                   const fs::path &root,
                                                   bool force, bool dry) {
  auto adapt = config_section(config, "adapt");
  auto body = path(config, adapt, "source_motion_npz", root, true),
       racket = path(config, adapt, "racket_trajectory_npz", root, true),
       body_out = path(config, adapt, "prepared_motion_npz", root, false),
       racket_out =
           path(config, adapt, "prepared_racket_trajectory_npz", root, false);
  int64_t stride =
      int64_t(number(get(adapt, "downsample_stride", Value::integer("4"))));
  double fps = number(get(adapt, "target_fps", Value::floating(30.)));
  if (stride <= 0)
    throw Error("ValueError", "adapt.downsample_stride must be positive");
  if (fs::exists(body_out) && fs::exists(racket_out) && !force) {
    std::cout << "[AdaPT] reuse prepared inputs: " << body_out << ", "
              << racket_out << "\n";
    return {body_out, racket_out};
  }
  if (dry) {
    std::cout << "[AdaPT] would prepare inputs: " << body << ", " << racket
              << "\n";
    return {body_out, racket_out};
  }
  auto motion = load_cache(body);
  auto poses = array_tensor(required(motion, "poses")).to(at::kFloat),
       trans = array_tensor(required(motion, "trans")).to(at::kFloat);
  if (poses.dim() == 0 || trans.dim() == 0)
    throw Error("TypeError", "len() of unsized object");
  if (poses.size(0) != trans.size(0))
    throw Error("ValueError", "Source body frame mismatch");
  auto frames = at::arange(0, poses.size(0), stride, at::kLong);
  auto betas = find(motion, "betas")
                   ? array_tensor(*find(motion, "betas")).to(at::kFloat)
                   : at::zeros({10}, at::kFloat);
  auto gender = find(motion, "gender")
                    ? scalar_item_array(*find(motion, "gender"))
                    : unicode_scalar("neutral");
  auto up = get(adapt, "source_output_up", Value::string("y"));
  std::string up_text = up.kind == Value::Kind::String ? up.text
                        : up.kind == Value::Kind::Null ? "None"
                        : up.kind == Value::Kind::Bool
                            ? (up.boolean ? "True" : "False")
                            : up.json();
  auto frame_array = tensor_array(frames.to(at::kInt)),
       fps_array = tensor_array(at::scalar_tensor(fps, at::kFloat));
  Cache prepared{{"poses", tensor_array(poses.index_select(0, frames))},
                 {"trans", tensor_array(trans.index_select(0, frames))},
                 {"betas", tensor_array(betas)},
                 {"gender", gender},
                 {"mocap_framerate", fps_array},
                 {"mocap_frame_rate", fps_array},
                 {"output_up", unicode_scalar(up_text)},
                 {"source_frame_ids", frame_array}};
  auto tracked = load_cache(racket);
  auto transforms =
      array_tensor(required(tracked, "mesh_world_transforms")).to(at::kFloat);
  if (transforms.dim() == 0)
    throw Error("TypeError", "len() of unsized object");
  if (transforms.size(0) != poses.size(0))
    throw Error("ValueError", "Body/racket frame mismatch before downsampling");
  int64_t offset =
      find(tracked, "frame_offset")
          ? array_tensor(*find(tracked, "frame_offset")).item<int64_t>()
          : 0;
  if (offset % stride)
    throw Error("ValueError",
                "Racket frame_offset=" + std::to_string(offset) +
                    " is not divisible by stride=" + std::to_string(stride));
  std::erase_if(tracked,
                [](auto &e) { return e.first == "mesh_world_transforms"; });
  set(tracked, "mesh_world_transforms",
      tensor_array(transforms.index_select(0, frames)));
  set(tracked, "fps", fps_array);
  set(tracked, "frame_offset",
      tensor_array(at::scalar_tensor(offset / stride, at::kLong)));
  set(tracked, "coordinate_up", unicode_scalar(up_text));
  set(tracked, "source_frame_ids", frame_array);
  fs::create_directories(body_out.parent_path());
  fs::create_directories(racket_out.parent_path());
  save_result_npz(body_out, prepared, true);
  save_result_npz(racket_out, tracked, true);
  std::cout << "[AdaPT] prepared synchronized inputs: " << poses.size(0)
            << " -> " << frames.numel() << " frames\n";
  return {body_out, racket_out};
}
void run_adapt_prepare(const std::vector<std::string> &cli,
                       const fs::path &root) {
  auto flags = Value::array();
  for (auto key : {"config", "force-prepare", "dry-run"}) {
    std::string k = key, dest = k;
    std::replace(dest.begin(), dest.end(), '-', '_');
    auto spec = Value::object(), names = Value::array();
    names.items.push_back(Value::string("--" + k));
    spec.set("flags", names);
    spec.set("dest", Value::string(dest));
    spec.set("action", Value::string(k == "config" ? "store" : "store_true"));
    spec.set("type", Value::string("str"));
    spec.set(
        "default",
        k == "config"
            ? Value::string(
                  (root /
                   "robot_configs/"
                   "humanoid_retarget_unitree_g1_racket_example_adapt.json")
                      .string())
            : Value::logical(false));
    spec.set("required", Value::logical(false));
    spec.set("choices", {});
    flags.items.push_back(spec);
  }
  auto schema = Value::object();
  schema.set("flags", flags);
  auto args = parse_schema_arguments(cli, schema);
  prepare_adapt_inputs(load_config(args.find("config")->text, root), root,
                       args.find("force_prepare")->truth(),
                       args.find("dry_run")->truth());
}
} // namespace umr
