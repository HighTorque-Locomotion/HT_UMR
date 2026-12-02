#include "umr/soma_mhr_source.hpp"
#include "umr/smplx.hpp"
#include "umr/soma_kinematics.hpp"
#include "umr/soma_mhr_body.hpp"
#include <ATen/DeviceAccelerator.h>
#include <ATen/core/grad_mode.h>
#include <fstream>
#include <iostream>
#include <list>
#include <mutex>
namespace umr {
namespace {
std::string text(const Value &v, const char *k, std::string fallback = {}) {
  auto p = v.find(k);
  return p ? p->text : fallback;
}
std::filesystem::path dependency(const char *env, const char *relative) {
  if (auto p = std::getenv(env); p && *p)
    return p;
  return std::filesystem::canonical("/proc/self/exe").parent_path() /
         "../share/umr" / relative;
}
struct Layer {
  std::unique_ptr<SomaMhrBody> model;
  std::vector<std::string> names;
  at::Tensor faces;
  std::string assets, lod, device;
};
std::list<std::shared_ptr<Layer>> layers;
std::mutex layer_mutex;
std::set<std::string> logged;
std::shared_ptr<Layer> layer(const SomaRaw &sequence,
                             const std::filesystem::path &root = {}) {
  auto &m = sequence.metadata;
  auto assets = text(m, "soma_assets_path");
  if (assets.empty()) {
    std::vector<std::filesystem::path> candidates;
    if (auto p = std::getenv("UMR_SOMA_ASSETS_PATH"); p && *p) {
      std::string value = p;
      if (value.starts_with("~/"))
        if (auto home = std::getenv("HOME"))
          value = std::string(home) + value.substr(1);
      candidates.emplace_back(value);
    }
    if (!root.empty())
      candidates.push_back(root / "sample_data/bones-seed/soma_assets");
    if (auto home = std::getenv("HOME"))
      candidates.push_back(std::filesystem::path(home) /
                           "boneseed_soma_proportional_samples/soma_assets");
    for (auto &candidate : candidates)
      if (std::filesystem::exists(candidate / "SOMA_neutral.npz")) {
        assets = std::filesystem::canonical(candidate).string();
        break;
      }
  }
  auto shape = text(m, "soma_shape_params_path");
  if (assets.empty() || !std::filesystem::exists(assets))
    throw Error("FileNotFoundError", "BONES-SEED SOMA assets not found");
  if (shape.empty() || !std::filesystem::exists(shape))
    throw Error("FileNotFoundError", "BONES-SEED shape params not found");
  auto lod = text(m, "soma_lod", "mid");
  auto configured = text(m, "soma_device");
  if (configured.empty())
    if (auto p = std::getenv("UMR_SOMA_DEVICE"))
      configured = p;
  auto device =
      configured.empty()
          ? (at::hasCUDA() && at::accelerator::deviceCount() > 0 ? "cuda:0"
                                                                 : "cpu")
          : configured;
  auto load = [&](const std::string &chosen) {
    for (auto it = layers.begin(); it != layers.end(); ++it)
      if ((*it)->assets == assets && (*it)->lod == lod &&
          (*it)->device == chosen) {
        auto result = *it;
        layers.splice(layers.begin(), layers, it);
        return result;
      }
    if (lod != "low" && lod != "mid" && lod != "xlo")
      throw Error("ValueError",
                  "Native SOMA identity LOD remains unfinished: " + lod);
    auto result = std::make_shared<Layer>();
    result->assets = assets;
    result->lod = lod;
    result->device = chosen;
    auto cache = dependency("UMR_WARP_CACHE", "warp_cache");
    if (!std::getenv("UMR_WARP_CACHE")) {
      if (auto home = std::getenv("HOME"))
        cache = std::filesystem::path(home) / ".cache/umr/warp";
    }
    result->model = std::make_unique<SomaMhrBody>(
        assets, lod, at::Device(chosen),
        dependency("UMR_WARP_ROOT", "warp"),
        dependency("UMR_WARP_SOURCES", "soma_warp"), cache);
    std::ifstream f(std::filesystem::path(assets) /
                    "SOMA_procedural_transforms.json");
    std::string s{std::istreambuf_iterator<char>(f), {}};
    auto definition = parse_json(s);
    auto public_rig = definition.find("public_rig_derivation");
    if (!public_rig || !public_rig->find("main_joint_names"))
      throw Error("ValueError", "Missing SOMA public names");
    for (auto &n : public_rig->find("main_joint_names")->items)
      result->names.push_back(n.text);
    std::vector<std::string> keys = {"triangles_" + lod, "faces_" + lod,
                                     "triangles", "faces"};
    auto arrays =
        load_cache_fields(std::filesystem::path(assets) / "SOMA_neutral.npz",
                          std::set<std::string>(keys.begin(), keys.end()));
    std::map<std::string, Array> a(arrays.begin(), arrays.end());
    for (auto &k : keys)
      if (a.contains(k) && a.at(k).shape.size() == 2 && a.at(k).shape[1] == 3) {
        result->faces = array_tensor(a.at(k)).to(at::kInt);
        break;
      }
    if (!result->faces.defined())
      throw Error("KeyError", "SOMA identity faces not found");
    layers.push_front(result);
    if (layers.size() > 2)
      layers.pop_back();
    return result;
  };
  std::shared_ptr<Layer> result;
  try {
    result = load(device);
  } catch (const std::exception &) {
    if (device == "cpu" || !configured.empty())
      throw;
    std::cout
        << "[SOMA] cuda:0 unavailable for SOMA layer; falling back to cpu.\n";
    device = "cpu";
    result = load(device);
  }
  auto key = assets + "\n" + lod + "\n" + device;
  if (logged.insert(key).second)
    std::cout << "[SOMA] BoneSeed SOMA layer device=" << device
              << " lod=" << lod << '\n';
  return result;
}
std::vector<at::Tensor> shape_inputs(const SomaRaw &sequence,
                                     at::Device device) {
  auto raw = load_cache(text(sequence.metadata, "soma_shape_params_path"));
  std::map<std::string, Array> a(raw.begin(), raw.end());
  auto identity = array_tensor(a.at("identity_params"))
                      .to(at::kFloat)
                      .reshape({1, -1})
                      .to(device),
       scale = array_tensor(a.at("scale_params"))
                   .to(at::kFloat)
                   .reshape({1, -1})
                   .to(device);
  at::Tensor flex;
  if (a.contains("pose_params")) {
    auto pose = array_tensor(a.at("pose_params"));
    if (pose.numel() >= 136)
      flex = pose.to(at::kFloat).reshape({1, -1}).slice(1, 130, 136).to(device);
  }
  return {identity, scale, flex};
}
std::pair<at::Tensor, at::Tensor> forward(const SomaRaw &sequence, Layer &layer,
                                          at::Tensor poses,
                                          at::Tensor translation, bool absolute,
                                          int batch) {
  auto shape = shape_inputs(sequence, at::Device(layer.device));
  std::vector<at::Tensor> vertices, transforms;
  at::NoGradGuard guard;
  for (int64_t start = 0; start < poses.size(0); start += std::max(1, batch)) {
    auto end = std::min<int64_t>(poses.size(0), start + std::max(1, batch)),
         n = end - start;
    auto flex = shape[2].defined() ? shape[2].expand({n, -1}) : at::Tensor{};
    layer.model->prepare(shape[0].expand({n, -1}), shape[1].expand({n, -1}),
                         flex);
    auto output = layer.model->pose(
        poses.slice(0, start, end).to(at::Device(layer.device)),
        translation.slice(0, start, end).to(at::Device(layer.device)),
        absolute);
    vertices.push_back(output.vertices.detach().cpu().to(at::kFloat));
    transforms.push_back(output.transforms.detach().cpu().to(at::kFloat));
  }
  if (vertices.empty())
    throw Error("ValueError", "need at least one array to concatenate");
  return {at::cat(vertices), at::cat(transforms)};
}
} // namespace
SomaRaw soma_mhr_template(const SomaRaw &sequence,
                          const std::filesystem::path &root) {
  std::lock_guard lock(layer_mutex);
  auto current = layer(sequence, root);
  auto poses =
           at::zeros({1, int64_t(current->names.size()) - 1, 3}, at::kFloat),
       translation = at::zeros({1, 3}, at::kFloat);
  auto [vertices, transforms] =
      forward(sequence, *current, poses, translation, false, 1);
  SomaRaw result;
  result.metadata = Value::object();
  result.metadata.set(
      "path", Value::string(text(sequence.metadata, "soma_shape_params_path")));
  result.metadata.set("soma_actor_id",
                      Value::string(text(sequence.metadata, "soma_actor_id")));
  result.metadata.set("soma_lod", Value::string(current->lod));
  auto names = Value::array();
  for (auto &n : current->names)
    names.items.push_back(Value::string(n));
  result.metadata.set("joint_short_names", std::move(names));
  result.arrays = {{"points", tensor_array(vertices[0])},
                   {"t_pose_world", tensor_array(transforms[0])},
                   {"faces", tensor_array(current->faces)}};
  return result;
}
Cache soma_mhr_motion(const SomaRaw &sequence,
                      const std::vector<int32_t> &frames, int batch,
                      bool zero) {
  std::lock_guard lock(layer_mutex);
  auto current = layer(sequence);
  auto input = soma_bvh_pose(sequence, frames, current->names, zero);
  auto [vertices, transforms] =
      forward(sequence, *current, array_tensor(input[0].second),
              array_tensor(input[1].second), true, batch);
  return {
      {"vertices", tensor_array(vertices)},
      {"joints", tensor_array(transforms.index(
                     {at::indexing::Ellipsis, at::indexing::Slice(0, 3), 3}))},
      {"faces", tensor_array(current->faces)}};
}
} // namespace umr
