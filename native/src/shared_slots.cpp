#include "umr/shared_slots.hpp"
#include "umr/config.hpp"
#include "umr/smplx.hpp"
#include "umr/source_surface.hpp"
#include "umr/unicode.hpp"
#include <algorithm>
#include <cstring>
namespace umr {
namespace {
bool enabled(const Value *p) {
  if (!p)
    return false;
  if (p->kind != Value::Kind::String)
    return p->truth();
  auto s = p->text;
  auto a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
  s = a == std::string::npos ? "" : s.substr(a, b - a + 1);
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return !s.empty() && s != "0" && s != "false" && s != "no" && s != "off";
}
template <class T> std::vector<T> values(at::Tensor t) {
  t = t.contiguous();
  std::vector<T> v(t.nbytes() / sizeof(T));
  std::memcpy(v.data(), t.data_ptr(), t.nbytes());
  return v;
}
std::string text(const Value &v, const char *key, std::string fallback = {}) {
  auto p = v.find(key);
  return p ? p->text : fallback;
}
void flatten(const Value &v, std::vector<float> &out) {
  if (v.kind == Value::Kind::Array)
    for (auto &x : v.items)
      flatten(x, out);
  else
    out.push_back(v.kind == Value::Kind::Float  ? v.real
                  : v.kind == Value::Kind::Bool ? v.boolean
                                                : std::stod(v.text));
}
} // namespace
std::optional<std::vector<Float3>> transfer_shared_slots(
    const Value &config, const std::filesystem::path &root,
    const std::filesystem::path &slots_path, const std::string &field,
    const SlotData &slots, const std::vector<Float3> &vertices,
    const std::vector<Face> &faces, const std::string &model_type,
    const std::filesystem::path &model_dir, int nearest_k) {
  auto corr = config_section(config, "correspondence");
  if (!enabled(corr.find("reuse_across_smplx_betas")))
    return std::nullopt;
  if (model_type != "smplx")
    throw Error("ValueError", "Shared beta-zero correspondence transfer "
                              "currently supports SMPL-X motion only");
  auto shared = config_section(corr, "shared_smplx_template");
  auto name = text(shared, "name");
  auto b = shared.find("betas");
  if (name.empty() || !b || b->kind == Value::Kind::Null)
    throw Error("ValueError", "Shared SMPL-X correspondence requires "
                              "shared_smplx_template.name and betas");
  if (slots.name != name)
    throw Error("ValueError", "Shared SMPL-X template mismatch");
  auto source = load_slots(slots_path, name, field);
  if (source.name != name || source.center_mode != slots.center_mode)
    throw Error("ValueError", "Shared SMPL-X slot metadata mismatch");
  auto path = model_dir;
  auto configured = shared.find("model_dir");
  if (configured && configured->kind != Value::Kind::Null)
    path = resolve_path(configured->text, config, root);
  SmplxModel model(path, at::kCPU, text(shared, "gender", "neutral"));
  std::vector<float> beta;
  flatten(*b, beta);
  beta.resize(10, 0);
  auto body = model.forward(
      at::from_blob(beta.data(), {1, 10}, at::kFloat).clone(),
      at::zeros({1, 66}, at::kFloat), at::zeros({1, 3}, at::kFloat));
  auto shared_faces = values<Face>(model.faces().to(at::kInt));
  if (faces != shared_faces)
    throw Error("ValueError", "Shared SMPL-X template topology does not match "
                              "the motion SMPL-X topology");
  auto centered =
      center_source_template(values<Float3>(body.vertices),
                             values<Float3>(body.joints), slots.center_mode);
  std::filesystem::path binding_path;
  auto p = shared.find("surface_binding");
  if (p && p->kind != Value::Kind::Null)
    binding_path = resolve_path(p->text, config, root);
  MeshBinding binding;
  bool loaded = false;
  if (!binding_path.empty() && std::filesystem::exists(binding_path)) {
    auto arrays = load_cache(binding_path);
    std::map<std::string, Array> data(arrays.begin(), arrays.end());
    auto saved = data.find("template_name");
    auto saved_name =
        saved == data.end() ? "" : unicode_scalar_text(saved->second);
    if (!data.contains("face_ids") || !data.contains("bary"))
      throw Error("KeyError",
                  "Shared surface binding missing face_ids or bary");
    auto ids = array_tensor(data.at("face_ids")).to(at::kInt);
    auto bary = array_tensor(data.at("bary")).to(at::kFloat);
    if (saved_name == name && ids.dim() == 0)
      throw Error("TypeError", "len() of unsized object");
    if (saved_name == name && size_t(ids.size(0)) == source.points.size() &&
        bary.dim() == 2 && size_t(bary.size(0)) == source.points.size() &&
        bary.size(1) == 3) {
      if (ids.dim() != 1)
        throw Error("ValueError",
                    "Shared surface binding face_ids must be one-dimensional");
      binding.face_ids = values<int>(ids);
      binding.bary = values<Float3>(bary);
      loaded = true;
    }
  }
  if (!loaded) {
    binding = bind_points_to_mesh(source.points, centered.vertices,
                                  shared_faces, nearest_k);
    if (!binding_path.empty()) {
      std::filesystem::create_directories(binding_path.parent_path());
      auto n = int64_t(binding.face_ids.size());
      auto published_path = binding_path;
      if (!published_path.string().ends_with(".npz"))
        published_path += ".npz";
      save_result_npz(
          published_path,
          {{"template_name", unicode_scalar(name)},
           {"face_ids", tensor_array(at::from_blob(binding.face_ids.data(), {n},
                                                   at::kInt))},
           {"bary", tensor_array(at::from_blob(binding.bary.data(), {n, 3},
                                               at::kFloat))},
           {"binding_errors", tensor_array(at::from_blob(binding.errors.data(),
                                                         {n}, at::kFloat))},
           {"template_center", tensor_array(at::from_blob(
                                   centered.center.data(), {3}, at::kFloat))}},
          true);
    }
  }
  for (auto &id : binding.face_ids) {
    if (id < 0)
      id += faces.size();
    if (id < 0 || size_t(id) >= faces.size())
      throw Error("IndexError", "Shared binding face index out of bounds");
  }
  return source_surface(vertices, faces, binding).points;
}
} // namespace umr
