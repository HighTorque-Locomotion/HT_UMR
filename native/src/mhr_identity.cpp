#include "umr/mhr_identity.hpp"
#include "umr/smplx.hpp"
#include "umr/soma_wrap.hpp"
#include <ATen/TensorIndexing.h>
namespace umr {
MhrIdentity::MhrIdentity(const std::filesystem::path &assets, bool low,
                         at::Device device, at::Tensor low_faces) {
  auto arrays = load_cache_fields(assets / "SOMA_neutral.npz",
                                  {"lod_mid_to_low", "triangles_low",
                                   "segment_eye_bags", "segment_mouth_bag"});
  std::map<std::string, Array> a(arrays.begin(), arrays.end());
  auto lod = low ? "lod6" : "lod1";
  model_ = std::make_unique<MhrModel>(
      assets / "MHR" / (std::string("mhr_model_") + lod + ".pt"), device);
  auto src = read_segment_obj(assets / "MHR" /
                              (std::string("base_body_") + lod + ".obj")),
       dst = read_segment_obj(assets / "MHR/SOMA_wrap_lod1.obj");
  auto v = at::from_blob(src.vertices.data(), {int64_t(src.vertices.size()), 3},
                         at::kFloat)
               .clone()
               .to(device);
  auto f =
      at::from_blob(src.faces.data(), {int64_t(src.faces.size()), 3}, at::kInt)
          .to(device, at::kLong);
  auto target = at::from_blob(dst.vertices.data(),
                              {int64_t(dst.vertices.size()), 3}, at::kFloat)
                    .clone()
                    .to(device);
  auto faces =
      at::from_blob(dst.faces.data(), {int64_t(dst.faces.size()), 3}, at::kInt)
          .to(device, at::kLong);
  auto exclude = at::cat({array_tensor(a.at("segment_eye_bags")),
                          array_tensor(a.at("segment_mouth_bag"))})
                     .to(device, at::kLong);
  if (low) {
    auto ids = array_tensor(a.at("lod_mid_to_low")).to(device, at::kLong);
    auto inv = at::full({target.size(0)}, -1, ids.options());
    inv.index_put_({ids}, at::arange(ids.numel(), ids.options()));
    auto facial = inv.index({exclude});
    exclude = facial.index({facial >= 0});
    target = target.index_select(0, ids);
    faces = low_faces.defined()
                ? low_faces.to(device, at::kLong)
                : array_tensor(a.at("triangles_low")).to(device, at::kLong);
  }
  transfer_ = std::make_unique<SomaTetraTransfer>(v, f, target);
  if (exclude.numel()) {
    auto mask = at::ones({target.size(0)}, target.options().dtype(at::kBool));
    mask.index_put_({exclude}, false);
    blend_ = std::make_unique<SomaLaplacian>(target, faces, mask);
  }
}
at::Tensor MhrIdentity::forward(at::Tensor identity, at::Tensor scale,
                                at::Tensor flex) {
  auto raw = model_->forward(identity, scale, flex).at(0);
  auto result = transfer_->forward(raw);
  if (blend_)
    result = blend_->forward(result);
  return result * .01;
}
} // namespace umr
