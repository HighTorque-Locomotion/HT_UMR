#include "umr/soma_mhr_body.hpp"
#include "umr/smplx.hpp"
#include "umr/soma_quaternion.hpp"
#include <fstream>
namespace umr {
using at::indexing::Ellipsis;
using at::indexing::Slice;
namespace {
std::vector<int64_t> integers(at::Tensor t) {
  t = t.to(at::kCPU, at::kLong).contiguous();
  return {t.data_ptr<int64_t>(), t.data_ptr<int64_t>() + t.numel()};
}
at::Tensor weights(const Cache &cache) {
  std::map<std::string, Array> a(cache.begin(), cache.end());
  auto shape = integers(array_tensor(a.at("skinning_weights_shape"))),
       ptr = integers(array_tensor(a.at("skinning_weights_indptr"))),
       row = integers(array_tensor(a.at("skinning_weights_indices")));
  auto values =
      array_tensor(a.at("skinning_weights_data")).to(at::kFloat).contiguous();
  TORCH_CHECK(shape.size() == 2 && shape[0] >= 0 && shape[1] >= 0 &&
                  ptr.size() == size_t(shape[1] + 1) && ptr[0] == 0 &&
                  row.size() == size_t(values.numel()),
              "Invalid SOMA CSC");
  auto out = at::zeros({shape[1], shape[0]}, at::kFloat).t();
  for (int64_t j = 0; j < shape[1]; ++j) {
    TORCH_CHECK(ptr[j] >= 0 && ptr[j + 1] >= ptr[j] &&
                    ptr[j + 1] <= values.numel(),
                "Invalid CSC pointers");
    for (auto k = ptr[j]; k < ptr[j + 1]; ++k) {
      TORCH_CHECK(row[k] >= 0 && row[k] < shape[0], "Invalid CSC row");
      out.data_ptr<float>()[j * shape[0] + row[k]] +=
          values.data_ptr<float>()[k];
    }
  }
  return out;
}
at::Tensor faces(const Cache &rig) {
  std::map<std::string, Array> a(rig.begin(), rig.end());
  auto counts = integers(array_tensor(a.at("face_vert_counts"))),
       indices = integers(array_tensor(a.at("face_vert_indices")));
  std::vector<int64_t> triangles;
  size_t offset = 0;
  for (auto count : counts) {
    TORCH_CHECK(count >= 0 && offset + count <= indices.size(),
                "Invalid SOMA face topology");
    for (int64_t j = 1; j < count - 1; ++j) {
      triangles.push_back(indices[offset]);
      triangles.push_back(indices[offset + j]);
      triangles.push_back(indices[offset + j + 1]);
    }
    offset += count;
  }
  return at::from_blob(triangles.data(), {int64_t(triangles.size() / 3), 3},
                       at::kLong)
      .clone();
}
} // namespace
SomaMhrBody::SomaMhrBody(const std::filesystem::path &assets,
                         const std::string &lod, at::Device device,
                         const std::filesystem::path &bundle,
                         const std::filesystem::path &sources,
                         const std::filesystem::path &cache) {
  TORCH_CHECK(lod == "low" || lod == "mid" || lod == "xlo",
              "Invalid SOMA LOD: ", lod);
  bool low = lod == "low", xlo = lod == "xlo";
  warp_ = std::make_unique<WarpAlignment>(bundle, sources, cache, device);
  auto mid_rig =
      read_soma_template_rig(assets / "SOMA_template_rig.usda", "c_skin_mid");
  auto rig = xlo ? read_soma_template_rig(assets / "SOMA_template_rig.usda",
                                          "c_skin_xlo")
                 : mid_rig;
  std::map<std::string, Array> mid(mid_rig.begin(), mid_rig.end());
  std::ifstream f(assets / "SOMA_procedural_transforms.json");
  if (!f)
    throw Error("FileNotFoundError", "SOMA procedural sidecar missing");
  std::string text{std::istreambuf_iterator<char>(f), {}};
  auto definition = parse_json(text);
  auto root = definition.find("public_rig_derivation");
  if (!root || !root->find("main_joint_names"))
    throw Error("ValueError", "Missing public rig definition");
  std::vector<std::string> names;
  for (auto &v : root->find("main_joint_names")->items)
    names.push_back(v.text);
  auto public_rig =
      soma_public_rig(xlo ? read_soma_template_rig(
                                assets / "SOMA_template_rig.usda", "c_skin_lo")
                          : rig,
                      names);
  std::map<std::string, Array> a(rig.begin(), rig.end()),
      p(public_rig.begin(), public_rig.end());
  auto get = [&](const char *k) {
    auto value = (std::string(k) == "bind_pose_world" ||
                  std::string(k) == "t_pose_local")
                     ? soma_usd_matrix(a.at(k))
                     : array_tensor(a.at(k));
    return value.to(device);
  };
  auto pg = [&](const char *k) {
    auto value = std::string(k) == "bind_pose_world" ? soma_usd_matrix(p.at(k))
                                                     : array_tensor(p.at(k));
    return value.to(device);
  };
  auto core = load_cache_fields(
      assets / "SOMA_neutral.npz",
      {"lod_mid_to_low", "segment_eye_bags", "segment_mouth_bag"});
  std::map<std::string, Array> c(core.begin(), core.end());
  auto exclude = at::cat({array_tensor(c.at("segment_eye_bags")),
                          array_tensor(c.at("segment_mouth_bag"))})
                     .to(device, at::kLong);
  auto target_weights = weights(rig).to(device),
       public_weights = weights(public_rig).to(device);
  auto shape = get("bind_shape"), public_shape = pg("bind_shape");
  if (low || xlo) {
    auto ids = array_tensor(c.at("lod_mid_to_low")).to(device, at::kLong);
    auto inverse =
        at::full({xlo ? int64_t(mid.at("bind_shape").shape[0]) : shape.size(0)},
                 -1, ids.options());
    inverse.index_put_({ids}, at::arange(ids.numel(), ids.options()));
    auto mapped = inverse.index({exclude});
    exclude = mapped.index({mapped >= 0});
    if (low) {
      shape = shape.index({ids});
      public_shape = public_shape.index({ids});
      target_weights = target_weights.index({ids});
      public_weights = public_weights.index({ids});
    }
  }
  bind_ = get("bind_pose_world");
  bind_local_ = get("bind_pose_local");
  procedural_ = std::make_unique<SomaProcedural>(definition, rig);
  control_ = procedural_->buffers().at("control_target_ids").to(device);
  auto parents = integers(get("joint_parent_ids")),
       public_parents = integers(pg("joint_parent_ids"));
  skeleton_ = std::make_unique<SomaSkeletonTransfer>(
      pg("joint_parent_ids"), pg("bind_pose_world"), public_shape,
      public_weights, exclude, *warp_);
  auto folded =
      at::zeros({target_weights.size(0), int64_t(public_parents.size())},
                target_weights.options());
  auto pc = integers(control_);
  std::map<int64_t, int64_t> mapping;
  for (size_t i = 0; i < pc.size(); ++i)
    mapping[pc[i]] = i;
  std::vector<int64_t> target_public;
  for (size_t i = 0; i < parents.size(); ++i) {
    auto id = int64_t(i);
    size_t steps = 0;
    while (!mapping.contains(id)) {
      auto next = parents.at(id);
      if (next == id)
        break;
      id = next;
      if (++steps > parents.size())
        throw Error("ValueError", "Cyclic SOMA rig");
    }
    target_public.push_back(mapping.contains(id) ? mapping.at(id) : 0);
  }
  auto indices = at::from_blob(target_public.data(),
                               {int64_t(target_public.size())}, at::kLong)
                     .clone()
                     .to(device);
  folded = folded.index_add(1, indices, target_weights);
  skin_ = std::make_unique<SomaSkinning>(parents, target_weights, bind_, shape,
                                         get("t_pose_world"));
  public_skin_ = std::make_unique<SomaSkinning>(
      public_parents, folded, bind_.index({control_}), shape,
      get("t_pose_world").index({control_}));
  source_fk_ = std::make_unique<SomaSkinning>(public_parents, folded,
                                              bind_.index({control_}), shape);
  auto low_faces = xlo ? faces(public_rig).to(device) : at::Tensor{};
  if (xlo)
    identity_lod_transfer_ =
        std::make_unique<SomaTetraTransfer>(public_shape, low_faces, shape);
  identity_ =
      std::make_unique<MhrIdentity>(assets, low || xlo, device, low_faces);
}
at::Tensor SomaMhrBody::expand_bind(at::Tensor public_bind) const {
  auto target =
      bind_.unsqueeze(0).expand({public_bind.size(0), -1, -1, -1}).clone();
  target.index_put_({Slice(), control_}, public_bind);
  return procedural_->translations(target);
}
void SomaMhrBody::prepare(at::Tensor identity, at::Tensor scale,
                          at::Tensor flex) {
  prepare_rest(identity_->forward(identity, scale, flex));
}
void SomaMhrBody::prepare_rest(at::Tensor rest, at::Tensor fitted_public) {
  rest_ = identity_lod_transfer_ ? identity_lod_transfer_->forward(rest) : rest;
  if (!fitted_public.defined())
    fitted_public = skeleton_->fit(rest);
  fitted_ = fitted_public;
  cached_ = expand_bind(fitted_public);
  auto public_bind = cached_.index({Slice(), control_});
  public_skin_->rebind(public_bind, rest_);
  auto local = bind_local_.index({control_});
  auto world = public_skin_->fk(
      local.index({Ellipsis, Slice(0, 3), Slice(0, 3)}),
      local.index({1, Slice(0, 3), 3}), at::zeros({3}, rest_.options()), true);
  rest_ = public_skin_->skin(world);
  auto eye = at::eye(4, world.options()).view({1, 1, 4, 4}),
       mask = at::zeros({1, world.size(1), 1, 1}, world.options());
  mask.index_put_({Slice(), 0}, 1.);
  world = world * (1 - mask) + eye * mask;
  cached_ = expand_bind(world);
  skin_->rebind(cached_, rest_);
  source_fk_->rebind(cached_.index({Slice(), control_}), rest_);
}
SomaMhrOutput SomaMhrBody::pose(at::Tensor poses, at::Tensor translation,
                                bool absolute) {
  TORCH_CHECK(rest_.defined(), "prepare must precede pose");
  auto batch = poses.size(0), j = poses.size(1);
  TORCH_CHECK(j == control_.numel() - 1, "Invalid SOMA pose joint count");
  auto rotations = soma_rodrigues(poses.view({-1, 3})).view({batch, j, 3, 3});
  auto identity =
      at::eye(3, poses.options()).unsqueeze(0).repeat({batch, 1, 1, 1});
  rotations = at::cat({identity, rotations}, 1);
  if (!absolute)
    rotations = procedural_->orient(rotations);
  auto bind = cached_, shape = rest_;
  if (bind.size(0) == 1 && batch > 1) {
    bind = bind.expand({batch, -1, -1, -1});
    shape = shape.expand({batch, -1, -1});
  }
  skin_->rebind(bind, shape);
  source_fk_->rebind(bind.index({Slice(), control_}), shape);
  auto world = source_fk_->fk(rotations, translation, {}, true);
  if (rotations.size(0) == 1 && world.size(0) > 1)
    rotations = rotations.expand({world.size(0), -1, -1, -1});
  auto full = procedural_->expand(rotations, world, skin_->local_rotations(),
                                  skin_->local_translations());
  return {skin_->skin(full),
          world.index({Ellipsis, Slice(0, 3), 3}).slice(1, 1), world};
}
} // namespace umr
