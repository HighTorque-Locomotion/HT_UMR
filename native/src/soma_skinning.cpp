// Dense BatchedSkinning operation order from SOMA-X (NVIDIA, Apache-2.0).
#include "umr/soma_skinning.hpp"
#include "umr/soma_rig.hpp"
namespace umr {
using at::indexing::Ellipsis;
using at::indexing::Slice;
at::Tensor soma_se3(at::Tensor r, at::Tensor t) {
  auto upper = at::cat({r, t.unsqueeze(-1)}, -1);
  auto shape = upper.sizes().vec();
  shape[shape.size() - 2] = 1;
  shape.back() = 3;
  auto zero = at::zeros(shape, r.options());
  shape.back() = 1;
  return at::cat({upper, at::cat({zero, at::ones(shape, r.options())}, -1)},
                 -2);
}
at::Tensor soma_se3_inverse(at::Tensor world) {
  auto rt = world.index({Ellipsis, Slice(0, 3), Slice(0, 3)}).transpose(-2, -1);
  auto t = -at::matmul(rt, world.index({Ellipsis, Slice(0, 3), Slice(3, 4)}));
  return soma_se3(rt, t.select(-1, 0));
}
SomaSkinning::SomaSkinning(std::vector<int64_t> parents, at::Tensor weights,
                           at::Tensor bind, at::Tensor shape, at::Tensor orient,
                           int64_t root)
    : parents_(std::move(parents)), weights_(weights), root_(root) {
  TORCH_CHECK(root >= 0 && root < int64_t(parents_.size()),
              "Invalid global translation joint");
  rebind(bind, shape);
  if (orient.defined()) {
    orient_ = orient.to(weights.options())
                  .index({Ellipsis, Slice(0, 3), Slice(0, 3)});
    auto ids =
        at::from_blob(parents_.data(), {int64_t(parents_.size())}, at::kLong)
            .to(weights.device());
    parent_orient_ = orient_.index({ids}).transpose(-2, -1);
  }
}
void SomaSkinning::rebind(at::Tensor bind, at::Tensor shape) {
  TORCH_CHECK(bind.dim() == 3 || bind.dim() == 4, "Invalid bind rank");
  TORCH_CHECK(bind.size(-3) == int64_t(parents_.size()) && bind.size(-2) == 4 &&
                  bind.size(-1) == 4,
              "Invalid bind shape");
  TORCH_CHECK(shape.dim() == 2 || shape.dim() == 3, "Invalid vertex rank");
  TORCH_CHECK(shape.size(-1) == 3 && weights_.dim() == 2 &&
                  weights_.size(0) == shape.size(-2) &&
                  weights_.size(1) == bind.size(-3),
              "Invalid skinning weights");
  bind_ = bind;
  shape_ = shape;
  local_ = soma_world_to_local(bind_, parents_);
  inverse_ = soma_se3_inverse(bind_);
}
at::Tensor SomaSkinning::fk(at::Tensor r, at::Tensor gt, at::Tensor align,
                            bool absolute, at::Tensor translation) const {
  int64_t j = parents_.size();
  TORCH_CHECK(r.size(-3) == j && r.size(-2) == 3 && r.size(-1) == 3,
              "Invalid rotations");
  if (r.dim() == 3)
    r = r.unsqueeze(0);
  auto rb = r.size(0), bb = bind_.dim() == 4 ? bind_.size(0) : 1;
  bool batched = bind_.dim() == 4;
  if (!gt.defined())
    gt = at::zeros({rb, 3}, r.options());
  TORCH_CHECK((gt.dim() == 1 && gt.size(0) == 3) ||
                  (gt.dim() == 2 && gt.size(0) == rb && gt.size(1) == 3),
              "Invalid global translation shape");
  int64_t batch = rb;
  if (rb == 1 && bb > 1) {
    batch = bb;
    r = r.to(weights_.options()).expand({batch, j, 3, 3});
  } else if ((rb >= 1 && bb == 1) || rb == bb)
    r = r.to(weights_.options());
  else
    TORCH_CHECK(false, "Incompatible pose and bind batches");
  auto t = (translation.defined() ? translation : local_translations())
               .to(weights_.options());
  if (batched) {
    if (rb >= 1 && bb == 1)
      t = t.expand({batch, j, 3});
  } else
    t = t.unsqueeze(0).expand({batch, j, 3});
  auto mask = at::zeros({j}, weights_.options());
  mask[root_] = 1.;
  mask = mask.unsqueeze(0).unsqueeze(-1);
  if (align.defined()) {
    align = align.to(weights_.options());
    auto components =
        at::tensor({1.f, 0.f, 1.f}, weights_.options()).reshape({1, 1, 3});
    auto m = mask * components;
    t = t * (1 - m) + align.unsqueeze(0).unsqueeze(0) * m;
  } else {
    gt = gt.to(weights_.options());
    if (gt.dim() == 1)
      gt = gt.unsqueeze(0);
    t = t * (1 - mask) + gt.unsqueeze(1) * mask;
  }
  if (orient_.defined() && !absolute)
    r = at::matmul(at::matmul(parent_orient_.unsqueeze(0), r),
                   orient_.unsqueeze(0));
  auto local = soma_se3(r, t);
  auto world = soma_levelorder(local, parents_);
  if (align.defined()) {
    auto y = world.index({Ellipsis, 1, 3});
    auto offset = std::get<0>(y.min(1, true));
    auto shift = offset + align[1];
    auto newy = y - shift;
    auto delta = (newy - y).unsqueeze(-1).unsqueeze(-1);
    auto e = at::zeros({4, 4}, weights_.options());
    e.index_put_({1, 3}, 1.);
    world = world + delta * e.unsqueeze(0).unsqueeze(0);
    // Preserve original local-alignment calculation even though only world is
    // returned.
    auto yl = local.index({Ellipsis, 1, 3});
    auto dl = ((yl - shift) - yl).unsqueeze(-1).unsqueeze(-1);
    auto joint = at::zeros({j}, weights_.options());
    joint[1] = 1.;
    local =
        local + dl * e.unsqueeze(0).unsqueeze(0) * joint.reshape({1, j, 1, 1});
  }
  return world;
}
at::Tensor SomaSkinning::skin(at::Tensor world) const {
  if (world.dim() == 3)
    world = world.unsqueeze(0);
  world = world.to(weights_.options());
  auto batch = world.size(0), j = int64_t(parents_.size());
  auto shape = shape_.to(weights_.options()),
       inv = inverse_.to(weights_.options());
  auto bb = shape.dim() == 3 ? shape.size(0) : 1;
  if (bb > 1 && batch == 1) {
    batch = bb;
    world = world.expand({batch, j, 4, 4});
  } else
    TORCH_CHECK(bb == 1 || bb == batch, "Incompatible shape/world batches");
  if (shape.dim() == 2)
    shape = shape.unsqueeze(0).expand({batch, -1, -1});
  else if (shape.size(0) == 1 && batch > 1)
    shape = shape.expand({batch, -1, -1});
  auto ib = inv.dim() == 4 ? inv.size(0) : 1;
  if (ib > 1 && batch == 1) {
    batch = ib;
    world = world.expand({batch, j, 4, 4});
    if (shape.size(0) == 1)
      shape = shape.expand({batch, -1, -1});
  } else
    TORCH_CHECK(ib == 1 || ib == batch, "Incompatible inverse/world batches");
  if (inv.dim() == 3)
    inv = inv.unsqueeze(0).expand({batch, j, 4, 4});
  else if (inv.size(0) == 1 && batch > 1)
    inv = inv.expand({batch, j, 4, 4});
  auto bone = at::matmul(world, inv),
       r = bone.index({Ellipsis, Slice(0, 3), Slice(0, 3)}),
       t = bone.index({Ellipsis, Slice(0, 3), 3});
  auto transformed =
      at::einsum("...jmk,...vk->...jvm", {r, shape}) + t.unsqueeze(-2);
  return at::einsum("vj,...jvm->...vm", {weights_, transformed});
}
} // namespace umr
