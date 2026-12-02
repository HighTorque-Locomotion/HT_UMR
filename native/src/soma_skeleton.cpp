// Port of SOMA-X geometry/skeleton_transfer.py (NVIDIA, Apache-2.0).
#include "umr/soma_skeleton.hpp"
#include <ATen/TensorIndexing.h>
namespace umr {
using at::indexing::Slice;
SomaSkeletonTransfer::SomaSkeletonTransfer(at::Tensor parents, at::Tensor bind,
                                           at::Tensor vertices,
                                           at::Tensor weights,
                                           at::Tensor exclude,
                                           WarpAlignment &warp)
    : bind_(bind), regressor_(parents, bind, vertices, weights, exclude),
      warp_(warp) {
  auto device = vertices.device();
  auto ints = vertices.options().dtype(at::kLong);
  auto cpu = parents.to(at::kCPU, at::kLong).contiguous();
  auto p = cpu.data_ptr<int64_t>();
  int64_t j = bind.size(0);
  TORCH_CHECK(parents.numel() == j && bind.dim() == 3 && bind.size(1) == 4 &&
                  bind.size(2) == 4 && weights.size(1) == j,
              "SOMA skeleton rig dimensions differ");
  std::vector<std::vector<int64_t>> children(j);
  for (int64_t i = 0; i < j; ++i) {
    TORCH_CHECK(p[i] >= 0 && p[i] < j, "Invalid SOMA parent");
    if (p[i] != i)
      children[p[i]].push_back(i);
  }
  auto put = [&](std::string name, const std::vector<int64_t> &v,
                 bool narrow = false) {
    auto t = at::from_blob(const_cast<int64_t *>(v.data()), {int64_t(v.size())},
                           at::kLong)
                 .clone()
                 .to(device);
    buffers_["_warp_" + name] = narrow ? t.to(at::kInt) : t;
  };
  auto &m = buffers_;
  auto get = [&](const std::string &n) { return m.at("_warp_" + n); };
  std::vector<int64_t> s1j, s1v, s1c, end, endparents;
  std::map<int64_t, int64_t> mapping;
  for (int64_t i = 1; i < j; ++i) {
    auto vids =
        at::nonzero(weights.select(1, i) > .01).select(1, 0).cpu().contiguous();
    if (children[i].empty()) {
      end.push_back(i);
      endparents.push_back(p[i]);
      continue;
    }
    mapping[i] = s1j.size();
    s1j.push_back(i);
    s1c.push_back(vids.numel());
    auto q = vids.data_ptr<int64_t>();
    s1v.insert(s1v.end(), q, q + vids.numel());
  }
  put("stage1_joint_indices", s1j);
  put("stage1_skinned_vids_flat", s1v);
  put("stage1_counts", s1c, true);
  auto offsets = [&](std::string stem) {
    auto c = get(stem + "counts"), o = at::zeros_like(c);
    if (c.numel() > 1)
      o.slice(0, 1).copy_(c.slice(0, 0, -1).cumsum(0));
    m["_warp_" + stem + "offsets"] = o;
  };
  offsets("stage1_");
  auto rep =
      at::repeat_interleave(at::arange(s1j.size(), ints), get("stage1_counts"));
  m["_warp_stage1_repeat_indices"] = rep;
  auto pos = bind.index({Slice(), Slice(0, 3), 3});
  m["_warp_stage1_skinned_orig_centered"] =
      s1j.empty() ? at::empty({0}, vertices.options())
                  : vertices.index_select(0, get("stage1_skinned_vids_flat")) -
                        at::repeat_interleave(
                            pos.index_select(0, get("stage1_joint_indices")),
                            get("stage1_counts"), 0);
  std::vector<int64_t> onej, onec, onemap, twoj, twoc, twocount, twomap;
  for (int64_t i = 1; i < j; ++i) {
    if (children[i].empty())
      continue;
    if (children[i].size() == 1) {
      onej.push_back(i);
      onec.push_back(children[i][0]);
      onemap.push_back(mapping.at(i));
    } else {
      twoj.push_back(i);
      twoc.insert(twoc.end(), children[i].begin(), children[i].end());
      twocount.push_back(children[i].size());
      twomap.push_back(mapping.at(i));
    }
  }
  put("stage2_n1_joint_indices", onej);
  put("stage2_n1_child_indices", onec);
  put("stage2_n1_to_stage1_indices", onemap);
  m["_warp_stage2_n1_children_orig_centered"] =
      onej.empty() ? at::empty({0}, vertices.options())
                   : pos.index_select(0, get("stage2_n1_child_indices")) -
                         pos.index_select(0, get("stage2_n1_joint_indices"));
  put("stage2_n2_joint_indices", twoj);
  put("stage2_n2_child_flat", twoc);
  put("stage2_n2_counts", twocount, true);
  put("stage2_n2_to_stage1_indices", twomap);
  offsets("stage2_n2_");
  auto rep2 = at::repeat_interleave(at::arange(twoj.size(), ints),
                                    get("stage2_n2_counts"));
  m["_warp_stage2_n2_repeat_indices"] = rep2;
  m["_warp_stage2_n2_R_repeat_indices"] = rep2;
  m["_warp_stage2_n2_children_orig_centered"] =
      twoj.empty()
          ? at::empty({0}, vertices.options())
          : pos.index_select(0, get("stage2_n2_child_flat")) -
                at::repeat_interleave(
                    pos.index_select(0, get("stage2_n2_joint_indices")),
                    get("stage2_n2_counts"), 0);
  auto both = onej;
  both.insert(both.end(), twoj.begin(), twoj.end());
  put("stage2_joint_indices", both);
  put("frozen_joints", {});
  put("frozen_parents", {});
  put("unskinned_end_joints", end);
  put("unskinned_end_joint_parents", endparents);
}
at::Tensor SomaSkeletonTransfer::positions(at::Tensor target) const {
  return regressor_.forward(target);
}
at::Tensor SomaSkeletonTransfer::fit(at::Tensor target) {
  return rotations(positions(target), target);
}
at::Tensor SomaSkeletonTransfer::rotations(at::Tensor t, at::Tensor target) {
  bool single = t.dim() == 2;
  if (single)
    t = t.unsqueeze(0);
  if (target.dim() == 2)
    target = target.unsqueeze(0);
  auto B = t.size(0), J = bind_.size(0);
  TORCH_CHECK(t.dim() == 3 && t.size(1) == J && t.size(2) == 3,
              "Invalid fitted joint positions");
  auto get = [&](const std::string &n) { return buffers_.at("_warp_" + n); };
  auto r0 = bind_.index({Slice(), Slice(0, 3), Slice(0, 3)}).clone();
  auto r = r0.unsqueeze(0).expand({B, J, 3, 3});
  at::Tensor init, align1, align2;
  auto batched_offsets = [&](const std::string &stem, int64_t n) {
    return (get(stem + "offsets").unsqueeze(0) +
            at::arange(B, t.options().dtype(at::kInt)).unsqueeze(1) * n)
        .flatten();
  };
  auto batched_counts = [&](const std::string &stem) {
    return get(stem + "counts").unsqueeze(0).expand({B, -1}).flatten();
  };
  auto ids = get("stage1_joint_indices");
  if (ids.numel()) {
    auto original = get("stage1_skinned_orig_centered");
    auto moved =
        target.index({Slice(), get("stage1_skinned_vids_flat"), Slice()}) -
        t.index({Slice(), ids, Slice()})
            .index({Slice(), get("stage1_repeat_indices"), Slice()});
    init =
        warp_
            .align(moved.reshape({-1, 3}),
                   original.unsqueeze(0).expand({B, -1, -1}).reshape({-1, 3}),
                   batched_offsets("stage1_", original.size(0)),
                   batched_counts("stage1_"))
            .reshape({B, ids.numel(), 3, 3});
    auto n1 = get("stage2_n1_joint_indices").numel(),
         n2 = get("stage2_n2_joint_indices").numel();
    auto source1 = at::empty({0, 3}, t.options()),
         target1 = at::empty_like(source1), source2 = at::empty_like(source1),
         target2 = at::empty_like(source1);
    if (n1) {
      auto original1 = get("stage2_n1_children_orig_centered")
                           .unsqueeze(0)
                           .expand({B, -1, -1});
      auto init1 = init.index(
          {Slice(), get("stage2_n1_to_stage1_indices"), Slice(), Slice()});
      source1 =
          at::bmm(init1.reshape({-1, 3, 3}), original1.reshape({-1, 3, 1}))
              .reshape({B, n1, 3})
              .reshape({-1, 3});
      target1 = (t.index({Slice(), get("stage2_n1_child_indices"), Slice()}) -
                 t.index({Slice(), get("stage2_n1_joint_indices"), Slice()}))
                    .reshape({-1, 3});
    }
    if (n2) {
      auto original2 = get("stage2_n2_children_orig_centered")
                           .unsqueeze(0)
                           .expand({B, -1, -1});
      auto init2 = init.index({Slice(), get("stage2_n2_to_stage1_indices"),
                               Slice(), Slice()})
                       .index({Slice(), get("stage2_n2_R_repeat_indices"),
                               Slice(), Slice()});
      source2 =
          at::bmm(init2.reshape({-1, 3, 3}), original2.reshape({-1, 3, 1}))
              .reshape({B, -1, 3})
              .reshape({-1, 3});
      target2 =
          (t.index({Slice(), get("stage2_n2_child_flat"), Slice()}) -
           t.index({Slice(), get("stage2_n2_joint_indices"), Slice()})
               .index({Slice(), get("stage2_n2_repeat_indices"), Slice()}))
              .reshape({-1, 3});
    }
    // Original implementation launches Rodrigues, covariance, then auto on the
    // same current stream (despite its wrapper's "two streams" docstring).
    align1 = warp_.rodrigues(target1, source1).reshape({B, n1, 3, 3});
    align2 = warp_
                 .align(target2, source2,
                        batched_offsets("stage2_n2_",
                                        get("stage2_n2_child_flat").numel()),
                        batched_counts("stage2_n2_"))
                 .reshape({B, n2, 3, 3});
  }
  auto result = r.clone();
  if (init.defined()) {
    result.index_put_({Slice(), ids, Slice(), Slice()},
                      at::bmm(init.reshape({B * ids.numel(), 3, 3}),
                              r.index({Slice(), ids, Slice(), Slice()})
                                  .reshape({B * ids.numel(), 3, 3}))
                          .reshape({B, ids.numel(), 3, 3}));
    for (int stage = 1; stage <= 2; ++stage) {
      auto stem = "stage2_n" + std::to_string(stage) + "_";
      auto joints = get(stem + "joint_indices");
      auto align = stage == 1 ? align1 : align2;
      auto initial = init.index(
          {Slice(), get(stem + "to_stage1_indices"), Slice(), Slice()});
      auto tmp = at::bmm(align.reshape({B * joints.numel(), 3, 3}),
                         initial.reshape({B * joints.numel(), 3, 3}))
                     .reshape({B, joints.numel(), 3, 3});
      result.index_put_({Slice(), joints, Slice(), Slice()},
                        at::bmm(tmp.reshape({B * joints.numel(), 3, 3}),
                                r.index({Slice(), joints, Slice(), Slice()})
                                    .reshape({B * joints.numel(), 3, 3}))
                            .reshape({B, joints.numel(), 3, 3}));
    }
  }
  auto ends = get("unskinned_end_joints");
  if (ends.numel())
    result.index_put_({Slice(), ends, Slice(), Slice()},
                      result.index({Slice(), get("unskinned_end_joint_parents"),
                                    Slice(), Slice()}));
  auto upper = at::cat({result, t.unsqueeze(-1)}, -1);
  auto bottom = at::cat({at::zeros({B, J, 1, 3}, t.options()),
                         at::ones({B, J, 1, 1}, t.options())},
                        -1);
  auto out = at::cat({upper, bottom}, -2);
  return single ? out[0] : out;
}
} // namespace umr
