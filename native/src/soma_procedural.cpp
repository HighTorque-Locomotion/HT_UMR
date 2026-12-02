// SOMA-X procedural parameter transforms (NVIDIA, Apache-2.0).
#include "umr/soma_procedural.hpp"
#include "umr/smplx.hpp"
#include "umr/soma_quaternion.hpp"
#include "umr/unicode.hpp"
#include <ATen/TensorIndexing.h>
#include <set>
namespace umr {
using at::indexing::Ellipsis;
using at::indexing::Slice;
namespace {
const Value &required(const Value &v, const char *k) {
  auto p = v.find(k);
  if (!p)
    throw Error("ValueError", std::string("Missing procedural field: ") + k);
  return *p;
}
std::string string(const Value &v) {
  if (v.kind != Value::Kind::String)
    throw Error("ValueError", "Expected procedural string");
  return v.text;
}
double number(const Value &v) {
  if (v.kind == Value::Kind::Float)
    return v.real;
  if (v.kind == Value::Kind::Integer)
    return std::stod(v.text);
  throw Error("ValueError", "Expected procedural number");
}
std::vector<std::string> names(const Array &a) {
  std::vector<std::string> out;
  for (size_t i = 0; i < a.shape.at(0); ++i) {
    auto scalar = a;
    scalar.shape = {};
    scalar.strides = {};
    scalar.data += i * a.strides[0];
    scalar.nbytes = a.itemsize;
    out.push_back(unicode_scalar_text(scalar));
  }
  return out;
}
at::Tensor ids(const std::vector<int64_t> &v) {
  return at::from_blob(const_cast<int64_t *>(v.data()), {int64_t(v.size())},
                       at::kLong)
      .clone();
}
at::Tensor se3(at::Tensor r, at::Tensor t) {
  auto upper = at::cat({r, t.unsqueeze(-1)}, -1);
  auto shape = upper.sizes().vec();
  shape[shape.size() - 2] = 1;
  shape.back() = 3;
  auto zero = at::zeros(shape, r.options());
  shape.back() = 1;
  return at::cat({upper, at::cat({zero, at::ones(shape, r.options())}, -1)},
                 -2);
}
} // namespace
SomaProcedural::SomaProcedural(const Value &definition, const Cache &rig) {
  std::map<std::string, Array> a(rig.begin(), rig.end());
  auto target_names = names(a.at("joint_names"));
  std::vector<std::string> source_names;
  for (auto &v : required(required(definition, "public_rig_derivation"),
                          "main_joint_names")
                     .items)
    source_names.push_back(string(v));
  source_count_ = source_names.size();
  target_count_ = target_names.size();
  std::map<std::string, int64_t> source, target, twistmap;
  for (size_t i = 0; i < source_names.size(); ++i)
    source[source_names[i]] = i;
  for (size_t i = 0; i < target_names.size(); ++i)
    target[target_names[i]] = i;
  auto parent =
      array_tensor(a.at("joint_parent_ids")).to(at::kLong).contiguous();
  target_parents_.assign(parent.data_ptr<int64_t>(),
                         parent.data_ptr<int64_t>() + parent.numel());
  std::vector<int64_t> control;
  for (auto &n : source_names)
    control.push_back(target.at(n));
  std::map<int64_t, int64_t> inverse;
  for (size_t i = 0; i < control.size(); ++i)
    inverse[control[i]] = i;
  for (auto id : control) {
    auto p = target_parents_.at(id);
    size_t steps = 0;
    while (!inverse.contains(p)) {
      auto next = target_parents_.at(p);
      if (next == p)
        break;
      p = next;
      if (++steps > target_parents_.size())
        throw Error("ValueError", "Cyclic procedural rig");
    }
    source_parents_.push_back(inverse.contains(p) ? inverse.at(p) : 0);
  }
  auto &m = buffers_;
  m["control_source_ids"] = at::arange(source_count_, at::kLong);
  m["control_target_ids"] = ids(control);
  m["source_parent_ids"] = ids(source_parents_);
  m["target_joint_parent_ids"] = parent;
  auto tpose = array_tensor(a.at("t_pose_world")).to(at::kFloat),
       bind = soma_usd_matrix(a.at("bind_pose_world")).to(at::kFloat),
       public_t = tpose.index({ids(control)}),
       public_bind = bind.index({ids(control)});
  m["target_t_pose_local_rotations"] =
      soma_world_to_local(tpose, target_parents_)
          .index({Ellipsis, Slice(0, 3), Slice(0, 3)});
  m["source_t_pose_local"] = soma_world_to_local(public_t, source_parents_);
  m["source_joint_orient"] =
      public_t.index({Ellipsis, Slice(0, 3), Slice(0, 3)});
  m["source_joint_orient_parent_t"] = m.at("source_joint_orient")
                                          .index({ids(source_parents_)})
                                          .transpose(-2, -1);
  m["source_bind_quaternions"] = soma_matrix_quaternion(
      public_bind.index({Ellipsis, Slice(0, 3), Slice(0, 3)}));
  std::vector<int64_t> starts, ends, parents, reverse, twist_ids, twist_parents,
      twist_axes;
  std::vector<float> twist_signs;
  std::vector<std::string> twist_names;
  auto axes = at::zeros({source_count_}, at::kLong),
       signs = at::ones({source_count_}, at::kFloat);
  std::map<std::string, std::pair<int, double>> assigned;
  for (auto &segment : required(definition, "segments").items) {
    auto sn = string(required(segment, "start_joint")),
         en = string(required(segment, "end_joint"));
    auto start = source.at(sn), end = source.at(en);
    auto pp = segment.find("parent_joint");
    starts.push_back(start);
    ends.push_back(end);
    parents.push_back(pp ? source.at(string(*pp)) : source_parents_.at(start));
    auto rev = segment.find("reverse");
    reverse.push_back(rev && rev->truth());
    int axis = 0;
    double sign = 1.;
    if (auto v = segment.find("source_axis")) {
      if (v->kind == Value::Kind::String) {
        auto at = std::string("xyz").find(v->text);
        if (at == std::string::npos || v->text.size() != 1)
          throw Error("ValueError", "Invalid source axis");
        axis = at;
      } else
        axis = number(*v);
    }
    if (auto v = segment.find("source_sign"))
      sign = number(*v);
    if (axis < 0 || axis > 2 || (sign != 1. && sign != -1.))
      throw Error("ValueError", "Invalid source twist channel");
    for (auto &n : {sn, en}) {
      auto pair = std::pair(axis, sign);
      if (assigned.contains(n) && assigned.at(n) != pair)
        throw Error("ValueError", "Conflicting source twist channels");
      assigned[n] = pair;
      axes[source.at(n)] = axis;
      signs[source.at(n)] = sign;
    }
    for (auto &v : required(segment, "twist_joints").items) {
      auto name = string(v);
      if (twistmap.contains(name))
        throw Error("ValueError", "Duplicate procedural output");
      twistmap[name] = twist_names.size();
      twist_names.push_back(name);
      auto id = target.at(name);
      twist_ids.push_back(id);
      twist_parents.push_back(target_parents_.at(id));
      twist_axes.push_back(axis);
      twist_signs.push_back(sign);
    }
  }
  m["source_twist_axis_ids"] = axes;
  m["source_twist_axis_signs"] = signs;
  m["twist_axis_ids"] = ids(twist_axes);
  m["twist_axis_signs"] =
      at::from_blob(twist_signs.data(), {int64_t(twist_signs.size())},
                    at::kFloat)
          .clone();
  m["twist_target_ids"] = ids(twist_ids);
  m["twist_parent_target_ids"] = ids(twist_parents);
  m["segment_start_source_ids"] = ids(starts);
  m["segment_end_source_ids"] = ids(ends);
  m["segment_parent_source_ids"] = ids(parents);
  m["segment_source_ids"] = at::arange(starts.size(), at::kLong);
  m["segment_reverse_mask"] = ids(reverse).to(at::kBool);
  m["segment_bind_align_quaternions"] =
      soma_bind_alignment(public_bind, ids(starts), ids(ends));
  auto virtual_joints = ends;
  virtual_joints.insert(virtual_joints.end(), starts.begin(), starts.end());
  virtual_joints.insert(virtual_joints.end(), parents.begin(), parents.end());
  m["aligned_virtual_joint_ids"] = ids(virtual_joints);
  m["aligned_virtual_segment_ids"] =
      at::cat({m.at("segment_source_ids"), m.at("segment_source_ids"),
               m.at("segment_source_ids")});
  auto make_matrix = [&](const char *key, bool translation) {
    auto &entries = required(
        required(required(definition, "parameter_matrices"), key), "entries");
    auto out =
        translation
            ? at::eye(target_count_, at::kFloat)
            : at::zeros({int64_t(twist_ids.size()), source_count_}, at::kFloat);
    std::set<int64_t> cleared;
    for (auto &v : entries.items) {
      auto row = string(required(v, "row")),
           column = string(required(v, "column"));
      auto r = translation ? target.at(row) : twistmap.at(row),
           c = translation ? target.at(column) : source.at(column);
      if (translation && cleared.insert(r).second)
        out[r] = 0.;
      out.index_put_({r, c}, number(required(v, "value")));
    }
    return out;
  };
  m["rotation_parameter_matrix"] = make_matrix("rotation", false);
  m["translation_parameter_matrix"] = make_matrix("translation", true);
  std::vector<at::Tensor> fractions;
  for (auto &segment : required(definition, "segments").items)
    for (auto &v : required(segment, "twist_joints").items)
      fractions.push_back(
          m.at("translation_parameter_matrix")
              .index({target.at(string(v)),
                      target.at(string(required(segment, "end_joint")))}));
  m["segment_fractions"] = fractions.empty()
                               ? at::empty({0}, at::kFloat)
                               : at::stack(fractions).to(at::kFloat);
  auto &extract = required(definition, "rotation_extraction");
  std::vector<std::string> per_joint;
  for (auto &name : twist_names) {
    if (extract.kind == Value::Kind::String)
      per_joint.push_back(string(extract));
    else {
      auto overrides = extract.find("per_procedural_joint");
      auto v = overrides ? overrides->find(name) : nullptr;
      per_joint.push_back(string(v ? *v : required(extract, "default")));
    }
  }
  std::vector<at::Tensor> matrices;
  for (auto mode :
       {"local_x_euler", "local_x_swing_twist", "aligned_x_swing_twist"})
    if (std::find(per_joint.begin(), per_joint.end(), mode) !=
        per_joint.end()) {
      modes_.push_back(mode);
      auto matrix = m.at("rotation_parameter_matrix").clone();
      for (size_t j = 0; j < per_joint.size(); ++j)
        if (per_joint[j] != mode)
          matrix[j] = 0.;
      matrices.push_back(matrix);
    }
  for (auto &mode : per_joint)
    if (std::find(modes_.begin(), modes_.end(), mode) == modes_.end())
      throw Error("ValueError", "Unknown procedural extraction mode");
  m["rotation_parameter_matrices_by_mode"] =
      matrices.empty()
          ? at::empty({0, int64_t(twist_ids.size()), source_count_}, at::kFloat)
          : at::stack(matrices);
  if (!twist_axes.empty() &&
      std::all_of(twist_axes.begin(), twist_axes.end(),
                  [&](auto x) { return x == twist_axes[0]; }))
    single_axis_ = twist_axes[0];
}
at::Tensor SomaProcedural::get(const std::string &name,
                               const at::Tensor &like) const {
  auto x = buffers_.at(name);
  return x.is_floating_point() ? x.to(like.options()) : x.to(like.device());
}
at::Tensor SomaProcedural::orient(at::Tensor r) const {
  return at::matmul(
      at::matmul(get("source_joint_orient_parent_t", r).unsqueeze(0), r),
      get("source_joint_orient", r).unsqueeze(0));
}
at::Tensor SomaProcedural::translations(at::Tensor world) const {
  bool single = world.dim() == 3;
  if (single)
    world = world.unsqueeze(0);
  auto out = world.clone();
  out.index_put_(
      {Ellipsis, Slice(0, 3), 3},
      at::matmul(get("translation_parameter_matrix", world).unsqueeze(0),
                 world.index({Ellipsis, Slice(0, 3), 3})));
  return single ? out[0] : out;
}
at::Tensor SomaProcedural::twist_angles(at::Tensor rotations,
                                        at::Tensor world) const {
  TORCH_CHECK(rotations.dim() == 4 && rotations.size(1) == source_count_ &&
                  rotations.size(2) == 3 && rotations.size(3) == 3,
              "Invalid procedural source rotations");
  auto batch = rotations.size(0);
  if (!world.defined() && std::find(modes_.begin(), modes_.end(),
                                    "aligned_x_swing_twist") != modes_.end()) {
    auto t = get("source_t_pose_local", rotations)
                 .index({Ellipsis, Slice(0, 3), 3})
                 .unsqueeze(0)
                 .expand({batch, -1, -1});
    world = soma_levelorder(se3(rotations, t), source_parents_);
  } else if (world.defined() && world.dim() == 3)
    world = world.unsqueeze(0);
  auto out = at::zeros({batch, buffers_.at("twist_target_ids").numel()},
                       rotations.options());
  auto axis = get("source_twist_axis_ids", rotations),
       sign = get("source_twist_axis_signs", rotations);
  auto matrices = get("rotation_parameter_matrices_by_mode", rotations);
  for (size_t i = 0; i < modes_.size(); ++i) {
    at::Tensor values;
    if (modes_[i] == "local_x_euler") {
      auto euler = soma_matrix_euler(rotations);
      auto channels = at::stack({at::atan2(rotations.index({Ellipsis, 2, 1}),
                                           rotations.index({Ellipsis, 1, 1})),
                                 euler.select(-1, 1), euler.select(-1, 2)},
                                -1);
      values =
          channels.gather(-1, axis.reshape({1, -1, 1}).expand({batch, -1, 1}))
              .squeeze(-1) *
          sign.unsqueeze(0);
    } else if (modes_[i] == "local_x_swing_twist")
      values = soma_quaternion_twist(soma_matrix_quaternion(rotations), axis) *
               sign.unsqueeze(0);
    else {
      auto joint_ids = get("aligned_virtual_joint_ids", rotations),
           segment_ids = get("aligned_virtual_segment_ids", rotations);
      auto current = soma_matrix_quaternion(
          world.index({Slice(), joint_ids, Slice(0, 3), Slice(0, 3)}));
      auto inv = soma_quaternion_conjugate(
          get("source_bind_quaternions", rotations).index({joint_ids}));
      auto align = get("segment_bind_align_quaternions", rotations)
                       .index({segment_ids})
                       .unsqueeze(0);
      auto q = soma_quaternion_normalize(soma_quaternion_multiply(
          soma_quaternion_multiply(current, inv.unsqueeze(0)), align));
      auto n = buffers_.at("segment_source_ids").numel();
      auto end = q.slice(1, 0, n), start = q.slice(1, n, 2 * n),
           parent = q.slice(1, 2 * n);
      auto zero = at::scalar_tensor(0, rotations.options().dtype(at::kLong));
      auto local = soma_quaternion_twist(
          soma_quaternion_normalize(
              soma_quaternion_multiply(soma_quaternion_conjugate(start), end)),
          zero);
      auto inherited = soma_quaternion_twist(
          soma_quaternion_normalize(soma_quaternion_multiply(
              soma_quaternion_conjugate(parent), start)),
          zero);
      values = at::zeros({batch, source_count_}, rotations.options());
      values.index_put_({Slice(), get("segment_end_source_ids", rotations)},
                        local);
      auto mask = get("segment_reverse_mask", rotations);
      if (mask.any().item<bool>())
        values.index_put_(
            {Slice(), get("segment_start_source_ids", rotations).index({mask})},
            inherited.index({Slice(), mask}));
    }
    out = out + at::matmul(values, matrices[i].t());
  }
  return out;
}
at::Tensor SomaProcedural::twist_rotations(at::Tensor r,
                                           at::Tensor world) const {
  auto angles = twist_angles(r, world);
  if (single_axis_ >= 0)
    return soma_axis_rotation(angles, single_axis_, get("twist_axis_signs", r));
  auto vectors =
      at::zeros({angles.size(0), angles.size(1), 3}, angles.options());
  auto signed_angles = angles * get("twist_axis_signs", r).unsqueeze(0);
  vectors.scatter_(-1,
                   get("twist_axis_ids", r)
                       .reshape({1, -1, 1})
                       .expand({angles.size(0), -1, 1}),
                   signed_angles.unsqueeze(-1));
  return soma_rodrigues(vectors.reshape({-1, 3}))
      .reshape({angles.size(0), angles.size(1), 3, 3});
}
at::Tensor SomaProcedural::expand(at::Tensor r, at::Tensor world,
                                  at::Tensor base, at::Tensor t) const {
  if (world.dim() == 3)
    world = world.unsqueeze(0);
  auto batch = world.size(0);
  if (t.dim() == 2)
    t = t.unsqueeze(0);
  t = t.to(world.options()).expand({batch, -1, -1});
  if (!base.defined())
    base = get("target_t_pose_local_rotations", world);
  if (base.dim() == 3)
    base = base.unsqueeze(0);
  base = base.to(world.options()).expand({batch, -1, -1, -1});
  auto out = at::eye(4, world.options())
                 .reshape({1, 1, 4, 4})
                 .expand({batch, target_count_, 4, 4})
                 .clone();
  auto controls = get("control_target_ids", world);
  out.index_put_({Slice(), controls},
                 world.index({Slice(), get("control_source_ids", world)}));
  auto assigned = at::zeros({target_count_}, world.options().dtype(at::kBool));
  assigned.index_put_({controls}, true);
  auto twist = get("twist_target_ids", world);
  if (twist.numel()) {
    auto local =
        se3(at::matmul(base.index({Slice(), twist}), twist_rotations(r, world)),
            t.index({Slice(), twist}));
    out.index_put_(
        {Slice(), twist},
        at::matmul(out.index({Slice(), get("twist_parent_target_ids", world)}),
                   local));
    assigned.index_put_({twist}, true);
  }
  if ((~assigned).any().item<bool>()) {
    auto local = se3(base, t);
    for (int64_t j = 0; j < target_count_; ++j)
      if (!assigned[j].item<bool>()) {
        out.select(1, j).copy_(at::matmul(out.select(1, target_parents_.at(j)),
                                          local.select(1, j)));
        assigned[j] = true;
      }
  }
  return out;
}
} // namespace umr
