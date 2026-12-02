#include "umr/local_regions.hpp"
#include "umr/config.hpp"
#include "umr/numerics.hpp"
#include <cmath>
#include <cstring>
#include <memory>
namespace umr {
LocalRegions load_local_regions(const std::filesystem::path &path) {
  auto arrays = load_cache(path);
  auto field = [&](const char *name) -> const Array & {
    for (auto &[key, value] : arrays)
      if (key == name)
        return value;
    throw Error("KeyError", name);
  };
  LocalRegions out;
  auto integers = [&](const char *key, std::vector<int> &v) {
    auto a = array_tensor(field(key)).to(at::kInt).contiguous();
    if (a.dim() != 1)
      throw Error("ValueError", "Region vector must be one dimensional");
    v.assign(a.data_ptr<int>(), a.data_ptr<int>() + a.numel());
  };
  integers("source_part_ids", out.parts);
  integers("geom_ordinal", out.ordinals);
  auto mask = array_tensor(field("constrained")).to(at::kBool).contiguous();
  if (mask.dim() != 1)
    throw Error("ValueError", "Region mask must be one dimensional");
  for (int64_t i = 0; i < mask.numel(); ++i)
    out.constrained.push_back(mask.data_ptr<bool>()[i]);
  auto vectors = [&](const char *key, std::vector<Vec3> &v) {
    auto a = array_tensor(field(key)).to(at::kDouble).contiguous();
    if (a.dim() != 2 || a.size(1) != 3)
      throw Error("ValueError", "Region positions must be Nx3");
    v.resize(a.size(0));
    std::memcpy(v.data(), a.data_ptr<double>(), v.size() * sizeof(Vec3));
  };
  vectors("robot_points", out.points);
  vectors("local_pos", out.positions);
  vectors("local_normals", out.normals);
  const auto &names = field("body_names");
  if (names.dtype[1] != 'U' || names.shape.size() != 1)
    throw Error("ValueError", "Region body names must be a Unicode vector");
  for (size_t i = 0; i < names.shape[0]; ++i) {
    std::string name;
    for (size_t j = 0; j < names.itemsize; j += 4) {
      uint32_t c;
      std::memcpy(&c, names.data + i * names.strides[0] + j, 4);
      if (names.dtype[0] == '>')
        c = __builtin_bswap32(c);
      if (c == 0)
        break;
      if (c < 128)
        name += char(c);
      else if (c < 2048) {
        name += char(192 | (c >> 6));
        name += char(128 | (c & 63));
      } else if (c < 65536) {
        name += char(224 | (c >> 12));
        name += char(128 | ((c >> 6) & 63));
        name += char(128 | (c & 63));
      } else {
        name += char(240 | (c >> 18));
        name += char(128 | ((c >> 12) & 63));
        name += char(128 | ((c >> 6) & 63));
        name += char(128 | (c & 63));
      }
    }
    out.bodies.push_back(name);
  }
  auto n = out.parts.size();
  if (out.ordinals.size() != n || out.constrained.size() != n ||
      out.points.size() != n || out.positions.size() != n ||
      out.normals.size() != n || out.bodies.size() != n)
    throw Error("ValueError", "Inconsistent region array shapes");
  return out;
}
Value calibrate_region_labels(std::vector<int> &parts, const LocalRegions &r) {
  if (parts.size() != r.parts.size())
    throw Error("AssertionError", "Source label shape mismatch");
  auto changed = Value::array();
  for (size_t i = 0; i < parts.size(); ++i)
    if (parts[i] != r.parts[i])
      changed.items.push_back(Value::integer(std::to_string(i)));
  if (changed.items.size() > 10)
    throw Error("ValueError", "Unexpected template/segmentation change; not a "
                              "boundary precision issue");
  parts = r.parts;
  auto audit = Value::object();
  audit.set("calibrated_source_labels", Value::logical(true));
  audit.set("count", Value::integer(std::to_string(changed.items.size())));
  audit.set("boundary_points_restored", changed);
  return audit;
}
RegionBindingAudit apply_local_regions(const mjModel *m, const Value &config,
                                       const std::string &source,
                                       SlotTemplate &slots,
                                       const LocalRegions &r) {
  if (slots.geom_ids.size() != r.parts.size())
    throw Error("AssertionError", "Region slot count mismatch");
  std::unique_ptr<mjData, decltype(&mj_deleteData)> data(mj_makeData(m),
                                                         mj_deleteData);
  auto *d = data.get();
  auto robot = robot_config(config);
  auto *p = robot.find("sample_pose");
  std::string pose = source == "soma" ? "tpose" : p ? p->text : "tpose";
  auto *values = robot.find(pose + "_qpos");
  if ((!values || values->kind == Value::Kind::Null) && pose != "default" &&
      pose != "none" && pose != "raw" && pose != "off")
    values = robot.find("tpose_qpos");
  // The production local-region audit applies only the explicit joint pose;
  // unlike the normal binding step it deliberately does not apply mimic_qpos.
  if (values && values->kind != Value::Kind::Null)
    for (auto &[key, value] : values->entries) {
      int j = mj_name2id(m, mjOBJ_JOINT, key.c_str());
      if (j >= 0)
        d->qpos[m->jnt_qposadr[j]] =
            value.kind == Value::Kind::Float  ? value.real
            : value.kind == Value::Kind::Bool ? value.boolean
                                              : std::stod(value.text);
    }
  mj_forward(m, d);
  for (size_t i = 0; i < r.parts.size(); ++i)
    if (r.constrained[i]) {
      int body = mj_name2id(m, mjOBJ_BODY, r.bodies[i].c_str());
      if (body < 0)
        throw Error("KeyError", "Invalid region body: " + r.bodies[i]);
      std::vector<int> geoms;
      for (int g = 0; g < m->ngeom; ++g)
        if (m->geom_bodyid[g] == body)
          geoms.push_back(g);
      int ordinal = r.ordinals[i];
      if (ordinal < 0)
        ordinal += geoms.size();
      if (ordinal < 0 || size_t(ordinal) >= geoms.size())
        throw Error("IndexError", "Region geom ordinal out of range");
      slots.geom_ids[i] = geoms[ordinal];
      int torso = mj_name2id(m, mjOBJ_BODY, "torso_link");
      if (torso < 0)
        throw Error("KeyError", "Invalid name 'torso_link'");
      for (int k = 0; k < 3; ++k)
        slots.root_points.at(i)[k] = r.points[i][k] - d->xpos[torso * 3 + k];
      for (int k = 0; k < 3; ++k) {
        slots.positions[i][k] = r.positions[i][k];
        slots.normals[i][k] = r.normals[i][k];
      }
    }
  RegionBindingAudit audit;
  audit.qpos.assign(d->qpos, d->qpos + m->nq);
  audit.maximum_error = 0;
  bool any = false;
  for (size_t i = 0; i < r.parts.size(); ++i) {
    int g = slots.geom_ids[i];
    Vec3 local{slots.positions[i][0], slots.positions[i][1],
               slots.positions[i][2]};
    auto p =
        matmul({d->geom_xmat + g * 9, 3, 3, 3, 1}, {local.data(), 3, 1, 1, 1});
    Vec3 world, delta;
    for (int k = 0; k < 3; ++k) {
      world[k] = p[k] + d->geom_xpos[g * 3 + k];
      delta[k] = world[k] - r.points[i][k];
    }
    audit.world.push_back(world);
    if (r.constrained[i]) {
      any = true;
      double error = row_norm3(delta.data());
      if (std::isnan(error) || error > audit.maximum_error)
        audit.maximum_error = error;
    }
  }
  if (!any)
    throw Error(
        "ValueError",
        "zero-size array to reduction operation maximum which has no identity");
  if (!(audit.maximum_error < 1e-6))
    throw Error("AssertionError", "Region projection error exceeds tolerance");
  return audit;
}
} // namespace umr
