#include "umr/region_prepare.hpp"
#include "umr/arguments.hpp"
#include "umr/numerics.hpp"
#include "umr/pickle.hpp"
#include "umr/proximity.hpp"
#include "umr/robot_mesh.hpp"
#include "umr/robot_xml.hpp"
#include "umr/source_setup.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
namespace umr {
namespace {
Value read_json(const std::filesystem::path &p) {
  std::ifstream f(p);
  if (!f)
    throw Error("FileNotFoundError", p.string());
  return parse_json(std::string(std::istreambuf_iterator<char>(f), {}));
}
template <class T>
Array arr(const std::vector<T> &v, const char *d, std::vector<size_t> s) {
  std::vector<std::byte> b(v.size() * sizeof(T));
  std::memcpy(b.data(), v.data(), b.size());
  return make_array(d, s, false, std::move(b));
}
double pairwise(const double *a, size_t n) {
  if (n < 8) {
    double r = -0.;
    for (size_t i = 0; i < n; ++i)
      r += a[i];
    return r;
  }
  if (n <= 128) {
    double r[8];
    std::copy(a, a + 8, r);
    size_t i = 8;
    for (; i < n - n % 8; i += 8)
      for (int j = 0; j < 8; ++j)
        r[j] += a[i + j];
    double s =
        ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i)
      s += a[i];
    return s;
  }
  size_t h = n / 2;
  h -= h % 8;
  return pairwise(a, h) + pairwise(a + h, n - h);
}
const Value &field(const Value &v, const char *k) {
  auto p = v.find(k);
  if (!p)
    throw Error("KeyError", k);
  return *p;
}
Vec3 vector_value(const Value &v) {
  Vec3 out;
  for (int k = 0; k < 3; ++k) {
    const auto &x = v.items.at(k);
    out[k] = x.kind == Value::Kind::Float ? x.real : std::stod(x.text);
  }
  return out;
}
} // namespace
Value parse_region_prepare_arguments(const std::vector<std::string> &cli,
                                     const std::filesystem::path &root) {
  Value schema = Value::object(), flags = Value::array();
  for (auto key : {"mapping", "mapping-report", "slots", "profile", "out"}) {
    Value s = Value::object(), f = Value::array();
    f.items.push_back(Value::string(std::string("--") + key));
    s.set("flags", f);
    s.set("dest", Value::string(key));
    s.set("default",
          std::string(key) == "profile"
              ? Value::string(
                    (root / "robot_configs/local_regions/piplus_40v_0908.json")
                        .string())
              : Value{});
    s.set("action", Value::string("store"));
    s.set("type", Value::string("str"));
    s.set("choices", Value{});
    s.set("required", Value::logical(std::string(key) != "profile"));
    flags.items.push_back(s);
  }
  schema.set("flags", flags);
  auto args = parse_schema_arguments(cli, schema);
  for (auto key : {"mapping", "mapping-report", "slots", "out"})
    if (!field(args, key).truth())
      throw Error("ArgumentError", std::string("required: --") + key);
  return args;
}
void prepare_regions(const Value &args) {
  namespace fs = std::filesystem;
  auto out = fs::weakly_canonical(fs::absolute(field(args, "out").text));
  if (fs::exists(out))
    throw Error("FileExistsError", out.string());
  fs::create_directories(out);
  std::map<std::string, Array> z;
  for (auto &[k, v] :
       load_cache_fields(field(args, "mapping").text,
                         {"robot_points", "robot_geom_ids", "source_part_ids",
                          "robot_xml", "robot_qpos"}))
    z.emplace(k, v);
  auto point_tensor =
      array_tensor(z.at("robot_points")).to(at::kDouble).contiguous();
  if (point_tensor.dim() == 0 || point_tensor.size(0) != 4096)
    throw Error("ValueError",
                "This calibrated profile expects 4096 source slots");
  if (point_tensor.dim() != 2 || point_tensor.size(1) != 3)
    throw Error("ValueError", "robot_points must have shape (4096, 3)");
  size_t n = point_tensor.size(0);
  std::vector<Vec3> points(n), normals(n), local(n), localn(n);
  std::memcpy(points.data(), point_tensor.data_ptr<double>(), n * sizeof(Vec3));
  auto gids_t = array_tensor(z.at("robot_geom_ids")).to(at::kInt).contiguous(),
       parts = array_tensor(z.at("source_part_ids")).to(at::kInt).contiguous();
  if (gids_t.dim() != 1 || gids_t.numel() != int64_t(n))
    throw Error("IndexError",
                "Mapping geometry indices must match source slot count");
  if (parts.dim() != 1 || parts.numel() != int64_t(n))
    throw Error("ValueError",
                "Source part labels must match source slot count");
  std::vector<int> gids(gids_t.data_ptr<int>(), gids_t.data_ptr<int>() + n);
  std::vector<uint8_t> constrained(n);
  char error[2048];
  std::unique_ptr<mjModel, decltype(&mj_deleteModel)> m(
      mj_loadXML(unicode_scalar_text(z.at("robot_xml")).c_str(), nullptr, error,
                 sizeof(error)),
      mj_deleteModel);
  if (!m)
    throw Error("ValueError", error);
  std::unique_ptr<mjData, decltype(&mj_deleteData)> d(mj_makeData(m.get()),
                                                      mj_deleteData);
  auto q = array_tensor(z.at("robot_qpos")).to(at::kDouble).contiguous();
  if (q.numel() != m->nq)
    throw Error("ValueError", "robot_qpos shape mismatch");
  std::copy(q.data_ptr<double>(), q.data_ptr<double>() + m->nq, d->qpos);
  mj_forward(m.get(), d.get());
  struct Mesh {
    int geom;
    std::vector<Vec3> v;
    std::vector<Face> f;
  };
  std::vector<Mesh> cache;
  for (int g = 0; g < m->ngeom; ++g)
    if (m->geom_group[g] == 1) {
      auto mesh = geom_local_mesh(m.get(), g);
      std::vector<Vec3> v;
      for (auto p : mesh.vertices)
        v.push_back({p[0], p[1], p[2]});
      auto world =
          matmul({reinterpret_cast<double *>(v.data()), v.size(), 3, 3, 1},
                 {d->geom_xmat + g * 9, 3, 3, 1, 3});
      for (size_t i = 0; i < v.size(); ++i)
        for (int k = 0; k < 3; ++k)
          v[i][k] = world[i * 3 + k] + d->geom_xpos[g * 3 + k];
      cache.push_back({g, std::move(v), std::move(mesh.faces)});
    }
  auto md = read_json(field(args, "mapping-report").text),
       profile = read_json(field(args, "profile").text),
       audit = Value::object();
  for (auto &[name, group] : field(md, "groups").entries) {
    bool allowed = false;
    for (auto suffix : {"Arm", "Hand", "UpLeg", "Leg", "Foot"})
      allowed |= name.ends_with(suffix);
    if (!allowed)
      continue;
    auto &reg = field(field(profile, "regions"), name.c_str());
    auto &bounds = field(reg, "target_region_bounds");
    auto lo = vector_value(bounds.items.at(0)),
         hi = vector_value(bounds.items.at(1));
    auto &bodies = field(reg, "allowed_bodies");
    ClippedMesh region;
    for (auto &mesh : cache) {
      const char *body =
          mj_id2name(m.get(), mjOBJ_BODY, m->geom_bodyid[mesh.geom]);
      bool match = false;
      for (auto &b : bodies.items)
        match |= b.text == (body ? body : "");
      if (!match)
        continue;
      auto clip = clip_region_mesh(mesh.v, mesh.f, mesh.geom, lo, hi);
      int offset = region.vertices.size();
      region.vertices.insert(region.vertices.end(), clip.vertices.begin(),
                             clip.vertices.end());
      for (auto f : clip.faces) {
        for (auto &i : f)
          i += offset;
        region.faces.push_back(f);
      }
      region.geoms.insert(region.geoms.end(), clip.geoms.begin(),
                          clip.geoms.end());
    }
    if (region.faces.empty())
      throw Error("ValueError", "No target surface for " + name +
                                    "; check robot assets and T-pose");
    int part = std::stoi(field(group, "part_id").text);
    std::vector<size_t> mask;
    std::vector<Vec3> old;
    for (size_t i = 0; i < n; ++i)
      if (parts.data_ptr<int>()[i] == part) {
        mask.push_back(i);
        old.push_back(points[i]);
      }
    if (old.empty())
      throw Error("ValueError", "No source slots for " + name +
                                    "; check calibrated source template");
    Vec3 rlo = region.vertices[0], rhi = rlo, olo = old[0], ohi = olo;
    for (auto &p : region.vertices)
      for (int k = 0; k < 3; ++k) {
        rlo[k] = std::min(rlo[k], p[k]);
        rhi[k] = std::max(rhi[k], p[k]);
      }
    for (auto &p : old)
      for (int k = 0; k < 3; ++k) {
        olo[k] = std::min(olo[k], p[k]);
        ohi[k] = std::max(ohi[k], p[k]);
      }
    auto query = old;
    for (auto &p : query)
      for (int k = 0; k < 3; ++k) {
        double t = (p[k] - olo[k]) / std::max(ohi[k] - olo[k], 1e-8);
        p[k] = rlo[k] + t * (rhi[k] - rlo[k]);
      }
    auto projection = project_surface(region.vertices, region.faces, query);
    std::vector<double> adjustment;
    for (size_t j = 0; j < mask.size(); ++j) {
      size_t i = mask[j];
      points[i] = projection.points[j];
      gids[i] = region.geoms[projection.faces[j]];
      normals[i] = projection.normals[projection.faces[j]];
      constrained[i] = 1;
      Vec3 delta;
      for (int k = 0; k < 3; ++k) {
        if (!(points[i][k] >= lo[k] - 1e-6 && points[i][k] <= hi[k] + 1e-6))
          throw Error("AssertionError", "Projected point outside region");
        delta[k] = points[i][k] - old[j][k];
      }
      adjustment.push_back(row_norm3(delta.data()));
    }
    Value a = Value::object();
    a.set("slots", Value::integer(std::to_string(mask.size())));
    a.set("allowed_bodies", bodies);
    a.set("bounds", bounds);
    a.set("mean_adjustment_mm",
          Value::floating(pairwise(adjustment.data(), adjustment.size()) /
                          adjustment.size() * 1000));
    a.set("max_projection_mm",
          Value::floating(*std::max_element(projection.distances.begin(),
                                            projection.distances.end()) *
                          1000));
    audit.set(name, a);
  }
  std::vector<std::string> names;
  std::vector<int64_t> ordinals;
  for (size_t i = 0; i < n; ++i) {
    int g = gids[i];
    if (g < -m->ngeom || g >= m->ngeom)
      throw Error("IndexError", "geometry index out of bounds");
    if (g < 0)
      throw Error("ValueError", std::to_string(g) + " is not in list");
    Vec3 delta;
    for (int k = 0; k < 3; ++k)
      delta[k] = points[i][k] - d->geom_xpos[g * 3 + k];
    auto pos = matmul({delta.data(), 1, 3, 3, 1},
                      {d->geom_xmat + g * 9, 3, 3, 3, 1}),
         normal = matmul({normals[i].data(), 1, 3, 3, 1},
                         {d->geom_xmat + g * 9, 3, 3, 3, 1});
    std::copy(pos.begin(), pos.end(), local[i].begin());
    std::copy(normal.begin(), normal.end(), localn[i].begin());
    int b = m->geom_bodyid[g], ordinal = 0;
    for (int j = 0; j < g; ++j)
      if (m->geom_bodyid[j] == b)
        ++ordinal;
    auto name = mj_id2name(m.get(), mjOBJ_BODY, b);
    names.emplace_back(name ? name : "");
    ordinals.push_back(ordinal);
  }
  save_result_npz(out / "regions.npz",
                  {{"robot_points", arr(points, "<f8", {n, 3})},
                   {"local_pos", arr(local, "<f8", {n, 3})},
                   {"local_normals", arr(localn, "<f8", {n, 3})},
                   {"body_names", unicode_strings(names)},
                   {"geom_ordinal", arr(ordinals, "<i8", {n})},
                   {"constrained", arr(constrained, "|b1", {n})},
                   {"source_part_ids", z.at("source_part_ids")}},
                  true);
  std::map<std::string, Array> orig;
  for (auto &[k, v] : load_cache_fields(
           field(args, "slots").text,
           {"reconstructed_slots", "names", "center_modes", "slot_index"}))
    orig.emplace(k, v);
  auto pairs = array_tensor(orig.at("reconstructed_slots")).clone();
  int torso = mj_name2id(m.get(), mjOBJ_BODY, "torso_link");
  if (torso < 0)
    throw Error("KeyError", "torso_link");
  auto target =
      at::empty({int64_t(n), 3}, at::TensorOptions().dtype(at::kDouble));
  for (size_t i = 0; i < n; ++i)
    for (int k = 0; k < 3; ++k) {
      int axis = (k + 1) % 3;
      target.data_ptr<double>()[i * 3 + k] =
          points[i][axis] - d->xpos[torso * 3 + axis];
    }
  pairs.select(0, 1).copy_(target);
  auto pa = tensor_array(pairs);
  save_result_npz(
      out / "constrained_slots.npz",
      {{"names", orig.at("names")},
       {"center_modes", orig.at("center_modes")},
       {"reconstructed_slots", pa},
       {"target_points", pa},
       {"slot_index", orig.at("slot_index")},
       {"mapping_method",
        unicode_scalar(
            "learned4096_then_region_extent_and_clipped_surface_projection")}},
      true);
  Value report = Value::object();
  report.set(
      "method",
      Value::string("custom inference-time domain restriction; official source "
                    "labels, slots and quotas unchanged; region-wise affine "
                    "placement preserves learned intra-region ordering"));
  report.set("regions", audit);
  Value unrestricted = Value::array();
  for (auto s : {"head", "hips", "torso", "leftShoulder", "rightShoulder"})
    unrestricted.items.push_back(Value::string(s));
  report.set("unrestricted", unrestricted);
  std::ofstream audit_file(out / "region_audit.json");
  audit_file << report.json();
  audit_file.close();
  if (!audit_file)
    throw Error("OSError", "Could not write region_audit.json");
  std::cout << "PREPARED "
            << std::count(constrained.begin(), constrained.end(), 1) << " of "
            << n << '\n';
}

Value parse_region_capture_arguments(const std::vector<std::string> &cli) {
  Value schema = Value::object(), flags = Value::array();
  for (auto key : {"config", "slots", "out"}) {
    Value spec = Value::object(), names = Value::array();
    names.items.push_back(Value::string(std::string("--") + key));
    spec.set("flags", names);
    spec.set("dest", Value::string(key));
    spec.set("default", Value{});
    spec.set("action", Value::string("store"));
    spec.set("type", Value::string("str"));
    spec.set("choices", Value{});
    spec.set("required", Value::logical(true));
    flags.items.push_back(spec);
  }
  schema.set("flags", flags);
  return parse_schema_arguments(cli, schema);
}
void capture_regions(Value args, const std::filesystem::path &root,
                     const std::filesystem::path &destination) {
  namespace fs = std::filesystem;
  auto out = fs::weakly_canonical(fs::absolute(destination));
  if (fs::exists(out))
    throw Error("FileExistsError", out.string());
  fs::create_directories(out);
  auto config_path =
      fs::weakly_canonical(fs::absolute(field(args, "config").text));
  auto slots_path =
      fs::weakly_canonical(fs::absolute(field(args, "slots").text));
  args = parse_retarget_arguments(
      {"--config", config_path.string(), "--slots", slots_path.string()}, root);
  args.set("native_full_source", Value::logical(true));
  auto setup = prepare_smpl_source(args, root);
  auto xml = prepare_robot_xml(args, root);
  char error[2048];
  std::unique_ptr<mjModel, decltype(&mj_deleteModel)> m(
      mj_loadXML(xml.c_str(), nullptr, error, sizeof(error)), mj_deleteModel);
  if (!m)
    throw Error("ValueError", error);
  auto &config = field(args, "config_data");
  auto slots = bind_robot_slots(
      m.get(), config, setup.robot_slots.points, setup.model_type,
      std::stoi(field(args, "bind_nearest_vertex_k").text),
      field(args, "project_robot_slots").truth());
  auto q = robot_sample_qpos(m.get(), config, setup.model_type);
  std::unique_ptr<mjData, decltype(&mj_deleteData)> d(mj_makeData(m.get()),
                                                      mj_deleteData);
  std::copy(q.begin(), q.end(), d->qpos);
  mj_forward(m.get(), d.get());
  std::vector<Vec3> points;
  std::vector<int> body_ids;
  std::vector<std::string> body_names;
  for (size_t i = 0; i < slots.geom_ids.size(); ++i) {
    int g = slots.geom_ids[i];
    Vec3 local = {slots.positions[i][0], slots.positions[i][1],
                  slots.positions[i][2]};
    auto p =
        matmul({d->geom_xmat + g * 9, 3, 3, 3, 1}, {local.data(), 3, 1, 1, 1});
    points.push_back({p[0] + d->geom_xpos[g * 3],
                      p[1] + d->geom_xpos[g * 3 + 1],
                      p[2] + d->geom_xpos[g * 3 + 2]});
    body_ids.push_back(m->geom_bodyid[g]);
    auto name = mj_id2name(m.get(), mjOBJ_BODY, m->geom_bodyid[g]);
    body_names.emplace_back(name ? name : "");
  }
  auto source =
      source_surface(setup.template_vertices, setup.faces, setup.binding);
  std::vector<uint8_t> selected(points.size());
  for (int i : setup.selected)
    selected.at(i) = 1;
  size_t n = points.size();
  save_result_npz(
      out / "mapping.npz",
      {{"source_points", arr(source.points, "<f4", {n, 3})},
       {"source_joints",
        arr(setup.template_joints, "<f4", {setup.template_joints.size(), 3})},
       {"source_joint_names", setup.joint_names.empty()
                                  ? object_none_scalar()
                                  : unicode_strings(setup.joint_names)},
       {"source_vertices", arr(setup.template_vertices, "<f4",
                               {setup.template_vertices.size(), 3})},
       {"source_faces", arr(setup.faces, "<i4", {setup.faces.size(), 3})},
       {"source_part_ids", arr(setup.parts, "<i4", {n})},
       {"source_binding_face_ids", arr(setup.binding.face_ids, "<i4", {n})},
       {"source_binding_bary", arr(setup.binding.bary, "<f4", {n, 3})},
       {"robot_points", arr(points, "<f8", {n, 3})},
       {"robot_geom_ids", arr(slots.geom_ids, "<i4", {n})},
       {"robot_body_ids", arr(body_ids, "<i4", {n})},
       {"robot_body_names", unicode_strings(body_names)},
       {"robot_qpos", arr(q, "<f8", {q.size()})},
       {"robot_xml", unicode_scalar(field(args, "robot_xml").text)},
       {"selected", arr(selected, "|b1", {n})},
       {"source_scale",
        arr(std::vector<double>{setup.options.scale}, "<f8", {})}},
      true);
  BodySegments segments;
  segments.configure(config);
  Value groups = Value::object();
  for (auto &part : segments.segments()) {
    size_t count = 0, chosen = 0;
    std::map<std::string, size_t> targets;
    for (size_t i = 0; i < n; ++i)
      if (setup.parts[i] == part.id) {
        ++count;
        chosen += selected[i];
        ++targets[body_names[i]];
      }
    Value group = Value::object(), target = Value::object();
    for (auto &[body, num] : targets)
      target.set(body, Value::integer(std::to_string(num)));
    group.set("part_id", Value::integer(std::to_string(part.id)));
    group.set("slots", Value::integer(std::to_string(count)));
    group.set("selected_slots", Value::integer(std::to_string(chosen)));
    group.set("target_bodies", target);
    groups.set(part.name, group);
  }
  Value report = Value::object();
  report.set("total_slots", Value::integer(std::to_string(n)));
  report.set("selected_slots",
             Value::integer(std::to_string(setup.selected.size())));
  report.set("groups", groups);
  report.set("source_segmentation",
             Value::string("official SMPLX-SOMA correspondence"));
  Value joint_labels;
  if (!setup.joint_names.empty()) {
    joint_labels = Value::array();
    for (auto &name : setup.joint_names)
      joint_labels.items.push_back(Value::string(name));
  }
  report.set("source_joint_names", joint_labels);
  std::ofstream output(out / "mapping.json");
  output << report.json();
  output.close();
  if (!output)
    throw Error("OSError", "Could not write mapping.json");
  std::cout << "CAPTURED " << n << " " << setup.selected.size() << '\n';
}
} // namespace umr
