#include "umr/object_source.hpp"
#include "umr/config.hpp"
#include "umr/kdtree.hpp"
#include "umr/numerics.hpp"
#include "umr/object_motion.hpp"
#include "umr/object_surface.hpp"
#include "umr/smplx.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <set>
extern "C" {
void cblas_sgemm64_(int, int, int, int64_t, int64_t, int64_t, float,
                    const float *, int64_t, const float *, int64_t, float,
                    float *, int64_t);
void cblas_sgemv64_(int, int, int64_t, int64_t, float, const float *, int64_t,
                    const float *, int64_t, float, float *, int64_t);
}
namespace umr {
namespace {
std::string text(const Value &v, const char *k, std::string d = {}) {
  auto p = v.find(k);
  return p ? p->text : d;
}
double number(const Value &v, const char *k, double d = 0) {
  auto p = v.find(k);
  if (!p)
    return d;
  if (p->kind == Value::Kind::Float)
    return p->real;
  if (p->kind == Value::Kind::Bool)
    return p->boolean;
  return std::stod(p->text);
}
bool boolean(const Value &v, const char *k, bool d) {
  auto p = v.find(k);
  if (!p || p->kind == Value::Kind::Null)
    return d;
  if (p->kind != Value::Kind::String)
    return p->truth();
  auto s = p->text;
  auto first = s.find_first_not_of(" \t\r\n"),
       last = s.find_last_not_of(" \t\r\n");
  s = first == std::string::npos ? "" : s.substr(first, last - first + 1);
  for (char &c : s)
    c = std::tolower(static_cast<unsigned char>(c));
  return !s.empty() && s != "false" && s != "0" && s != "off" && s != "no";
}
std::filesystem::path prop_path(const std::filesystem::path &p) {
  auto prop = p.parent_path() / ("prop_" + p.stem().string() + ".csv");
  if (std::filesystem::exists(prop))
    return prop;
  std::vector<std::filesystem::path> paths;
  for (auto &e : std::filesystem::directory_iterator(p.parent_path()))
    if (e.path().filename().string().starts_with("prop_") &&
        e.path().extension() == ".csv")
      paths.push_back(e.path());
  std::sort(paths.begin(), paths.end());
  if (paths.size() == 1)
    return paths[0];
  if (paths.empty())
    throw Error("FileNotFoundError",
                "No prop_*.csv found next to " + p.string());
  std::string names;
  for (size_t i = 0; i < std::min<size_t>(paths.size(), 8); ++i) {
    if (i)
      names += ", ";
    names += paths[i].filename().string();
  }
  throw Error("ValueError", "Multiple prop_*.csv files found next to " +
                                p.string() + ": " + names);
}
at::Tensor world(at::Tensor local, const float *r, const float *p) {
  auto out = at::empty_like(local);
  auto n = local.size(0);
  if (n == 1)
    cblas_sgemv64_(101, 111, 3, 3, 1, r, 3, local.data_ptr<float>(), 1, 0,
                   out.data_ptr<float>(), 1);
  else if (n)
    cblas_sgemm64_(101, 111, 112, n, 3, 3, 1, local.data_ptr<float>(), 3, r, 3,
                   0, out.data_ptr<float>(), 3);
  for (int64_t i = 0; i < n * 3; ++i)
    out.data_ptr<float>()[i] += p[i % 3];
  return out;
}
} // namespace
std::optional<ObjectSource>
load_object_source(Value &args, const std::filesystem::path &root,
                   const std::vector<int32_t> &frames,
                   const std::vector<std::array<float, 3>> &source,
                   size_t slots, double scale) {
  bool contact = number(args, "object_contact_map_cost") > 0,
       collision = boolean(args, "robot_object_hard_constraint", false) ||
                   number(args, "robot_object_penetration_soft_cost") > 0;
  if (!contact && !collision)
    return {};
  auto disable = [&]() {
    args.set("object_contact_map_cost", Value::floating(0));
    args.set("robot_object_hard_constraint", Value::logical(false));
    args.set("robot_object_penetration_soft_cost", Value::floating(0));
  };
  auto &config = *args.find("config_data");
  auto hsi = config_section(config, "hsi_hoi");
  struct Candidate {
    std::string name;
    std::filesystem::path mesh, prop;
  };
  std::vector<Candidate> candidates;
  auto configured = hsi.find("source_objects");
  if (configured && configured->truth()) {
    if (configured->kind != Value::Kind::Array)
      throw Error("ValueError", "hsi_hoi.source_objects must be a list");
    for (auto &item : configured->items) {
      if (item.kind != Value::Kind::Object)
        throw Error("ValueError",
                    "Each hsi_hoi.source_objects entry must be an object");
      auto path = [&](const char *k) {
        auto p = item.find(k);
        return p && p->truth() ? resolve_path(p->text, config, root)
                               : std::filesystem::path{};
      };
      auto xml = path("xml"), obj = path("obj"), prop = path("prop");
      if (collision && !std::filesystem::is_regular_file(xml))
        throw Error("FileNotFoundError",
                    "Preprocessed object XML is required by robot-object "
                    "penetration constraints: " +
                        (xml.empty() ? "None" : xml.string()));
      auto mesh = std::filesystem::is_regular_file(xml) ? xml : obj;
      if (!std::filesystem::is_regular_file(mesh))
        throw Error("FileNotFoundError",
                    "Configured object mesh is missing for " +
                        text(item, "name", "<unnamed>") +
                        ": xml=" + (xml.empty() ? "None" : xml.string()) +
                        " obj=" + (obj.empty() ? "None" : obj.string()));
      if (!std::filesystem::is_regular_file(prop))
        throw Error("FileNotFoundError",
                    "Configured object trajectory is missing for " +
                        text(item, "name", "<unnamed>") + ": " +
                        (prop.empty() ? "None" : prop.string()));
      auto name = text(item, "name");
      candidates.push_back(
          {name.empty() ? mesh.stem().string() : name, mesh, prop});
    }
  } else {
    std::filesystem::path dir;
    auto configured_dir = text(hsi, "source_sequence_dir");
    if (!configured_dir.empty()) {
      auto p = resolve_path(configured_dir, config, root);
      if (std::filesystem::is_directory(p))
        dir = p;
    }
    if (dir.empty() && std::filesystem::is_directory(text(args, "data")))
      dir = text(args, "data");
    if (dir.empty()) {
      std::cout
          << "[HumanoidRetarget][ObjectSource][WARN] no source object "
             "directory; disabling object contact/robot-object constraints.\n";
      disable();
      return {};
    }
    std::set<std::string> stems;
    for (auto &e : std::filesystem::directory_iterator(dir))
      if (e.path().extension() == ".xml" || e.path().extension() == ".obj")
        stems.insert(e.path().stem().string());
    for (auto &stem : stems) {
      auto mesh = dir / (stem + ".xml");
      if (!std::filesystem::exists(mesh))
        mesh = dir / (stem + ".obj");
      try {
        candidates.push_back({stem, mesh, prop_path(mesh)});
      } catch (const Error &e) {
        if (e.category != "FileNotFoundError")
          throw;
      }
    }
    if (candidates.empty()) {
      std::cout << "[HumanoidRetarget][ObjectSource][WARN] no object XML/OBJ "
                   "with prop_*.csv found in "
                << dir << "; disabling.\n";
      disable();
      return {};
    }
  }
  if (candidates.size() > 1)
    std::cout << "[HumanoidRetarget][ObjectContactMap][WARN] multiple objects "
                 "found; using first: "
              << candidates[0].name << '\n';
  auto chosen = candidates[0];
  auto cfg = config_section(hsi, "object");
  ObjectMotionOptions motion;
  motion.output_up = text(cfg, "output_up", text(hsi, "output_up", "z"));
  motion.convert_y_up = boolean(cfg, "convert_y_up", true);
  motion.ground_align = boolean(cfg, "ground_align", false);
  motion.floor_y = number(cfg, "floor_y");
  motion.ground_offset = number(cfg, "ground_offset");
  motion.scale = scale;
  auto size = text(args, "retarget_object_size");
  for (char &c : size)
    c = std::tolower(static_cast<unsigned char>(c));
  if (size != "scaled" && size != "original")
    throw Error("ValueError",
                "retarget_object_size must be 'scaled' or 'original', got '" +
                    size + "'");
  double target_scale = size == "original" ? 1. : scale;
  int count = number(args, "object_contact_map_samples");
  uint64_t seed = number(args, "seed");
  auto suffix = chosen.mesh.extension().string();
  for (char &c : suffix)
    c = std::tolower(static_cast<unsigned char>(c));
  auto sample = [&](double value) {
    return suffix == ".xml"
               ? object_points_from_mjcf(chosen.mesh, count, seed, value)
               : object_points_from_obj(
                     chosen.mesh, motion.output_up, motion.convert_y_up, count,
                     seed, number(cfg, "object_scale", .01), value);
  };
  auto local = sample(scale), target = std::abs(target_scale - scale) < 1e-12
                                           ? local
                                           : sample(target_scale);
  ObjectSource source_template;
  source_template.metadata = Value::object();
  source_template.metadata.set("name", Value::string(chosen.name));
  source_template.metadata.set("path", Value::string(chosen.mesh.string()));
  source_template.metadata.set("prop_path",
                               Value::string(chosen.prop.string()));
  source_template.metadata.set("source_mesh_scale", Value::floating(scale));
  source_template.metadata.set("retarget_mesh_scale",
                               Value::floating(target_scale));
  source_template.metadata.set("retarget_object_size", Value::string(size));
  source_template.arrays = {{"source_points_local", tensor_array(local)},
                            {"retarget_points_local", tensor_array(target)}};
  return object_source_from_template(args, source_template, frames, source,
                                     slots, scale);
}
ObjectSource
object_source_from_template(const Value &args,
                            const ObjectSource &source_template,
                            const std::vector<int32_t> &frames,
                            const std::vector<std::array<float, 3>> &source,
                            size_t slots, double scale) {
  auto hsi = config_section(*args.find("config_data"), "hsi_hoi"),
       cfg = config_section(hsi, "object");
  ObjectMotionOptions motion;
  motion.output_up = text(cfg, "output_up", text(hsi, "output_up", "z"));
  motion.convert_y_up = boolean(cfg, "convert_y_up", true);
  motion.ground_align = boolean(cfg, "ground_align", false);
  motion.floor_y = number(cfg, "floor_y");
  motion.ground_offset = number(cfg, "ground_offset");
  motion.scale = scale;
  std::map<std::string, Array> template_arrays(source_template.arrays.begin(),
                                               source_template.arrays.end());
  auto local = array_tensor(template_arrays.at("source_points_local")),
       target = array_tensor(template_arrays.at("retarget_points_local"));
  auto raw = read_object_motion(
      source_template.metadata.find("prop_path")->text, frames, motion);
  std::map<std::string, Array> ma(raw.begin(), raw.end());
  auto pos = array_tensor(ma.at("positions")),
       rot = array_tensor(ma.at("rot_mats"));
  TORCH_CHECK(source.size() == frames.size() * slots,
              "Object source slot shape mismatch");
  auto distances =
           at::empty({int64_t(frames.size()), int64_t(slots)}, at::kFloat),
       ids = at::empty(distances.sizes(), at::kInt),
       vectors =
           at::empty({int64_t(frames.size()), int64_t(slots), 3}, at::kFloat),
       source_world =
           at::empty({int64_t(frames.size()), local.size(0), 3}, at::kFloat),
       target_world =
           at::empty({int64_t(frames.size()), target.size(0), 3}, at::kFloat);
  double snap = number(args, "object_contact_map_snap_threshold");
  for (size_t f = 0; f < frames.size(); ++f) {
    auto sw = world(local, rot.data_ptr<float>() + f * 9,
                    pos.data_ptr<float>() + f * 3),
         tw = world(target, rot.data_ptr<float>() + f * 9,
                    pos.data_ptr<float>() + f * 3);
    source_world[f].copy_(sw);
    target_world[f].copy_(tw);
    std::vector<Vec3> points(sw.size(0)), query(slots);
    for (size_t i = 0; i < points.size(); ++i)
      for (int k = 0; k < 3; ++k)
        points[i][k] = sw.data_ptr<float>()[i * 3 + k];
    for (size_t i = 0; i < slots; ++i)
      for (int k = 0; k < 3; ++k)
        query[i][k] = source[f * slots + i][k];
    auto nearest = KDTree(points).query(query, 1);
    for (size_t i = 0; i < slots; ++i) {
      auto id = nearest[i];
      if (id < 0 || size_t(id) >= points.size())
        throw Error("IndexError",
                    "Object nearest-neighbor index is out of bounds");
      Vec3 delta;
      for (int k = 0; k < 3; ++k)
        delta[k] = query[i][k] - points[id][k];
      double distance = row_norm3(delta.data());
      bool zero = snap > 0 && distance < snap;
      distances.data_ptr<float>()[f * slots + i] = zero ? 0.f : float(distance);
      ids.data_ptr<int>()[f * slots + i] = id;
      for (int k = 0; k < 3; ++k)
        vectors.data_ptr<float>()[(f * slots + i) * 3 + k] =
            zero ? 0.f : float(query[i][k]) - float(points[id][k]);
    }
  }
  ObjectSource out;
  out.metadata = source_template.metadata;
  out.arrays = {{"source_points_local", tensor_array(local)},
                {"source_points_world", tensor_array(source_world)},
                {"retarget_points_local", tensor_array(target)},
                {"retarget_points_world", tensor_array(target_world)},
                {"distances", tensor_array(distances)},
                {"object_ids", tensor_array(ids)},
                {"pair_vectors", tensor_array(vectors)},
                {"motion_positions", ma.at("positions")},
                {"motion_quats_wxyz", ma.at("quats_wxyz")}};
  return out;
}
ObjectContact ObjectSource::frame(size_t f) const {
  std::map<std::string, Array> a(arrays.begin(), arrays.end());
  ObjectContact out;
  auto d = array_tensor(a.at("distances"))[f],
       ids = array_tensor(a.at("object_ids"))[f],
       v = array_tensor(a.at("pair_vectors"))[f],
       p = array_tensor(a.at("retarget_points_world"))[f];
  for (int64_t i = 0; i < d.numel(); ++i) {
    out.distances.push_back(d.data_ptr<float>()[i]);
    out.ids.push_back(ids.data_ptr<int>()[i]);
    out.vectors.push_back({v.data_ptr<float>()[i * 3],
                           v.data_ptr<float>()[i * 3 + 1],
                           v.data_ptr<float>()[i * 3 + 2]});
  }
  for (int64_t i = 0; i < p.size(0); ++i)
    out.points.push_back({p.data_ptr<float>()[i * 3],
                          p.data_ptr<float>()[i * 3 + 1],
                          p.data_ptr<float>()[i * 3 + 2]});
  auto pos = array_tensor(a.at("motion_positions"))[f],
       quat = array_tensor(a.at("motion_quats_wxyz"))[f];
  for (int i = 0; i < 3; ++i)
    out.pose.push_back(pos.data_ptr<float>()[i]);
  for (int i = 0; i < 4; ++i)
    out.pose.push_back(quat.data_ptr<float>()[i]);
  out.robot_slots = text(metadata, "mode") == "robot_slot_object";
  return out;
}
} // namespace umr
