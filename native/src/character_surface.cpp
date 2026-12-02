#include "umr/character_surface.hpp"
#include "umr/numerics.hpp"
#include "umr/pickle.hpp"
#include "umr/unicode.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <map>
#include <sstream>
extern "C" {
void cblas_sgemm64_(int, int, int, int64_t, int64_t, int64_t, float,
                    const float *, int64_t, const float *, int64_t, float,
                    float *, int64_t);
void cblas_sgemv64_(int, int, int64_t, int64_t, float, const float *, int64_t,
                    const float *, int64_t, float, float *, int64_t);
}
namespace umr {
namespace {
const std::vector<std::string> segments = {
    "pelvis",          "torso",           "head",
    "left_upper_arm",  "left_lower_arm",  "left_hand",
    "right_upper_arm", "right_lower_arm", "right_hand",
    "left_thigh",      "left_shin",       "left_foot",
    "right_thigh",     "right_shin",      "right_foot"};
Float3 convert(Float3 p, bool enabled) {
  return enabled ? Float3{p[1], p[2], p[0]} : p;
}
Float3 normalize3(Float3 p) {
  Vec3 d{p[0], p[1], p[2]};
  double n = std::max(row_norm3(d.data()), 1e-12);
  return {float(d[0] / n), float(d[1] / n), float(d[2] / n)};
}
std::vector<double> world_vertices(const mjData *d, int g,
                                   const LocalMesh &mesh) {
  std::vector<Vec3> v;
  for (auto p : mesh.vertices)
    v.push_back({p[0], p[1], p[2]});
  auto w = matmul({reinterpret_cast<double *>(v.data()), v.size(), 3, 3, 1},
                  {d->geom_xmat + 9 * g, 3, 3, 1, 3});
  for (size_t i = 0; i < v.size(); ++i)
    for (int k = 0; k < 3; ++k)
      w[3 * i + k] += d->geom_xpos[3 * g + k];
  return w;
}
void rotate_points(const std::vector<Float3> &points, const float *rotation,
                   std::vector<Float3> &out) {
  out.resize(points.size());
  if (points.size() == 1)
    cblas_sgemv64_(101, 111, 3, 3, 1, rotation, 3, points[0].data(), 1, 0,
                   out[0].data(), 1);
  else if (!points.empty())
    cblas_sgemm64_(101, 111, 112, points.size(), 3, 3, 1, points[0].data(), 3,
                   rotation, 3, 0, out[0].data(), 3);
}
std::map<int, std::vector<size_t>> groups(const CharacterBinding &binding,
                                          const CharacterTransforms &t) {
  std::map<std::string, int> ids;
  for (size_t i = 0; i < t.names.size(); ++i)
    ids[t.names[i]] = i;
  std::map<int, std::vector<size_t>> out;
  for (size_t i = 0; i < binding.names.size(); ++i) {
    if (!ids.contains(binding.names[i]))
      throw Error("ValueError",
                  "Character binding body missing from transforms: " +
                      binding.names[i]);
    out[ids[binding.names[i]]].push_back(i);
  }
  return out;
}
template <class T>
Array array(const std::vector<T> &v, const char *dtype,
            std::vector<size_t> shape) {
  std::vector<std::byte> bytes(v.size() * sizeof(T));
  std::memcpy(bytes.data(), v.data(), bytes.size());
  return make_array(dtype, shape, false, std::move(bytes));
}
} // namespace
int character_segment_id(std::string label) {
  for (char &c : label)
    c = std::tolower(static_cast<unsigned char>(c));
  for (size_t i = 0; i < segments.size(); ++i)
    if (label.find(segments[i]) != std::string::npos)
      return i + 1;
  auto has = [&](const char *s) { return label.find(s) != std::string::npos; };
  std::string side = has("left") ? "left" : has("right") ? "right" : "";
  auto id = [&](const std::string &suffix) {
    return int(std::find(segments.begin(), segments.end(), side + suffix) -
               segments.begin()) +
           1;
  };
  if (!side.empty()) {
    if (has("lower_arm") || has("forearm"))
      return id("_lower_arm");
    if (has("upper_arm"))
      return id("_upper_arm");
    if (has("thigh") || has("hip"))
      return id("_thigh");
    if (has("shin") || has("leg"))
      return id("_shin");
    if (has("foot"))
      return id("_foot");
    if (has("hand"))
      return id("_hand");
  }
  if (has("pelvis") || has("waist"))
    return 1;
  if (has("head") || has("neck"))
    return 3;
  return 2;
}
CharacterSurface character_surface(const std::filesystem::path &xml,
                                   const std::string &center,
                                   const std::string &policy, bool converted) {
  char error[4096];
  std::unique_ptr<mjModel, decltype(&mj_deleteModel)> m(
      mj_loadXML(xml.c_str(), nullptr, error, sizeof(error)), mj_deleteModel);
  if (!m)
    throw Error("ValueError", error);
  std::unique_ptr<mjData, decltype(&mj_deleteData)> d(mj_makeData(m.get()),
                                                      mj_deleteData);
  mj_resetData(m.get(), d.get());
  mj_forward(m.get(), d.get());
  auto geoms = surface_geoms(m.get(), policy);
  CenterFrame frame;
  if (center.starts_with("bbox_ratio_")) {
    double ratio = std::stod(center.substr(11));
    if (!(ratio >= 0 && ratio <= 1))
      throw Error("ValueError", "Bounding-box center ratio must be in [0, 1]");
    Vec3 lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
    size_t count = 0;
    for (int g : geoms) {
      auto mesh = geom_local_mesh(m.get(), g);
      auto v = world_vertices(d.get(), g, mesh);
      count += mesh.vertices.size();
      for (size_t i = 0; i < mesh.vertices.size(); ++i)
        for (int k = 0; k < 3; ++k) {
          lo[k] = std::min(lo[k], v[3 * i + k]);
          hi[k] = std::max(hi[k], v[3 * i + k]);
        }
    }
    if (!count)
      throw Error("ValueError",
                  "Cannot resolve a bounding-box center from zero vertices");
    for (int k = 0; k < 3; ++k)
      frame.position[k] = .5 * (lo[k] + hi[k]);
    frame.position[2] = lo[2] + ratio * (hi[2] - lo[2]);
    frame.rotation = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    std::ostringstream label;
    label << "bbox_ratio_" << std::fixed << std::setprecision(6) << ratio;
    frame.label = label.str();
  } else
    frame = point_cloud_center(m.get(), d.get(), Value::string(center));
  CharacterSurface out;
  out.center_label = frame.label;
  for (int g : geoms) {
    int b = m->geom_bodyid[g];
    auto *bn = mj_id2name(m.get(), mjOBJ_BODY, b),
         *gn = mj_id2name(m.get(), mjOBJ_GEOM, g);
    std::string body = bn ? bn : "", geom = gn ? gn : "";
    auto mesh = geom_local_mesh(m.get(), g);
    auto w = world_vertices(d.get(), g, mesh), v = w;
    for (size_t i = 0; i < mesh.vertices.size(); ++i)
      for (int k = 0; k < 3; ++k)
        v[3 * i + k] -= frame.position[k];
    auto centered = matmul({v.data(), mesh.vertices.size(), 3, 3, 1},
                           {frame.rotation.data(), 3, 3, 3, 1});
    for (size_t i = 0; i < mesh.vertices.size(); ++i)
      for (int k = 0; k < 3; ++k)
        w[3 * i + k] -= d->xpos[3 * b + k];
    auto local = matmul({w.data(), mesh.vertices.size(), 3, 3, 1},
                        {d->xmat + 9 * b, 3, 3, 3, 1});
    auto r = matmul({d->xmat + 9 * b, 3, 3, 1, 3},
                    {frame.rotation.data(), 3, 3, 3, 1});
    std::array<float, 9> rotation;
    for (int k = 0; k < 9; ++k)
      rotation[k] = r[k];
    int offset = out.vertices.size();
    for (size_t i = 0; i < mesh.vertices.size(); ++i) {
      Float3 p{float(centered[3 * i]), float(centered[3 * i + 1]),
               float(centered[3 * i + 2])};
      out.native_vertices.push_back(p);
      out.vertices.push_back(convert(p, converted));
      out.body_vertices.push_back({float(local[3 * i]), float(local[3 * i + 1]),
                                   float(local[3 * i + 2])});
      out.vertex_names.push_back(body);
    }
    for (auto face : mesh.faces) {
      for (int &x : face)
        x += offset;
      out.faces.push_back(face);
      out.geom_ids.push_back(g);
      out.body_ids.push_back(b);
      out.body_names.push_back(body);
      out.parts.push_back(character_segment_id(body + " " + geom));
      out.body_to_native.push_back(rotation);
    }
  }
  if (out.vertices.empty())
    throw Error("RuntimeError", "No surface geoms found in " + xml.string());
  return out;
}
CharacterBinding bind_character(const CharacterSurface &s,
                                const std::vector<Float3> &points, int nearest,
                                bool converted) {
  CharacterBinding out;
  out.projection = bind_points_to_mesh(points, s.vertices, s.faces, nearest);
  for (size_t i = 0; i < points.size(); ++i) {
    int f = out.projection.face_ids[i];
    auto face = s.faces[f];
    auto bary = out.projection.bary[i];
    out.body_ids.push_back(s.body_ids[f]);
    out.names.push_back(s.body_names[f]);
    out.parts.push_back(s.parts[f]);
    out.body_to_native.push_back(s.body_to_native[f]);
    Float3 p{}, a, b;
    for (int k = 0; k < 3; ++k) {
      // NumPy einsum's multiply/add loop starts with zero.
      for (int j = 0; j < 3; ++j)
        p[k] += s.body_vertices[face[j]][k] * bary[j];
      a[k] = s.body_vertices[face[1]][k] - s.body_vertices[face[0]][k];
      b[k] = s.body_vertices[face[2]][k] - s.body_vertices[face[0]][k];
    }
    auto n = normalize3({a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                         a[0] * b[1] - a[1] * b[0]});
    Float3 t{};
    for (int k = 0; k < 3; ++k)
      for (int j = 0; j < 3; ++j)
        t[k] += n[j] * s.body_to_native[f][j * 3 + k];
    out.positions.push_back(p);
    out.normals.push_back(n);
    out.tpose_normals.push_back(convert(normalize3(t), converted));
  }
  return out;
}
SourceSurface character_world_slots(const CharacterBinding &binding,
                                    const CharacterTransforms &t,
                                    bool converted) {
  auto rotation = character_quat_matrix(t.rotations).contiguous(),
       position = t.positions.contiguous();
  auto ids = groups(binding, t);
  size_t width = binding.positions.size(), frames = t.positions.size(0),
         bodies = t.names.size();
  SourceSurface out;
  out.points.resize(frames * width);
  out.normals.resize(frames * width);
  for (size_t f = 0; f < frames; ++f)
    for (auto &[body, slots] : ids) {
      std::vector<Float3> p, n, wp, wn;
      for (auto i : slots) {
        p.push_back(binding.positions[i]);
        n.push_back(binding.normals[i]);
      }
      auto *r = rotation.data_ptr<float>() + (f * bodies + body) * 9,
           *pos = position.data_ptr<float>() + (f * bodies + body) * 3;
      rotate_points(p, r, wp);
      rotate_points(n, r, wn);
      for (size_t i = 0; i < slots.size(); ++i) {
        for (int k = 0; k < 3; ++k)
          wp[i][k] += pos[k];
        out.points[f * width + slots[i]] = convert(wp[i], converted);
        out.normals[f * width + slots[i]] =
            normalize3(convert(wn[i], converted));
      }
    }
  return out;
}
std::vector<Float3> character_normal_targets(const CharacterBinding &binding,
                                             const CharacterTransforms &t,
                                             const std::vector<Float3> &vectors,
                                             bool converted) {
  CharacterBinding temp = binding;
  temp.positions.clear();
  for (size_t i = 0; i < vectors.size(); ++i) {
    auto n = vectors[i];
    if (converted)
      n = {n[2], n[0], n[1]};
    Float3 p{};
    for (int k = 0; k < 3; ++k)
      for (int j = 0; j < 3; ++j)
        p[k] += n[j] * binding.body_to_native[i][k * 3 + j];
    temp.normals[i] = normalize3(p);
    temp.positions.push_back({0, 0, 0});
  }
  return character_world_slots(temp, t, converted).normals;
}
Cache character_surface_arrays(const CharacterSurface &s) {
  return {
      {"vertices_native",
       array(s.native_vertices, "<f4", {s.vertices.size(), 3})},
      {"vertices_smpl", array(s.vertices, "<f4", {s.vertices.size(), 3})},
      {"vertices_body", array(s.body_vertices, "<f4", {s.vertices.size(), 3})},
      {"faces", array(s.faces, "<i4", {s.faces.size(), 3})},
      {"face_geom_ids", array(s.geom_ids, "<i4", {s.faces.size()})},
      {"face_body_ids", array(s.body_ids, "<i4", {s.faces.size()})},
      {"face_body_names", object_string_array(s.body_names)},
      {"vertex_body_names", object_string_array(s.vertex_names)},
      {"face_part_ids", array(s.parts, "<i4", {s.faces.size()})},
      {"face_body_to_native_rot",
       array(s.body_to_native, "<f4", {s.faces.size(), 3, 3})}};
}
Cache character_binding_arrays(const CharacterBinding &s) {
  size_t n = s.positions.size();
  return {
      {"face_ids", array(s.projection.face_ids, "<i4", {n})},
      {"body_ids", array(s.body_ids, "<i4", {n})},
      {"body_names", unicode_strings(s.names)},
      {"part_ids", array(s.parts, "<i4", {n})},
      {"local_pos", array(s.positions, "<f4", {n, 3})},
      {"local_normals", array(s.normals, "<f4", {n, 3})},
      {"tpose_body_to_native_rot", array(s.body_to_native, "<f4", {n, 3, 3})},
      {"tpose_normals_smpl", array(s.tpose_normals, "<f4", {n, 3})}};
}
} // namespace umr
