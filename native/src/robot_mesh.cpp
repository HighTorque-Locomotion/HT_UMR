#include "umr/robot_mesh.hpp"
#include "umr/numerics.hpp"
#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>
extern "C" {
void cblas_sgemm64_(int, int, int, int64_t, int64_t, int64_t, float,
                    const float *, int64_t, const float *, int64_t, float,
                    float *, int64_t);
void cblas_sgemv64_(int, int, int64_t, int64_t, float, const float *, int64_t,
                    const float *, int64_t, float, float *, int64_t);
}
namespace umr {
namespace {
std::string name(const mjModel *m, mjtObj kind, int id) {
  const char *s = mj_id2name(m, kind, id);
  return s ? s : "";
}
std::string lower(std::string text) {
  std::transform(text.begin(), text.end(), text.begin(),
                 [](unsigned char x) { return std::tolower(x); });
  return text;
}
bool floor(const mjModel *m, int geom) {
  auto body = name(m, mjOBJ_BODY, m->geom_bodyid[geom]);
  auto label = lower(body + " " + name(m, mjOBJ_GEOM, geom));
  return body == "world" || label.find("floor") != std::string::npos ||
         label.find("ground") != std::string::npos ||
         m->geom_type[geom] == mjGEOM_PLANE;
}
std::vector<Vec3> ring(double radius, double z) {
  std::vector<Vec3> v;
  double step = (2. * std::numbers::pi) / 24.;
  for (int col = 0; col < 24; ++col) {
    double angle = static_cast<double>(col) * step;
    v.push_back({radius * std::cos(angle), radius * std::sin(angle), z});
  }
  return v;
}
std::vector<Face> connect(int rings) {
  std::vector<Face> faces;
  for (int row = 0; row < rings - 1; ++row)
    for (int col = 0; col < 24; ++col) {
      int j = (col + 1) % 24, base = row * 24, next = (row + 1) * 24;
      faces.push_back({base + col, next + col, next + j});
      faces.push_back({base + col, next + j, base + j});
    }
  return faces;
}
std::string strip(std::string text) {
  auto first = text.find_first_not_of(" \t\r\n"),
       last = text.find_last_not_of(" \t\r\n");
  return first == std::string::npos ? "" : text.substr(first, last - first + 1);
}
} // namespace
LocalMesh geom_local_mesh(const mjModel *m, int geom) {
  if (geom < 0 || geom >= m->ngeom)
    throw std::out_of_range("geom ID");
  int type = m->geom_type[geom];
  LocalMesh mesh;
  auto *size = m->geom_size + geom * 3;
  if (type == mjGEOM_MESH) {
    int id = m->geom_dataid[geom];
    if (id < 0)
      throw std::invalid_argument("Mesh geom has no mesh data");
    for (int i = 0; i < m->mesh_vertnum[id]; ++i) {
      auto *p = m->mesh_vert + (m->mesh_vertadr[id] + i) * 3;
      mesh.vertices.push_back({p[0], p[1], p[2]});
    }
    for (int i = 0; i < m->mesh_facenum[id]; ++i) {
      auto *p = m->mesh_face + (m->mesh_faceadr[id] + i) * 3;
      mesh.faces.push_back({p[0], p[1], p[2]});
    }
    return mesh;
  }
  std::vector<Vec3> vertices;
  auto add_ring = [&](double radius, double z) {
    auto v = ring(radius, z);
    vertices.insert(vertices.end(), v.begin(), v.end());
  };
  if (type == mjGEOM_SPHERE || type == mjGEOM_ELLIPSOID) {
    double radius = type == mjGEOM_SPHERE ? size[0] : 1.;
    for (int row = 0; row <= 12; ++row) {
      double theta = -.5 * std::numbers::pi + (std::numbers::pi * row) / 12.;
      add_ring(radius * std::cos(theta), radius * std::sin(theta));
    }
    if (type == mjGEOM_ELLIPSOID)
      for (auto &v : vertices)
        for (int k = 0; k < 3; ++k)
          v[k] *= size[k];
    mesh.faces = connect(13);
  } else if (type == mjGEOM_CAPSULE) {
    for (int row = 0; row <= 8; ++row) {
      double theta =
          -.5 * std::numbers::pi + (.5 * std::numbers::pi * row) / 8.;
      add_ring(size[0] * std::cos(theta), -size[1] + size[0] * std::sin(theta));
    }
    add_ring(size[0], size[1]);
    for (int row = 1; row <= 8; ++row) {
      double theta = (.5 * std::numbers::pi * row) / 8.;
      add_ring(size[0] * std::cos(theta), size[1] + size[0] * std::sin(theta));
    }
    mesh.faces = connect(18);
  } else if (type == mjGEOM_CYLINDER) {
    add_ring(size[0], -size[1]);
    add_ring(size[0], size[1]);
    vertices.push_back({0., 0., -size[1]});
    vertices.push_back({0., 0., size[1]});
    mesh.faces = connect(2);
    for (int col = 0; col < 24; ++col) {
      int j = (col + 1) % 24;
      mesh.faces.push_back({48, j, col});
      mesh.faces.push_back({49, 24 + col, 24 + j});
    }
  } else if (type == mjGEOM_BOX) {
    double x = size[0], y = size[1], z = size[2];
    vertices = {{-x, -y, -z}, {x, -y, -z}, {x, y, -z}, {-x, y, -z},
                {-x, -y, z},  {x, -y, z},  {x, y, z},  {-x, y, z}};
    mesh.faces = {{0, 2, 1}, {0, 3, 2}, {4, 5, 6}, {4, 6, 7},
                  {0, 1, 5}, {0, 5, 4}, {1, 2, 6}, {1, 6, 5},
                  {2, 3, 7}, {2, 7, 6}, {3, 0, 4}, {3, 4, 7}};
  } else
    throw std::invalid_argument("Unsupported geom type for surface sampling");
  for (auto &v : vertices)
    mesh.vertices.push_back({static_cast<float>(v[0]), static_cast<float>(v[1]),
                             static_cast<float>(v[2])});
  return mesh;
}
std::vector<int> surface_geoms(const mjModel *m, const std::string &policy) {
  std::vector<int> ids, visual, filtered, filtered_visual, primitive;
  for (int i = 0; i < m->ngeom; ++i) {
    if (m->geom_type[i] == mjGEOM_MESH) {
      ids.push_back(i);
      if (!floor(m, i))
        filtered.push_back(i);
      if (m->geom_contype[i] == 0 && m->geom_conaffinity[i] == 0 &&
          m->geom_group[i] != 3) {
        visual.push_back(i);
        if (!floor(m, i))
          filtered_visual.push_back(i);
      }
    } else if (!floor(m, i) && (m->geom_type[i] == mjGEOM_SPHERE ||
                                m->geom_type[i] == mjGEOM_CAPSULE ||
                                m->geom_type[i] == mjGEOM_ELLIPSOID ||
                                m->geom_type[i] == mjGEOM_CYLINDER ||
                                m->geom_type[i] == mjGEOM_BOX))
      primitive.push_back(i);
  }
  if (ids.empty())
    return primitive;
  if (policy == "visual")
    return visual.empty() ? ids : visual;
  if (policy == "all_mesh")
    return ids;
  if (policy == "mesh_no_floor")
    return filtered.empty() ? ids : filtered;
  if (!filtered_visual.empty())
    return filtered_visual;
  return filtered.empty() ? ids : filtered;
}
CenterFrame point_cloud_center(const mjModel *m, const mjData *d,
                               const Value &spec) {
  std::string kind, object;
  if (spec.kind == Value::Kind::Object) {
    auto *k = spec.find("type");
    if (!k || !k->truth())
      k = spec.find("kind");
    if (k && k->kind != Value::Kind::Null)
      kind = lower(k->text);
    auto *n = spec.find("name");
    if (!n || !n->truth())
      throw std::invalid_argument("Point cloud center dict requires name");
    object = n->text;
  } else {
    object = spec.text;
    auto pos = object.find(':');
    if (pos != std::string::npos) {
      auto proposed = lower(strip(object.substr(0, pos)));
      auto remainder = strip(object.substr(pos + 1));
      if ((proposed == "body" || proposed == "geom" || proposed == "joint") &&
          !remainder.empty()) {
        kind = proposed;
        object = remainder;
      }
    }
  }
  if (object.empty())
    throw std::invalid_argument("Point cloud center cannot be empty");
  CenterFrame out;
  out.rotation = {1., 0., 0., 0., 1., 0., 0., 0., 1.};
  for (auto type : {mjOBJ_BODY, mjOBJ_GEOM, mjOBJ_JOINT}) {
    std::string label = type == mjOBJ_BODY   ? "body"
                        : type == mjOBJ_GEOM ? "geom"
                                             : "joint";
    if (!kind.empty() && kind != label)
      continue;
    int id = mj_name2id(m, type, object.c_str());
    if (id < 0)
      continue;
    const double *position = type == mjOBJ_BODY   ? d->xpos + id * 3
                             : type == mjOBJ_GEOM ? d->geom_xpos + id * 3
                             : m->jnt_type[id] == mjJNT_FREE
                                 ? d->qpos + m->jnt_qposadr[id]
                                 : d->xanchor + id * 3;
    std::copy_n(position, 3, out.position.begin());
    if (type != mjOBJ_JOINT) {
      auto *rotation =
          type == mjOBJ_BODY ? d->xmat + id * 9 : d->geom_xmat + id * 9;
      std::copy_n(rotation, 9, out.rotation.begin());
    }
    out.label = label + ":" + object;
    return out;
  }
  throw std::invalid_argument("Point cloud center not found: " + object);
}
RootMesh collect_root_mesh(const mjModel *m, const mjData *d,
                           const std::vector<int> &geoms, const Value &center) {
  return collect_root_mesh_frame(m, d, geoms, point_cloud_center(m, d, center));
}
RootMesh collect_root_mesh_frame(const mjModel *m, const mjData *d,
                                 const std::vector<int> &geoms,
                                 const CenterFrame &center) {
  RootMesh out;
  out.center = center;
  for (int geom : geoms) {
    auto local = geom_local_mesh(m, geom);
    std::vector<Vec3> v;
    for (auto &point : local.vertices)
      v.push_back({point[0], point[1], point[2]});
    auto world =
        matmul({reinterpret_cast<double *>(v.data()), v.size(), 3, 3, 1},
               {d->geom_xmat + geom * 9, 3, 3, 1, 3});
    for (size_t i = 0; i < v.size(); ++i)
      for (int k = 0; k < 3; ++k)
        world[i * 3 + k] = (world[i * 3 + k] + d->geom_xpos[geom * 3 + k]) -
                           out.center.position[k];
    auto root = matmul({world.data(), v.size(), 3, 3, 1},
                       {out.center.rotation.data(), 3, 3, 3, 1});
    int offset = out.mesh.vertices.size();
    for (size_t i = 0; i < v.size(); ++i)
      out.mesh.vertices.push_back({static_cast<float>(root[i * 3]),
                                   static_cast<float>(root[i * 3 + 1]),
                                   static_cast<float>(root[i * 3 + 2])});
    for (auto face : local.faces) {
      for (auto &index : face)
        index += offset;
      out.mesh.faces.push_back(face);
      out.face_geoms.push_back(geom);
    }
  }
  if (out.mesh.vertices.empty())
    throw std::runtime_error("No mesh vertices found for robot slot binding.");
  return out;
}
SlotTemplate bind_robot_mesh(const mjModel *m, const mjData *d,
                             const RootMesh &mesh,
                             const std::vector<Float3> &points,
                             const std::array<float, 9> &transform,
                             int nearest_k, bool project) {
  std::vector<Float3> root(points.size());
  if (points.size() == 1)
    cblas_sgemv64_(101, 111, 3, 3, 1.f, transform.data(), 3, points[0].data(),
                   1, 0.f, root[0].data(), 1);
  else if (!points.empty())
    cblas_sgemm64_(101, 111, 112, points.size(), 3, 3, 1.f,
                   reinterpret_cast<const float *>(points.data()), 3,
                   transform.data(), 3, 0.f,
                   reinterpret_cast<float *>(root.data()), 3);
  auto binding =
      bind_points_to_mesh(root, mesh.mesh.vertices, mesh.mesh.faces, nearest_k);
  auto &bound = project ? binding.points : root;
  std::vector<Vec3> pos, norm;
  for (size_t i = 0; i < points.size(); ++i) {
    pos.push_back({bound[i][0], bound[i][1], bound[i][2]});
    norm.push_back(
        {binding.normals[i][0], binding.normals[i][1], binding.normals[i][2]});
  }
  auto world =
      matmul({reinterpret_cast<double *>(pos.data()), pos.size(), 3, 3, 1},
             {mesh.center.rotation.data(), 3, 3, 1, 3});
  auto normals =
      matmul({reinterpret_cast<double *>(norm.data()), norm.size(), 3, 3, 1},
             {mesh.center.rotation.data(), 3, 3, 1, 3});
  for (size_t i = 0; i < points.size(); ++i)
    for (int k = 0; k < 3; ++k)
      world[i * 3 + k] += mesh.center.position[k];
  SlotTemplate out;
  out.root_points = bound;
  out.positions.resize(points.size());
  out.normals.resize(points.size());
  std::map<int, std::vector<size_t>> groups;
  for (size_t i = 0; i < points.size(); ++i) {
    int geom = mesh.face_geoms.at(binding.face_ids[i]);
    out.geom_ids.push_back(geom);
    groups[geom].push_back(i);
  }
  for (auto &[geom, ids] : groups) {
    std::vector<double> p, n;
    for (auto id : ids)
      for (int k = 0; k < 3; ++k) {
        p.push_back(world[id * 3 + k] - d->geom_xpos[geom * 3 + k]);
        n.push_back(normals[id * 3 + k]);
      }
    auto local = matmul({p.data(), ids.size(), 3, 3, 1},
                        {d->geom_xmat + geom * 9, 3, 3, 3, 1});
    auto local_n = matmul({n.data(), ids.size(), 3, 3, 1},
                          {d->geom_xmat + geom * 9, 3, 3, 3, 1});
    for (size_t i = 0; i < ids.size(); ++i)
      for (int k = 0; k < 3; ++k) {
        out.positions[ids[i]][k] = local[i * 3 + k];
        out.normals[ids[i]][k] = local_n[i * 3 + k];
      }
  }
  return out;
}
} // namespace umr
