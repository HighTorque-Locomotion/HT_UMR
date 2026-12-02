// Native port of the pinned Three.js FBX skin export arithmetic.
// Three.js MIT license is retained in reference/Three-LICENSE.txt.
#include "umr/nr_fbx.hpp"
#include "umr/earcut.hpp"
#include "umr/fbx_document.hpp"
#include "umr/pickle.hpp"
#include "umr/three_math.hpp"
#include "umr/unicode.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <numbers>
#include <numeric>
#include <set>
#include <type_traits>
namespace umr {
namespace {
using namespace three;
using Id = int64_t;
const FbxNode &required(const FbxNode &n, const std::string &key) {
  auto p = n.find(key);
  if (!p)
    throw Error("KeyError", "FBX node " + key);
  return *p;
}
double numeric(const FbxProperty &p) {
  return p.type == 'D' || p.type == 'F' ? p.real : double(p.integer);
}
std::map<std::string, std::vector<double>> properties(const FbxNode &n) {
  std::map<std::string, std::vector<double>> out;
  auto p = n.find("Properties70");
  if (!p)
    return out;
  for (auto &node : p->children)
    if (node.name == "P" && node.properties.size() >= 4) {
      std::vector<double> v;
      for (size_t i = 4; i < node.properties.size(); ++i)
        v.push_back(numeric(node.properties[i]));
      out[node.properties[0].text] = v;
    }
  return out;
}
Vector vector(const std::map<std::string, std::vector<double>> &p,
              const std::string &key, Vector fallback = {}) {
  auto it = p.find(key);
  if (it == p.end())
    return fallback;
  if (it->second.size() < 3)
    throw Error("ValueError", "Invalid FBX vector");
  return {it->second[0], it->second[1], it->second[2]};
}
Matrix translation(const Vector &p) {
  auto m = identity();
  std::copy(p.begin(), p.end(), m.begin() + 12);
  return m;
}
Matrix scaling(const Vector &s) {
  auto m = identity();
  for (int k = 0; k < 3; ++k)
    m[k * 5] = s[k];
  return m;
}
double length(double x, double y, double z) {
  return std::sqrt(x * x + y * y + z * z);
}
Vector normalized(Vector v) {
  double n = length(v[0], v[1], v[2]);
  double inv = 1. / (n ? n : 1.);
  for (auto &x : v)
    x *= inv;
  return v;
}
Vector cross(const Vector &a, const Vector &b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}
double dot(const Vector &a, const Vector &b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
Vector apply_point(const Matrix &m, const Vector &p) {
  double w = 1. / (m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15]);
  return {(m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12]) * w,
          (m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13]) * w,
          (m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14]) * w};
}
Matrix extract_rotation(Matrix m) {
  auto out = identity();
  for (int k = 0; k < 3; ++k) {
    double inv = 1. / length(m[k * 4], m[k * 4 + 1], m[k * 4 + 2]);
    for (int j = 0; j < 3; ++j)
      out[k * 4 + j] = m[k * 4 + j] * inv;
  }
  return out;
}
void decompose(const Matrix &m, Vector &p, Quaternion &q, Vector &s) {
  for (int k = 0; k < 3; ++k) {
    p[k] = m[12 + k];
    s[k] = length(m[k * 4], m[k * 4 + 1], m[k * 4 + 2]);
  }
  if (determinant(m) < 0)
    s[0] = -s[0];
  auto r = m;
  for (int k = 0; k < 3; ++k) {
    double inv = 1. / s[k];
    for (int j = 0; j < 3; ++j)
      r[k * 4 + j] *= inv;
  }
  q = quaternion(r);
}
Matrix generate_transform(const std::map<std::string, std::vector<double>> &p,
                          const Matrix &parent, const Matrix &parent_local,
                          bool geometric = false) {
  auto order_it = p.find("RotationOrder");
  int order_id = order_it == p.end() ? 0 : int(order_it->second.at(0));
  const std::string orders[] = {"ZYX", "YZX", "XZY", "ZXY",
                                "YXZ", "XYZ", "ZYX"};
  if (order_id < 0 || order_id > 6)
    throw Error("ValueError", "Invalid FBX rotation order");
  std::string order =
      geometric && order_it == p.end() ? "XYZ" : orders[order_id];
  auto rotate = [&](const char *key) {
    auto it = p.find(key);
    if (it == p.end())
      return identity();
    auto a = vector(p, key);
    for (auto &x : a)
      x *= std::numbers::pi / 180.;
    return rotation(a, order);
  };
  auto t = translation(
           vector(p, geometric ? "GeometricTranslation" : "Lcl Translation")),
       r = rotate(geometric ? "GeometricRotation" : "Lcl Rotation"),
       s = scaling(vector(p, geometric ? "GeometricScaling" : "Lcl Scaling",
                          {1, 1, 1}));
  auto pre = geometric ? identity() : rotate("PreRotation"),
       post = geometric ? identity() : inverse(rotate("PostRotation"));
  auto so = translation(geometric ? Vector{} : vector(p, "ScalingOffset")),
       sp = translation(geometric ? Vector{} : vector(p, "ScalingPivot")),
       ro = translation(geometric ? Vector{} : vector(p, "RotationOffset")),
       rp = translation(geometric ? Vector{} : vector(p, "RotationPivot"));
  auto lrm = multiply(multiply(pre, r), post), pgr = extract_rotation(parent),
       pt = translation({parent[12], parent[13], parent[14]}),
       pgrs = multiply(inverse(pt), parent), pgs = multiply(inverse(pgr), pgrs);
  auto inherit = p.find("InheritType");
  int kind = inherit == p.end() ? 0 : int(inherit->second.at(0));
  Matrix global;
  if (kind == 0)
    global = multiply(multiply(multiply(pgr, lrm), pgs), s);
  else if (kind == 1)
    global = multiply(multiply(multiply(pgr, pgs), lrm), s);
  else {
    Vector ls;
    for (int k = 0; k < 3; ++k)
      ls[k] = length(parent_local[k * 4], parent_local[k * 4 + 1],
                     parent_local[k * 4 + 2]);
    auto no_local = multiply(pgs, inverse(scaling(ls)));
    global = multiply(multiply(multiply(pgr, lrm), no_local), s);
  }
  auto local = t;
  for (auto &m : {ro, rp, pre, r, post, inverse(rp), so, sp, s, inverse(sp)})
    local = multiply(local, m);
  auto gt = multiply(parent, translation({local[12], local[13], local[14]}));
  return multiply(inverse(parent),
                  multiply(translation({gt[12], gt[13], gt[14]}), global));
}
std::string name(const FbxNode &n) {
  std::string s = n.properties.at(1).text;
  s.resize(s.find('\0') == s.npos ? s.size() : s.find('\0'));
  std::string out;
  for (char c : s) {
    if (c == ' ')
      out += '_';
    else if (std::string("[].:/").find(c) == std::string::npos)
      out += c;
  }
  return out;
}
struct Model {
  const FbxNode *node = nullptr;
  Id parent = 0;
  std::vector<Id> children;
  Matrix local = identity(), world = identity();
  Vector p{}, s{1, 1, 1};
  Quaternion q{0, 0, 0, 1};
};
std::vector<std::array<int, 3>> triangles(const std::vector<Vector> &v) {
  if (v.size() <= 3)
    return {{0, 1, 2}};
  Vector normal{};
  for (size_t i = 0; i < v.size(); ++i) {
    auto &a = v[i];
    auto &b = v[(i + 1) % v.size()];
    normal[0] += (a[1] - b[1]) * (a[2] + b[2]);
    normal[1] += (a[2] - b[2]) * (a[0] + b[0]);
    normal[2] += (a[0] - b[0]) * (a[1] + b[1]);
  }
  normal = normalized(normal);
  auto tangent = normalized(
           cross(std::abs(normal[2]) > .5 ? Vector{0, 1, 0} : Vector{0, 0, 1},
                 normal)),
       bitangent = normalized(cross(normal, tangent));
  std::vector<std::array<double, 2>> p;
  for (auto &x : v)
    p.push_back({dot(x, tangent), dot(x, bitangent)});
  if (p.size() > 1 && p.front() == p.back())
    p.pop_back();
  return earcut_polygon(p);
}

template <class T>
Array array(const std::vector<T> &v, const char *d, std::vector<size_t> shape) {
  std::vector<std::byte> b(v.size() * sizeof(T));
  if constexpr (std::is_floating_point_v<T>) {
    // The original exporter crosses JSON: nonfinite numbers become null,
    // which NumPy loads as canonical NaN, and JSON serializes -0 as 0.
    for (size_t i = 0; i < v.size(); ++i) {
      T x = !std::isfinite(v[i]) ? std::numeric_limits<T>::quiet_NaN()
            : v[i] == T(0)       ? T(0)
                                 : v[i];
      std::memcpy(b.data() + i * sizeof(T), &x, sizeof(T));
    }
  } else
    std::memcpy(b.data(), v.data(), b.size());
  return make_array(d, std::move(shape), false, std::move(b));
}
void append_matrix(std::vector<float> &v, const Matrix &m) {
  for (int row = 0; row < 4; ++row)
    for (int col = 0; col < 4; ++col)
      v.push_back(float(m[col * 4 + row]));
}
} // namespace
Cache load_nr_fbx(const std::filesystem::path &path) {
  auto doc = read_fbx_document(path);
  auto objects = doc.find("Objects"), links = doc.find("Connections");
  if (!objects || !links)
    throw Error("ValueError", "FBX lacks Objects/Connections");
  std::map<Id, const FbxNode *> nodes;
  std::map<Id, std::vector<Id>> children, parents;
  std::vector<Id> model_order;
  for (auto &n : objects->children)
    if (!n.properties.empty()) {
      Id id = n.properties[0].integer;
      nodes[id] = &n;
      if (n.name == "Model")
        model_order.push_back(id);
    }
  for (auto &n : links->children)
    if (n.name == "C" && n.properties.size() >= 3) {
      Id child = n.properties[1].integer, parent = n.properties[2].integer;
      children[parent].push_back(child);
      parents[child].push_back(parent);
    }
  std::stable_sort(model_order.begin(), model_order.end(), [](Id a, Id b) {
    bool ai = a >= 0 && a < 4294967295LL, bi = b >= 0 && b < 4294967295LL;
    return ai != bi ? ai : ai ? a < b : false;
  });
  std::map<Id, Model> models;
  for (Id id : model_order)
    models[id].node = nodes.at(id);
  for (Id id : model_order) {
    auto &m = models.at(id);
    for (Id parent : parents[id])
      if (models.contains(parent))
        m.parent = parent;
    if (m.parent)
      models[m.parent].children.push_back(id);
  }
  std::function<void(Id)> update = [&](Id id) {
    auto &m = models.at(id);
    auto p = m.parent ? models.at(m.parent).world : identity(),
         pl = m.parent ? models.at(m.parent).local : identity();
    auto transform = generate_transform(properties(*m.node), p, pl);
    auto applied = multiply(transform, m.local);
    decompose(applied, m.p, m.q, m.s);
    m.local = compose(m.p, m.q, m.s);
    m.world = multiply(p, m.local);
    for (Id child : m.children)
      update(child);
  };
  for (Id id : model_order)
    if (!models[id].parent)
      update(id);
  // Select the largest skinned geometry, as the original exporter does.
  Id geometry_id = 0, skin_id = 0, mesh_id = 0;
  size_t largest = 0;
  for (auto &n : objects->children)
    if (n.name == "Geometry" && n.properties.size() > 2 &&
        n.properties[2].text == "Mesh") {
      Id id = n.properties[0].integer, skin = 0, mesh = 0;
      for (Id child : children[id])
        if (nodes.contains(child) && nodes[child]->name == "Deformer" &&
            nodes[child]->properties[2].text == "Skin")
          skin = child;
      for (Id parent : parents[id])
        if (models.contains(parent)) {
          mesh = parent;
          break;
        }
      if (!skin || !mesh)
        continue;
      auto indices =
          required(n, "PolygonVertexIndex").properties.at(0).integers;
      size_t expanded = 0, length = 0;
      for (auto index : indices) {
        ++length;
        if (index < 0) {
          expanded += (length - 2) * 3;
          length = 0;
        }
      }
      if (expanded > largest) {
        largest = expanded;
        geometry_id = id;
        skin_id = skin;
        mesh_id = mesh;
      }
    }
  if (!geometry_id)
    throw Error("ValueError", "No SkinnedMesh found in FBX");
  auto &geo = *nodes.at(geometry_id);
  std::vector<Id> clusters, bone_models;
  for (Id id : children[skin_id])
    if (nodes.contains(id) && nodes[id]->properties.size() > 2 &&
        nodes[id]->properties[2].text == "Cluster") {
      clusters.push_back(id);
      Id model = 0;
      for (Id child : children[id])
        if (models.contains(child)) {
          model = child;
          break;
        }
      if (!model)
        throw Error("ValueError", "Missing FBX cluster model");
      bone_models.push_back(model);
    }
  std::map<Id, size_t> bone_index;
  for (size_t i = 0; i < bone_models.size(); ++i)
    bone_index[bone_models[i]] = i;
  std::vector<Matrix> inverse_bones;
  std::map<int, std::vector<std::pair<int, double>>> weight_table;
  for (size_t bone = 0; bone < clusters.size(); ++bone) {
    auto &cluster = *nodes.at(clusters[bone]);
    auto values = required(cluster, "TransformLink").properties.at(0).numbers;
    Matrix m;
    std::copy(values.begin(), values.end(), m.begin());
    inverse_bones.push_back(inverse(m));
    if (auto idx = cluster.find("Indexes")) {
      auto &ids = idx->properties[0].integers;
      auto &w = required(cluster, "Weights").properties[0].numbers;
      for (size_t i = 0; i < ids.size(); ++i)
        weight_table[int(ids[i])].push_back({int(bone), w.at(i)});
    }
  }
  Matrix bind = identity();
  bool has_bind = false;
  for (auto &n : objects->children)
    if (n.name == "Pose" && n.properties.size() > 2 &&
        n.properties[2].text == "BindPose")
      for (auto &pn : n.children)
        if (pn.name == "PoseNode" &&
            required(pn, "Node").properties[0].integer == mesh_id) {
          auto &v = required(pn, "Matrix").properties[0].numbers;
          std::copy(v.begin(), v.end(), bind.begin());
          has_bind = true;
        }
  if (!has_bind)
    bind = identity();
  auto bind_inv = inverse(bind), mesh_world = models.at(mesh_id).world;
  auto geometry_transform = generate_transform(
      properties(*models.at(mesh_id).node), identity(), identity(), true);
  auto &raw_positions = required(geo, "Vertices").properties.at(0).numbers;
  auto &indices = required(geo, "PolygonVertexIndex").properties.at(0).integers;
  std::vector<float> positions, weights, template_vertices;
  std::vector<int32_t> skin_indices, faces;
  std::vector<int> polygon;
  auto emit = [&](int id) {
    Vector v{float(raw_positions.at(id * 3)),
             float(raw_positions.at(id * 3 + 1)),
             float(raw_positions.at(id * 3 + 2))};
    v = apply_point(geometry_transform, v);
    for (auto &x : v)
      x = float(x);
    for (double x : v)
      positions.push_back(float(x));
    std::array<double, 4> w{};
    std::array<int, 4> wi{};
    auto &influences = weight_table[id];
    if (influences.size() <= 4) {
      for (size_t i = 0; i < influences.size(); ++i) {
        wi[i] = influences[i].first;
        w[i] = influences[i].second;
      }
    } else
      for (auto [bone, weight] : influences)
        for (int k = 0; k < 4; ++k)
          if (weight > w[k]) {
            std::swap(weight, w[k]);
            std::swap(bone, wi[k]);
          }
    for (auto &x : w)
      x = float(x);
    double sum = std::abs(w[0]) + std::abs(w[1]) + std::abs(w[2]) +
                 std::abs(w[3]),
           scale = 1. / sum;
    if (std::isfinite(scale))
      for (auto &x : w)
        x = float(x * scale);
    else
      w = {1, 0, 0, 0};
    for (int k = 0; k < 4; ++k) {
      weights.push_back(float(w[k]));
      skin_indices.push_back(uint16_t(wi[k]));
    }
    auto base = apply_point(bind, v);
    Vector point{};
    for (int k = 0; k < 4; ++k)
      if (w[k] != 0) {
        auto bone_transform = multiply(models.at(bone_models.at(wi[k])).world,
                                       inverse_bones.at(wi[k]));
        auto x = apply_point(bone_transform, base);
        for (int j = 0; j < 3; ++j)
          point[j] += x[j] * w[k];
      }
    point = apply_point(mesh_world, apply_point(inverse(mesh_world), point));
    for (double x : point)
      template_vertices.push_back(float(x));
    faces.push_back(faces.size());
  };
  for (auto encoded : indices) {
    polygon.push_back(encoded < 0 ? int(-encoded - 1) : int(encoded));
    if (encoded >= 0)
      continue;
    std::vector<Vector> vertices;
    for (int id : polygon)
      vertices.push_back({raw_positions.at(id * 3),
                          raw_positions.at(id * 3 + 1),
                          raw_positions.at(id * 3 + 2)});
    for (auto triangle : triangles(vertices))
      for (int index : triangle)
        emit(polygon.at(index));
    polygon.clear();
  }
  std::vector<std::string> names, match_names;
  std::vector<int32_t> bone_parents;
  std::vector<float> parent_world, rest_positions, rest_quaternions,
      rest_scales, inverse_matrices, rest_world;
  for (size_t i = 0; i < bone_models.size(); ++i) {
    auto &m = models.at(bone_models[i]);
    auto n = name(*m.node);
    names.push_back(n);
    if (n.starts_with("BVH") && n.size() > 3 && n[3] >= 'A' && n[3] <= 'Z')
      n.erase(0, 3);
    match_names.push_back(n);
    int parent = bone_index.contains(m.parent) ? int(bone_index[m.parent]) : -1;
    bone_parents.push_back(parent);
    append_matrix(parent_world, parent >= 0 ? identity()
                                : m.parent  ? models.at(m.parent).world
                                            : identity());
    for (double x : m.p)
      rest_positions.push_back(float(x));
    for (double x : m.q)
      rest_quaternions.push_back(float(x));
    for (double x : m.s)
      rest_scales.push_back(float(x));
    append_matrix(inverse_matrices, inverse_bones[i]);
    append_matrix(rest_world, m.world);
  }
  std::vector<float> bind_values, bind_inverse_values, mesh_values;
  append_matrix(bind_values, bind);
  append_matrix(bind_inverse_values, inverse(mesh_world));
  append_matrix(mesh_values, mesh_world);
  size_t n = positions.size() / 3, b = bone_models.size();
  return {{"mesh_name", unicode_scalar(name(*models.at(mesh_id).node))},
          {"positions", array(positions, "<f4", {n, 3})},
          {"faces", array(faces, "<i4", {n / 3, 3})},
          {"skin_indices", array(skin_indices, "<i4", {n, 4})},
          {"skin_weights", array(weights, "<f4", {n, 4})},
          {"bind_matrix", array(bind_values, "<f4", {4, 4})},
          {"bind_matrix_inverse", array(bind_inverse_values, "<f4", {4, 4})},
          {"mesh_matrix_world", array(mesh_values, "<f4", {4, 4})},
          {"template_vertices_world", array(template_vertices, "<f4", {n, 3})},
          {"bone_names", object_string_array(names)},
          {"bone_match_names", object_string_array(match_names)},
          {"bone_parents", array(bone_parents, "<i4", {b})},
          {"bone_parent_world", array(parent_world, "<f4", {b, 4, 4})},
          {"bone_rest_positions", array(rest_positions, "<f4", {b, 3})},
          {"bone_rest_quaternions", array(rest_quaternions, "<f4", {b, 4})},
          {"bone_rest_scales", array(rest_scales, "<f4", {b, 3})},
          {"bone_inverse_matrices", array(inverse_matrices, "<f4", {b, 4, 4})},
          {"bone_rest_world_matrices", array(rest_world, "<f4", {b, 4, 4})}};
}
} // namespace umr
