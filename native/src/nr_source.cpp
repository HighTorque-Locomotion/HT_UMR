#include "umr/nr_source.hpp"
#include "umr/numerics.hpp"
#include "umr/pickle.hpp"
#include "umr/smplx.hpp"
#include "umr/unicode.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <numbers>
#include <sstream>
namespace umr {
namespace {
std::string trim(const std::string &s) {
  auto a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
  return a == s.npos ? "" : s.substr(a, b - a + 1);
}
std::vector<std::string> split(const std::string &s) {
  std::istringstream in(s);
  std::vector<std::string> v;
  std::string word;
  while (in >> word)
    v.push_back(word);
  return v;
}
std::string upper(std::string s) {
  for (char &c : s)
    c = std::toupper(static_cast<unsigned char>(c));
  return s;
}
template <class T>
Array array(const std::vector<T> &v, const char *d, std::vector<size_t> shape) {
  std::vector<std::byte> b(v.size() * sizeof(T));
  std::memcpy(b.data(), v.data(), b.size());
  return make_array(d, std::move(shape), false, std::move(b));
}
const Array &field(const Cache &c, const std::string &key) {
  for (auto &[k, a] : c)
    if (k == key)
      return a;
  throw Error("KeyError", key);
}
std::array<double, 4> euler(const std::vector<int> &axes,
                            const std::vector<double> &angles) {
  if (axes.empty())
    return {0, 0, 0, 1};
  if (axes.size() > 3)
    throw Error("ValueError", "Expected up to three Euler axes");
  std::array<double, 4> q{};
  for (size_t k = 0; k < axes.size(); ++k) {
    int axis = axes[k];
    if (axis < 0 || (k && axis == axes[k - 1]))
      throw Error("ValueError", "Invalid Euler axis sequence");
    double angle = angles[k] * (std::numbers::pi / 180.);
    std::array<double, 4> r{};
    r[3] = std::cos(angle / 2.);
    r[axis] = std::sin(angle / 2.);
    if (!k)
      q = r;
    else {
      auto p = q;
      std::array<double, 3> cross{p[1] * r[2] - p[2] * r[1],
                                  p[2] * r[0] - p[0] * r[2],
                                  p[0] * r[1] - p[1] * r[0]};
      for (int j = 0; j < 3; ++j)
        q[j] = p[3] * r[j] + r[3] * p[j] + cross[j];
      q[3] = p[3] * r[3] - p[0] * r[0] - p[1] * r[1] - p[2] * r[2];
    }
  }
  return q;
}
std::array<double, 16> compose(const double *p, const double *input,
                               const double *s) {
  double q[4];
  std::copy(input, input + 4, q);
  double norm =
      std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  if (norm == 0)
    throw Error("ValueError", "Found zero norm quaternion");
  for (auto &v : q)
    v /= norm;
  double x = q[0], y = q[1], z = q[2], w = q[3], xx = x * x, yy = y * y,
         zz = z * z, ww = w * w, xy = x * y, zw = z * w, xz = x * z, yw = y * w,
         yz = y * z, xw = x * w;
  std::array<double, 16> m{xx - yy - zz + ww,
                           2 * (xy - zw),
                           2 * (xz + yw),
                           p[0],
                           2 * (xy + zw),
                           -xx + yy - zz + ww,
                           2 * (yz - xw),
                           p[1],
                           2 * (xz - yw),
                           2 * (yz + xw),
                           -xx - yy + zz + ww,
                           p[2],
                           0,
                           0,
                           0,
                           1};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      m[i * 4 + j] *= s[j];
  return m;
}
} // namespace
NrBvh read_nr_bvh(const std::filesystem::path &path) {
  std::ifstream f(path);
  if (!f)
    throw Error("FileNotFoundError", path.string());
  std::vector<std::string> lines;
  std::string line;
  while (std::getline(f, line))
    lines.push_back(line);
  size_t index = 0;
  auto next = [&]() {
    while (index < lines.size() && trim(lines[index]).empty())
      ++index;
    if (index >= lines.size())
      throw Error("IndexError", "BVH line index out of range");
    return trim(lines[index]);
  };
  NrBvh out;
  std::function<void(std::string, int)> parse = [&](std::string first,
                                                    int parent) {
    auto tokens = split(first);
    bool end = upper(tokens.at(0)) == "END";
    NrBvhNode node;
    node.name = end ? (parent >= 0 ? out.nodes.at(parent).name + "_End" : "End")
                    : tokens.at(1);
    node.parent = parent;
    node.channel_start = out.width;
    size_t id = out.nodes.size();
    out.nodes.push_back(node);
    if (next() != "{")
      throw Error("ValueError", "Expected '{' after " + first);
    ++index;
    auto offsets = split(next());
    if (offsets.empty() || upper(offsets[0]) != "OFFSET")
      throw Error("ValueError", "Expected OFFSET");
    if (offsets.size() < 4)
      throw Error("ValueError", "BVH OFFSET has fewer than three values");
    for (int k = 0; k < 3; ++k)
      out.nodes[id].offset[k] = std::stod(offsets[k + 1]);
    ++index;
    if (!end) {
      auto c = split(next());
      if (c.at(0) != "CHANNELS")
        throw Error("ValueError", "Expected CHANNELS");
      size_t count = std::stoull(c.at(1));
      for (size_t k = 2; k < std::min(c.size(), count + 2); ++k)
        out.nodes[id].channels.push_back(c[k]);
      out.nodes[id].channel_start = out.width;
      out.width += count;
      ++index;
    }
    while (true) {
      auto s = next();
      ++index;
      if (s == "}")
        break;
      parse(s, int(id));
    }
  };
  if (upper(next()) != "HIERARCHY")
    throw Error("ValueError", "BVH must start with HIERARCHY");
  ++index;
  auto first = next();
  ++index;
  parse(first, -1);
  if (upper(next()) != "MOTION")
    throw Error("ValueError", "Expected MOTION");
  ++index;
  auto colon = [&](const std::string &s) {
    auto i = s.find(':');
    if (i == s.npos)
      throw Error("IndexError", "Missing BVH header colon");
    return trim(s.substr(i + 1));
  };
  out.frames = std::stoull(colon(lines.at(index++)));
  out.frame_time = std::stod(colon(lines.at(index++)));
  size_t rows = 0;
  while (index < lines.size() && rows < out.frames) {
    auto row = lines[index++];
    auto comment = row.find('#');
    if (comment != row.npos)
      row.resize(comment);
    auto tokens = split(row);
    if (tokens.empty())
      continue;
    if (tokens.size() != out.width)
      throw Error("ValueError", "BVH values shape mismatch");
    for (auto &s : tokens)
      out.values.push_back(std::stod(s));
    ++rows;
  }
  if (rows != out.frames)
    throw Error("ValueError", "BVH values frame count mismatch");
  return out;
}
Cache nr_bvh_tracks(const NrBvh &b, const std::vector<int32_t> &frames) {
  Cache out;
  for (auto &node : b.nodes) {
    if (node.channels.empty())
      continue;
    bool has_pos = false;
    for (auto &ch : node.channels)
      has_pos |= ch.ends_with("position");
    std::vector<double> positions, quaternions;
    for (int32_t raw : frames) {
      int64_t frame = raw;
      if (frame < 0)
        frame += b.frames;
      if (frame < 0 || size_t(frame) >= b.frames)
        throw Error("IndexError", "BVH frame index out of bounds");
      auto p = has_pos ? std::array<double, 3>{} : node.offset;
      std::vector<int> axes;
      std::vector<double> angles;
      for (size_t k = 0; k < node.channels.size(); ++k) {
        auto &ch = node.channels[k];
        int axis = ch.empty()     ? -1
                   : ch[0] == 'X' ? 0
                   : ch[0] == 'Y' ? 1
                   : ch[0] == 'Z' ? 2
                                  : -1;
        double value = b.values.at(frame * b.width + node.channel_start + k);
        if (ch.ends_with("position")) {
          if (axis < 0)
            throw Error("ValueError", "Invalid position axis");
          p[axis] = value;
        } else if (ch.ends_with("rotation")) {
          axes.push_back(axis);
          angles.push_back(value);
        }
      }
      auto q = euler(axes, angles);
      positions.insert(positions.end(), p.begin(), p.end());
      quaternions.insert(quaternions.end(), q.begin(), q.end());
    }
    // Python dictionary assignment keeps insertion order and overwrites
    // duplicate names.
    auto set = [&](std::string key, Array a) {
      for (auto &[k, v] : out)
        if (k == key) {
          v = std::move(a);
          return;
        }
      out.emplace_back(key, std::move(a));
    };
    set(node.name + "/positions", array(positions, "<f8", {frames.size(), 3}));
    set(node.name + "/quaternions",
        array(quaternions, "<f8", {frames.size(), 4}));
  }
  return out;
}
std::vector<double> nr_bone_world_matrices(const Cache &asset, const NrBvh &b,
                                           const std::vector<int32_t> &frames) {
  auto tracks = nr_bvh_tracks(b, frames);
  auto names_array = field(asset, "bone_match_names");
  std::vector<std::string> names;
  if (names_array.dtype.at(1) == 'O') {
    auto decoded = decode_pickle(std::vector<std::byte>(
        names_array.data, names_array.data + names_array.nbytes));
    for (auto &value : decoded->items)
      names.push_back(value->text);
  } else
    for (size_t i = 0; i < names_array.shape.at(0); ++i) {
      auto a = names_array;
      a.shape.clear();
      a.data += i * a.itemsize;
      a.nbytes = a.itemsize;
      names.push_back(unicode_scalar_text(a));
    }
  auto parents =
      array_tensor(field(asset, "bone_parents")).to(at::kInt).contiguous();
  auto positions = array_tensor(field(asset, "bone_rest_positions"))
                       .to(at::kDouble)
                       .contiguous(),
       quaternions = array_tensor(field(asset, "bone_rest_quaternions"))
                         .to(at::kDouble)
                         .contiguous(),
       scales = array_tensor(field(asset, "bone_rest_scales"))
                    .to(at::kDouble)
                    .contiguous(),
       parent_world = array_tensor(field(asset, "bone_parent_world"))
                          .to(at::kDouble)
                          .contiguous();
  std::vector<double> out(frames.size() * names.size() * 16);
  for (size_t bone = 0; bone < names.size(); ++bone) {
    int parent = parents.data_ptr<int>()[bone];
    const Array *tp = nullptr, *tq = nullptr;
    for (auto &[k, a] : tracks) {
      if (k == names[bone] + "/positions")
        tp = &a;
      if (k == names[bone] + "/quaternions")
        tq = &a;
    }
    for (size_t frame = 0; frame < frames.size(); ++frame) {
      auto p = parent >= 0 || !tp
                   ? positions.data_ptr<double>() + bone * 3
                   : reinterpret_cast<const double *>(tp->data) + frame * 3;
      auto q = tq ? reinterpret_cast<const double *>(tq->data) + frame * 4
                  : quaternions.data_ptr<double>() + bone * 4;
      auto local = compose(p, q, scales.data_ptr<double>() + bone * 3);
      auto world = parent >= 0
                       ? out.data() + (frame * names.size() + parent) * 16
                       : parent_world.data_ptr<double>() + bone * 16;
      auto product = matmul({world, 4, 4, 4, 1}, {local.data(), 4, 4, 4, 1});
      std::copy(product.begin(), product.end(),
                out.begin() + (frame * names.size() + bone) * 16);
    }
  }
  return out;
}
} // namespace umr
namespace umr {
std::vector<Float3> nr_skin_vertices(const Cache &asset,
                                     const std::vector<double> &world,
                                     size_t frames,
                                     const std::vector<int32_t> &ids) {
  auto tensor = [&](const char *k) {
    return array_tensor(field(asset, k)).to(at::kDouble).contiguous();
  };
  auto positions = tensor("positions"), weights = tensor("skin_weights"),
       inverse = tensor("bone_inverse_matrices"), bind = tensor("bind_matrix"),
       bind_inv = tensor("bind_matrix_inverse"),
       mesh = tensor("mesh_matrix_world");
  auto indices =
      array_tensor(field(asset, "skin_indices")).to(at::kInt).contiguous();
  size_t bones = inverse.size(0);
  if (world.size() != frames * bones * 16)
    throw Error("ValueError", "NR bone world shape mismatch");
  auto mv = [](const double *m, const double *v) {
    std::array<double, 4> r{};
    for (int i = 0; i < 4; ++i)
      for (int k = 0; k < 4; ++k)
        r[i] += m[i * 4 + k] * v[k];
    return r;
  };
  std::vector<Float3> out(frames * ids.size());
  for (size_t v = 0; v < ids.size(); ++v) {
    int64_t id = ids[v];
    if (id < 0)
      id += positions.size(0);
    if (id < 0 || id >= positions.size(0))
      throw Error("IndexError", "NR vertex index out of bounds");
    auto pos = positions.data_ptr<double>() + id * 3;
    double homogeneous[4] = {pos[0], pos[1], pos[2], 1.};
    auto bound = mv(bind.data_ptr<double>(), homogeneous);
    std::array<std::array<double, 4>, 4> local;
    for (int k = 0; k < 4; ++k) {
      int bone = indices.data_ptr<int>()[id * 4 + k];
      if (bone < 0)
        bone += bones;
      if (bone < 0 || size_t(bone) >= bones)
        throw Error("IndexError", "NR influence bone index out of bounds");
      local[k] = mv(inverse.data_ptr<double>() + bone * 16, bound.data());
    }
    for (size_t frame = 0; frame < frames; ++frame) {
      std::array<double, 4> weighted{};
      for (int k = 0; k < 4; ++k) {
        int bone = indices.data_ptr<int>()[id * 4 + k];
        if (bone < 0)
          bone += bones;
        auto transformed =
            mv(world.data() + (frame * bones + bone) * 16, local[k].data());
        for (int j = 0; j < 4; ++j)
          weighted[j] +=
              transformed[j] * weights.data_ptr<double>()[id * 4 + k];
      }
      auto local_point = mv(bind_inv.data_ptr<double>(), weighted.data()),
           point = mv(mesh.data_ptr<double>(), local_point.data());
      for (int j = 0; j < 3; ++j)
        out[frame * ids.size() + v][j] = float(point[j]) * .01f;
    }
  }
  return out;
}
NrSurface nr_skin_surface(const Cache &asset, const NrBvh &bvh,
                          const std::vector<int32_t> &frames,
                          const std::vector<Face> &faces,
                          const MeshBinding &binding, size_t chunk_size) {
  std::vector<int32_t> ids;
  for (int f : binding.face_ids)
    for (int v : faces.at(f))
      ids.push_back(v);
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  std::vector<Face> remapped;
  for (int f : binding.face_ids) {
    Face r;
    for (int k = 0; k < 3; ++k)
      r[k] = std::lower_bound(ids.begin(), ids.end(), faces.at(f)[k]) -
             ids.begin();
    remapped.push_back(r);
  }
  const size_t slots = remapped.size(),
               bones = field(asset, "bone_parents").shape[0];
  NrSurface out;
  out.points.resize(frames.size() * slots);
  out.normals.resize(out.points.size());
  out.joints.resize(frames.size() * bones);
  chunk_size = std::max(size_t(1), chunk_size);
  for (size_t start = 0; start < frames.size(); start += chunk_size) {
    size_t end = std::min(frames.size(), start + chunk_size);
    std::vector<int32_t> chunk(frames.begin() + start, frames.begin() + end);
    auto world = nr_bone_world_matrices(asset, bvh, chunk);
    auto vertices = nr_skin_vertices(asset, world, chunk.size(), ids);
    for (size_t f = 0; f < chunk.size(); ++f) {
      for (size_t b = 0; b < bones; ++b)
        for (int k = 0; k < 3; ++k)
          out.joints[(start + f) * bones + b][k] =
              float(world[(f * bones + b) * 16 + k * 4 + 3]) * .01f;
      for (size_t slot = 0; slot < slots; ++slot) {
        auto a = vertices[f * ids.size() + remapped[slot][0]];
        auto b = vertices[f * ids.size() + remapped[slot][1]];
        auto c = vertices[f * ids.size() + remapped[slot][2]];
        auto &p = out.points[(start + f) * slots + slot];
        Float3 u, v;
        for (int k = 0; k < 3; ++k) {
          p[k] = a[k] * binding.bary[slot][0] + b[k] * binding.bary[slot][1] +
                 c[k] * binding.bary[slot][2];
          u[k] = b[k] - a[k];
          v[k] = c[k] - a[k];
        }
        Float3 n{u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
                 u[0] * v[1] - u[1] * v[0]};
        float norm = std::max(
            std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]), 1e-12f);
        for (int k = 0; k < 3; ++k)
          out.normals[(start + f) * slots + slot][k] = n[k] / norm;
      }
    }
  }
  return out;
}
std::vector<Float3> nr_transport_vectors(const Cache &asset, const NrBvh &bvh,
                                         const std::vector<int32_t> &frames,
                                         const std::vector<Float3> &reference,
                                         const std::vector<Face> &faces,
                                         const MeshBinding &binding,
                                         const std::vector<Float3> &vectors,
                                         size_t chunk_size) {
  using D3 = std::array<double, 3>;
  auto normalize = [](D3 p) {
    double length =
        std::max(std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]), 1e-12);
    for (auto &x : p)
      x /= length;
    return p;
  };
  auto cross = [](D3 a, D3 b) {
    return D3{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
              a[0] * b[1] - a[1] * b[0]};
  };
  auto basis = [&](const Float3 &a, const Float3 &b, const Float3 &c) {
    D3 u, v;
    for (int k = 0; k < 3; ++k) {
      u[k] = double(b[k]) - a[k];
      v[k] = double(c[k]) - a[k];
    }
    auto edge = normalize(u), normal = normalize(cross(u, v)),
         tangent = normalize(cross(normal, edge));
    std::array<double, 9> out;
    for (int k = 0; k < 3; ++k) {
      out[k * 3] = edge[k];
      out[k * 3 + 1] = tangent[k];
      out[k * 3 + 2] = normal[k];
    }
    return out;
  };
  std::vector<int32_t> ids;
  for (int face : binding.face_ids)
    for (int v : faces.at(face))
      ids.push_back(v);
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  std::vector<Face> mapped;
  std::vector<std::array<double, 9>> templates;
  std::vector<D3> normals;
  for (size_t slot = 0; slot < binding.face_ids.size(); ++slot) {
    auto face = faces.at(binding.face_ids[slot]);
    Face map;
    for (int k = 0; k < 3; ++k)
      map[k] = std::lower_bound(ids.begin(), ids.end(), face[k]) - ids.begin();
    mapped.push_back(map);
    templates.push_back(basis(reference.at(face[0]), reference.at(face[1]),
                              reference.at(face[2])));
    normals.push_back(normalize(
        {vectors.at(slot)[0], vectors.at(slot)[1], vectors.at(slot)[2]}));
  }
  const size_t slots = mapped.size();
  std::vector<Float3> result(frames.size() * slots);
  chunk_size = std::max(size_t(1), chunk_size);
  for (size_t start = 0; start < frames.size(); start += chunk_size) {
    size_t end = std::min(frames.size(), start + chunk_size);
    std::vector<int32_t> chunk(frames.begin() + start, frames.begin() + end);
    auto world = nr_bone_world_matrices(asset, bvh, chunk);
    auto vertices = nr_skin_vertices(asset, world, chunk.size(), ids);
    for (size_t f = 0; f < chunk.size(); ++f)
      for (size_t slot = 0; slot < slots; ++slot) {
        auto face = mapped[slot];
        auto offset = f * ids.size();
        auto dynamic =
            basis(vertices[offset + face[0]], vertices[offset + face[1]],
                  vertices[offset + face[2]]);
        std::array<double, 9> rotation{};
        for (int i = 0; i < 3; ++i)
          for (int k = 0; k < 3; ++k)
            for (int j = 0; j < 3; ++j)
              rotation[i * 3 + k] +=
                  dynamic[i * 3 + j] * templates[slot][k * 3 + j];
        D3 target{};
        for (int i = 0; i < 3; ++i)
          for (int j = 0; j < 3; ++j)
            target[i] += rotation[i * 3 + j] * normals[slot][j];
        target = normalize(target);
        for (int k = 0; k < 3; ++k)
          result[(start + f) * slots + slot][k] = float(target[k]);
      }
  }
  return result;
}
} // namespace umr
