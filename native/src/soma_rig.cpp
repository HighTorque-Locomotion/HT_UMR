// SOMA-X io.py numeric rig loading and procedural public-joint pruning.
#include "umr/soma_rig.hpp"
#include "umr/smplx.hpp"
#include "umr/unicode.hpp"
#include "umr/value.hpp"
#include <ATen/TensorIndexing.h>
#include <fstream>
#include <map>
#include <regex>
#include <set>
namespace umr {
using at::indexing::Slice;
namespace {
std::string block(const std::string &s, const std::string &key) {
  auto start = s.find(key);
  if (start == std::string::npos)
    throw Error("KeyError", key);
  auto eq = s.find('=', start), a = s.find('[', eq);
  if (a == std::string::npos)
    throw Error("ValueError", "Missing USDA array");
  bool quoted = false;
  int depth = 0;
  for (size_t i = a; i < s.size(); ++i) {
    if (s[i] == '"' && (i == 0 || s[i - 1] != '\\'))
      quoted = !quoted;
    if (quoted)
      continue;
    if (s[i] == '[')
      ++depth;
    if (s[i] == ']' && !--depth)
      return s.substr(a, i - a + 1);
  }
  throw Error("ValueError", "Unterminated USDA array");
}
std::string prim(const std::string &s, const std::string &definition) {
  auto a = s.find(definition);
  if (a == std::string::npos)
    throw Error("ValueError", "Missing USDA prim: " + definition);
  auto b = s.find("\n", a);
  auto end = s.find("def ", b);
  return s.substr(a, end == std::string::npos ? end : end - a);
}
std::vector<std::string> strings(const std::string &s) {
  std::regex re("\"([^\"]+)\"");
  std::vector<std::string> out;
  for (std::sregex_iterator i(s.begin(), s.end(), re), end; i != end; ++i)
    out.push_back((*i)[1]);
  return out;
}
template <class T> std::vector<T> nums(const std::string &s) {
  std::regex re(R"([-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?)");
  std::vector<T> out;
  for (std::sregex_iterator i(s.begin(), s.end(), re), end; i != end; ++i)
    out.push_back(T(std::stod(i->str())));
  return out;
}
template <class T> at::Tensor tensor(std::vector<T> x, at::ScalarType dtype) {
  return at::from_blob(x.data(), {int64_t(x.size())}, dtype).clone();
}
std::vector<std::string> names(const Array &a) {
  std::vector<std::string> out;
  for (size_t i = 0; i < a.shape.at(0); ++i) {
    auto x = a;
    x.shape = {};
    x.strides = {};
    x.data += i * a.strides[0];
    x.nbytes = x.itemsize;
    out.push_back(unicode_scalar_text(x));
  }
  return out;
}
void sparse(Cache &out, at::Tensor w) {
  w = w.contiguous();
  auto n = w.size(0), j = w.size(1);
  std::vector<float> v;
  std::vector<int32_t> ids, ptr{0};
  for (int64_t col = 0; col < j; ++col) {
    for (int64_t row = 0; row < n; ++row) {
      float x = w.data_ptr<float>()[row * j + col];
      if (x != 0) {
        v.push_back(x);
        ids.push_back(row);
      }
    }
    ptr.push_back(v.size());
  }
  auto set = [&](std::string k, Array a) {
    for (auto &[key, b] : out)
      if (key == k) {
        b = std::move(a);
        return;
      }
    out.emplace_back(k, std::move(a));
  };
  set("skinning_weights_data", tensor_array(tensor(v, at::kFloat)));
  set("skinning_weights_indices", tensor_array(tensor(ids, at::kInt)));
  set("skinning_weights_indptr", tensor_array(tensor(ptr, at::kInt)));
  set("skinning_weights_shape",
      tensor_array(
          tensor(std::vector<int32_t>{int32_t(n), int32_t(j)}, at::kInt)));
}
} // namespace
at::Tensor soma_usd_matrix(const Array &array) {
  // Cache stores NPY-compatible contiguous values. USD matrix batches are
  // individually transposed, a non-NPY layout that must be restored before
  // native arithmetic to preserve CUDA dispatch and rounding.
  return array_tensor(array).transpose(-2, -1).contiguous().transpose(-2, -1);
}
at::Tensor soma_levelorder(at::Tensor local,
                           const std::vector<int64_t> &parents) {
  bool single = local.dim() == 3;
  if (single)
    local = local.unsqueeze(0);
  auto world = local.clone();
  auto B = local.size(0), M = local.size(-1);
  std::vector<int64_t> depth(parents.size(), 0);
  int64_t maxdepth = 0;
  for (size_t i = 1; i < parents.size(); ++i) {
    if (parents[i] < 0 || size_t(parents[i]) >= i)
      throw Error("ValueError", "Non-topological SOMA hierarchy");
    depth[i] = depth[parents[i]] + 1;
    maxdepth = std::max(maxdepth, depth[i]);
  }
  for (int64_t d = 1; d <= maxdepth; ++d) {
    std::vector<int64_t> js, ps;
    for (size_t i = 0; i < parents.size(); ++i)
      if (depth[i] == d) {
        js.push_back(i);
        ps.push_back(parents[i]);
      }
    auto j = tensor(js, at::kLong).to(local.device()),
         p = tensor(ps, at::kLong).to(local.device());
    auto n = int64_t(js.size());
    world.index_put_({Slice(), j},
                     at::bmm(world.index({Slice(), p}).reshape({B * n, M, M}),
                             local.index({Slice(), j}).reshape({B * n, M, M}))
                         .reshape({B, n, M, M}));
  }
  return single ? world[0] : world;
}
at::Tensor soma_world_to_local(at::Tensor world,
                               const std::vector<int64_t> &p) {
  bool single = world.dim() == 3;
  if (single)
    world = world.unsqueeze(0);
  auto r = world.index({Slice(), Slice(), Slice(0, 3), Slice(0, 3)})
               .transpose(-2, -1);
  auto t =
      -at::matmul(r, world.index({Slice(), Slice(), Slice(0, 3), Slice(3, 4)}));
  auto inv = at::zeros_like(world);
  inv.index_put_({Slice(), Slice(), Slice(0, 3), Slice(0, 3)}, r);
  inv.index_put_({Slice(), Slice(), Slice(0, 3), Slice(3, 4)}, t);
  inv.index_put_({Slice(), Slice(), 3, 3}, 1);
  auto ids = tensor(p, at::kLong).to(world.device());
  auto local = at::matmul(inv.index_select(1, ids), world);
  for (size_t i = 0; i < p.size(); ++i)
    if (p[i] == int64_t(i))
      local.select(1, i).copy_(world.select(1, i));
  return single ? local[0] : local;
}
at::Tensor soma_local_to_world(at::Tensor local,
                               const std::vector<int64_t> &p) {
  bool single = local.dim() == 3;
  if (single)
    local = local.unsqueeze(0);
  std::vector<at::Tensor> out{local.select(1, 0)};
  for (size_t i = 1; i < p.size(); ++i) {
    if (p[i] < 0 || size_t(p[i]) >= i)
      throw Error("ValueError", "Non-topological SOMA hierarchy");
    out.push_back(at::matmul(out[p[i]], local.select(1, i)));
  }
  auto result = at::stack(out, 1);
  return single ? result[0] : result;
}
Cache read_soma_template_rig(const std::filesystem::path &path,
                             const std::string &mesh) {
  std::ifstream file(path);
  if (!file)
    throw Error("FileNotFoundError", path.string());
  std::string text{std::istreambuf_iterator<char>(file), {}};
  auto skel = prim(text, "def Skeleton "),
       skin = prim(text, "def Mesh \"" + mesh + "\"");
  auto paths = strings(block(skel, "token[] joints"));
  std::vector<std::string> shorts;
  std::map<std::string, int64_t> lookup;
  for (size_t i = 0; i < paths.size(); ++i)
    lookup[paths[i]] = i;
  std::vector<int64_t> parents;
  for (auto &s : paths) {
    auto slash = s.rfind('/');
    shorts.push_back(slash == std::string::npos ? s : s.substr(slash + 1));
    auto p = lookup.find(slash == std::string::npos ? "" : s.substr(0, slash));
    parents.push_back(p == lookup.end() ? 0 : p->second);
  }
  auto j = int64_t(paths.size());
  auto bind =
      tensor(nums<float>(block(skel, "matrix4d[] bindTransforms")), at::kFloat)
          .reshape({j, 4, 4})
          .transpose(-2, -1);
  auto local =
      tensor(nums<float>(block(skel, "matrix4d[] restTransforms")), at::kFloat)
          .reshape({j, 4, 4})
          .transpose(-2, -1);
  auto world = soma_local_to_world(local, parents);
  auto points = tensor(nums<float>(block(skin, "point3f[] points")), at::kFloat)
                    .reshape({-1, 3});
  auto n = points.size(0);
  auto indices = nums<int32_t>(block(skin, "int[] primvars:skel:jointIndices"));
  auto weights = nums<float>(block(skin, "float[] primvars:skel:jointWeights"));
  if (!n || indices.size() % n || indices.size() != weights.size())
    throw Error("ValueError", "Invalid USDA skinning size");
  auto width = indices.size() / n;
  auto joint_paths = strings(block(skin, "token[] skel:joints"));
  std::vector<int64_t> map;
  for (auto &s : joint_paths) {
    auto it = lookup.find(s);
    map.push_back(it == lookup.end() ? -1 : it->second);
  }
  auto w = at::zeros({n, j}, at::kFloat);
  for (size_t i = 0; i < indices.size(); ++i) {
    auto id = indices[i];
    if (id < 0)
      id += map.size();
    if (id < 0 || size_t(id) >= map.size())
      throw Error("IndexError", "USDA skin joint index out of range");
    auto joint = map[id];
    if (weights[i] > 0 && joint >= 0)
      w.data_ptr<float>()[(i / width) * j + joint] += weights[i];
  }
  Cache out{
      {"joint_names", unicode_strings(shorts)},
      {"joint_parent_ids",
       tensor_array(tensor(parents, at::kLong).to(at::kInt))},
      {"bind_pose_world", tensor_array(bind)},
      {"bind_pose_local", tensor_array(soma_world_to_local(bind, parents))},
      {"t_pose_world", tensor_array(world)},
      {"t_pose_local", tensor_array(local)},
      {"bind_shape", tensor_array(points)}};
  sparse(out, w);
  out.emplace_back(
      "face_vert_indices",
      tensor_array(tensor(nums<int32_t>(block(skin, "int[] faceVertexIndices")),
                          at::kInt)));
  out.emplace_back(
      "face_vert_counts",
      tensor_array(tensor(nums<int32_t>(block(skin, "int[] faceVertexCounts")),
                          at::kInt)));
  return out;
}
Cache soma_public_rig(const Cache &input,
                      const std::vector<std::string> &public_names) {
  std::map<std::string, Array> a(input.begin(), input.end());
  auto old_names = names(a.at("joint_names"));
  auto p = array_tensor(a.at("joint_parent_ids")).to(at::kLong).contiguous();
  std::vector<int64_t> parents(p.data_ptr<int64_t>(),
                               p.data_ptr<int64_t>() + p.numel()),
      keep;
  std::map<int64_t, int64_t> mapped;
  for (auto &name : public_names) {
    auto it = std::find(old_names.begin(), old_names.end(), name);
    if (it == old_names.end())
      throw Error("ValueError",
                  "Template rig missing public SOMA joint: " + name);
    keep.push_back(it - old_names.begin());
    mapped[keep.back()] = keep.size() - 1;
  }
  if (mapped.size() == old_names.size())
    return input;
  auto nearest = [&](int64_t i) {
    auto parent = parents.at(i);
    size_t steps = 0;
    while (!mapped.contains(parent) && parent != parents.at(parent)) {
      parent = parents[parent];
      if (++steps > parents.size())
        throw Error("ValueError", "Cyclic SOMA hierarchy");
    }
    return parent;
  };
  std::vector<int64_t> newp;
  for (size_t index = 0; index < keep.size(); ++index) {
    auto id = keep[index];
    newp.push_back(parents.at(id) == id ? int64_t(index)
                                        : mapped.at(nearest(id)));
  }
  auto shape = array_tensor(a.at("skinning_weights_shape")).to(at::kLong);
  if (shape.dim() != 1 || shape.numel() != 2 || shape[0].item<int64_t>() < 0 ||
      shape[1].item<int64_t>() != int64_t(old_names.size()))
    throw Error("ValueError", "Invalid SOMA CSC shape");
  auto w = at::zeros({shape[0].item<int64_t>(), shape[1].item<int64_t>()},
                     at::kFloat);
  auto data = array_tensor(a.at("skinning_weights_data"))
                  .to(at::kFloat)
                  .contiguous(),
       indices = array_tensor(a.at("skinning_weights_indices"))
                     .to(at::kLong)
                     .contiguous(),
       ptr = array_tensor(a.at("skinning_weights_indptr"))
                 .to(at::kLong)
                 .contiguous();
  if (data.dim() != 1 || indices.dim() != 1 || ptr.dim() != 1 ||
      data.numel() != indices.numel() || ptr.numel() != w.size(1) + 1 ||
      ptr[0].item<int64_t>() != 0)
    throw Error("ValueError", "Invalid SOMA CSC array shapes");
  auto pointers = ptr.data_ptr<int64_t>();
  for (int64_t j = 0; j < w.size(1); ++j)
    if (pointers[j] < 0 || pointers[j + 1] < pointers[j] ||
        pointers[j + 1] > data.numel())
      throw Error("ValueError", "Invalid SOMA CSC indptr");
  for (int64_t k = 0; k < pointers[w.size(1)]; ++k)
    if (indices.data_ptr<int64_t>()[k] < 0 ||
        indices.data_ptr<int64_t>()[k] >= w.size(0))
      throw Error("ValueError", "Invalid SOMA CSC row");
  for (int64_t j = 0; j < w.size(1); ++j)
    for (auto k = ptr.data_ptr<int64_t>()[j];
         k < ptr.data_ptr<int64_t>()[j + 1]; ++k)
      w.data_ptr<float>()[indices.data_ptr<int64_t>()[k] * w.size(1) + j] +=
          data.data_ptr<float>()[k];
  for (size_t j = 0; j < old_names.size(); ++j)
    if (!mapped.contains(j))
      w.select(1, nearest(j)).add_(w.select(1, j));
  auto ids = tensor(keep, at::kLong);
  w = w.index_select(1, ids);
  auto bind = array_tensor(a.at("bind_pose_world")).index_select(0, ids),
       tpose = array_tensor(a.at("t_pose_world")).index_select(0, ids);
  Cache out = input;
  auto set = [&](std::string key, Array v) {
    for (auto &[k, a] : out)
      if (k == key) {
        a = std::move(v);
        return;
      }
  };
  set("joint_names", unicode_strings(public_names));
  set("joint_parent_ids", tensor_array(tensor(newp, at::kLong).to(at::kInt)));
  set("bind_pose_world", tensor_array(bind));
  set("t_pose_world", tensor_array(tpose));
  set("bind_pose_local", tensor_array(soma_world_to_local(bind, newp)));
  set("t_pose_local", tensor_array(soma_world_to_local(tpose, newp)));
  sparse(out, w);
  return out;
}
} // namespace umr
