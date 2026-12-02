#include "umr/soma_body.hpp"
#include "umr/numerics.hpp"
#include "umr/smplx.hpp"
#include "umr/unicode.hpp"
#include <algorithm>
#include <cstring>
#include <map>
extern "C" void dgesv_64_(const int64_t *, const int64_t *, double *,
                          const int64_t *, int64_t *, double *, const int64_t *,
                          int64_t *);
namespace umr {
namespace {
std::vector<double> inverse(const double *a) {
  double matrix[16], rhs[16]{};
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c)
      matrix[c * 4 + r] = a[r * 4 + c];
  for (int i = 0; i < 4; ++i)
    rhs[i * 4 + i] = 1.;
  int64_t n = 4, nrhs = 4, piv[4], info;
  dgesv_64_(&n, &nrhs, matrix, &n, piv, rhs, &n, &info);
  if (info)
    throw Error("LinAlgError", "Singular matrix");
  std::vector<double> out(16);
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c)
      out[r * 4 + c] = rhs[c * 4 + r];
  return out;
}
std::map<std::string, Array> fields(const SomaRaw &v) {
  return {v.arrays.begin(), v.arrays.end()};
}
std::vector<std::string> names(const Array &a) {
  std::vector<std::string> out;
  for (size_t i = 0; i < a.shape.at(0); ++i) {
    Array scalar = a;
    scalar.shape = {};
    scalar.strides = {};
    scalar.data = a.data + i * a.strides[0];
    scalar.nbytes = a.itemsize;
    out.push_back(unicode_scalar_text(scalar));
  }
  return out;
}
at::Tensor f64(const Array &a) {
  return array_tensor(a).to(at::kDouble).contiguous();
}
at::Tensor i64(const Array &a) {
  return array_tensor(a).to(at::kLong).contiguous();
}
Array faces(const std::map<std::string, Array> &data, const std::string &lod) {
  for (auto &key : std::vector<std::string>{"triangles_" + lod, "faces_" + lod,
                                            "triangles", "faces"}) {
    auto it = data.find(key);
    if (it != data.end() && it->second.shape.size() == 2 &&
        it->second.shape[1] == 3)
      return tensor_array(array_tensor(it->second).to(at::kInt).contiguous());
  }
  auto ck = lod == "low" ? "face_vert_counts_low" : "face_vert_counts",
       ik = lod == "low" ? "face_vert_indices_low" : "face_vert_indices";
  if (!data.contains(ck) || !data.contains(ik))
    throw Error("KeyError",
                "Could not find SOMA " + lod + " faces in rig_data.");
  auto counts = i64(data.at(ck)), indices = i64(data.at(ik));
  std::vector<int32_t> out;
  size_t cursor = 0;
  for (int64_t i = 0; i < counts.numel(); ++i) {
    size_t end = std::min<size_t>(indices.numel(),
                                  cursor + counts.data_ptr<int64_t>()[i]);
    for (size_t j = cursor + 1; j + 1 < end; ++j) {
      out.push_back(indices.data_ptr<int64_t>()[cursor]);
      out.push_back(indices.data_ptr<int64_t>()[j]);
      out.push_back(indices.data_ptr<int64_t>()[j + 1]);
    }
    cursor += counts.data_ptr<int64_t>()[i];
  }
  auto t = at::empty({int64_t(out.size() / 3), 3}, at::kInt);
  std::memcpy(t.data_ptr<int>(), out.data(), out.size() * 4);
  return tensor_array(t);
}
} // namespace
std::filesystem::path resolve_soma_assets(const std::filesystem::path &root) {
  namespace fs = std::filesystem;
  std::vector<fs::path> candidates;
  if (auto p = std::getenv("UMR_SOMA_ASSETS_PATH"); p && *p)
    candidates.push_back(p);
  candidates.push_back(root / "sample_data/soma/soma_assets");
  candidates.push_back(root.parent_path().parent_path() / "SOMA-X/assets");
  candidates.push_back(root / "sample_data/bones-seed/soma_assets");
  if (auto p = std::getenv("HOME"))
    candidates.push_back(fs::path(p) /
                         "boneseed_soma_proportional_samples/soma_assets");
  std::set<std::string> required = {"bind_shape",
                                    "bind_pose_world",
                                    "t_pose_world",
                                    "joint_names",
                                    "skinning_weights_data",
                                    "skinning_weights_indices",
                                    "skinning_weights_indptr",
                                    "skinning_weights_shape"};
  for (auto &p : candidates)
    if (fs::exists(p / "SOMA_neutral.npz")) {
      auto data = load_cache_fields(p / "SOMA_neutral.npz", required);
      if (data.size() == required.size())
        return p;
    }
  throw Error("FileNotFoundError",
              "Complete SOMA bind/T-pose assets not found.");
}
SomaRaw load_soma_bind_template(const std::filesystem::path &assets,
                                std::string lod) {
  std::transform(lod.begin(), lod.end(), lod.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  std::map<std::string, Array> data;
  for (auto &[key, a] : load_cache(assets / "SOMA_neutral.npz"))
    data.emplace(key, a);
  if (lod != "mid" && lod != "low")
    throw Error("ValueError",
                "SOMA bind T-pose template lod must be 'mid' or 'low', got '" +
                    lod + "'");
  auto vertices = f64(data.at("bind_shape")) * .01;
  auto bind = f64(data.at("bind_pose_world")),
       pose = f64(data.at("t_pose_world"));
  auto joint_names = names(data.at("joint_names"));
  size_t n = vertices.size(0), joints = joint_names.size();
  if (vertices.dim() != 2 || vertices.size(1) != 3 ||
      bind.numel() != int64_t(joints * 16) ||
      pose.numel() != int64_t(joints * 16))
    throw Error("ValueError", "Invalid SOMA bind arrays");
  for (size_t j = 0; j < joints; ++j)
    for (int r = 0; r < 3; ++r) {
      bind.data_ptr<double>()[j * 16 + r * 4 + 3] *= .01;
      pose.data_ptr<double>()[j * 16 + r * 4 + 3] *= .01;
    }
  auto shape = i64(data.at("skinning_weights_shape")),
       index = i64(data.at("skinning_weights_indices")),
       ptr = i64(data.at("skinning_weights_indptr"));
  auto sparse = array_tensor(data.at("skinning_weights_data"));
  if (shape.dim() != 1 || shape.numel() != 2 || ptr.dim() != 1 ||
      index.dim() != 1 || sparse.dim() != 1)
    throw Error("ValueError", "Invalid SOMA CSC array shapes");
  int64_t rows = shape.data_ptr<int64_t>()[0],
          cols = shape.data_ptr<int64_t>()[1];
  if (rows < 0 || cols < 0)
    throw Error("ValueError", "Negative SOMA CSC shape");
  auto dense = at::zeros({rows, cols}, sparse.options());
  if (ptr.numel() != cols + 1)
    throw Error("ValueError", "Invalid SOMA CSC indptr");
  for (int64_t c = 0; c < cols; ++c)
    for (int64_t k = ptr.data_ptr<int64_t>()[c];
         k < ptr.data_ptr<int64_t>()[c + 1]; ++k) {
      if (k < 0 || k >= index.numel() || k >= sparse.numel())
        throw Error("ValueError", "Invalid SOMA CSC data");
      auto row = index.data_ptr<int64_t>()[k];
      if (row < 0 || row >= rows)
        throw Error("ValueError", "Invalid SOMA CSC row");
      dense[row][c].add_(sparse[k]);
    }
  auto weights = dense.to(at::kDouble);
  if (rows == int64_t(joints) && cols == int64_t(n))
    weights = weights.transpose(0, 1);
  if (weights.size(0) != int64_t(n) || weights.size(1) != int64_t(joints))
    throw Error("ValueError", "SOMA skinning weight shape mismatch");
  weights = weights.contiguous();
  auto output = at::zeros({int64_t(n), 3}, at::kDouble);
  for (size_t j = 0; j < joints; ++j) {
    auto inv = inverse(bind.data_ptr<double>() + j * 16);
    auto transform = matmul({pose.data_ptr<double>() + j * 16, 4, 4, 4, 1},
                            {inv.data(), 4, 4, 4, 1});
    std::vector<size_t> active;
    std::vector<double> points;
    for (size_t i = 0; i < n; ++i)
      if (weights.data_ptr<double>()[i * joints + j] > 1e-12) {
        active.push_back(i);
        points.insert(points.end(), vertices.data_ptr<double>() + i * 3,
                      vertices.data_ptr<double>() + i * 3 + 3);
      }
    auto posed = matmul({points.data(), active.size(), 3, 3, 1},
                        {transform.data(), 3, 3, 1, 4});
    for (size_t a = 0; a < active.size(); ++a)
      for (int k = 0; k < 3; ++k)
        output.data_ptr<double>()[active[a] * 3 + k] +=
            (posed[a * 3 + k] + transform[k * 4 + 3]) *
            weights.data_ptr<double>()[active[a] * joints + j];
  }
  output = output.to(at::kFloat);
  auto selected_points = output, selected_weights = weights;
  if (lod == "low") {
    auto ids = i64(data.at("lod_mid_to_low"));
    selected_points = output.index_select(0, ids);
    selected_weights = weights.index_select(0, ids);
  }
  SomaRaw result;
  result.metadata = Value::object();
  result.metadata.set("path",
                      Value::string((assets / "SOMA_neutral.npz").string()));
  Value labels = Value::array();
  for (auto &s : joint_names)
    labels.items.push_back(Value::string(s));
  result.metadata.set("joint_names", labels);
  result.metadata.set("joint_short_names", labels);
  result.metadata.set("pose", Value::string("tpose"));
  result.metadata.set("lod", Value::string(lod));
  result.arrays = {{"points", tensor_array(selected_points.contiguous())},
                   {"faces", faces(data, lod)},
                   {"skinning_weights",
                    tensor_array(selected_weights.to(at::kFloat).contiguous())},
                   {"bind_transforms", tensor_array(pose.to(at::kFloat))},
                   {"bind_shape", tensor_array(vertices.to(at::kFloat))},
                   {"bind_pose_world", tensor_array(bind.to(at::kFloat))},
                   {"t_pose_world", tensor_array(pose.to(at::kFloat))}};
  return result;
}

Cache soma_motion(const SomaRaw &sequence, const SomaRaw &body,
                  const std::vector<int32_t> &frames, int batch_size,
                  bool zero_fingers) {
  if (frames.empty())
    throw Error("ValueError", "need at least one array to concatenate");
  auto arrays = fields(body);
  auto points = f64(arrays.at("points")),
       weights = f64(arrays.at("skinning_weights")),
       bind = f64(arrays.at("bind_transforms"));
  if (points.dim() != 2 || points.size(1) != 3 || bind.dim() != 3 ||
      bind.size(1) != 4 || bind.size(2) != 4 || weights.dim() != 2)
    throw Error("ValueError", "Invalid SOMA motion body shapes");
  size_t vertices = points.size(0), joints = bind.size(0);
  auto *labels = body.metadata.find("joint_short_names");
  auto *source_labels = sequence.metadata.find("joint_names");
  if (!labels || !source_labels || labels->items.size() != joints ||
      weights.size(0) != int64_t(vertices) ||
      weights.size(1) != int64_t(joints))
    throw Error("ValueError", "SOMA motion joints/weights/names mismatch");
  std::map<std::string, size_t> lookup;
  auto &source_names = sequence.metadata.find("joint_names")->items;
  for (size_t i = 0; i < source_names.size(); ++i)
    lookup[source_names[i].text] = i;
  std::vector<size_t> mapping;
  for (auto &name : body.metadata.find("joint_short_names")->items) {
    if (!lookup.contains(name.text))
      throw Error("KeyError", "SOMA BVH joint '" + name.text +
                                  "' required by USD template was not found.");
    mapping.push_back(lookup.at(name.text));
  }
  auto global = soma_global_transforms(sequence, frames, zero_fingers);
  auto g = reinterpret_cast<const double *>(global.data);
  size_t source_joints = global.shape[1];
  std::vector<double> inverses(joints * 16);
  for (size_t j = 0; j < joints; ++j) {
    auto inv = inverse(bind.data_ptr<double>() + j * 16);
    std::copy(inv.begin(), inv.end(), inverses.begin() + j * 16);
  }
  auto output = at::empty({int64_t(frames.size()), int64_t(vertices), 3},
                          at::kFloat),
       outj =
           at::empty({int64_t(frames.size()), int64_t(joints), 3}, at::kFloat);
  size_t chunk = std::max(1, batch_size);
  for (size_t start = 0; start < frames.size(); start += chunk) {
    size_t count = std::min(chunk, frames.size() - start);
    std::vector<double> posed(count * vertices * 3, 0.);
    for (size_t j = 0; j < joints; ++j) {
      std::vector<size_t> active;
      for (size_t v = 0; v < vertices; ++v)
        if (weights.data_ptr<double>()[v * joints + j] > 0)
          active.push_back(v);
      for (size_t f = 0; f < count; ++f) {
        auto world = g + ((start + f) * source_joints + mapping[j]) * 16;
        for (int k = 0; k < 3; ++k)
          outj.data_ptr<float>()[((start + f) * joints + j) * 3 + k] =
              world[k * 4 + 3];
        auto transform =
            matmul({world, 4, 4, 4, 1}, {inverses.data() + j * 16, 4, 4, 4, 1});
        for (size_t v : active)
          for (int k = 0; k < 3; ++k) {
            double value = 0.;
            for (int a = 0; a < 3; ++a)
              value +=
                  transform[k * 4 + a] * points.data_ptr<double>()[v * 3 + a];
            value += transform[k * 4 + 3];
            posed[(f * vertices + v) * 3 + k] +=
                value * weights.data_ptr<double>()[v * joints + j];
          }
      }
    }
    for (size_t i = 0; i < posed.size(); ++i)
      output.data_ptr<float>()[start * vertices * 3 + i] = float(posed[i]);
  }
  return {{"vertices", tensor_array(output)},
          {"joints", tensor_array(outj)},
          {"faces", arrays.at("faces")}};
}
} // namespace umr
