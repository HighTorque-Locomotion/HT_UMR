// Native ATen operation sequence corresponding to the installed SMPL-X loader
// (use_pca=false, flat_hand_mean=true, 10 shape and expression coefficients).
#include "umr/smplx.hpp"
#include "umr/body_asset.hpp"
#include "umr/pickle.hpp"
#include "umr/value.hpp"
#include <ATen/TensorIndexing.h>
#include <cstring>
#include <map>
#include <stdexcept>
namespace umr {
using at::indexing::Slice;
at::Tensor array_tensor(const Array &a) {
  std::vector<int64_t> shape(a.shape.begin(), a.shape.end()), strides;
  for (auto stride : a.strides)
    strides.push_back(stride / a.itemsize);
  if (a.dtype.find('O') != std::string::npos) {
    auto object =
        decode_pickle(std::vector<std::byte>(a.data, a.data + a.nbytes));
    std::vector<double> values;
    for (auto &item : object->items) {
      if (item->kind == PickleValue::Kind::Integer)
        values.push_back(double(item->integer));
      else if (item->kind == PickleValue::Kind::Float)
        values.push_back(item->real);
      else if (item->kind == PickleValue::Kind::Bool)
        values.push_back(item->boolean);
      else if (item->kind == PickleValue::Kind::String ||
               item->kind == PickleValue::Kind::Bytes) {
        size_t end = 0;
        double v = std::stod(item->text, &end);
        if (end != item->text.size())
          throw std::invalid_argument("invalid object numeric string");
        values.push_back(v);
      } else
        throw std::invalid_argument("unsupported object tensor element");
    }
    return at::from_blob(values.data(), shape,
                         at::TensorOptions().dtype(at::kDouble))
        .clone();
  }
  std::string kind = a.dtype.substr(1);
  at::ScalarType dtype;
  if (kind == "f4")
    dtype = at::kFloat;
  else if (kind == "f8")
    dtype = at::kDouble;
  else if (kind == "f2")
    dtype = at::kHalf;
  else if (kind == "i8")
    dtype = at::kLong;
  else if (kind == "i4")
    dtype = at::kInt;
  else if (kind == "i2")
    dtype = at::kShort;
  else if (kind == "i1")
    dtype = at::kChar;
  else if (kind == "u1")
    dtype = at::kByte;
  else if (kind == "u2")
    dtype = at::kUInt16;
  else if (kind == "u4")
    dtype = at::kUInt32;
  else if (kind == "u8")
    dtype = at::kUInt64;
  else if (kind == "b1")
    dtype = at::kBool;
  else
    throw std::invalid_argument("unsupported native tensor asset dtype: " +
                                a.dtype);
  std::vector<std::byte> swapped;
  const std::byte *data = a.data;
  if (a.dtype[0] == '>' && a.itemsize > 1) {
    swapped.assign(a.data, a.data + a.nbytes);
    for (size_t i = 0; i < swapped.size(); i += a.itemsize)
      std::reverse(swapped.begin() + i, swapped.begin() + i + a.itemsize);
    data = swapped.data();
  }
  return at::from_blob(const_cast<std::byte *>(data), shape, strides,
                       at::TensorOptions().dtype(dtype))
      .clone();
}
Array tensor_array(const at::Tensor &input) {
  auto t = input.detach().to(at::kCPU).contiguous();
  std::string dtype;
  switch (t.scalar_type()) {
  case at::kBool:
    dtype = "|b1";
    break;
  case at::kFloat:
    dtype = "<f4";
    break;
  case at::kDouble:
    dtype = "<f8";
    break;
  case at::kLong:
    dtype = "<i8";
    break;
  case at::kInt:
    dtype = "<i4";
    break;
  default:
    throw std::invalid_argument("unsupported native tensor output dtype");
  }
  std::vector<std::byte> bytes(t.nbytes());
  std::memcpy(bytes.data(), t.const_data_ptr(), bytes.size());
  std::vector<size_t> shape(t.sizes().begin(), t.sizes().end());
  return make_array(dtype, shape, false, std::move(bytes));
}
namespace {
Pickle model_state(const Pickle &p) {
  for (auto i = p->items.rbegin(); i != p->items.rend(); ++i)
    if ((*i)->kind == PickleValue::Kind::Dict)
      return *i;
  throw Error("ValueError", "Model pickle instance has no state: " + p->text);
}
Array model_array(const Pickle &p) {
  if (p->array)
    return *p->array;
  auto state = model_state(p);
  if (p->text == "chumpy.ch.Ch") {
    auto x = state->find("x");
    if (x && x->array)
      return *x->array;
    throw Error("ValueError", "Unsupported Chumpy model expression");
  }
  bool csr = p->text.find("csr_matrix") != std::string::npos;
  bool csc = p->text.find("csc_matrix") != std::string::npos;
  if (csr || csc) {
    auto shape = state->find("_shape");
    if (!shape || shape->items.size() != 2 ||
        shape->items[0]->kind != PickleValue::Kind::Integer ||
        shape->items[1]->kind != PickleValue::Kind::Integer ||
        shape->items[0]->integer < 0 || shape->items[1]->integer < 0)
      throw Error("ValueError", "Invalid sparse model shape");
    int64_t rows = shape->items[0]->integer, cols = shape->items[1]->integer;
    auto field = [&](const char *key) {
      auto v = state->find(key);
      if (!v || !v->array || v->array->shape.size() != 1)
        throw Error("ValueError",
                    std::string("Invalid sparse model array: ") + key);
      return array_tensor(*v->array).contiguous();
    };
    auto values = field("data"), indices = field("indices").to(at::kLong),
         pointers = field("indptr").to(at::kLong);
    int64_t major = csr ? rows : cols, minor = csr ? cols : rows;
    if (major == INT64_MAX || pointers.numel() != major + 1 ||
        indices.numel() != values.numel() ||
        pointers.data_ptr<int64_t>()[0] != 0)
      throw Error("ValueError", "Invalid sparse model pointer shape");
    auto *ptr = pointers.data_ptr<int64_t>();
    for (int64_t i = 0; i < major; ++i)
      if (ptr[i] < 0 || ptr[i + 1] < ptr[i] || ptr[i + 1] > values.numel())
        throw Error("ValueError", "Invalid sparse model pointer range");
    for (int64_t j = 0; j < ptr[major]; ++j)
      if (indices.data_ptr<int64_t>()[j] < 0 ||
          indices.data_ptr<int64_t>()[j] >= minor)
        throw Error("ValueError", "Invalid sparse model index range");
    auto dense = at::zeros({rows, cols}, values.options());
    auto add = [&]<class T>() {
      auto *dst = dense.data_ptr<T>();
      auto *src = values.data_ptr<T>();
      for (int64_t i = 0; i < (csr ? rows : cols); ++i)
        for (auto j = pointers.data_ptr<int64_t>()[i];
             j < pointers.data_ptr<int64_t>()[i + 1]; ++j) {
          auto index = indices.data_ptr<int64_t>()[j];
          dst[csr ? i * cols + index : index * cols + i] += src[j];
        }
    };
    if (values.scalar_type() == at::kDouble)
      add.operator()<double>();
    else if (values.scalar_type() == at::kFloat)
      add.operator()<float>();
    else
      throw Error("ValueError", "Unsupported model sparse scalar type");
    if (csc) {
      // scipy CSC.toarray defaults to Fortran order. Preserve strides because
      // the ATen einsum reduction dispatch depends on the regressor layout.
      auto packed = tensor_array(dense.t().contiguous());
      return make_array(
          packed.dtype, {size_t(rows), size_t(cols)}, true,
          std::vector<std::byte>(packed.data, packed.data + packed.nbytes));
    }
    return tensor_array(dense);
  }
  throw Error("ValueError", "Unsupported model pickle array: " + p->text);
}
Cache model_pickle_arrays(const std::filesystem::path &path,
                          const std::set<std::string> &fields) {
  auto root = read_pickle(path);
  Cache out;
  for (auto &[k, v] : root->entries)
    if (fields.contains(k->text))
      out.emplace_back(k->text, model_array(v));
  return out;
}
} // namespace
SmplxModel::SmplxModel(const std::filesystem::path &path, at::Device device,
                       std::string gender, std::string model_type,
                       int64_t requested_betas)
    : device_(device), model_type_(std::move(model_type)) {
  BodyAsset asset;
  if (model_type_ == "smplx")
    asset = resolve_body_asset(path, gender);
  else if (model_type_ == "smpl" || model_type_ == "smplh") {
    asset.model = path;
    if (std::filesystem::is_directory(path)) {
      auto upper = gender;
      std::transform(upper.begin(), upper.end(), upper.begin(),
                     [](unsigned char c) { return std::toupper(c); });
      if (model_type_ == "smplh" &&
          std::filesystem::is_regular_file(path / gender / "model.npz"))
        asset.model = path / gender / "model.npz";
      else
        asset.model =
            path / ((model_type_ == "smpl" ? "SMPL_" : "SMPLH_") + upper +
                    (model_type_ == "smpl" ? ".pkl" : ".npz"));
    }
    if (!std::filesystem::exists(asset.model))
      throw Error("AssertionError",
                  "Path " + asset.model.string() + " does not exist!");
  } else
    throw Error("ValueError", "Unsupported SMPL model type: " + model_type_);
  std::map<std::string, Array> arrays;
  std::set<std::string> fields{
      "v_template",  "shapedirs",     "posedirs",
      "J_regressor", "kintree_table", "weights",
      "f",           "lmk_faces_idx", "lmk_bary_coords"};
  if (model_type_ != "smplx") {
    fields.erase("lmk_faces_idx");
    fields.erase("lmk_bary_coords");
  }
  auto data = asset.model.extension() == ".pkl"
                  ? model_pickle_arrays(asset.model, fields)
                  : load_cache_fields(asset.model, fields);
  for (auto &[k, a] : data)
    arrays[k] = a;
  auto load = [&](const char *key) { return array_tensor(arrays.at(key)); };
  auto shape = load("shapedirs");
  int64_t betas = shape.size(2) < 300 ? shape.size(2) : 10;
  if (requested_betas >= 0)
    betas = std::min<int64_t>(requested_betas,
                              std::min<int64_t>(shape.size(2), 300));
  int64_t expression_start = shape.size(2) < 400 ? 10 : 300;
  shapedirs_ = shape.slice(2, 0, betas).to(at::kFloat).contiguous().to(device_);
  expr_dirs_ = shape.slice(2, expression_start, expression_start + 10)
                   .to(at::kFloat)
                   .contiguous()
                   .to(device_);
  template_ = load("v_template").to(at::kFloat).to(device_);
  regressor_ = load("J_regressor").to(at::kFloat).to(device_);
  auto pose = load("posedirs");
  posedirs_ =
      pose.reshape({-1, pose.size(2)}).t().to(at::kFloat).clone().to(device_);
  auto parents =
      load("kintree_table").select(0, 0).to(at::kFloat).to(at::kLong);
  parents.index_put_({0}, -1);
  parent_ids_.assign(parents.data_ptr<int64_t>(),
                     parents.data_ptr<int64_t>() + parents.numel());
  parents_ = parents.to(device_);
  weights_ = load("weights").to(at::kFloat).to(device_);
  faces_ = load("f").to(at::kLong).to(device_);
  if (model_type_ == "smplx") {
    landmark_faces_ = load("lmk_faces_idx").to(at::kLong).to(device_);
    landmark_bary_ = load("lmk_bary_coords").to(at::kFloat).to(device_);
    extra_joints_ = at::tensor({9120, 9929, 9448, 616,  6,    5770, 5780,
                                8846, 8463, 8474, 8635, 5361, 4933, 5058,
                                5169, 5286, 8079, 7669, 7794, 7905, 8022},
                               at::TensorOptions().dtype(at::kLong))
                        .to(device_);
  } else {
    extra_joints_ = at::tensor({332,  6260, 2800, 4071, 583,  3216, 3226,
                                3387, 6617, 6624, 6787, 2746, 2319, 2445,
                                2556, 2673, 6191, 5782, 5905, 6016, 6133},
                               at::TensorOptions().dtype(at::kLong))
                        .to(device_);
  }
  if (asset.template_vertices) {
    auto replacement = array_tensor(*asset.template_vertices);
    if (replacement.sizes() != template_.sizes())
      throw std::invalid_argument("SMPL-X overlay template shape mismatch");
    template_.copy_(replacement.to(device_));
    shapedirs_.zero_();
    expr_dirs_.zero_();
    posedirs_.mul_(asset.pose_scale);
  }
}
namespace {
at::Tensor rodrigues(const at::Tensor &vectors) {
  auto angle = at::norm(vectors + 1e-8, 2, {1}, true);
  auto direction = vectors / angle;
  auto cosine = at::cos(angle).unsqueeze(1), sine = at::sin(angle).unsqueeze(1);
  auto split = direction.split(1, 1);
  auto rx = split[0], ry = split[1], rz = split[2];
  auto zeros = at::zeros({vectors.size(0), 1}, vectors.options());
  auto k = at::cat({zeros, -rz, ry, rz, zeros, -rx, -ry, rx, zeros}, 1)
               .view({vectors.size(0), 3, 3});
  auto identity = at::eye(3, vectors.options()).unsqueeze(0);
  return (identity + sine * k) + (1 - cosine) * at::bmm(k, k);
}
} // namespace
BodyOutput SmplxModel::forward(at::Tensor betas, at::Tensor pose,
                               at::Tensor translation) const {
  betas = betas.to(device_);
  pose = pose.to(device_);
  translation = translation.to(device_);
  int64_t batch = std::max(betas.size(0), pose.size(0));
  auto opts = betas.options();
  auto zeros = at::zeros({batch, 3}, opts);
  auto hands = at::zeros({batch, 45}, opts);
  at::Tensor full, components, shapes;
  if (model_type_ == "smplx") {
    full = at::cat({pose.slice(1, 0, 3).reshape({-1, 1, 3}),
                    pose.slice(1, 3, 66).reshape({-1, 21, 3}),
                    zeros.reshape({-1, 1, 3}), zeros.reshape({-1, 1, 3}),
                    zeros.reshape({-1, 1, 3}), hands.reshape({-1, 15, 3}),
                    hands.reshape({-1, 15, 3})},
                   1)
               .reshape({-1, 165});
    full += at::zeros({165}, opts);
    auto expression = at::zeros({batch, 10}, opts);
    components = at::cat({betas, expression}, -1);
    shapes = at::cat({shapedirs_, expr_dirs_}, -1);
  } else {
    auto width = model_type_ == "smpl" ? 72 : 156;
    full = at::cat({pose, at::zeros({batch, width - pose.size(1)}, opts)}, 1);
    if (model_type_ == "smplh")
      full += at::zeros({156}, opts);
    components = betas;
    shapes = shapedirs_;
  }
  auto shaped = template_ + at::einsum("bl,mkl->bmk", {components, shapes});
  auto joints = at::einsum("bik,ji->bjk", {shaped, regressor_});
  auto rotations = rodrigues(full.view({-1, 3})).view({batch, -1, 3, 3});
  auto feature = (rotations.slice(1, 1) - at::eye(3, opts)).view({batch, -1});
  auto offsets = at::matmul(feature, posedirs_).view({batch, -1, 3});
  auto posed = offsets + shaped;
  auto joint_columns = joints.unsqueeze(-1);
  auto relative = joint_columns.clone();
  relative.index({Slice(), Slice(1)}) -=
      joint_columns.index({Slice(), parents_.slice(0, 1)});
  auto transforms_local =
      at::cat(
          {at::constant_pad_nd(rotations.reshape({-1, 3, 3}), {0, 0, 0, 1}, 0),
           at::constant_pad_nd(relative.reshape({-1, 3, 1}), {0, 0, 0, 1}, 1)},
          2)
          .reshape({-1, joints.size(1), 4, 4});
  std::vector<at::Tensor> chain{transforms_local.select(1, 0)};
  for (size_t i = 1; i < parent_ids_.size(); ++i)
    chain.push_back(
        at::matmul(chain.at(parent_ids_[i]), transforms_local.select(1, i)));
  auto transforms = at::stack(chain, 1);
  auto transformed_joints =
      transforms.index({Slice(), Slice(), Slice(0, 3), 3});
  auto homogen_joints = at::constant_pad_nd(joint_columns, {0, 0, 0, 1}, 0);
  auto rel_transforms =
      transforms - at::constant_pad_nd(at::matmul(transforms, homogen_joints),
                                       {3, 0, 0, 0, 0, 0, 0, 0}, 0);
  auto w = weights_.unsqueeze(0).expand({batch, -1, -1});
  auto t = at::matmul(w, rel_transforms.view({batch, regressor_.size(0), 16}))
               .view({batch, -1, 4, 4});
  auto homo = at::cat({posed, at::ones({batch, posed.size(1), 1}, opts)}, 2);
  auto vertices = at::matmul(t, homo.unsqueeze(-1))
                      .index({Slice(), Slice(), Slice(0, 3), 0});
  auto extra = at::index_select(vertices, 1, extra_joints_);
  auto output_joints = at::cat({transformed_joints, extra}, 1);
  if (model_type_ == "smplx") {
    auto lmk_faces_idx =
        landmark_faces_.unsqueeze(0).expand({batch, -1}).contiguous();
    auto lmk_bary = landmark_bary_.unsqueeze(0).repeat({batch, 1, 1});
    auto lmk_faces = at::index_select(faces_, 0, lmk_faces_idx.view({-1}))
                         .view({batch, -1, 3});
    lmk_faces += at::arange(batch, opts.dtype(at::kLong)).view({-1, 1, 1}) *
                 vertices.size(1);
    auto lmk_vertices =
        vertices.reshape({-1, 3}).index({lmk_faces}).view({batch, -1, 3, 3});
    auto landmarks = at::einsum("blfi,blf->bli", {lmk_vertices, lmk_bary});
    output_joints = at::cat({output_joints, landmarks}, 1);
  }
  output_joints += translation.unsqueeze(1);
  vertices += translation.unsqueeze(1);
  auto output_shaped =
      template_ + at::einsum("bl,mkl->bmk", {betas, shapedirs_});
  return {vertices, output_joints, output_shaped};
}
} // namespace umr
