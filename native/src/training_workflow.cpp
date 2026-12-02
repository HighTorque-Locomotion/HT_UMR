#include "umr/training_workflow.hpp"
#include "umr/pickle.hpp"
#include "umr/source_setup.hpp"
#include "umr/training_checkpoint.hpp"
#include "umr/training_data.hpp"
#include "umr/training_geometry.hpp"
#include "umr/training_surface.hpp"
#include <ATen/DeviceAccelerator.h>
#include <ATen/Parallel.h>
#include <algorithm>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <map>
#include <torch/utils.h>
namespace umr {
namespace {
double number(const Value &args, const char *key) {
  auto *v = args.find(key);
  return v->kind == Value::Kind::Float  ? v->real
         : v->kind == Value::Kind::Bool ? v->boolean
                                        : std::stod(v->text);
}
std::vector<std::string> strings(const Array &a) {
  std::vector<std::string> out;
  size_t count = 1;
  for (auto n : a.shape)
    count *= n;
  if (a.dtype[1] == 'O') {
    auto p = decode_pickle(std::vector<std::byte>(a.data, a.data + a.nbytes));
    for (auto &v : p->items) {
      if (v->kind != PickleValue::Kind::String)
        throw Error("ValueError", "Training object names must be strings");
      out.push_back(v->text);
    }
  } else
    for (size_t i = 0; i < count; ++i) {
      auto scalar = a;
      scalar.shape.clear();
      scalar.strides.clear();
      scalar.nbytes = a.itemsize;
      scalar.data = a.data + i * a.itemsize;
      out.push_back(unicode_scalar_text(scalar));
    }
  return out;
}
struct Dataset {
  std::vector<std::string> names, centers;
  std::string robot, normalize;
  at::Tensor raw, points, offsets, norm_centers, norm_scales;
  std::vector<at::Tensor> vertices, faces, sample_faces;
  SurfaceSamplingOptions sampling;
};
Dataset load_dataset(const std::filesystem::path &path,
                     const std::string &normalization) {
  std::map<std::string, Array> arrays;
  for (auto &[key, value] : load_cache(path))
    arrays[key] = value;
  Dataset d;
  d.names = strings(arrays.at("names"));
  d.raw = array_tensor(arrays.at("points")).to(at::kFloat).clone();
  d.normalize = normalization;
  if (arrays.contains("custom_robot_name"))
    d.robot = strings(arrays.at("custom_robot_name")).at(0);
  d.offsets =
      arrays.contains("root_offsets")
          ? array_tensor(arrays.at("root_offsets")).to(at::kFloat).clone()
          : at::zeros({int64_t(d.names.size()), 3}, at::kFloat);
  d.centers = arrays.contains("center_modes")
                  ? strings(arrays.at("center_modes"))
                  : std::vector<std::string>(d.names.size(), "model_origin");
  for (size_t i = 0; i < d.names.size(); ++i) {
    for (auto &[prefix, store] :
         std::vector<std::pair<std::string, std::vector<at::Tensor> *>>{
             {"mesh_vertices_", &d.vertices},
             {"mesh_faces_", &d.faces},
             {"sample_face_ids_", &d.sample_faces}}) {
      auto key = prefix + std::to_string(i);
      store->push_back(
          arrays.contains(key)
              ? array_tensor(arrays.at(key))
                    .to(prefix == "mesh_vertices_" ? at::kFloat : at::kInt)
                    .clone()
              : at::Tensor());
    }
  }
  auto scalar = [&](const char *key, double fallback) {
    return arrays.contains(key)
               ? array_tensor(arrays.at(key)).flatten()[0].item<double>()
               : fallback;
  };
  d.sampling.points = d.raw.size(1);
  d.sampling.oversample = scalar("surface_oversample_ratio", 8);
  d.sampling.curvature_weight = scalar("surface_curvature_weight", 0.);
  d.sampling.curvature_power = scalar("surface_curvature_power", 1.);
  d.sampling.exterior = scalar("robot_exterior_surface", 1.) != 0.;
  d.sampling.occlusion_distance =
      scalar("robot_exterior_occlusion_distance", .12);
  d.sampling.ray_distance = scalar("robot_exterior_ray_distance", 0.);
  d.sampling.exterior_method =
      arrays.contains("robot_exterior_method")
          ? strings(arrays.at("robot_exterior_method")).at(0)
          : "first_hit";
  auto norm = normalize_training_points(d.raw, normalization, d.vertices);
  d.points = norm.points;
  d.norm_centers = norm.centers;
  d.norm_scales = norm.scales;
  return d;
}
bool robot_name(const std::string &name) {
  for (auto prefix : {"smpl", "smplx", "smplh"})
    if (name == prefix || name.starts_with(std::string(prefix) + "_"))
      return false;
  return true;
}
at::Tensor indices(const std::vector<int64_t> &v) {
  return at::from_blob(const_cast<int64_t *>(v.data()), {int64_t(v.size())},
                       at::kLong)
      .clone();
}
void export_slots(const std::filesystem::path &path, CorrespondenceModel &model,
                  const Dataset &d, at::Device device, const Value &args,
                  at::Tensor sort, at::Tensor raw_sorted, at::Tensor edges,
                  const std::vector<int64_t> &train,
                  const std::vector<int64_t> &fixed) {
  model->eval();
  at::NoGradGuard guard;
  auto [r, s, l] = model->forward(d.points.to(device));
  auto recon = r.detach().cpu().clone(), residual = s.detach().cpu().clone(),
       latent = l.detach().cpu().clone();
  if (!fixed.empty()) {
    auto template_points = model->template_points.detach().cpu();
    for (auto i : fixed)
      if (i >= 0 && i < recon.size(0)) {
        recon[i].copy_(template_points);
        residual[i].zero_();
        latent[i].zero_();
      }
  }
  auto reconstructed = recon * d.norm_scales + d.norm_centers,
       residual_slots = residual * d.norm_scales;
  Cache fields;
  auto add = [&](const char *key, at::Tensor t) {
    fields.emplace_back(key, tensor_array(t.contiguous()));
  };
  fields.emplace_back("names", unicode_strings(d.names));
  add("target_points", d.raw);
  add("reconstructed_slots", reconstructed);
  add("residual_slots", residual_slots);
  add("root_offsets", d.offsets);
  fields.emplace_back("center_modes", unicode_strings(d.centers));
  add("normalized_target_points", d.points);
  add("normalized_reconstructed_slots", recon);
  add("normalized_residual_slots", residual);
  fields.emplace_back("normalization_mode", unicode_scalar(d.normalize));
  add("normalization_centers", d.norm_centers.select(1, 0));
  add("normalization_scales", d.norm_scales.select(1, 0).select(1, 0));
  fields.emplace_back("normalization_height_mode",
                      unicode_scalar("per_sample_height"));
  add("normalization_robot_height", at::full({1}, NAN, at::kFloat));
  fields.emplace_back("template_name",
                      unicode_scalar(args.find("template_name")->text));
  add("template_points", raw_sorted);
  add("template_sort_index", sort.to(at::kInt));
  add("template_edge_index", edges.to(at::kLong));
  fields.emplace_back("template_edge_graph",
                      unicode_scalar(args.find("edge_graph")->text));
  add("latents", latent);
  add("slot_index", at::arange(d.points.size(1), at::kInt));
  fields.emplace_back(
      "training_mode",
      unicode_scalar(fixed.empty() ? "all_samples" : "robot2smpl_only"));
  add("train_sample_indices", indices(train).to(at::kInt));
  add("fixed_template_indices", indices(fixed).to(at::kInt));
  save_result_npz(path, fields, true);
}
} // namespace
void train_correspondence(Value args) {
  for (auto key : {"OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                   "NUMEXPR_NUM_THREADS"})
    setenv(key, "1", 0);
  at::set_num_threads(std::max(1, std::atoi(std::getenv("OMP_NUM_THREADS"))));
  auto seed = static_cast<uint64_t>(number(args, "seed"));
  LegacyRandom numpy(seed), python(seed, true);
  torch::manual_seed(seed);
  auto device_name = args.find("device")->text;
  if (device_name == "auto")
    device_name =
        at::hasCUDA() && at::accelerator::deviceCount() > 0 ? "cuda" : "cpu";
  at::Device device(device_name);
  std::filesystem::path out = args.find("out_dir")->text;
  std::filesystem::create_directories(out);
  auto dataset =
      load_dataset(args.find("data")->text, args.find("normalize")->text);
  auto resample = [&](uint64_t resample_seed) {
    std::vector<at::Tensor> points;
    for (size_t i = 0; i < dataset.names.size(); ++i) {
      if (!dataset.vertices[i].defined() || !dataset.faces[i].defined())
        throw Error("ValueError", "Cannot dynamically resample " +
                                      dataset.names[i] +
                                      ": mesh metadata missing.");
      auto options = dataset.sampling;
      options.seed = resample_seed + i * 1009;
      options.exterior = options.exterior && robot_name(dataset.names[i]);
      if (number(args, "resample_surface_oversample_ratio") > 0)
        options.oversample = number(args, "resample_surface_oversample_ratio");
      if (number(args, "resample_surface_curvature_weight") >= 0)
        options.curvature_weight =
            number(args, "resample_surface_curvature_weight");
      if (number(args, "resample_surface_curvature_power") >= 0)
        options.curvature_power =
            number(args, "resample_surface_curvature_power");
      auto [p, f] = sample_training_surface(dataset.vertices[i],
                                            dataset.faces[i], options);
      points.push_back(p);
      dataset.sample_faces[i] = f;
    }
    dataset.raw = at::stack(points);
    auto norm = normalize_training_points(dataset.raw, dataset.normalize,
                                          dataset.vertices);
    dataset.points = norm.points;
    dataset.norm_centers = norm.centers;
    dataset.norm_scales = norm.scales;
  };
  if (number(args, "resample_every") > 0)
    resample(seed);
  auto name = args.find("template_name")->text;
  auto it = std::find(dataset.names.begin(), dataset.names.end(), name);
  if (it == dataset.names.end())
    throw Error("ValueError", "Template not found: " + name);
  int64_t template_index = it - dataset.names.begin();
  auto sort = sort_training_template(dataset.points[template_index],
                                     args.find("template_sort")->text);
  auto sorted =
      dataset.points[template_index].index_select(0, sort.to(at::kLong));
  auto raw_sorted =
      dataset.raw[template_index].index_select(0, sort.to(at::kLong));
  auto edges =
      args.find("edge_graph")->text == "geodesic"
          ? training_geodesic_edges(
                raw_sorted, dataset.vertices[template_index],
                dataset.faces[template_index],
                dataset.sample_faces[template_index].defined()
                    ? dataset.sample_faces[template_index].index_select(
                          0, sort.to(at::kLong))
                    : at::Tensor(),
                number(args, "edge_k"))
          : training_knn_edges(sorted, number(args, "edge_k"));
  auto device_edges = edges.to(device);
  std::vector<int64_t> train, fixed;
  bool fixed_mode =
      args.find("fixed_template")->truth() || number(args, "batch_size") == 1;
  for (int64_t i = 0; i < dataset.points.size(0); ++i) {
    bool active = !fixed_mode ||
                  (!dataset.robot.empty() ? dataset.names.at(i) == dataset.robot
                                          : robot_name(dataset.names.at(i)));
    (active ? train : fixed).push_back(i);
  }
  if (train.empty())
    throw Error(
        "ValueError",
        "fixed-template correspondence training requires robot sample names");
  int64_t batch = std::min<int64_t>(number(args, "batch_size"), train.size());
  if (batch <= 0)
    throw Error("ValueError", "batch_size should be a positive integer value");
  auto model = CorrespondenceModel(
      sorted, number(args, "latent_dim"), number(args, "hidden_dim"),
      !args.find("no_zero_init_residual")->truth());
  model->to(device);
  CorrespondenceAdamW optimizer(model->parameters());
  double lr = number(args, "lr");
  int64_t epochs = number(args, "epochs");
  AugmentationOptions augment{number(args, "noise_std"),
                              number(args, "dropout_ratio"), true};
  auto save = [&](const char *suffix, int64_t epoch) {
    save_training_checkpoint(
        out / (std::string("checkpoint-") + suffix + ".pt"), model, optimizer,
        args, dataset.names, sort, edges, epoch, lr);
    export_slots(out / (std::string("correspondence_slots_") + suffix + ".npz"),
                 model, dataset, device, args, sort, raw_sorted, edges, train,
                 fixed);
  };
  for (int64_t epoch = 1; epoch <= epochs; ++epoch) {
    if (number(args, "resample_every") > 0 && epoch > 1 &&
        (epoch - 1) % int64_t(number(args, "resample_every")) == 0) {
      resample(seed + epoch - 1);
      sort = sort_training_template(dataset.points[template_index],
                                    args.find("template_sort")->text);
      sorted =
          dataset.points[template_index].index_select(0, sort.to(at::kLong));
      raw_sorted =
          dataset.raw[template_index].index_select(0, sort.to(at::kLong));
      edges = args.find("edge_graph")->text == "geodesic"
                  ? training_geodesic_edges(
                        raw_sorted, dataset.vertices[template_index],
                        dataset.faces[template_index],
                        dataset.sample_faces[template_index].index_select(
                            0, sort.to(at::kLong)),
                        number(args, "edge_k"))
                  : training_knn_edges(sorted, number(args, "edge_k"));
      device_edges = edges.to(device);
      at::NoGradGuard guard;
      model->template_points.copy_(sorted.to(device));
    }
    model->train();
    auto order = training_epoch_order(train.size());
    auto *ids = order.data_ptr<int64_t>();
    double total = 0.;
    double terms[4] = {};
    int64_t batches = 0;
    for (size_t start = 0; start < train.size(); start += batch) {
      std::vector<at::Tensor> sources, targets;
      for (size_t j = start; j < std::min(train.size(), start + batch); ++j) {
        auto target = dataset.points[train[ids[j]]].clone();
        sources.push_back(
            augment_correspondence(target, numpy, python, augment));
        targets.push_back(target);
      }
      auto source = at::stack(sources).to(device),
           target = at::stack(targets).to(device);
      auto [recon, residual, latent] = model->forward(source);
      auto loss = correspondence_loss(
          recon, residual, target, device_edges, number(args, "repulsion_k"),
          number(args, "repulsion_radius"), number(args, "chamfer_weight"),
          number(args, "repulsion_weight"), number(args, "residual_weight"),
          number(args, "edge_weight"));
      model->zero_grad(true);
      loss.total.backward();
      optimizer.step(lr);
      total += loss.total.detach().cpu().item<double>();
      terms[0] += (number(args, "chamfer_weight") * loss.chamfer)
                      .detach()
                      .cpu()
                      .item<double>();
      terms[1] += (number(args, "repulsion_weight") * loss.repulsion)
                      .detach()
                      .cpu()
                      .item<double>();
      terms[2] += (number(args, "residual_weight") * loss.regular)
                      .detach()
                      .cpu()
                      .item<double>();
      terms[3] += (number(args, "edge_weight") * loss.edge)
                      .detach()
                      .cpu()
                      .item<double>();
      ++batches;
    }
    if (args.find("lr_scheduler")->text == "cosine")
      lr = cosine_learning_rate(lr, number(args, "lr"), number(args, "min_lr"),
                                epochs, epoch);
    int64_t log_every = number(args, "log_every"),
            save_every = number(args, "save_every");
    if (epoch != 1 && log_every == 0)
      throw Error("ZeroDivisionError", "integer modulo by zero");
    if (epoch == 1 || epoch % log_every == 0) {
      double denom = std::max<int64_t>(1, batches);
      std::cout << "[TrainResidual] epoch=" << std::setw(5) << std::setfill('0')
                << epoch << std::fixed << std::setprecision(6)
                << " loss=" << total / denom << " chamfer=" << terms[0] / denom
                << " repulsion=" << terms[1] / denom
                << " residual=" << terms[2] / denom
                << " edge=" << terms[3] / denom << std::setprecision(8)
                << " lr=" << lr << "\n"
                << std::flush;
    }
    if (save_every > 0 && epoch % save_every == 0)
      save("latest", epoch);
  }
  save("final", epochs);
}
} // namespace umr
