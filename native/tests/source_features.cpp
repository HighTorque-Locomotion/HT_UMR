#include "umr/source_features.hpp"
#include "umr/segments.hpp"
#include "umr/slots.hpp"
#include <ATen/Parallel.h>
#include <cstring>
#include <fstream>
#include <map>
template <class T> std::vector<T> values(const umr::Array &a) {
  std::vector<T> v(a.nbytes / sizeof(T));
  std::memcpy(v.data(), a.data, a.nbytes);
  return v;
}
int main(int argc, char **argv) {
  if (argc != 7)
    return 2;
  at::set_num_threads(1);
  auto motion = umr::load_smpl_motion(argv[2]);
  std::ifstream input(argv[4]);
  std::string text{std::istreambuf_iterator<char>(input), {}};
  auto root = umr::parse_json(text);
  auto &args = *root.find("args");
  auto number = [&](const char *key) {
    auto *v = args.find(key);
    return v->kind == umr::Value::Kind::Float ? v->real : std::stod(v->text);
  };
  auto string = [&](const char *key) { return args.find(key)->text; };
  auto slots =
      umr::load_slots(argv[3], string("smpl_name"), string("slots_field"));
  umr::SmplxModel model(argv[1], at::kCPU, motion.gender);
  auto beta = motion.betas.slice(0, 0, 10);
  if (beta.numel() < 10)
    beta = at::constant_pad_nd(beta, {0, 10 - beta.numel()}, 0);
  auto zero = at::zeros({1, 66}, at::kFloat);
  auto shape =
      model.forward(beta.unsqueeze(0), zero, at::zeros({1, 3}, at::kFloat));
  auto vertices = values<umr::Float3>(umr::tensor_array(shape.vertices)),
       joints = values<umr::Float3>(umr::tensor_array(shape.joints));
  auto faces = values<umr::Face>(umr::tensor_array(model.faces().to(at::kInt)));
  float low = vertices[0][1], high = low;
  for (auto &p : vertices) {
    low = std::min(low, p[1]);
    high = std::max(high, p[1]);
  }
  double height =
      number("human_height") > 0 ? number("human_height") : double(high - low);
  if (number("human_height") <= 0 &&
      (motion.scale_mode == "local" || motion.scale_mode == "world"))
    height *= motion.human_scale;
  auto centered =
      umr::center_source_template(vertices, joints, slots.center_mode);
  auto binding =
      umr::bind_points_to_mesh(slots.points, centered.vertices, faces,
                               int(number("bind_nearest_vertex_k")));
  umr::BodySegments segments;
  segments.configure(*args.find("config_data"));
  auto parts =
      segments.label_slots(umr::load_smplx_face_parts(argv[5]), binding);
  auto selected = segments.sample(parts, number("seed"));
  umr::SourceFeatureOptions options;
  options.scale = number("robot_height") / std::max(height, 1e-8);
  options.chunk_frames = number("stream_chunk_frames");
  options.body.batch_size = number("batch_size");
  options.body.device = string("smplx_device");
  options.body.requested_batch_size = number("smplx_batch_size");
  options.body.max_batch_size = number("smplx_batch_size_max");
  options.body.safety_factor = number("smplx_batch_size_safety_factor");
  options.mat_height = number("mat_height");
  options.ground_align = string("source_ground_align") != "none";
  options.ground_snap = number("ground_contact_map_snap_threshold");
  options.contact.threshold = number("self_contact_map_threshold");
  options.contact.max_pairs = number("self_contact_map_max_pairs");
  auto frames = umr::slice_frames(motion.pose.size(0), 0, -1, 1, 0);
  umr::BodyRuntime runtime;
  umr::build_smpl_source_features(argv[6], runtime, argv[1], motion, frames,
                                  centered.vertices, faces, binding, parts,
                                  selected, options);
}
