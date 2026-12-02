// Native CPU execution of the pinned lafan_to_smplx mapping and centroid
// alignment.
#include "umr/lafan.hpp"
#include "umr/smplx.hpp"
#include "umr/unicode.hpp"
#include "umr/value.hpp"
#include <ATen/Parallel.h>
namespace umr {
void convert_lafan(const std::filesystem::path &input,
                   const std::filesystem::path &model_path,
                   const std::filesystem::path &output,
                   const std::string &type) {
  if (type != "smplx" && type != "smpl")
    throw Error("ValueError", "Expected smpl or smplx");
  auto motion = read_lafan_motion(input);
  auto poses = array_tensor(lafan_smpl_pose(motion)).to(at::kFloat);
  const Array *positions = nullptr;
  for (auto &[key, a] : motion.arrays)
    if (key == "global_pos")
      positions = &a;
  auto points = array_tensor(*positions).to(at::kFloat);
  std::vector<float> beta_values =
      type == "smplx"
          ? std::vector<float>{1.4775f,  0.6674f,  -1.1742f, 0.4731f,
                               1.2984f,  -0.2159f, 1.5276f,  -0.3152f,
                               -0.6441f, -0.2986f, 0.5089f,  -0.6354f,
                               0.3321f,  -0.1099f, -0.3060f, -0.7330f}
          : std::vector<float>{0.9597f, 1.0887f,  -2.1717f, -0.8611f, 1.3940f,
                               0.1401f, -0.2469f, 0.3182f,  -0.2482f, 0.3085f};
  auto betas = at::from_blob(beta_values.data(),
                             {1, int64_t(beta_values.size())}, at::kFloat)
                   .clone();
  auto asset = std::filesystem::is_directory(model_path) ? model_path / type
                                                         : model_path;
  SmplxModel model(asset, at::kCPU, "neutral", type, beta_values.size());
  auto full = at::zeros({int64_t(motion.frames), type == "smplx" ? 55 : 24, 3},
                        at::kFloat);
  full.slice(1, 0, 22).copy_(poses);
  auto translation = at::zeros({int64_t(motion.frames), 3}, at::kFloat);
  for (size_t i = 0; i < motion.frames; ++i) {
    auto body = model.forward(betas, full[i].reshape({1, -1}),
                              at::zeros({1, 3}, at::kFloat));
    translation[i].copy_(points[i].mean(0) -
                         body.joints[0].slice(0, 0, 22).mean(0));
  }
  auto destination = output;
  if (!destination.string().ends_with(".npz"))
    destination += ".npz";
  auto parent = destination.parent_path();
  if (!parent.empty() && !std::filesystem::exists(parent))
    throw Error("FileNotFoundError", destination.string());
  save_result_npz(
      destination,
      {{"trans", tensor_array(translation)},
       {"gender", unicode_scalar("neutral")},
       {"mocap_frame_rate", tensor_array(at::scalar_tensor(30, at::kLong))},
       {"betas", tensor_array(betas.squeeze())},
       {"poses", tensor_array(full)}},
      false);
}
} // namespace umr
