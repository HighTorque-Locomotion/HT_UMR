#include "umr/hsi_motion.hpp"
#include "umr/hsi_source.hpp"
#include "umr/pickle.hpp"
#include "umr/unicode.hpp"
#include "umr/value.hpp"
#include <algorithm>
#include <map>
namespace umr {
namespace {
std::string lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return s;
}
at::Tensor numeric(const Pickle &v) {
  if (!v)
    throw Error("KeyError", "missing HSI numeric field");
  if (v->array)
    return array_tensor(*v->array);
  if (v->kind == PickleValue::Kind::Float)
    return at::scalar_tensor(v->real, at::kDouble);
  if (v->kind == PickleValue::Kind::Integer)
    return at::scalar_tensor(v->integer, at::kLong);
  throw Error("ValueError", "HSI numeric value must be an array or scalar");
}
std::string text(const Pickle &v, const char *fallback) {
  if (!v)
    return fallback;
  if (v->array)
    return unicode_scalar_text(*v->array);
  return v->text;
}
} // namespace
SmplMotion load_hsi_motion(const std::filesystem::path &path) {
  SmplMotion out;
  if (is_grail_sequence(path)) {
    auto root = read_pickle(path), human = root->find("human_data");
    if (!human)
      throw Error("KeyError", "human_data");
    out.pose = numeric(human->find("poses")).to(at::kFloat).reshape({-1, 165});
    out.translation = numeric(human->find("trans"))
                          .to(at::kFloat)
                          .reshape({out.pose.size(0), 3});
    out.betas = human->find("betas")
                    ? numeric(human->find("betas")).to(at::kFloat).reshape({-1})
                    : at::zeros({10}, at::kFloat);
    out.model_type = lower(text(human->find("model"), "smplx"));
    out.gender = lower(text(human->find("gender"), "neutral"));
    if (auto v = human->find("mocap_frame_rate"))
      out.fps = numeric(v).item<double>();
    if (auto v = human->find("scale"))
      out.human_scale =
          numeric(v).to(at::kFloat).reshape({-1})[0].item<double>();
    out.scale_mode = "local";
  } else {
    std::map<std::string, Array> fields;
    bool packed =
        std::filesystem::is_regular_file(path / "motion_actor_smplx.npz") &&
        !std::filesystem::exists(path / "poses.npy") &&
        !std::filesystem::exists(path / "smpl_pose_axis_angle.npy");
    if (packed) {
      for (auto &[k, v] : load_cache(path / "motion_actor_smplx.npz"))
        fields[k] = v;
    } else {
      for (auto key :
           {"poses", "smpl_pose_axis_angle", "transl", "trans", "betas",
            "gender", "model_type", "mocap_framerate", "fps", "output_up"}) {
        auto file = path / (std::string(key) + ".npy");
        if (std::filesystem::exists(file))
          fields[key] = read_npy(file);
      }
    }
    auto tensor = [&](const char *key) {
      return array_tensor(fields.at(key)).to(at::kFloat);
    };
    auto str = [&](const char *key, std::string fallback) {
      if (!fields.contains(key))
        return fallback;
      auto a = fields.at(key);
      if (packed && !a.shape.empty()) {
        a.shape = {};
        a.strides = {};
        a.nbytes = a.itemsize;
      }
      return unicode_scalar_text(a);
    };
    auto scalar = [&](const char *key, double fallback) {
      if (!fields.contains(key))
        return fallback;
      auto value = array_tensor(fields.at(key));
      return packed ? value.reshape({-1})[0].item<double>()
                    : value.item<double>();
    };
    auto poses =
        tensor(fields.contains("poses") ? "poses" : "smpl_pose_axis_angle");
    out.pose = packed ? poses.reshape({poses.size(0), -1})
                      : poses.reshape({-1, poses.size(-1)});
    out.translation = tensor(fields.contains("transl") ? "transl" : "trans")
                          .reshape({out.pose.size(0), 3});
    out.betas = tensor("betas").reshape({-1});
    out.gender = lower(str("gender", "neutral"));
    out.model_type = lower(str("model_type", "smplx"));
    out.fps = scalar("mocap_framerate", scalar("fps", 30.));
    out.output_up =
        lower(str("output_up", packed ? str("coordinate_up", "y") : "z"));
  }
  if (out.model_type != "smplx")
    throw Error("ValueError", "HSI motion expects SMPL-X data");
  return out;
}
} // namespace umr
