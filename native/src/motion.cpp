#include "umr/motion.hpp"
#include "umr/python_string.hpp"
#include "umr/value.hpp"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
namespace umr {
namespace {
std::string lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return s;
}

} // namespace
SmplMotion load_smpl_motion(const std::filesystem::path &path) {
  auto extension = path.extension().string();
  std::transform(extension.begin(), extension.end(), extension.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  if (extension == ".bvh") {
    SmplMotion out;
    out.model_type = "soma";
    out.soma_sequence = std::make_shared<SomaRaw>(read_soma_bvh(path, {}));
    auto &m = out.soma_sequence->metadata;
    out.pose =
        at::empty({std::stoll(m.find("num_frames")->text), 0}, at::kFloat);
    out.translation = at::zeros({out.pose.size(0), 3}, at::kFloat);
    out.betas = at::zeros({10}, at::kFloat);
    out.fps = m.find("fps")->real;
    out.source_format = m.find("source_format")->text;
    out.source_file = path.string();
    return out;
  }
  bool flat = std::filesystem::is_directory(path);
  std::map<std::string, Array> a;
  if (flat) {
    for (auto key :
         {"poses", "smpl_pose_axis_angle", "transl", "trans", "betas", "gender",
          "model_type", "mocap_framerate", "output_up", "scale"})
      if (std::filesystem::exists(path / (std::string(key) + ".npy")))
        a[key] = read_npy(path / (std::string(key) + ".npy"));
  } else
    for (auto &[key, value] : load_cache_fields(
             path, {"poses", "pose_aa", "root_orient", "pose_body", "trans",
                    "trans_orig", "betas", "beta", "gender", "mocap_frame_rate",
                    "mocap_framerate", "fps", "samp_output_up", "output_up",
                    "human_scale", "human_scale_mode"}))
      a[key] = value;
  auto tensor = [&](const char *key) {
    return array_tensor(a.at(key)).to(at::kFloat);
  };
  auto string = [&](const char *key, const char *fallback) {
    return a.contains(key) ? array_metadata_string(a.at(key), flat)
                           : std::string(fallback);
  };
  auto scalar = [&](const char *key, double fallback) {
    if (!a.contains(key))
      return fallback;
    auto value = array_tensor(a.at(key));
    if (flat) {
      if (!value.numel())
        throw Error("IndexError",
                    "index 0 is out of bounds for axis 0 with size 0");
      return value.reshape({-1})[0].item<double>();
    }
    if (value.numel() != 1)
      throw Error("TypeError",
                  "only length-1 arrays can be converted to Python scalars");
    return value.item<double>();
  };
  SmplMotion out;
  if (flat) {
    auto pose = tensor(a.contains("poses") ? "poses" : "smpl_pose_axis_angle");
    out.pose = pose.reshape({pose.size(0), -1});
    out.translation = tensor(a.contains("transl") ? "transl" : "trans")
                          .reshape({out.pose.size(0), 3});
    out.betas = tensor("betas").reshape({-1});
    if (lower(string("model_type", "smplx")) != "smplx")
      throw std::invalid_argument("Expected SMPL-X sequence");
    out.fps = scalar("mocap_framerate", 30.);
    out.output_up = lower(string("output_up", "z"));
    out.human_scale = scalar("scale", 1.);
    out.source_format = "smplx_npy_sequence";
  } else {
    if (a.contains("poses")) {
      auto pose = tensor("poses");
      out.pose = pose.reshape({pose.size(0), -1});
    } else if (a.contains("pose_aa")) {
      auto pose = tensor("pose_aa");
      out.pose = pose.reshape({pose.size(0), -1});
    } else if (a.contains("root_orient") && a.contains("pose_body")) {
      auto root = tensor("root_orient").reshape({-1, 3});
      auto body = tensor("pose_body").reshape({root.size(0), -1});
      out.pose = at::cat({root, body}, 1);
    } else
      throw std::invalid_argument(
          "motion does not contain poses, pose_aa, or root_orient/pose_body");
    auto opts = at::TensorOptions().dtype(at::kFloat);
    out.translation = a.contains("trans") ? tensor("trans")
                      : a.contains("trans_orig")
                          ? tensor("trans_orig")
                          : at::zeros({out.pose.size(0), 3}, opts);
    if (out.translation.numel() != out.pose.size(0) * 3)
      throw Error("ValueError", "cannot reshape array of size " +
                                    std::to_string(out.translation.numel()) +
                                    " into shape (" +
                                    std::to_string(out.pose.size(0)) + ",3)");
    out.translation = out.translation.reshape({out.pose.size(0), 3});
    out.betas = (a.contains("betas")  ? tensor("betas")
                 : a.contains("beta") ? tensor("beta")
                                      : at::zeros({10}, opts))
                    .reshape({-1});
    out.fps = scalar("mocap_frame_rate",
                     scalar("mocap_framerate", scalar("fps", 30.)));
    out.output_up = lower(a.contains("samp_output_up")
                              ? array_metadata_string(a.at("samp_output_up"))
                              : string("output_up", "z"));
    out.human_scale = scalar("human_scale", 1.);
    out.scale_mode = string("human_scale_mode", "off");
    out.source_format = "smplx_npz";
  }
  out.gender = lower(string("gender", "neutral"));
  out.source_file = path.string();
  return out;
}
std::pair<std::string, SmplMotion>
select_smpl_motion(const std::filesystem::path &path, const std::string &key,
                   int64_t index) {
  namespace fs = std::filesystem;
  std::vector<std::pair<std::string, SmplMotion>> motions;
  auto add = [&](const std::string &name, const SmplMotion &motion) {
    for (auto &[existing, value] : motions)
      if (existing == name) {
        value = motion;
        return;
      }
    motions.emplace_back(name, motion);
  };
  if (fs::is_directory(path)) {
    bool flat =
        (fs::exists(path / "poses.npy") ||
         fs::exists(path / "smpl_pose_axis_angle.npy")) &&
        (fs::exists(path / "transl.npy") || fs::exists(path / "trans.npy")) &&
        fs::exists(path / "betas.npy");
    std::vector<fs::path> nr_models;
    for (auto &entry : fs::directory_iterator(path))
      if (entry.path().extension() == ".fbx")
        nr_models.push_back(entry.path());
    bool nr = !nr_models.empty() &&
              fs::is_directory(path / "motion_actor_retarget_205_with_ids");
    if (nr) {
      std::sort(nr_models.begin(), nr_models.end());
      std::vector<fs::path> files;
      for (auto &entry :
           fs::directory_iterator(path / "motion_actor_retarget_205_with_ids"))
        if (entry.path().extension() == ".bvh")
          files.push_back(entry.path());
      std::sort(files.begin(), files.end());
      if (files.empty())
        throw Error("FileNotFoundError", "No NR BVH motions found under " +
                                             fs::absolute(path).string());
      for (auto &file : files) {
        std::ifstream input(file);
        std::string line;
        int64_t count = 0;
        double dt = 0.;
        bool have_count = false, have_time = false;
        while (std::getline(input, line)) {
          auto pos = line.find_first_not_of(" \t\r\n");
          line = pos == std::string::npos ? "" : line.substr(pos);
          if (line.starts_with("Frames:")) {
            count = std::stoll(line.substr(7));
            have_count = true;
          } else if (line.starts_with("Frame Time:")) {
            dt = std::stod(line.substr(11));
            have_time = true;
            break;
          }
        }
        if (!have_count || !have_time)
          throw Error("ValueError",
                      "BVH motion header is incomplete: " + file.string());
        if (dt == 0.)
          throw Error("ZeroDivisionError", "float division by zero");
        SmplMotion motion;
        motion.nr_sequence = std::make_shared<NrSequence>();
        motion.nr_sequence->root = fs::canonical(path);
        motion.nr_sequence->fbx_path = fs::canonical(nr_models.front());
        motion.nr_sequence->bvh_path = fs::canonical(file);
        motion.pose = at::empty({count, 0}, at::kFloat);
        motion.translation = at::zeros({count, 3}, at::kFloat);
        motion.betas = at::zeros({10}, at::kFloat);
        motion.model_type = "nr_fbx";
        motion.source_format = "nr_fbx_bvh";
        motion.source_file = motion.nr_sequence->bvh_path.string();
        motion.output_up = "y";
        motion.fps = 1. / dt;
        add(file.stem().string(), motion);
        add(file.filename().string(), motion);
      }
    } else if (flat) {
      auto motion = load_smpl_motion(path);
      add(path.filename().string(), motion);
      add(path.stem().string(), motion);
    } else {
      std::vector<fs::path> files;
      for (auto &entry : fs::directory_iterator(path))
        if (entry.path().extension() == ".npz" ||
            entry.path().extension() == ".bvh")
          files.push_back(entry.path());
      std::sort(files.begin(), files.end());
      if (files.empty())
        throw Error("FileNotFoundError",
                    "No .npz or .bvh motion files found in " + path.string() +
                        ".");
      for (auto &file : files) {
        auto motion = load_smpl_motion(file);
        add(file.stem().string(), motion);
        add(file.filename().string(), motion);
      }
    }
  } else
    add(path.stem().string(), load_smpl_motion(path));
  if (!key.empty()) {
    for (auto &entry : motions)
      if (entry.first == key)
        return entry;
    std::string first;
    for (size_t i = 0; i < std::min(size_t(8), motions.size()); ++i) {
      if (i)
        first += ", ";
      first += motions[i].first;
    }
    throw Error("KeyError",
                "Sequence key '" + key + "' not found. First keys: " + first);
  }
  if (index < 0 || size_t(index) >= motions.size())
    throw Error("IndexError", "seq_index=" + std::to_string(index) +
                                  " outside [0, " +
                                  std::to_string(motions.size()) + ")");
  return motions[index];
}
std::vector<int32_t> slice_frames(int64_t count, int64_t start, int64_t end,
                                  int64_t stride, int64_t maximum) {
  end = end < 0 ? count : std::min(end, count);
  stride = std::max<int64_t>(1, stride);
  std::vector<int32_t> out;
  for (int64_t i = start; i < end; ++i) {
    out.push_back(static_cast<int32_t>(i));
    if (maximum > 0 && out.size() >= static_cast<size_t>(maximum))
      break;
    if (i > std::numeric_limits<int64_t>::max() - stride)
      break;
    i += stride - 1;
  }
  if (out.empty())
    throw std::invalid_argument("No frames selected.");
  return out;
}
BodyOutput smpl_motion_batch(const SmplxModel &model, const SmplMotion &motion,
                             const std::vector<int32_t> &frames) {
  std::vector<int64_t> indices(frames.begin(), frames.end());
  for (auto &i : indices)
    if (i < 0)
      i += motion.pose.size(0);
  auto ids =
      at::from_blob(indices.data(), {static_cast<int64_t>(indices.size())},
                    at::TensorOptions().dtype(at::kLong))
          .clone();
  auto pose = motion.pose.index_select(0, ids);
  auto translation = motion.translation.index_select(0, ids);
  auto betas = motion.betas.slice(0, 0, 10);
  if (betas.numel() < 10)
    betas = at::constant_pad_nd(betas, {0, 10 - betas.numel()}, 0);
  betas = betas.unsqueeze(0).repeat({static_cast<int64_t>(frames.size()), 1});
  auto output = model.forward(betas, pose, translation);
  output.vertices = output.vertices.detach().to(at::kCPU).contiguous();
  output.joints = output.joints.detach().to(at::kCPU).contiguous();
  output.shaped = at::Tensor();
  std::string mode = lower(motion.scale_mode);
  bool close = std::abs(motion.human_scale - 1.) <= 1e-8 + 1e-5;
  float scale = static_cast<float>(motion.human_scale);
  if ((mode == "local" || mode == "world") && !close) {
    auto trans = translation.contiguous();
    auto *origin = trans.data_ptr<float>();
    for (auto *t : {&output.vertices, &output.joints}) {
      float *data = t->data_ptr<float>();
      size_t points = t->size(1);
      for (size_t f = 0; f < frames.size(); ++f)
        for (size_t j = 0; j < points; ++j)
          for (int k = 0; k < 3; ++k) {
            auto &value = data[(f * points + j) * 3 + k];
            value = mode == "local" ? (value - origin[f * 3 + k]) * scale +
                                          origin[f * 3 + k]
                                    : value * scale;
          }
    }
  }
  return output;
}
} // namespace umr
