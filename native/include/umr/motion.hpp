#pragma once
#include "umr/smplx.hpp"
#include "umr/soma_reader.hpp"
#include <optional>
namespace umr {
struct NrBvh;
struct NrSequence {
  std::filesystem::path root, fbx_path, bvh_path;
  std::shared_ptr<Cache> asset;
  std::shared_ptr<NrBvh> bvh;
};
struct SmplMotion {
  std::shared_ptr<NrSequence> nr_sequence;
  at::Tensor pose, translation, betas;
  std::shared_ptr<SomaRaw> soma_sequence, soma_template;
  std::string model_type = "smplx";
  bool zero_fingers = false;
  // Raw collection metadata, independent of pose storage length/string display.
  std::optional<Array> sequence_key_value;
  std::optional<int64_t> frame_count;
  bool translation_defaulted = false;
  std::string gender = "neutral", output_up = "z", scale_mode = "off",
              source_format, source_file;
  double fps = 30., human_scale = 1.;
};
std::pair<std::string, SmplMotion>
select_smpl_motion(const std::filesystem::path &, const std::string &, int64_t);
int64_t motion_frame_count(const SmplMotion &);
Array motion_sequence_key(const SmplMotion &, const std::string &);
SmplMotion load_smpl_motion(const std::filesystem::path &);
std::vector<int32_t> slice_frames(int64_t count, int64_t start, int64_t end,
                                  int64_t stride, int64_t maximum);
BodyOutput smpl_motion_batch(const SmplxModel &, const SmplMotion &,
                             const std::vector<int32_t> &frames);
} // namespace umr
