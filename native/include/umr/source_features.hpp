#pragma once
#include "umr/body_runtime.hpp"
#include "umr/source_contacts.hpp"
#include "umr/source_surface.hpp"
#include <optional>
namespace umr {
struct CompositeRacketInputs;
struct SourceFeatureOptions {
  std::shared_ptr<CompositeRacketInputs> composite;
  BodyBatchOptions body;
  Cache metadata;
  int chunk_frames = 300;
  int maximum_part = 19;
  double scale = 1., mat_height = 0., ground_snap = .005;
  bool nr_uniform = true;
  bool ground_align = false, ground_contacts = true, self_contacts = true,
       normal_rotations = true;
  std::vector<std::string> contact_modes{"threshold_global_topk",
                                         "source_clearance_body_pair_topk"};
  SourceContactOptions contact;
  int left_toe = 10, right_toe = 11;
};
// The source binding/segmentation are native values. Their cold construction is
// separate from the motion-feature pass, matching the original workflow order.
void build_smpl_source_features(
    const std::filesystem::path &destination, BodyRuntime &,
    const std::filesystem::path &model, const SmplMotion &,
    const std::vector<int32_t> &frames, const std::vector<Float3> &reference,
    const std::vector<Face> &faces, const MeshBinding &,
    const std::vector<int> &parts, const std::vector<int> &selected,
    const SourceFeatureOptions &);
Cache build_smpl_batch_features(
    BodyRuntime &, const std::filesystem::path &, const SmplMotion &,
    const std::vector<int32_t> &, const std::vector<Float3> &,
    const std::vector<Face> &, const MeshBinding &, const std::vector<int> &,
    const std::vector<int> &, const SourceFeatureOptions &);
double estimate_smpl_stream_ground(BodyRuntime &, const std::filesystem::path &,
                                   const SmplMotion &,
                                   const std::vector<int32_t> &,
                                   const SourceFeatureOptions &);
Cache build_smpl_full_features(
    BodyRuntime &, const std::filesystem::path &model, const SmplMotion &,
    const std::vector<int32_t> &frames, const std::vector<Float3> &reference,
    const std::vector<Face> &faces, const MeshBinding &,
    const std::vector<int> &parts, const std::vector<int> &selected,
    const std::vector<Float3> &robot_normals, const SourceFeatureOptions &,
    std::optional<double> stream_ground = std::nullopt);
} // namespace umr
