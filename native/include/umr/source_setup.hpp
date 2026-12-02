#pragma once
#include "umr/segments.hpp"
#include "umr/slots.hpp"
#include "umr/source_features.hpp"
#include "umr/unicode.hpp"
namespace umr {
struct SmplSourceSetup {
  SmplMotion motion;
  std::vector<int32_t> frames;
  std::string sequence_key, template_name, model_type = "smplx";
  std::vector<std::string> joint_names;
  std::vector<Float3> reference, template_vertices, template_joints;
  std::vector<Face> faces;
  MeshBinding binding;
  std::vector<int> parts, selected;
  std::vector<double> point_costs, normal_costs;
  SlotData robot_slots;
  SourceFeatureOptions options;
};
SmplSourceSetup prepare_smpl_source(Value &args,
                                    const std::filesystem::path &root);
} // namespace umr
