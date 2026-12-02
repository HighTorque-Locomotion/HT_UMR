#pragma once
#include "umr/collision.hpp"
#include "umr/kinematics.hpp"
#include "umr/qp_step.hpp"
#include "umr/step_bounds.hpp"
namespace umr {
struct SelfContact {
  std::vector<std::array<int, 2>> pairs;
  std::vector<double> distances, weights;
};
struct ObjectContact {
  std::vector<double> distances;
  std::vector<int> ids;
  std::vector<Vec3> vectors, points;
  bool robot_slots = false;
  std::vector<double> pose;
};
struct FrameInput {
  std::vector<double> qpos;
  std::optional<std::vector<double>> previous, previous2;
  std::vector<Vec3> source;
  std::optional<std::vector<Vec3>> normals, normal_targets;
  std::vector<int> selected, joint_qpos, joint_dofs;
  std::vector<double> point_costs;
  std::optional<std::vector<double>> normal_costs;
  std::optional<SelfContact> self_contact;
  std::optional<ObjectContact> object_contact;
  std::optional<std::vector<double>> ground_distances, ground_weights;
};
struct FrameOptions {
  bool legacy_geometry = false, legacy_core = false;
  int iterations = 1;
  double damping = 0, smooth = 0, temporal_smooth = 0;
  double self_contact_cost = 0, ground_cost = 0, anchor_cost = 0,
         ground_contact_threshold = 0;
  int ground_contact_maximum = 0;
  double object_cost = 0, object_threshold = 0;
  int object_maximum = 0;
  bool local_box = true, local_l2 = false, root_box = false, root_l2 = false;
  double max_dq = 0, local_radius = 0, root_translation_max = 0,
         root_rotation_max = 0, root_translation_radius = 0,
         root_rotation_radius = 0;
  bool ground_hard = false, ground_all = false, ground_collision = false;
  double ground_margin = 0, ground_threshold = 0, ground_slack = 0;
  int ground_maximum = 0;
  double self_penetration_cost = 0, self_tolerance = 0, self_margin = 0,
         self_threshold = 0, self_slack = 0;
  bool self_hard = false;
  double object_penetration_cost = 0, object_margin = 0,
         object_collision_threshold = 0, object_slack = 0;
  int object_max_pairs = 0;
  bool object_hard = false;
  std::vector<JointLimit> limits;
  std::vector<DofBox> dof_boxes;
};
struct FrameTrace {
  std::vector<double> qpos, jacobian, residual;
  QpStepResult qp;
};
struct FrameResult {
  std::vector<double> qpos;
  double cost = 0;
  std::vector<FrameTrace> trace;
};
FrameResult solve_frame(mjModel *, mjData *, const SlotTemplate &,
                        const FrameInput &, const FrameOptions &,
                        std::map<int, Vec3> &anchors,
                        const CollisionCache *self_cache = nullptr,
                        const CollisionCache *ground_cache = nullptr,
                        bool trace = false,
                        ObjectCollisionCache *object_cache = nullptr);
} // namespace umr
