#pragma once
#include <array>
#include <map>
#include <mujoco/mujoco.h>
#include <vector>
namespace umr {
using Vec3 = std::array<double, 3>;
struct SlotTemplate {
  std::vector<int> geom_ids;
  std::vector<std::array<float, 3>> positions, normals, root_points;
};
std::vector<Vec3> template_world(const mjData *, const SlotTemplate &,
                                 const std::vector<int> &,
                                 bool normals = false);
std::vector<double> template_world_z(const mjData *, const SlotTemplate &,
                                     const std::vector<int> &);
std::vector<Vec3> legacy_template_world(const mjData *, const SlotTemplate &,
                                        const std::vector<int> &,
                                        bool normals = false);
class SlotKinematics {
  const mjModel *model_;
  const mjData *data_;
  const SlotTemplate &template_;
  bool legacy_ = false;
  std::map<int, Vec3> points_, normals_;
  std::map<int, double> z_;
  std::map<int, std::pair<std::vector<double>, std::vector<double>>> jac_;
  std::map<int, std::vector<double>> normal_jac_;

public:
  SlotKinematics(const mjModel *m, const mjData *d, const SlotTemplate &t,
                 bool legacy = false)
      : model_(m), data_(d), template_(t), legacy_(legacy) {}
  void ensure(const std::vector<int> &);
  std::vector<Vec3> points(const std::vector<int> &);
  std::vector<Vec3> normals(const std::vector<int> &);
  std::vector<double> points_z(const std::vector<int> &);
  const Vec3 &point(int);
  const Vec3 &normal(int);
  const std::pair<std::vector<double>, std::vector<double>> &jacobians(int);
  const std::vector<double> &normal_jacobian(int);
};
} // namespace umr
