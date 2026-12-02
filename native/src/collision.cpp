#include "umr/collision.hpp"
#include "umr/numerics.hpp"
#include "umr/sort.hpp"
#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
namespace umr {
std::vector<double>
collision_relative_jacobian(const mjModel *m, const mjData *d, int g1, int g2,
                            const std::vector<std::string> &labels,
                            const double *fromto, double distance) {
  double delta[3], normal[3];
  for (int k = 0; k < 3; ++k)
    delta[k] = fromto[k] - fromto[k + 3];
  double norm = norm3(delta);
  double sign = distance >= 0. ? 1. : -1.;
  auto ground = [](const std::string &s) {
    return s.find("ground") != std::string::npos ||
           s.find("floor") != std::string::npos;
  };
  if (norm > 1e-12) {
    for (int k = 0; k < 3; ++k)
      normal[k] = sign * (delta[k] / norm);
  } else if (ground(labels.at(g2))) {
    normal[0] = 0. * sign;
    normal[1] = 0. * sign;
    normal[2] = 1. * sign;
  } else if (ground(labels.at(g1))) {
    normal[0] = 0. * sign;
    normal[1] = 0. * sign;
    normal[2] = -1. * sign;
  } else
    std::fill(normal, normal + 3, 0.);
  std::vector<double> j1(3 * m->nv), j2(3 * m->nv), rotation(3 * m->nv);
  mj_jac(m, d, j1.data(), rotation.data(), fromto, m->geom_bodyid[g1]);
  std::fill(rotation.begin(), rotation.end(), 0.);
  mj_jac(m, d, j2.data(), rotation.data(), fromto + 3, m->geom_bodyid[g2]);
  for (size_t i = 0; i < j1.size(); ++i)
    j1[i] -= j2[i];
  return matmul({normal, 1, 3, 3, 1},
                {j1.data(), 3, static_cast<size_t>(m->nv), m->nv, 1});
}
namespace {
struct RestoreMargins {
  mjModel *m;
  std::vector<double> original;
  explicit RestoreMargins(mjModel *model)
      : m(model),
        original(model->geom_margin, model->geom_margin + model->ngeom) {}
  ~RestoreMargins() {
    std::copy(original.begin(), original.end(), m->geom_margin);
  }
};
CollisionRows collision_rows(mjModel *m, mjData *d, const CollisionCache *c,
                             double activation, bool ground, int maximum,
                             bool object = false) {
  CollisionRows out;
  if (!c || c->robot_geoms.empty() || (ground && c->ground_geoms.empty()))
    return out;
  std::set<int> robots(c->robot_geoms.begin(), c->robot_geoms.end()),
      grounds(c->ground_geoms.begin(), c->ground_geoms.end());
  std::set<std::pair<int, int>> candidates;
  {
    RestoreMargins restore(m);
    struct RestoreMasks {
      mjModel *m;
      std::vector<int> type, affinity;
      explicit RestoreMasks(mjModel *v)
          : m(v), type(v->geom_contype, v->geom_contype + v->ngeom),
            affinity(v->geom_conaffinity, v->geom_conaffinity + v->ngeom) {}
      ~RestoreMasks() {
        std::copy(type.begin(), type.end(), m->geom_contype);
        std::copy(affinity.begin(), affinity.end(), m->geom_conaffinity);
      }
    } masks(m);
    if (object) {
      for (int g : c->robot_geoms)
        m->geom_contype[g] = m->geom_conaffinity[g] = 1;
      for (int g : c->ground_geoms)
        m->geom_contype[g] = m->geom_conaffinity[g] = 1;
    }
    for (int g = 0; g < m->ngeom; ++g)
      m->geom_margin[g] = std::isnan(m->geom_margin[g])
                              ? m->geom_margin[g]
                              : std::max(m->geom_margin[g], activation);
    mj_collision(m, d);
    for (int i = 0; i < d->ncon; ++i) {
      int a = d->contact[i].geom[0], b = d->contact[i].geom[1];
      if (a < 0 || b < 0)
        continue;
      if (ground) {
        if (robots.contains(a) && grounds.contains(b))
          candidates.emplace(a, b);
        else if (robots.contains(b) && grounds.contains(a))
          candidates.emplace(b, a);
      } else if (robots.contains(a) && robots.contains(b))
        candidates.emplace(std::min(a, b), std::max(a, b));
    }
  }
  for (auto [a, b] : candidates) {
    double fromto[6] = {};
    double distance = mj_geomDistance(m, d, a, b, activation, fromto);
    if (object ? !(distance > activation) : distance <= activation) {
      out.jacobians.push_back(
          collision_relative_jacobian(m, d, a, b, c->labels, fromto, distance));
      out.distances.push_back(distance);
    }
  }
  if (maximum > 0 && out.distances.size() > static_cast<size_t>(maximum)) {
    auto order = argsort(out.distances);
    CollisionRows selected;
    for (int i = 0; i < maximum; ++i) {
      selected.jacobians.push_back(out.jacobians[order[i]]);
      selected.distances.push_back(out.distances[order[i]]);
    }
    return selected;
  }
  return out;
}
} // namespace
CollisionRows self_collision_rows(mjModel *m, mjData *d,
                                  const CollisionCache *c, double threshold) {
  return collision_rows(m, d, c, threshold, false, 0);
}
CollisionRows ground_collision_rows(mjModel *m, mjData *d,
                                    const CollisionCache *c, double margin,
                                    double threshold, int maximum) {
  return collision_rows(
      m, d, c, threshold >= 0. ? std::max(0., margin + threshold) : 1e6, true,
      maximum);
}
CollisionRows object_collision_rows(const std::vector<double> &qpos,
                                    const std::vector<double> &pose,
                                    ObjectCollisionCache *c, double margin,
                                    double threshold, int maximum) {
  if (!c)
    return {};
  auto *m = c->model;
  auto *d = c->data;
  if (pose.size() != 7 || qpos.size() < static_cast<size_t>(c->robot_nq))
    throw std::invalid_argument("object collision pose size mismatch");
  mj_resetData(m, d);
  std::copy(qpos.begin(), qpos.begin() + c->robot_nq, d->qpos);
  std::copy(pose.begin(), pose.end(), d->qpos + c->object_qadr);
  mj_forward(m, d);
  auto rows =
      collision_rows(m, d, &c->geometry, std::max({threshold, margin, 0.}),
                     true, maximum, true);
  for (auto &row : rows.jacobians)
    row.resize(c->robot_nv);
  return rows;
}

} // namespace umr
