#include "umr/step_bounds.hpp"
#include "umr/numerics.hpp"
#include "umr/sort.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace umr {
StepBounds step_bounds(const mjModel *m, const std::vector<double> &qpos,
                       double maximum, const std::vector<JointLimit> &limits,
                       bool box, const std::optional<std::vector<int>> &ids,
                       const std::vector<DofBox> &overrides) {
  const double inf = std::numeric_limits<double>::infinity();
  maximum = std::abs(maximum);
  StepBounds b{std::vector<double>(m->nv, -inf),
               std::vector<double>(m->nv, inf)};
  if (box && std::isfinite(maximum)) {
    if (ids) {
      for (int id : *ids) {
        b.lower.at(id) = std::max(b.lower.at(id), -maximum);
        b.upper.at(id) = std::min(b.upper.at(id), maximum);
      }
    } else {
      std::fill(b.lower.begin(), b.lower.end(), -maximum);
      std::fill(b.upper.begin(), b.upper.end(), maximum);
    }
  }
  for (auto &v : overrides) {
    b.lower.at(v.dof_id) = -std::abs(v.maximum);
    b.upper.at(v.dof_id) = std::abs(v.maximum);
  }
  for (auto &v : limits) {
    if (!std::isfinite(v.lower) && !std::isfinite(v.upper))
      continue;
    double q = qpos.at(m->jnt_qposadr[v.joint_id]);
    double lo = std::isfinite(v.lower) ? v.lower - q : -inf,
           hi = std::isfinite(v.upper) ? v.upper - q : inf;
    auto &l = b.lower.at(v.dof_id);
    auto &u = b.upper.at(v.dof_id);
    l = std::max(l, lo);
    u = std::min(u, hi);
    if (l > u) {
      if (!box)
        l = u = .5 * (lo + hi);
      else if (q < v.lower)
        l = u = std::min(lo, maximum);
      else if (q > v.upper)
        l = u = std::max(hi, -maximum);
    }
  }
  return b;
}
namespace {
double clip(double x, double lo, double hi) {
  if (std::isnan(lo))
    return lo;
  if (std::isnan(hi))
    return hi;
  return x < lo ? lo : (x > hi ? hi : x);
}
} // namespace
std::vector<double> clamp_joint_ranges(const mjModel *m, std::vector<double> q,
                                       const std::vector<JointLimit> &limits) {
  for (int j = 0; j < m->njnt; ++j) {
    if (m->jnt_type[j] != mjJNT_HINGE && m->jnt_type[j] != mjJNT_SLIDE)
      continue;
    int adr = m->jnt_qposadr[j];
    auto i = std::find_if(limits.begin(), limits.end(),
                          [&](auto &v) { return v.qpos_id == adr; });
    if (i != limits.end()) {
      if (std::isfinite(i->lower) || std::isfinite(i->upper))
        q.at(adr) = clip(q.at(adr), i->lower, i->upper);
    } else if (m->jnt_limited[j])
      q.at(adr) = clip(q.at(adr), m->jnt_range[2 * j], m->jnt_range[2 * j + 1]);
  }
  size_t n = q.size() > 3 ? std::min<size_t>(4, q.size() - 3) : 0;
  double norm = n ? std::sqrt(dot(q.data() + 3, 1, q.data() + 3, 1, n)) : 0.;
  double denominator = std::max(norm, 1e-12);
  for (size_t i = 0; i < n; ++i)
    q[3 + i] /= denominator;
  return q;
}
GroundSelection ground_penetration_slots(const std::vector<double> &z,
                                         const std::vector<int> &ids,
                                         int maximum, double threshold,
                                         double margin) {
  GroundSelection out;
  if (ids.empty())
    return out;
  if (z.size() != ids.size())
    throw std::invalid_argument(
        "Ground penetration z count does not match slot count");
  for (size_t i = 0; i < ids.size(); ++i)
    if (!(threshold >= 0.) || z[i] < margin + threshold) {
      out.ids.push_back(ids[i]);
      out.z.push_back(z[i]);
    }
  if (maximum > 0 && out.ids.size() > static_cast<size_t>(maximum)) {
    auto chosen = argpartition(out.z, maximum - 1);
    chosen.resize(maximum);
    std::stable_sort(chosen.begin(), chosen.end(), [&](auto a, auto b) {
      double x = out.z[a], y = out.z[b];
      if (x < y || (!std::isnan(x) && std::isnan(y)))
        return true;
      if (y < x || (!std::isnan(y) && std::isnan(x)))
        return false;
      return out.ids[a] < out.ids[b];
    });
    GroundSelection selected;
    for (auto i : chosen) {
      selected.ids.push_back(out.ids[i]);
      selected.z.push_back(out.z[i]);
    }
    return selected;
  }
  return out;
}
} // namespace umr
