#include "umr/kinematics.hpp"
#include "umr/numerics.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
extern "C" void geometry(int, const int *, const int *, const double *,
                         const double *, const double *, int, double *);
extern "C" void batch_jac(uintptr_t, uintptr_t, int, const int *,
                          const double *, const double *, double *, double *,
                          double *);
namespace umr {
namespace {
std::map<int, std::vector<size_t>> groups(const SlotTemplate &t,
                                          const std::vector<int> &ids) {
  std::map<int, std::vector<size_t>> g;
  for (size_t i = 0; i < ids.size(); ++i)
    g[t.geom_ids.at(ids[i])].push_back(i);
  return g;
}
} // namespace
std::vector<Vec3> template_world(const mjData *d, const SlotTemplate &t,
                                 const std::vector<int> &ids, bool normal) {
  std::vector<Vec3> out(ids.size());
  for (const auto &[geom, indices] : groups(t, ids)) {
    std::vector<double> local;
    local.reserve(indices.size() * 3);
    for (auto i : indices)
      for (float x : (normal ? t.normals : t.positions).at(ids[i]))
        local.push_back(x);
    auto product = matmul({local.data(), indices.size(), 3, 3, 1},
                          {d->geom_xmat + geom * 9, 3, 3, 1, 3});
    for (size_t j = 0; j < indices.size(); ++j)
      for (size_t k = 0; k < 3; ++k)
        out[indices[j]][k] =
            normal ? product[j * 3 + k]
                   : product[j * 3 + k] + d->geom_xpos[geom * 3 + k];
  }
  if (normal)
    for (auto &v : out) {
      double n = row_norm3(v.data());
      double divisor = std::isnan(n) ? n : std::max(n, 1e-12);
      for (auto &x : v)
        x /= divisor;
    }
  return out;
}
std::vector<double> template_world_z(const mjData *d, const SlotTemplate &t,
                                     const std::vector<int> &ids) {
  std::vector<double> out(ids.size());
  for (const auto &[geom, indices] : groups(t, ids)) {
    std::vector<double> local;
    local.reserve(indices.size() * 3);
    for (auto i : indices)
      for (float x : t.positions.at(ids[i]))
        local.push_back(x);
    auto product = matmul({local.data(), indices.size(), 3, 3, 1},
                          {d->geom_xmat + geom * 9 + 6, 3, 1, 1, 1});
    for (size_t j = 0; j < indices.size(); ++j)
      out[indices[j]] = product[j] + d->geom_xpos[geom * 3 + 2];
  }
  return out;
}
std::vector<Vec3> legacy_template_world(const mjData *d, const SlotTemplate &t,
                                        const std::vector<int> &ids,
                                        bool normal) {
  std::vector<double> local;
  for (const auto &v : normal ? t.normals : t.positions)
    local.insert(local.end(), v.begin(), v.end());
  // The historical ABI expects contiguous binary64 locals, including all slots.
  std::vector<Vec3> out(ids.size());
  for (int id : ids)
    (void)t.geom_ids.at(id);
  geometry(static_cast<int>(ids.size()), ids.data(), t.geom_ids.data(),
           local.data(), d->geom_xmat, d->geom_xpos, !normal,
           reinterpret_cast<double *>(out.data()));
  return out;
}
std::vector<Vec3> SlotKinematics::points(const std::vector<int> &ids) {
  if (legacy_ && points_.empty()) {
    std::vector<int> all(template_.geom_ids.size());
    std::iota(all.begin(), all.end(), 0);
    auto dense = legacy_template_world(data_, template_, all);
    for (size_t i = 0; i < all.size(); ++i) {
      points_[all[i]] = dense[i];
      z_[all[i]] = dense[i][2];
    }
  }
  std::vector<int> missing;
  for (int id : ids)
    if (!points_.contains(id))
      missing.push_back(id);
  auto values = template_world(data_, template_, missing);
  for (size_t i = 0; i < missing.size(); ++i) {
    points_[missing[i]] = values[i];
    z_[missing[i]] = values[i][2];
  }
  std::vector<Vec3> out;
  for (int id : ids)
    out.push_back(points_.at(id));
  return out;
}
std::vector<Vec3> SlotKinematics::normals(const std::vector<int> &ids) {
  if (legacy_ && normals_.empty()) {
    std::vector<int> all(template_.geom_ids.size());
    std::iota(all.begin(), all.end(), 0);
    auto dense = legacy_template_world(data_, template_, all, true);
    for (size_t i = 0; i < all.size(); ++i) {
      double divisor = std::max(row_norm3(dense[i].data()), 1e-12);
      for (auto &v : dense[i])
        v /= divisor;
      normals_[all[i]] = dense[i];
    }
  }
  std::vector<int> missing;
  for (int id : ids)
    if (!normals_.contains(id))
      missing.push_back(id);
  auto values = template_world(data_, template_, missing, true);
  for (size_t i = 0; i < missing.size(); ++i)
    normals_[missing[i]] = values[i];
  std::vector<Vec3> out;
  for (int id : ids)
    out.push_back(normals_.at(id));
  return out;
}
std::vector<double> SlotKinematics::points_z(const std::vector<int> &ids) {
  if (legacy_) {
    auto p = points(ids);
    std::vector<double> z;
    for (const auto &v : p)
      z.push_back(v[2]);
    return z;
  }
  std::vector<int> missing;
  for (int id : ids)
    if (!z_.contains(id) && !points_.contains(id))
      missing.push_back(id);
  auto values = template_world_z(data_, template_, missing);
  for (size_t i = 0; i < missing.size(); ++i)
    z_[missing[i]] = values[i];
  std::vector<double> out;
  for (int id : ids)
    out.push_back(points_.contains(id) ? points_.at(id)[2] : z_.at(id));
  return out;
}
void SlotKinematics::ensure(const std::vector<int> &ids) {
  auto ordered = ids;
  std::sort(ordered.begin(), ordered.end());
  ordered.erase(std::unique(ordered.begin(), ordered.end()), ordered.end());
  for (int id : ordered) {
    if (!legacy_) {
      jacobians(id);
      continue;
    }
    if (jac_.contains(id))
      continue;
    const auto &p = point(id);
    const auto &n = normal(id);
    auto &j = jac_[id];
    j.first.resize(3 * model_->nv);
    j.second.resize(3 * model_->nv);
    auto &jn = normal_jac_[id];
    jn.resize(3 * model_->nv);
    int body = model_->geom_bodyid[template_.geom_ids.at(id)];
    batch_jac(reinterpret_cast<uintptr_t>(model_),
              reinterpret_cast<uintptr_t>(data_), 1, &body, p.data(), n.data(),
              j.first.data(), j.second.data(), jn.data());
  }
}
const Vec3 &SlotKinematics::point(int id) {
  if (!points_.contains(id))
    points({id});
  return points_.at(id);
}
const Vec3 &SlotKinematics::normal(int id) {
  if (!normals_.contains(id))
    normals({id});
  return normals_.at(id);
}
const std::pair<std::vector<double>, std::vector<double>> &
SlotKinematics::jacobians(int id) {
  if (!jac_.contains(id)) {
    const auto &p = point(id);
    auto &j = jac_[id];
    j.first.resize(3 * model_->nv);
    j.second.resize(3 * model_->nv);
    int body = model_->geom_bodyid[template_.geom_ids.at(id)];
    mj_jac(model_, data_, j.first.data(), j.second.data(), p.data(), body);
  }
  return jac_.at(id);
}
const std::vector<double> &SlotKinematics::normal_jacobian(int id) {
  if (!normal_jac_.contains(id)) {
    auto n = normal(id);
    const auto &j = jacobians(id).second;
    double skew[9] = {0., -n[2], n[1], n[2], 0., -n[0], -n[1], n[0], 0.};
    for (auto &x : skew)
      x = -x;
    normal_jac_[id] =
        matmul({skew, 3, 3, 3, 1},
               {j.data(), 3, static_cast<size_t>(model_->nv), model_->nv, 1});
  }
  return normal_jac_.at(id);
}
} // namespace umr
