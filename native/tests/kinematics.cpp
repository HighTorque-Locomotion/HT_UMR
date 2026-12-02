#include "umr/kinematics.hpp"
#include "umr/array.hpp"
#include "umr/collision.hpp"
#include "umr/step_bounds.hpp"
#include <cstring>
#include <stdexcept>
int main(int argc, char **argv) {
  if (argc < 4 || argc > 6)
    return 2;
  char error[2048];
  auto *m = mj_loadXML(argv[1], nullptr, error, sizeof(error));
  if (!m)
    throw std::runtime_error(error);
  auto *d = mj_makeData(m);
  auto input = umr::load_cache(argv[2]);
  std::map<std::string, umr::Array> a;
  for (auto &[k, v] : input)
    a[k] = v;
  umr::SlotTemplate t;
  auto n = a.at("geom").shape[0];
  auto *g = reinterpret_cast<const int *>(a.at("geom").data);
  t.geom_ids.assign(g, g + n);
  t.positions.resize(n);
  t.normals.resize(n);
  std::memcpy(t.positions.data(), a.at("pos").data, n * 12);
  std::memcpy(t.normals.data(), a.at("normal").data, n * 12);
  std::memcpy(d->qpos, a.at("qpos").data, m->nq * 8);
  mj_forward(m, d);
  auto *ids_ptr = reinterpret_cast<const int *>(a.at("ids").data);
  std::vector<int> ids(ids_ptr, ids_ptr + a.at("ids").shape[0]);
  umr::SlotKinematics cache(m, d, t, argc >= 5);
  umr::Cache out;
  auto add = [&](std::string name, const auto &v, std::vector<size_t> shape) {
    std::vector<std::byte> bytes(v.size() * sizeof(v[0]));
    std::memcpy(bytes.data(), v.data(), bytes.size());
    out.emplace_back(name,
                     umr::make_array("<f8", shape, false, std::move(bytes)));
  };
  add("z_before", cache.points_z(ids), {ids.size()});
  add("points", cache.points(ids), {ids.size(), 3});
  add("z_after", cache.points_z(ids), {ids.size()});
  add("normals", cache.normals(ids), {ids.size(), 3});
  if (argc == 6) {
    cache.jacobians(ids.at(0));
    cache.ensure(ids);
  }
  for (size_t i = 0; i < ids.size(); ++i) {
    auto &j = cache.jacobians(ids[i]);
    add("jp" + std::to_string(i), j.first, {3, static_cast<size_t>(m->nv)});
    add("jr" + std::to_string(i), j.second, {3, static_cast<size_t>(m->nv)});
    add("jn" + std::to_string(i), cache.normal_jacobian(ids[i]),
        {3, static_cast<size_t>(m->nv)});
  }
  std::vector<double> q(d->qpos, d->qpos + m->nq);
  std::vector<umr::JointLimit> limits{{1, 6, 7, -.2, .3}};
  add("clamped", umr::clamp_joint_ranges(m, q, limits), {q.size()});
  for (int mode = 0; mode < 4; ++mode) {
    auto b = umr::step_bounds(m, q, .05, limits, mode % 2, std::vector<int>{6},
                              mode > 1 ? std::vector<umr::DofBox>{{6, .09}}
                                       : std::vector<umr::DofBox>{});
    add("lower" + std::to_string(mode), b.lower, {b.lower.size()});
    add("upper" + std::to_string(mode), b.upper, {b.upper.size()});
  }
  auto z = cache.points_z(ids);
  auto selection = umr::ground_penetration_slots(z, ids, 3, -1., 0.);
  add("ground_z", selection.z, {selection.z.size()});
  std::vector<double> selected_ids(selection.ids.begin(), selection.ids.end());
  add("ground_ids", selected_ids, {selected_ids.size()});
  umr::CollisionCache collision;
  for (int g = 0; g < m->ngeom; ++g) {
    collision.labels.push_back(g == 0 ? "floor" : "robot");
    if (g == 0)
      collision.ground_geoms.push_back(g);
    else
      collision.robot_geoms.push_back(g);
  }
  for (int mode = 0; mode < 2; ++mode) {
    auto rows = mode ? umr::ground_collision_rows(m, d, &collision, .01, .2, 2)
                     : umr::self_collision_rows(m, d, &collision, .3);
    add("collision_d" + std::to_string(mode), rows.distances,
        {rows.distances.size()});
    std::vector<double> flat;
    for (auto &row : rows.jacobians)
      flat.insert(flat.end(), row.begin(), row.end());
    add("collision_j" + std::to_string(mode), flat,
        {rows.distances.size(), static_cast<size_t>(m->nv)});
  }
  add("margins", std::vector<double>(m->geom_margin, m->geom_margin + m->ngeom),
      {static_cast<size_t>(m->ngeom)});
  umr::save_cache(argv[3], out);
  mj_deleteData(d);
  mj_deleteModel(m);
}
