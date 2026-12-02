#include "umr/object_collision.hpp"
#include "umr/smplx.hpp"
#include <fstream>
#include <iostream>
int main(int argc, char **argv) {
  if (argc != 6)
    return 2;
  try {
    char error[2048] = {};
    std::unique_ptr<mjModel, decltype(&mj_deleteModel)> main(
        mj_loadXML(argv[1], nullptr, error, sizeof(error)), mj_deleteModel);
    if (!main)
      throw std::runtime_error(error);
    umr::ObjectSource source;
    source.metadata = umr::Value::object();
    source.metadata.set("path", umr::Value::string(argv[2]));
    source.metadata.set("retarget_mesh_scale", umr::Value::floating(.789123));
    auto args = umr::Value::object();
    args.set("robot_object_hard_constraint", umr::Value::logical(true));
    args.set("robot_object_penetration_soft_cost", umr::Value::floating(2));
    auto cache =
        umr::build_object_collision(argv[1], &source, main.get(), args);
    if (!cache)
      return 3;
    auto raw = umr::load_cache(argv[3]);
    std::map<std::string, umr::Array> a(raw.begin(), raw.end());
    auto q = umr::array_tensor(a.at("qpos")),
         poses = umr::array_tensor(a.at("poses"));
    umr::Cache out;
    auto save = [&](const std::string &key, at::Tensor t) {
      out.emplace_back(key, umr::tensor_array(t));
    };
    auto ints = [&](const char *key, const std::vector<int> &v) {
      save(key, at::from_blob(const_cast<int *>(v.data()), {int64_t(v.size())},
                              at::kInt));
    };
    ints("robot_geoms", cache->cache.geometry.robot_geoms);
    ints("object_geoms", cache->cache.geometry.ground_geoms);
    save("qadr", at::scalar_tensor(cache->cache.object_qadr, at::kLong));
    for (int64_t i = 0; i < q.size(0); ++i) {
      std::vector<double> v(q[i].data_ptr<double>(),
                            q[i].data_ptr<double>() + q.size(1)),
          p(poses[i].data_ptr<double>(), poses[i].data_ptr<double>() + 7);
      auto rows = umr::object_collision_rows(v, p, &cache->cache, .01, .25, 3);
      std::vector<double> flat;
      for (auto &r : rows.jacobians)
        flat.insert(flat.end(), r.begin(), r.end());
      save("jac" + std::to_string(i),
           at::from_blob(flat.data(),
                         {int64_t(rows.jacobians.size()), main->nv},
                         at::kDouble));
      save("dist" + std::to_string(i),
           at::from_blob(rows.distances.data(),
                         {int64_t(rows.distances.size())}, at::kDouble));
    }
    umr::save_cache(argv[4], out);
    std::ofstream labels(argv[5]);
    for (auto &v : cache->cache.geometry.labels)
      labels << v << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
