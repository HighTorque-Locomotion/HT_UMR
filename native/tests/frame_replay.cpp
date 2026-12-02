#include "umr/array.hpp"
#include "umr/frame_options.hpp"
#include "umr/source_cache.hpp"
#include "umr/trajectory.hpp"
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
template <class T> std::vector<T> values(const umr::Array &a) {
  std::vector<T> v(a.nbytes / sizeof(T));
  std::memcpy(v.data(), a.data, a.nbytes);
  return v;
}
int main(int argc, char **argv) {
  try {
    if (argc != 5 && argc != 6)
      return 2;
    char error[4096];
    auto *m = mj_loadXML(argv[1], nullptr, error, sizeof(error));
    if (!m)
      throw std::runtime_error(error);
    auto *d = mj_makeData(m);
    std::map<std::string, umr::Array> a;
    for (auto &[k, v] : umr::load_cache(argv[2]))
      a[k] = v;
    std::ifstream f(argv[3]);
    std::ostringstream stream;
    stream << f.rdbuf();
    auto config = umr::parse_json(stream.str());
    auto o = umr::frame_options(*config.find("args"));
    auto number = [](const umr::Value &v) {
      return v.kind == umr::Value::Kind::Float ? v.real : std::stod(v.text);
    };
    for (auto &item : config.find("limits")->items)
      o.limits.push_back({static_cast<int>(number(*item.find("joint_id"))),
                          static_cast<int>(number(*item.find("dof_id"))),
                          static_cast<int>(number(*item.find("qpos_id"))),
                          number(*item.find("lower")),
                          number(*item.find("upper"))});
    for (auto &item : config.find("dof_boxes")->items)
      o.dof_boxes.push_back({static_cast<int>(number(*item.find("dof_id"))),
                             number(*item.find("max_dq"))});
    umr::SlotTemplate t{values<int>(a.at("geom")),
                        values<std::array<float, 3>>(a.at("pos")),
                        values<std::array<float, 3>>(a.at("normal"))};
    umr::FrameInput in;
    in.qpos = values<double>(a.at("qpos"));
    if (a.contains("prev"))
      in.previous = values<double>(a.at("prev"));
    if (a.contains("prev2"))
      in.previous2 = values<double>(a.at("prev2"));
    in.source = values<umr::Vec3>(a.at("source"));
    in.selected = values<int>(a.at("ids"));
    in.point_costs = values<double>(a.at("costs"));
    in.joint_qpos = values<int>(a.at("joint_qpos"));
    in.joint_dofs = values<int>(a.at("joint_dofs"));
    if (a.contains("targets"))
      in.normals = values<umr::Vec3>(a.at("targets"));
    if (a.contains("normal_targets"))
      in.normal_targets = values<umr::Vec3>(a.at("normal_targets"));
    if (a.contains("normal_costs"))
      in.normal_costs = values<double>(a.at("normal_costs"));
    if (a.contains("ground"))
      in.ground_distances = values<double>(a.at("ground"));
    if (a.contains("ground_weight"))
      in.ground_weights = values<double>(a.at("ground_weight"));
    if (a.contains("pairs"))
      in.self_contact =
          umr::SelfContact{values<std::array<int, 2>>(a.at("pairs")),
                           values<double>(a.at("pair_dist")),
                           values<double>(a.at("pair_weight"))};
    std::map<int, umr::Vec3> anchors;
    if (a.contains("anchor_ids")) {
      auto ids = values<int>(a.at("anchor_ids"));
      auto points = values<umr::Vec3>(a.at("anchor_points"));
      for (size_t i = 0; i < ids.size(); ++i)
        anchors[ids[i]] = points[i];
    }
    auto collision =
        [&](const char *key) -> std::optional<umr::CollisionCache> {
      auto *c = config.find(key);
      if (!c || c->kind == umr::Value::Kind::Null)
        return {};
      umr::CollisionCache out;
      for (auto &g : c->find("geom_ids")->items)
        out.robot_geoms.push_back(number(g));
      if (auto *ground = c->find("ground_geom_ids"))
        for (auto &g : ground->items)
          out.ground_geoms.push_back(number(g));
      for (auto &label : c->find("labels")->items)
        out.labels.push_back(label.text);
      return out;
    };
    auto self = collision("self_cache"), ground = collision("ground_cache");
    auto frame_options = o;
    if (auto *i = config.find("frame_iters");
        i && i->kind != umr::Value::Kind::Null)
      frame_options.iterations = number(*i);
    auto result = umr::solve_frame(m, d, t, in, frame_options, anchors,
                                   self ? &*self : nullptr,
                                   ground ? &*ground : nullptr, true);
    umr::Cache out;
    auto add = [&](std::string name, const std::vector<double> &v,
                   std::vector<size_t> shape) {
      std::vector<std::byte> bytes(v.size() * 8);
      std::memcpy(bytes.data(), v.data(), bytes.size());
      out.emplace_back(name,
                       umr::make_array("<f8", shape, false, std::move(bytes)));
    };
    add("qpos", result.qpos, {result.qpos.size()});
    add("cost", {result.cost}, {1});
    for (size_t i = 0; i < result.trace.size(); ++i) {
      auto &tr = result.trace[i];
      auto n = std::to_string(i);
      add("qpos" + n, tr.qpos, {tr.qpos.size()});
      add("J" + n, tr.jacobian,
          {tr.residual.size(), static_cast<size_t>(m->nv)});
      add("r" + n, tr.residual, {tr.residual.size()});
      add("dq" + n, tr.qp.dq, {tr.qp.dq.size()});
    }
    if (argc == 6) {
      auto &args = *config.find("args");
      auto refs = values<std::array<float, 3>>(a.at("reference_normals"));
      auto initial = values<double>(a.at("q_body_zero"));
      umr::CachedFrameReader reader(
          umr::load_cache(argv[5]), in, refs, initial,
          args.find("surface_normal_cost_mode")->text == "tpose_offset",
          o.self_contact_cost > 0);
      umr::TrajectoryOptions settings;
      settings.frames = reader.frames();
      settings.initial_iterations = number(*args.find("pose_init_iters"));
      settings.bidirectional =
          args.find("trajectory_warm_start_mode")->text == "bidirectional";
      settings.continuity_cost = number(
          *args.find("trajectory_warm_start_bidirectional_continuity_cost"));
      settings.switch_cost =
          number(*args.find("trajectory_warm_start_bidirectional_switch_cost"));
      auto trajectory = umr::solve_trajectory(m, d, t, reader, o, settings,
                                              self ? &*self : nullptr,
                                              ground ? &*ground : nullptr);
      auto direction = [&](const char *prefix, const umr::DirectionResult &v) {
        add(std::string(prefix) + "_qpos",
            std::vector<double>(v.qpos.begin(), v.qpos.end()),
            {v.frames, v.nq});
        add(std::string(prefix) + "_costs",
            std::vector<double>(v.costs.begin(), v.costs.end()), {v.frames});
        add(std::string(prefix) + "_raw_qpos", v.raw_qpos, {v.frames, v.nq});
        add(std::string(prefix) + "_raw_costs", v.raw_costs, {v.frames});
      };
      direction("forward", trajectory.forward);
      direction("backward", trajectory.backward);
      direction("selected", trajectory.selected);
      add("dp", trajectory.selection.scores, {settings.frames, 2});
      std::vector<double> mask;
      for (bool b : trajectory.selection.backward)
        mask.push_back(b);
      add("mask", mask, {settings.frames});
    }
    umr::save_cache(argv[4], out);
    mj_deleteData(d);
    mj_deleteModel(m);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
