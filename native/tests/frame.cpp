#include "umr/frame.hpp"
#include "umr/array.hpp"
#include "umr/trajectory.hpp"
#include <cstring>
#include <iostream>
template <class T> std::vector<T> vector_of(const umr::Array &a) {
  std::vector<T> out(a.nbytes / sizeof(T));
  std::memcpy(out.data(), a.data, a.nbytes);
  return out;
}
int main(int argc, char **argv) {
  try {
    if (argc < 5 || argc > 7)
      return 2;
    char error[2048];
    auto *m = mj_loadXML(argv[1], nullptr, error, sizeof(error));
    if (!m)
      throw std::runtime_error(error);
    auto *d = mj_makeData(m);
    std::map<std::string, umr::Array> a;
    for (auto &[k, v] : umr::load_cache(argv[2]))
      a[k] = v;
    int mode = std::stoi(argv[4]);
    umr::SlotTemplate t{vector_of<int>(a.at("geom")),
                        vector_of<std::array<float, 3>>(a.at("pos")),
                        vector_of<std::array<float, 3>>(a.at("normal"))};
    umr::FrameInput in;
    in.qpos = vector_of<double>(a.at("qpos"));
    in.previous = vector_of<double>(a.at("prev"));
    in.previous2 = vector_of<double>(a.at("prev2"));
    in.source = vector_of<umr::Vec3>(a.at("source"));
    in.selected = vector_of<int>(a.at("ids"));
    in.point_costs = vector_of<double>(a.at("costs"));
    in.joint_qpos = {7};
    in.joint_dofs = {6};
    if (mode & 1) {
      in.normals = vector_of<umr::Vec3>(a.at("targets"));
      in.normal_costs = vector_of<double>(a.at("normal_costs"));
    }
    if (mode & 2) {
      in.ground_distances = vector_of<double>(a.at("ground"));
      in.ground_weights = vector_of<double>(a.at("ground_weight"));
    }
    if (mode & 4)
      in.self_contact =
          umr::SelfContact{vector_of<std::array<int, 2>>(a.at("pairs")),
                           vector_of<double>(a.at("pair_dist")),
                           vector_of<double>(a.at("pair_weight"))};
    if (mode & 16) {
      umr::ObjectContact contact;
      contact.distances = vector_of<double>(a.at("object_dist"));
      contact.ids = vector_of<int>(a.at("object_ids"));
      contact.vectors = vector_of<umr::Vec3>(a.at("object_vectors"));
      contact.points = in.source;
      contact.robot_slots = mode & 32;
      in.object_contact = contact;
    }
    umr::FrameOptions o;
    bool trajectory = false;
    for (int i = 5; i < argc; ++i) {
      std::string option = argv[i];
      if (option == "trajectory")
        trajectory = true;
      else if (option == "cpp" || option == "cpp_core") {
        o.legacy_geometry = true;
        o.legacy_core = option == "cpp_core";
      } else
        throw std::runtime_error("unknown test mode");
    }
    o.object_cost = .3;
    o.object_threshold = .1;
    o.object_maximum = 5;
    o.iterations = 3;
    o.damping = .01;
    o.smooth = .2;
    o.temporal_smooth = .1;
    o.max_dq = .2;
    o.local_l2 = true;
    o.local_radius = .2;
    o.root_box = true;
    o.root_translation_max = .15;
    o.root_rotation_max = .1;
    o.root_l2 = true;
    o.root_translation_radius = .15;
    o.root_rotation_radius = .1;
    o.ground_cost = 2.;
    o.anchor_cost = .4;
    o.ground_contact_threshold = .1;
    o.ground_contact_maximum = 3;
    o.self_contact_cost = .3;
    o.limits = {{1, 6, 7, -1., 1.}};
    o.ground_hard = mode & 8;
    o.ground_all = true;
    o.ground_margin = .001;
    o.ground_threshold = .2;
    o.ground_maximum = 3;
    o.ground_slack = 20.;
    std::map<int, umr::Vec3> anchors;
    auto result =
        umr::solve_frame(m, d, t, in, o, anchors, nullptr, nullptr, true);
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
      auto &trace = result.trace[i];
      auto suffix = std::to_string(i);
      add("qpos" + suffix, trace.qpos, {trace.qpos.size()});
      add("J" + suffix, trace.jacobian,
          {trace.residual.size(), static_cast<size_t>(m->nv)});
      add("r" + suffix, trace.residual, {trace.residual.size()});
      add("dq" + suffix, trace.qp.dq, {trace.qp.dq.size()});
    }
    if (trajectory) {
      umr::TrajectoryOptions options;
      options.frames = 12;
      options.initial_iterations = 5;
      options.bidirectional = true;
      options.continuity_cost = .01;
      options.switch_cost = .01;
      auto trajectory = umr::solve_trajectory(
          m, d, t,
          [&](size_t frame) {
            auto input = in;
            for (auto &point : input.source)
              point[0] += static_cast<double>(frame) * .001;
            return input;
          },
          o, options);
      auto save_direction = [&](const char *prefix,
                                const umr::DirectionResult &direction) {
        add(std::string(prefix) + "_qpos",
            std::vector<double>(direction.qpos.begin(), direction.qpos.end()),
            {direction.frames, direction.nq});
        add(std::string(prefix) + "_costs",
            std::vector<double>(direction.costs.begin(), direction.costs.end()),
            {direction.frames});
      };
      save_direction("forward", trajectory.forward);
      save_direction("backward", trajectory.backward);
      save_direction("selected", trajectory.selected);
      add("dp", trajectory.selection.scores, {options.frames, 2});
      std::vector<double> mask;
      for (bool b : trajectory.selection.backward)
        mask.push_back(b);
      add("mask", mask, {options.frames});
    }
    umr::save_cache(argv[3], out);
    mj_deleteData(d);
    mj_deleteModel(m);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
