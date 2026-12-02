#include "umr/trajectory.hpp"
#include "umr/numerics.hpp"
#include "umr/profile.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace umr {
BidirectionalSelection select_bidirectional(const DirectionResult &f,
                                            const DirectionResult &b,
                                            const std::vector<int> &joints,
                                            double continuity,
                                            double switch_cost) {
  if (f.frames != b.frames || f.nq != b.nq || f.frames == 0)
    throw std::invalid_argument("bidirectional trajectory shape mismatch");
  continuity = std::max(0., continuity);
  switch_cost = std::max(0., switch_cost);
  BidirectionalSelection out;
  out.backward.resize(f.frames);
  out.scores.resize(f.frames * 2, std::numeric_limits<double>::infinity());
  std::vector<unsigned char> parents(f.frames * 2, 0);
  out.scores[0] = f.costs.at(0);
  out.scores[1] = b.costs.at(0);
  auto argmin = [](double a, double b) {
    return (b < a || (!std::isnan(a) && std::isnan(b))) ? 1 : 0;
  };
  for (size_t frame = 1; frame < f.frames; ++frame)
    for (int state = 0; state < 2; ++state) {
      double scores[2];
      auto &current = state ? b : f;
      for (int prev = 0; prev < 2; ++prev) {
        auto &previous = prev ? b : f;
        std::vector<double> dq;
        for (int adr : joints)
          dq.push_back(
              static_cast<double>(current.qpos.at(frame * f.nq + adr)) -
              static_cast<double>(previous.qpos.at((frame - 1) * f.nq + adr)));
        double transition =
            continuity * dot(dq.data(), 1, dq.data(), 1, dq.size());
        if (state != prev)
          transition += switch_cost;
        scores[prev] = out.scores[(frame - 1) * 2 + prev] + transition;
      }
      int best = argmin(scores[0], scores[1]);
      parents[frame * 2 + state] = best;
      out.scores[frame * 2 + state] =
          static_cast<double>(current.costs.at(frame)) + scores[best];
    }
  out.backward.back() = argmin(out.scores[(f.frames - 1) * 2],
                               out.scores[(f.frames - 1) * 2 + 1]);
  for (size_t frame = f.frames - 1; frame > 0; --frame)
    out.backward[frame - 1] = parents[frame * 2 + out.backward[frame]];
  return out;
}
TrajectoryResult solve_trajectory(mjModel *m, mjData *d, const SlotTemplate &t,
                                  const FrameReader &reader,
                                  const FrameOptions &options,
                                  const TrajectoryOptions &settings,
                                  const CollisionCache *self_cache,
                                  const CollisionCache *ground_cache,
                                  ObjectCollisionCache *object_cache) {
  ProfileStage profile("trajectory_solve_and_selection");
  if (settings.frames == 0)
    throw std::invalid_argument("empty trajectory");
  TrajectoryResult result;
  std::vector<int> joints;
  auto direction = [&](bool reverse) {
    DirectionResult out;
    out.frames = settings.frames;
    out.nq = m->nq;
    out.qpos.resize(out.frames * out.nq);
    out.costs.resize(out.frames);
    out.raw_qpos.resize(out.frames * out.nq);
    out.raw_costs.resize(out.frames);
    std::optional<std::vector<double>> previous, previous2;
    std::map<int, Vec3> anchors;
    for (size_t step = 0; step < settings.frames; ++step) {
      size_t frame = reverse ? settings.frames - step - 1 : step;
      auto input = reader(frame);
      if (joints.empty())
        joints = input.joint_qpos;
      input.previous = previous;
      input.previous2 = previous2;
      if (previous)
        input.qpos = *previous;
      auto frame_options = options;
      if (!previous && settings.initial_iterations > 0)
        frame_options.iterations = settings.initial_iterations;
      if (settings.observer)
        settings.observer(frame, reverse, nullptr);
      auto solved = solve_frame(m, d, t, input, frame_options, anchors,
                                self_cache, ground_cache, false, object_cache);
      if (settings.observer)
        settings.observer(frame, reverse, &solved);
      out.qp_calls += std::max(1, frame_options.iterations);
      for (size_t j = 0; j < out.nq; ++j)
        out.qpos[frame * out.nq + j] = static_cast<float>(solved.qpos[j]);
      std::copy(solved.qpos.begin(), solved.qpos.end(),
                out.raw_qpos.begin() + frame * out.nq);
      out.raw_costs[frame] = solved.cost;
      out.costs[frame] = static_cast<float>(solved.cost);
      previous2 = std::move(previous);
      previous = std::move(solved.qpos);
    }
    return out;
  };
  result.forward = direction(false);
  result.selected = result.forward;
  if (settings.bidirectional) {
    result.backward = direction(true);
    result.selection =
        select_bidirectional(result.forward, result.backward, joints,
                             settings.continuity_cost, settings.switch_cost);
    for (size_t frame = 0; frame < settings.frames; ++frame)
      if (result.selection.backward[frame]) {
        std::copy_n(result.backward.qpos.begin() + frame * m->nq, m->nq,
                    result.selected.qpos.begin() + frame * m->nq);
        result.selected.costs[frame] = result.backward.costs[frame];
        std::copy_n(result.backward.raw_qpos.begin() + frame * m->nq, m->nq,
                    result.selected.raw_qpos.begin() + frame * m->nq);
        result.selected.raw_costs[frame] = result.backward.raw_costs[frame];
      }
  } else
    result.selection.backward.resize(settings.frames, false);
  return result;
}
} // namespace umr
