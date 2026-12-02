#include "umr/lqr.hpp"
#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>
namespace umr {
LqrResult lqr_smooth(const mjModel *m, const std::vector<double> &qpos,
                     size_t frames, const std::vector<int> &input_columns,
                     const std::vector<JointLimit> &limits,
                     const LqrOptions &options) {
  if (qpos.size() != frames * static_cast<size_t>(m->nq))
    throw std::invalid_argument("LQR qpos shape mismatch");
  LqrResult result;
  result.qpos = qpos;
  if (frames <= 1)
    return result;
  double data = std::max(options.data, 1e-12),
         velocity = std::max(options.velocity, 0.),
         acceleration = std::max(options.acceleration, 0.),
         jerk = std::max(options.jerk, 0.);
  if (velocity <= 0 && acceleration <= 0 && jerk <= 0)
    return result;
  std::set<int> columns;
  for (int id : input_columns)
    if (id >= 0 && id < m->nq)
      columns.insert(id);
  if (options.root_translation)
    for (int id = 0; id < 3 && id < m->nq; ++id)
      columns.insert(id);
  if (columns.empty())
    return result;
  std::vector<std::map<int, double>> system(frames);
  for (size_t i = 0; i < frames; ++i)
    system[i][i] = data;
  auto add_difference = [&](std::vector<int> coeff, double cost) {
    size_t order = coeff.size() - 1;
    if (!(cost > 0) || frames <= order)
      return;
    std::vector<std::map<int, int>> gram(frames);
    for (size_t row = 0; row < frames - order; ++row)
      for (size_t i = 0; i <= order; ++i)
        for (size_t j = 0; j <= order; ++j)
          gram[row + j][row + i] += coeff[i] * coeff[j];
    for (size_t col = 0; col < frames; ++col)
      for (auto [row, value] : gram[col]) {
        auto &entry = system[col][row];
        entry += cost * static_cast<double>(value);
        if (entry == 0.)
          system[col].erase(row);
      }
  };
  add_difference({-1, 1}, velocity);
  add_difference({1, -2, 1}, acceleration);
  add_difference({-1, 3, -3, 1}, jerk);
  std::vector<int> fixed, free, index(frames, -1);
  int start = std::max(options.anchor_start, 0),
      end = std::max(options.anchor_end, 0);
  for (size_t frame = 0; frame < frames; ++frame) {
    if (frame < std::min<size_t>(start, frames) ||
        frame >= frames - std::min<size_t>(end, frames))
      fixed.push_back(frame);
    else {
      index[frame] = free.size();
      free.push_back(frame);
    }
  }
  if (!free.empty()) {
    result.system.size = free.size();
    result.system.colptr.push_back(0);
    for (int col : free) {
      for (auto [row, value] : system[col])
        if (index[row] >= 0) {
          result.system.rows.push_back(index[row]);
          result.system.values.push_back(value);
        }
      result.system.colptr.push_back(result.system.values.size());
    }
    result.rhs.resize(free.size() * columns.size());
    size_t column = 0;
    for (int qcol : columns) {
      std::vector<double> correction(free.size(), 0.);
      for (int fixed_col : fixed)
        for (auto [row, value] : system[fixed_col])
          if (index[row] >= 0)
            correction[index[row]] +=
                value * qpos[static_cast<size_t>(fixed_col) * m->nq + qcol];
      for (size_t row = 0; row < free.size(); ++row) {
        double rhs = data * qpos[static_cast<size_t>(free[row]) * m->nq + qcol];
        result.rhs[column * free.size() + row] =
            fixed.empty() ? rhs : rhs - correction[row];
      }
      ++column;
    }
    auto solved = sparse_solve(result.system, result.rhs, columns.size());
    column = 0;
    for (int qcol : columns) {
      for (size_t row = 0; row < free.size(); ++row)
        result.qpos[static_cast<size_t>(free[row]) * m->nq + qcol] =
            solved[column * free.size() + row];
      ++column;
    }
  }
  for (size_t frame = 0; frame < frames; ++frame) {
    auto begin = result.qpos.begin() + frame * m->nq;
    auto clamped = clamp_joint_ranges(
        m, std::vector<double>(begin, begin + m->nq), limits);
    std::copy(clamped.begin(), clamped.end(), begin);
  }
  return result;
}
} // namespace umr
