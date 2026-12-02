#include "umr/solver.hpp"
#include <iostream>
int main() {
  umr::CscMatrix p{2, 2, {0, 1, 2}, {0, 1}, {2., 2.}};
  umr::CscMatrix a{2, 2, {0, 1, 2}, {0, 1}, {-1., -1.}};
  auto settings = umr::Value::object();
  settings.set("verbose", umr::Value::logical(false));
  umr::Solver solver(p, {-2., -4.}, a, {0., 0.}, {{1, 2, 0.}}, settings);
  auto result = solver.solve();
  if (result.status != "Solved" || result.x.size() != 2 ||
      result.s.size() != 2 || result.z.size() != 2)
    return 1;
  if (result.x[0] < 0.999 || result.x[0] > 1.001 || result.x[1] < 1.999 ||
      result.x[1] > 2.001)
    return 2;
  bool caught = false;
  try {
    umr::CscMatrix bad{2, 2, {0, 1, 3}, {0, 1}, {2., 2.}};
    umr::Solver invalid(bad, {-2., -4.}, a, {0., 0.}, {{1, 2, 0.}}, settings);
  } catch (const std::exception &) {
    caught = true;
  }
  return caught ? 0 : 3;
}
