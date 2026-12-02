#include "umr/qp_step.hpp"
#include <iostream>
int main() {
  umr::QpProblem p;
  p.p = {1, 1, {0, 1}, {0}, {1.}};
  p.q = {0.};
  p.a = {2, 1, {0, 2}, {0, 1}, {1., -1.}};
  p.b = {-1., -1.};
  p.cones = {{1, 2, 0.}};
  auto result = umr::solve_legacy_core(p);
  if (result.status != "CoreFailed")
    return 1;
  auto report = umr::Value::object();
  report.set("infeasible_status", umr::Value::string(result.status));
  // All backing arrays remain valid; only cone dimensions are inconsistent.
  p.cones = {{1, 3, 0.}};
  bool caught = false;
  try {
    umr::solve_legacy_core(p);
  } catch (const umr::Error &e) {
    caught = e.category == "RuntimeError" &&
             std::string(e.what()) == "Clarabel core constructor failed";
    report.set("constructor_error", umr::Value::string(e.what()));
  }
  std::cout << report.json() << '\n';
  return caught ? 0 : 2;
}
