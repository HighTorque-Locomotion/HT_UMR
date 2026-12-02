#include "umr/solver.hpp"
#include <bit>
#include <fstream>
#include <iostream>
#include <sstream>
namespace {
const umr::Value &field(const umr::Value &v, const char *k) {
  auto *x = v.find(k);
  if (!x)
    throw std::runtime_error(k);
  return *x;
}
size_t size(const umr::Value &v) { return std::stoull(v.text); }
double real(const umr::Value &v) {
  return v.kind == umr::Value::Kind::Float ? v.real : std::stod(v.text);
}
std::vector<double> doubles(const umr::Value &v) {
  std::vector<double> result;
  for (auto &x : v.items)
    result.push_back(real(x));
  return result;
}
std::vector<size_t> indices(const umr::Value &v) {
  std::vector<size_t> result;
  for (auto &x : v.items)
    result.push_back(size(x));
  return result;
}
umr::CscMatrix csc(const umr::Value &v) {
  return {size(field(v, "m")), size(field(v, "n")), indices(field(v, "colptr")),
          indices(field(v, "rowval")), doubles(field(v, "nzval"))};
}
umr::Value bits(double x) {
  return umr::Value::integer(std::to_string(std::bit_cast<uint64_t>(x)));
}
umr::Value bits(const std::vector<double> &x) {
  auto v = umr::Value::array();
  for (auto e : x)
    v.items.push_back(bits(e));
  return v;
}
} // namespace
int main(int argc, char **argv) {
  try {
    if (argc != 3)
      return 2;
    std::ifstream in(argv[1]);
    std::ostringstream text;
    text << in.rdbuf();
    auto problems = umr::parse_json(text.str());
    auto output = umr::Value::array();
    for (auto &p : problems.items) {
      std::vector<umr::Cone> cones;
      for (auto &v : field(p, "cones").items) {
        auto [name, d] = v.entries.at(0);
        uint32_t kind = name == "NonnegativeConeT"   ? 1
                        : name == "SecondOrderConeT" ? 2
                        : name == "ZeroConeT"        ? 0
                                                     : 99;
        cones.push_back({kind, size(d), 0});
      }
      umr::Solver solver(csc(field(p, "P")), doubles(field(p, "q")),
                         csc(field(p, "A")), doubles(field(p, "b")), cones,
                         field(p, "settings"));
      auto r = solver.solve();
      auto o = umr::Value::object();
      o.set("status", umr::Value::string(r.status));
      o.set("iterations", umr::Value::integer(std::to_string(r.iterations)));
      o.set("x_bits", bits(r.x));
      o.set("s_bits", bits(r.s));
      o.set("z_bits", bits(r.z));
      o.set("obj_val_bits", bits(r.objective));
      o.set("obj_val_dual_bits", bits(r.dual_objective));
      o.set("r_prim_bits", bits(r.primal_residual));
      o.set("r_dual_bits", bits(r.dual_residual));
      output.items.push_back(std::move(o));
    }
    std::ofstream out(argv[2]);
    out << output.json();
    return out ? 0 : 3;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
