#include "umr/qp_step.hpp"
#include "umr/array.hpp"
#include "umr/profile.hpp"
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
const umr::Array &field(const umr::Cache &c, const std::string &key) {
  for (auto &[k, a] : c)
    if (k == key)
      return a;
  throw std::runtime_error(key);
}
std::vector<double> vec(const umr::Array &a) {
  std::vector<double> v(a.nbytes / 8);
  std::memcpy(v.data(), a.data, a.nbytes);
  return v;
}
template <class T>
umr::Array array(const std::vector<T> &v, const char *dtype) {
  std::vector<std::byte> raw(v.size() * sizeof(T));
  std::memcpy(raw.data(), v.data(), raw.size());
  return umr::make_array(dtype, {v.size()}, false, std::move(raw));
}
int main(int argc, char **argv) {
  try {
    if (argc != 4 && argc != 5)
      return 2;
    auto cache = umr::load_cache(argv[1]);
    std::ifstream file(argv[2]);
    std::ostringstream text;
    text << file.rdbuf();
    auto config = umr::parse_json(text.str());
    umr::QpStepInput input;
    input.legacy_core = argc == 5;
    auto &j = field(cache, "J");
    input.rows = j.shape.at(0);
    input.variables = j.shape.at(1);
    input.jacobian = vec(j);
    input.residual = vec(field(cache, "residual"));
    input.lower = vec(field(cache, "lower"));
    input.upper = vec(field(cache, "upper"));
    input.inequality_matrix = vec(field(cache, "ineq_A"));
    input.inequality_bounds = vec(field(cache, "ineq_b"));
    input.soft_costs = vec(field(cache, "soft_costs"));
    input.damping = config.find("damping")->real;
    for (auto &g : config.find("groups")->items) {
      umr::L2Group group;
      for (auto &id : g.find("ids")->items)
        group.ids.push_back(std::stoi(id.text));
      group.radius = g.find("radius")->real;
      group.label = g.find("label")->text;
      input.groups.push_back(group);
    }
    auto result = [&] {
      umr::ProfileRun profile;
      return umr::solve_qp_step(input);
    }();
    auto &p = result.problem;
    std::vector<uint32_t> kinds;
    std::vector<size_t> dims;
    for (auto &c : p.cones) {
      kinds.push_back(c.kind);
      dims.push_back(c.dimension);
    }
    umr::save_cache(argv[3], {{"P_values", array(p.p.values, "<f8")},
                              {"P_colptr", array(p.p.colptr, "<u8")},
                              {"P_rows", array(p.p.rowval, "<u8")},
                              {"q", array(p.q, "<f8")},
                              {"A_values", array(p.a.values, "<f8")},
                              {"A_colptr", array(p.a.colptr, "<u8")},
                              {"A_rows", array(p.a.rowval, "<u8")},
                              {"b", array(p.b, "<f8")},
                              {"dq", array(result.dq, "<f8")},
                              {"cone_types", array(kinds, "<u4")},
                              {"cone_dims", array(dims, "<u8")}});
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
