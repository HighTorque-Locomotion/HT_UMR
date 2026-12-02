#include "umr/soma_skeleton.hpp"
#include "umr/smplx.hpp"
#include <ATen/Parallel.h>
int main(int argc, char **argv) {
  if (argc != 7)
    return 2;
  at::set_num_threads(1);
  at::Device d(argv[4]);
  umr::WarpAlignment warp(argv[1], argv[2], argv[3], d);
  auto raw = umr::load_cache(argv[5]);
  std::map<std::string, umr::Array> a(raw.begin(), raw.end());
  auto get = [&](const char *k) { return umr::array_tensor(a.at(k)).to(d); };
  umr::SomaSkeletonTransfer fit(get("parents"), get("bind"), get("vertices"),
                                get("weights"), get("exclude"), warp);
  umr::Cache out;
  for (auto &[k, v] : fit.buffers())
    out.emplace_back(k, umr::tensor_array(v));
  out.emplace_back("positions",
                   umr::tensor_array(fit.positions(get("deformed"))));
  // Oracle positions isolate rotation migration from baseline sparse CUDA mm
  // nondeterminism.
  auto p = a.contains("oracle_positions") ? get("oracle_positions")
                                          : fit.positions(get("deformed"));
  out.emplace_back("transforms",
                   umr::tensor_array(fit.rotations(p, get("deformed"))));
  umr::save_cache(argv[6], out);
}
