#include "umr/warp_alignment.hpp"
#include "umr/smplx.hpp"
#include <ATen/Parallel.h>
int main(int argc, char **argv) {
  if (argc != 7)
    return 2;
  at::set_num_threads(1);
  at::Device device(argv[4]);
  umr::WarpAlignment warp(argv[1], argv[2], argv[3], device);
  auto raw = umr::load_cache(argv[5]);
  std::map<std::string, umr::Array> a(raw.begin(), raw.end());
  auto get = [&](const char *k) {
    return umr::array_tensor(a.at(k)).to(device);
  };
  auto [cov, r] = warp.raw_align(get("target"), get("source"), get("offsets"),
                                 get("counts"));
  auto rod = warp.rodrigues(get("single_target"), get("single_source"));
  umr::save_cache(argv[6], {{"aligned", umr::tensor_array(warp.align(
                                            get("target"), get("source"),
                                            get("offsets"), get("counts")))},
                            {"covariance", umr::tensor_array(cov)},
                            {"rotation", umr::tensor_array(r)},
                            {"rodrigues", umr::tensor_array(rod)}});
}
