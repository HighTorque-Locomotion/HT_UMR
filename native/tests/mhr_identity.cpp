#include "umr/mhr_identity.hpp"
#include "umr/smplx.hpp"
#include <ATen/Parallel.h>
int main(int argc, char **argv) {
  if (argc != 6)
    return 2;
  at::set_num_threads(1);
  if (std::getenv("UMR_MHR_DIAGNOSTIC_DETERMINISTIC"))
    at::globalContext().setDeterministicAlgorithms(true, false);
  at::Device d(argv[3]);
  umr::MhrIdentity m(argv[1], std::string(argv[2]) == "low", d);
  auto arrays = umr::load_cache(argv[4]);
  std::map<std::string, umr::Array> a(arrays.begin(), arrays.end());
  auto get = [&](auto k) { return umr::array_tensor(a.at(k)).to(d); };
  auto out = m.forward(get("identity"), get("scale"), get("flex"));
  umr::save_cache(argv[5], {{"vertices", umr::tensor_array(out)}});
}
