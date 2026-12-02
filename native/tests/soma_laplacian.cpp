#include "umr/soma_laplacian.hpp"
#include "umr/smplx.hpp"
#include <ATen/Parallel.h>
int main(int argc, char **argv) {
  if (argc != 4)
    return 2;
  at::set_num_threads(1);
  at::Device d(argv[1]);
  auto arrays = umr::load_cache(argv[2]);
  std::map<std::string, umr::Array> a(arrays.begin(), arrays.end());
  auto get = [&](const char *k) { return umr::array_tensor(a.at(k)).to(d); };
  umr::SomaLaplacian t(get("vertices"), get("faces"), get("mask"));
  umr::save_cache(argv[3],
                  {{"vertices", umr::tensor_array(t.forward(get("deformed")))},
                   {"btilde", umr::tensor_array(t.btilde())},
                   {"factor", umr::tensor_array(t.factor())},
                   {"L_FF", umr::tensor_array(t.ff().to_dense())},
                   {"L_FG", umr::tensor_array(t.fg().to_dense())}});
}
