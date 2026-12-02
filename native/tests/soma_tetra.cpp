#include "umr/soma_tetra.hpp"
#include "umr/smplx.hpp"
#include <ATen/Parallel.h>
int main(int argc, char **argv) {
  if (argc != 4)
    return 2;
  at::set_num_threads(1);
  at::Device d(argv[1]);
  auto arrays = umr::load_cache(argv[2]);
  std::map<std::string, umr::Array> a(arrays.begin(), arrays.end());
  umr::SomaTetraTransfer t(umr::array_tensor(a.at("vertices")).to(d),
                           umr::array_tensor(a.at("faces")).to(d),
                           umr::array_tensor(a.at("target")).to(d));
  auto out = t.forward(umr::array_tensor(a.at("deformed")).to(d));
  umr::save_cache(argv[3], {{"vertices", umr::tensor_array(out)},
                            {"face_ids", umr::tensor_array(t.face_ids())},
                            {"bary", umr::tensor_array(t.bary())},
                            {"tet_faces", umr::tensor_array(t.tet_faces())}});
}
