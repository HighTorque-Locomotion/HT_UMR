#include "umr/viser_overlay.hpp"
#include <iostream>
#include <memory>
int main(int argc, char **argv) try {
  if (argc == 4 && std::string(argv[1]) == "rgb") {
    umr::write_npy(argv[3], umr::viser_rgb_u8(umr::read_npy(argv[2])));
    return 0;
  }
  if (argc != 5)
    return 2;
  char error[4096];
  std::unique_ptr<mjModel, decltype(&mj_deleteModel)> m(
      mj_loadXML(argv[1], nullptr, error, sizeof(error)), mj_deleteModel);
  if (!m)
    throw umr::Error("ValueError", error);
  std::unique_ptr<mjData, decltype(&mj_deleteData)> d(mj_makeData(m.get()),
                                                      mj_deleteData);
  mj_forward(m.get(), d.get());
  auto fields = umr::load_cache(argv[2]);
  umr::save_result_npz(argv[4],
                       umr::prepare_viser_overlay_frame(
                           m.get(), d.get(), fields, std::stoll(argv[3])),
                       false);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
