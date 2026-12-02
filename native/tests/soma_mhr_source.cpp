#include "umr/soma_mhr_source.hpp"
#include <iostream>
#include <numeric>
int main(int argc, char **argv) {
  if (argc != 9)
    return 2;
  try {
    auto seq = umr::read_soma_bvh(argv[1], {});
    seq.metadata.set("soma_shape_params_path", umr::Value::string(argv[2]));
    seq.metadata.set("soma_assets_path", umr::Value::string(argv[3]));
    seq.metadata.set("soma_lod", umr::Value::string(argv[4]));
    seq.metadata.set("soma_device", umr::Value::string(argv[5]));
    auto result = umr::soma_mhr_template(seq).arrays;
    for (auto &pair : result)
      pair.first = "template_" + pair.first;
    std::vector<int32_t> frames(
        std::stoll(seq.metadata.find("num_frames")->text));
    std::iota(frames.begin(), frames.end(), 0);
    auto motion = umr::soma_mhr_motion(seq, frames, std::stoi(argv[6]),
                                       std::stoi(argv[7]));
    result.insert(result.end(), motion.begin(), motion.end());
    umr::save_cache(argv[8], result);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
