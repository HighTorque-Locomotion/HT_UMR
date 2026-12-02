#include "umr/soma_body.hpp"
#include <iostream>
#include <numeric>
int main(int argc, char **argv) {
  if (argc != 7)
    return 2;
  try {
    auto seq = umr::read_soma_bvh(argv[1], argv[2]);
    auto body = umr::load_soma_bind_template(argv[3]);
    std::vector<int32_t> frames(
        std::stoll(seq.metadata.find("num_frames")->text));
    std::iota(frames.begin(), frames.end(), 0);
    umr::save_result_npz(argv[6],
                         umr::soma_motion(seq, body, frames, std::stoi(argv[4]),
                                          std::stoi(argv[5])),
                         false);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
