#include "umr/object_motion.hpp"
#include <cstring>
#include <iostream>
int main(int argc, char **argv) {
  if (argc != 10)
    return 2;
  try {
    umr::ObjectMotionOptions o;
    o.output_up = argv[2];
    o.convert_y_up = std::stoi(argv[3]);
    o.ground_align = std::stoi(argv[4]);
    o.floor_y = std::stod(argv[5]);
    o.ground_offset = std::stod(argv[6]);
    o.scale = std::stod(argv[7]);
    auto c = umr::load_cache(argv[8]);
    auto &a = c[0].second;
    std::vector<int32_t> frames(a.nbytes / 4);
    std::memcpy(frames.data(), a.data, a.nbytes);
    umr::save_cache(argv[9], umr::read_object_motion(argv[1], frames, o));
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
