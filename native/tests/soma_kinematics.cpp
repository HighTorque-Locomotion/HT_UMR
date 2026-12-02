#include "umr/soma_kinematics.hpp"
#include <cstring>
#include <iostream>
#include <numeric>
int main(int argc, char **argv) {
  if (argc != 4)
    return 2;
  try {
    auto source = umr::read_soma_bvh(argv[1], argv[2]);
    std::vector<int32_t> frames(
        std::stoll(source.metadata.find("num_frames")->text));
    std::iota(frames.begin(), frames.end(), 0);
    auto &v = source.arrays.back().second;
    auto data = reinterpret_cast<const float *>(v.data);
    std::vector<double> rotations;
    for (size_t i = 0; i < v.nbytes / 4; ++i) {
      auto r = umr::soma_axis_rotation('x', double(data[i]));
      rotations.insert(rotations.end(), r.begin(), r.end());
    }
    std::vector<std::byte> bytes(rotations.size() * 8);
    std::memcpy(bytes.data(), rotations.data(), bytes.size());
    umr::save_result_npz(
        argv[3],
        {{"axis_x", umr::make_array("<f8", {v.nbytes / 4, 3, 3}, false,
                                    std::move(bytes))},
         {"normal", umr::soma_global_transforms(source, frames, false)},
         {"zero_fingers", umr::soma_global_transforms(source, frames, true)}},
        false);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
