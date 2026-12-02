#include "umr/pickle.hpp"
#include <cstring>
#include <iostream>
int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  try {
    std::vector<std::byte> q(24), ids(8);
    float values[6] = {1, 2, 3, 4, 5, 6};
    int frames[2] = {0, 1};
    std::memcpy(q.data(), values, 24);
    std::memcpy(ids.data(), frames, 8);
    umr::publish_result_npz(
        argv[1],
        {{"qpos", umr::make_array("<f4", {2, 3}, false, std::move(q))},
         {"frame_ids", umr::make_array("<i4", {2}, false, std::move(ids))},
         {"names", umr::object_string_array({"robot"})}},
        true);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
