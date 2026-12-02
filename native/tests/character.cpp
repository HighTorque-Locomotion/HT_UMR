#include "umr/character.hpp"
#include "umr/unicode.hpp"
#include <ATen/Parallel.h>
#include <iostream>
int main(int argc, char **argv) try {
  if (argc != 5)
    return 2;
  at::set_num_threads(1);
  auto sequence = umr::read_character_motion(argv[2]);
  auto skeleton = umr::read_character_skeleton(argv[3]);
  auto transforms = umr::character_transforms(skeleton, sequence.frames);
  umr::save_cache(argv[4],
                  {{"body_names", umr::unicode_strings(transforms.names)},
                   {"body_pos", umr::tensor_array(transforms.positions)},
                   {"body_rot_xyzw", umr::tensor_array(transforms.rotations)},
                   {"body_matrix", umr::tensor_array(umr::character_quat_matrix(
                                       transforms.rotations))}});
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
