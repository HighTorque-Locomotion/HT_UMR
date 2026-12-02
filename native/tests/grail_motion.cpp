#include "umr/grail_motion.hpp"
#include <iostream>
int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  auto p = umr::read_pickle(argv[1])->find("obj_data");
  auto scale = umr::grail_object_scale(p);
  std::cout << umr::write_grail_object_motion(argv[2], p) << "\n";
}
