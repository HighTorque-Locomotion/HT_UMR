#include "umr/view_objects.hpp"
#include <iostream>
int main(int argc, char **argv) try {
  if (argc != 7)
    return 2;
  auto a = umr::convert_view_obj_mesh(argv[1], argv[2], argv[3],
                                      std::string(argv[4]) == "true",
                                      std::stod(argv[5]));
  umr::save_result_npz(argv[6], a, false);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
