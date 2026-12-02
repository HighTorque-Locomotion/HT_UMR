#include "umr/mesh_winding.hpp"
#include <iostream>
int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  std::cout << umr::repair_obj_winding(argv[1]) << "\n";
}
