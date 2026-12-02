#include "umr/object_surface.hpp"
#include "umr/smplx.hpp"
#include <iostream>
int main(int argc, char **argv) {
  if (argc != 9)
    return 2;
  try {
    auto result =
        std::filesystem::path(argv[1]).extension() == ".xml"
            ? umr::object_points_from_mjcf(argv[1], std::stoi(argv[4]),
                                           std::stoull(argv[5]),
                                           std::stod(argv[7]))
            : umr::object_points_from_obj(
                  argv[1], argv[2], std::stoi(argv[3]), std::stoi(argv[4]),
                  std::stoull(argv[5]), std::stod(argv[6]), std::stod(argv[7]));
    umr::save_cache(argv[8], {{"points", umr::tensor_array(result)}});
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
