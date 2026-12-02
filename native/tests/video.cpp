#include "umr/array.hpp"
#include "umr/video_writer.hpp"
#include <iostream>
int main(int argc, char **argv) try {
  if (argc == 2) {
    std::cout << umr::video_fps_fraction(std::stod(argv[1])) << '\n';
    return 0;
  }
  if (argc != 5)
    return 2;
  auto a = umr::read_npy(argv[2]);
  if (a.dtype != "|u1" || a.fortran || a.shape.size() != 4 || a.shape[3] != 3)
    return 2;
  umr::VideoWriter writer(argv[1], argv[3], a.shape[2], a.shape[1],
                          std::stod(argv[4]));
  size_t size = a.shape[1] * a.shape[2] * 3;
  for (size_t i = 0; i < a.shape[0]; ++i)
    writer.append({a.data + i * size, size});
  std::cout << writer.finish() << '\n';
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
