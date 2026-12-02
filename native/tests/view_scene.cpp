#include "umr/view_scene.hpp"
#include <fstream>
#include <iostream>
int main(int argc, char **argv) try {
  if (argc != 4)
    return 2;
  std::ifstream in(argv[1]);
  std::string text{std::istreambuf_iterator<char>(in), {}};
  std::ofstream out(argv[3]);
  out << umr::normalize_view_scene_xml(text, argv[1], argv[2]);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
