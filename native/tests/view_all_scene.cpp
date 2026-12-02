#include "umr/view_scene.hpp"
#include <fstream>
#include <iostream>
int main(int argc, char **argv) try {
  if (argc < 3 || (argc - 3) % 2)
    return 2;
  std::vector<std::pair<std::string, std::filesystem::path>> entries;
  for (int i = 3; i < argc; i += 2)
    entries.emplace_back(argv[i], argv[i + 1]);
  std::ofstream out(argv[2]);
  out << umr::all_view_scene_xml(entries, argv[1]);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
