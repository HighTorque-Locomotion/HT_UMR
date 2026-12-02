#include "umr/view_scene.hpp"
#include <iostream>
int main(int argc, char **argv) {
  if (argc < 2)
    return 2;
  std::vector<std::filesystem::path> paths;
  for (int i = 2; i < argc; ++i)
    paths.emplace_back(argv[i]);
  std::cout << umr::resolve_view_source_directory(paths, argv[1]).string()
            << '\n';
}
