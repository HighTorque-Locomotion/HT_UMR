#include "umr/hsi_config.hpp"
#include <fstream>
#include <iostream>
int main(int argc, char **argv) {
  if (argc != 7)
    return 2;
  auto config = umr::load_hsi_config(argv[1], argv[2], argv[3]);
  std::ifstream file(argv[4]);
  auto options =
      umr::parse_json(std::string(std::istreambuf_iterator<char>(file), {}));
  auto [key, path] = umr::resolve_hsi_sequence(config, options, argv[3]);
  auto output =
      umr::hsi_runtime_config(config, key, path,
                              std::filesystem::path(argv[5]) / "motion" /
                                  (umr::hsi_safe_name(key) + ".npz"),
                              argv[5], options, argv[3]);
  std::ofstream(argv[6]) << output.json();
}
