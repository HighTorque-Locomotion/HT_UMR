#include "umr/grail_assets.hpp"
#include <fstream>
#include <iostream>
int main(int argc, char **argv) {
  if (argc != 5)
    return 2;
  std::ifstream in(argv[2]);
  auto c = umr::parse_json(std::string(std::istreambuf_iterator<char>(in), {}));
  std::filesystem::path source = argv[1];
  auto result = umr::prepare_grail_assets(source.stem().string(), source, c,
                                          false, false, argv[3], argv[4]);
  std::cout << result.string() << "\n";
}
