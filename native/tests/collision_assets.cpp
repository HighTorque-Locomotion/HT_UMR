#include "umr/collision_assets.hpp"
#include <fstream>
int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  std::ifstream f(argv[1]);
  auto item =
      umr::parse_json(std::string(std::istreambuf_iterator<char>(f), {}));
  umr::prepare_hiphi_object(item);
}
