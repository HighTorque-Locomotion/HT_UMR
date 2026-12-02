#include "umr/viser_png.hpp"
#include "umr/array.hpp"
#include <fstream>
#include <iostream>
int main(int argc, char **argv) try {
  if (argc != 3)
    return 2;
  auto fields = umr::load_cache(argv[1]);
  auto &a = fields.at(0).second;
  if (a.dtype != "|u1" || a.shape.size() != 3)
    return 3;
  umr::ViserImage image{int(a.shape[1]), int(a.shape[0]), int(a.shape[2]), {}};
  for (size_t i = 0; i < a.nbytes; ++i)
    image.pixels.push_back(std::to_integer<uint8_t>(a.data[i]));
  auto bytes = umr::encode_viser_png(image);
  std::ofstream out(argv[2], std::ios::binary);
  out.write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
