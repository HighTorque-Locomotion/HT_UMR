#include "umr/viser_codec.hpp"
#include "umr/array.hpp"
#include <fstream>
#include <iostream>
int main(int argc, char **argv) try {
  if (argc != 3)
    return 2;
  std::ifstream in(argv[1], std::ios::binary);
  std::string s{std::istreambuf_iterator<char>(in), {}};
  auto image = umr::decode_viser_render(
      {reinterpret_cast<const std::byte *>(s.data()), s.size()});
  std::vector<std::byte> bytes;
  for (auto x : image.pixels)
    bytes.push_back(std::byte(x));
  umr::save_result_npz(
      argv[2],
      {{"image", umr::make_array("|u1",
                                 {size_t(image.height), size_t(image.width),
                                  size_t(image.channels)},
                                 false, std::move(bytes))}},
      false);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
