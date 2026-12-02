#include "umr/viser_image.hpp"
#include "umr/array.hpp"
#include <iostream>
int main(int argc, char **argv) try {
  if (argc != 5)
    return 2;
  auto cache = umr::load_cache(argv[1]);
  auto &a = cache.at(0).second;
  if (a.dtype != "|u1" || a.shape.size() != 3)
    return 3;
  umr::ViserImage image{int(a.shape[1]), int(a.shape[0]), int(a.shape[2]), {}};
  for (size_t i = 0; i < a.nbytes; ++i)
    image.pixels.push_back(std::to_integer<uint8_t>(a.data[i]));
  auto rgb = umr::viser_rgb_frame(image, image.width, image.height);
  auto resized =
      umr::viser_resize_lanczos(rgb, std::stoi(argv[3]), std::stoi(argv[4]));
  umr::Cache result;
  for (auto entry : {std::pair{"rgb", rgb}, std::pair{"resized", resized}}) {
    std::vector<std::byte> bytes;
    for (auto x : entry.second.pixels)
      bytes.push_back(std::byte(x));
    result.emplace_back(entry.first,
                        umr::make_array("|u1",
                                        {size_t(entry.second.height),
                                         size_t(entry.second.width), 3},
                                        false, std::move(bytes)));
  }
  umr::save_result_npz(argv[2], result, false);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
