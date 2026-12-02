#include "umr/view_render.hpp"
#include <ATen/Parallel.h>
#include <fstream>
#include <iostream>
int main(int argc, char **argv) try {
  if (argc != 6)
    return 2;
  at::set_num_threads(1);
  auto fields = umr::load_cache(argv[2]);
  std::ifstream in(argv[3]);
  std::string text{std::istreambuf_iterator<char>(in), {}};
  auto options = umr::parse_json(text);
  umr::Array q;
  for (auto &[name, a] : fields)
    if (name == "qpos")
      q = a;
  auto overlays = umr::load_cache(argv[4]);
  std::vector<std::byte> rgb;
  size_t count = 0;
  umr::render_view_frames(argv[1], q, options, overlays,
                          [&](size_t, std::span<const std::byte> bytes) {
                            rgb.insert(rgb.end(), bytes.begin(), bytes.end());
                            ++count;
                          });
  auto n = [&](const char *k) {
    return size_t(std::stoull(options.find(k)->text));
  };
  umr::write_npy(
      argv[5],
      umr::make_array("|u1", {count, n("record_height"), n("record_width"), 3},
                      false, std::move(rgb)));
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
