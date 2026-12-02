#include "umr/viser_capture_protocol.hpp"
#include <fstream>
#include <iostream>
int main(int argc, char **argv) try {
  if (argc != 4)
    return 2;
  size_t n = std::stoull(argv[2]);
  std::vector<std::byte> bytes(n);
  for (size_t i = 0; i < n; ++i)
    bytes[i] = std::byte(i % 256);
  auto out = umr::Value::array();
  out.items.push_back(umr::viser_render_request("RENDER", "png", 3840, 2160,
                                                {1, 2, 3}, {1, 0, 0, 0}, 1.2));
  auto downloads = umr::viser_download_messages("DOWNLOAD", argv[3], bytes);
  for (auto &m : downloads.items)
    out.items.push_back(m);
  out.items.push_back(
      umr::viser_notification("NOTIFY", "Snapshot ready", "example", true));
  out.items.push_back(
      umr::viser_notification("ERROR", "Snapshot failed", "example", false));
  auto encoded = umr::encode_viser_metadata(out);
  std::ofstream file(argv[1], std::ios::binary);
  file.write(reinterpret_cast<const char *>(encoded.data()), encoded.size());
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
