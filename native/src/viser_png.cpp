// Pillow 13.0.0 ZipEncode.c default RGB filter ordering and PNG chunk layout.
// See native/reference/Pillow-LICENSE.txt. zlib is pinned and symbol-prefixed.
#include "umr/viser_png.hpp"
#include "zlib.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
namespace umr {
namespace {
using Bytes = std::vector<std::byte>;
void big(Bytes &out, uint32_t n) {
  for (int i = 3; i >= 0; --i)
    out.push_back(std::byte(n >> (i * 8)));
}
void chunk(Bytes &out, const char *type, const Bytes &bytes) {
  big(out, bytes.size());
  size_t start = out.size();
  for (int i = 0; i < 4; ++i)
    out.push_back(std::byte(type[i]));
  out.insert(out.end(), bytes.begin(), bytes.end());
  big(out, crc32(0, reinterpret_cast<const Bytef *>(out.data() + start),
                 bytes.size() + 4));
}
struct Stream {
  z_stream s{};
  Stream() {
    if (deflateInit2(&s, -1, Z_DEFLATED, 15, 9, Z_FILTERED) != Z_OK)
      throw Error("RuntimeError",
                  "Pillow PNG compressor initialization failed");
  }
  ~Stream() { deflateEnd(&s); }
};
} // namespace
std::vector<std::byte> encode_viser_png(const ViserImage &image) {
  if (image.width <= 0 || image.height <= 0 || image.channels != 3 ||
      image.pixels.size() != size_t(image.width) * size_t(image.height) * 3)
    throw Error("ValueError", "PNG snapshot requires nonempty RGB bytes");
  Bytes out{std::byte{137}, std::byte{80}, std::byte{78}, std::byte{71},
            std::byte{13},  std::byte{10}, std::byte{26}, std::byte{10}};
  Bytes header;
  big(header, image.width);
  big(header, image.height);
  for (auto x : {8, 2, 0, 0, 0})
    header.push_back(std::byte(x));
  chunk(out, "IHDR", header);
  size_t width = size_t(image.width) * 3;
  std::vector<uint8_t> previous(width), row(width + 1), candidate(width + 1);
  Stream compressor;
  size_t block = std::max<size_t>(65536, size_t(image.width) * 4);
  Bytes output(block);
  compressor.s.next_out = reinterpret_cast<Bytef *>(output.data());
  compressor.s.avail_out = block;
  auto drain = [&](bool final) {
    size_t used = block - compressor.s.avail_out;
    if (used && (final || !compressor.s.avail_out)) {
      Bytes data(output.begin(), output.begin() + used);
      chunk(out, "IDAT", data);
      compressor.s.next_out = reinterpret_cast<Bytef *>(output.data());
      compressor.s.avail_out = block;
    }
  };
  for (int y = 0; y < image.height; ++y) {
    const auto *current = image.pixels.data() + size_t(y) * width;
    row[0] = 0;
    std::copy_n(current, width, row.begin() + 1);
    int64_t best = 0;
    for (size_t i = 0; i < width; ++i)
      best += std::min(int(current[i]), 256 - int(current[i]));
    for (int filter : {2, 1, 4}) {
      if (best == 0)
        break;
      candidate[0] = filter;
      int64_t score = 0;
      for (size_t i = 0; i < width; ++i) {
        int predictor = 0;
        if (filter == 2)
          predictor = previous[i];
        else if (filter == 1)
          predictor = i < 3 ? 0 : current[i - 3];
        else if (i < 3)
          predictor = previous[i];
        else {
          int a = current[i - 3], b = previous[i], c = previous[i - 3],
              pa = std::abs(b - c), pb = std::abs(a - c),
              pc = std::abs(a + b - 2 * c);
          predictor = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
        }
        uint8_t v = current[i] - predictor;
        candidate[i + 1] = v;
        score += std::min(int(v), 256 - int(v));
      }
      if (score < best) {
        best = score;
        row = candidate;
      }
    }
    compressor.s.next_in = row.data();
    compressor.s.avail_in = row.size();
    while (compressor.s.avail_in) {
      int status = deflate(&compressor.s, Z_NO_FLUSH);
      if (status != Z_OK)
        throw Error("RuntimeError", "Pillow PNG compression failed");
      drain(false);
    }
    std::copy_n(current, width, previous.begin());
  }
  for (;;) {
    int status = deflate(&compressor.s, Z_FINISH);
    if (status != Z_OK && status != Z_STREAM_END)
      throw Error("RuntimeError", "Pillow PNG compression finish failed");
    drain(status == Z_STREAM_END);
    if (status == Z_STREAM_END)
      break;
  }
  chunk(out, "IEND", {});
  return out;
}
} // namespace umr
