#include "umr/joblib_compression.hpp"
#include "umr/value.hpp"
#include <algorithm>
#include <array>
#include <bzlib.h>
#include <cstring>
#include <limits>
#include <lz4frame.h>
#include <lzma.h>
#include <zlib.h>
namespace umr {
std::vector<std::byte> decompress_joblib(std::vector<std::byte> data) {
  auto prefix = [&](const char *p, size_t n) {
    return data.size() >= n && std::memcmp(data.data(), p, n) == 0;
  };
  enum class Codec { None, Zlib, Bzip, Lzma, Lz4 };
  Codec codec = Codec::None;
  const bool zlib_header = data.size() >= 2 &&
      (std::to_integer<unsigned>(data[0]) & 15) == 8 &&
      (std::to_integer<unsigned>(data[0]) >> 4) <= 7 &&
      ((std::to_integer<unsigned>(data[0]) << 8) +
       std::to_integer<unsigned>(data[1])) % 31 == 0;
  if (zlib_header || prefix("\x78", 1) || prefix("\x1f\x8b", 2))
    codec = Codec::Zlib;
  else if (prefix("BZ", 2))
    codec = Codec::Bzip;
  else if (prefix("\xfd"
                  "7zXZ",
                  5) ||
           prefix("\x5d\0", 2))
    codec = Codec::Lzma;
  else if (prefix("\x04\x22\x4d\x18", 4))
    codec = Codec::Lz4;
  if (codec == Codec::None)
    return data;
  std::vector<std::byte> out;
  std::array<std::byte, 1 << 16> buffer;
  size_t position = 0;
  auto append = [&](size_t n) {
    out.insert(out.end(), buffer.begin(), buffer.begin() + n);
  };
  auto fail = [] {
    throw Error("ValueError", "invalid or truncated compressed joblib stream");
  };
  if (codec == Codec::Zlib) {
    z_stream stream{};
    if (inflateInit2(&stream, 47) != Z_OK)
      fail();
    struct Cleanup {
      z_stream *s;
      ~Cleanup() { inflateEnd(s); }
    } cleanup{&stream};
    while (true) {
      if (!stream.avail_in && position < data.size()) {
        auto n = std::min(data.size() - position,
                          size_t(std::numeric_limits<uInt>::max()));
        stream.next_in = reinterpret_cast<Bytef *>(data.data() + position);
        stream.avail_in = n;
        position += n;
      }
      stream.next_out = reinterpret_cast<Bytef *>(buffer.data());
      stream.avail_out = buffer.size();
      int status = inflate(&stream, Z_NO_FLUSH);
      append(buffer.size() - stream.avail_out);
      if (status == Z_STREAM_END)
        break;
      if (status != Z_OK ||
          (!stream.avail_in && position == data.size() && stream.avail_out))
        fail();
    }
  } else if (codec == Codec::Bzip) {
    bz_stream stream{};
    if (BZ2_bzDecompressInit(&stream, 0, 0) != BZ_OK)
      fail();
    struct Cleanup {
      bz_stream *s;
      ~Cleanup() { BZ2_bzDecompressEnd(s); }
    } cleanup{&stream};
    while (true) {
      if (!stream.avail_in && position < data.size()) {
        auto n = std::min(data.size() - position,
                          size_t(std::numeric_limits<unsigned>::max()));
        stream.next_in = reinterpret_cast<char *>(data.data() + position);
        stream.avail_in = n;
        position += n;
      }
      stream.next_out = reinterpret_cast<char *>(buffer.data());
      stream.avail_out = buffer.size();
      int status = BZ2_bzDecompress(&stream);
      append(buffer.size() - stream.avail_out);
      if (status == BZ_STREAM_END)
        break;
      if (status != BZ_OK ||
          (!stream.avail_in && position == data.size() && stream.avail_out))
        fail();
    }
  } else if (codec == Codec::Lzma) {
    lzma_stream stream = LZMA_STREAM_INIT;
    if (lzma_auto_decoder(&stream, UINT64_MAX, LZMA_CONCATENATED) != LZMA_OK)
      fail();
    struct Cleanup {
      lzma_stream *s;
      ~Cleanup() { lzma_end(s); }
    } cleanup{&stream};
    stream.next_in = reinterpret_cast<const uint8_t *>(data.data());
    stream.avail_in = data.size();
    while (true) {
      stream.next_out = reinterpret_cast<uint8_t *>(buffer.data());
      stream.avail_out = buffer.size();
      auto status = lzma_code(&stream, LZMA_FINISH);
      append(buffer.size() - stream.avail_out);
      if (status == LZMA_STREAM_END)
        break;
      if (status != LZMA_OK)
        fail();
    }
  } else {
    LZ4F_dctx *context = nullptr;
    if (LZ4F_isError(LZ4F_createDecompressionContext(&context, LZ4F_VERSION)))
      fail();
    struct Cleanup {
      LZ4F_dctx *s;
      ~Cleanup() { LZ4F_freeDecompressionContext(s); }
    } cleanup{context};
    while (true) {
      size_t input = data.size() - position, output = buffer.size();
      size_t status = LZ4F_decompress(context, buffer.data(), &output,
                                      data.data() + position, &input, nullptr);
      if (LZ4F_isError(status))
        fail();
      position += input;
      append(output);
      if (status == 0)
        break;
      if (!input && !output)
        fail();
    }
  }
  return out;
}
} // namespace umr
