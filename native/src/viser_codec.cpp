#include "umr/viser_codec.hpp"
#include <climits>
#include <cstdio>
#include <cstring>
#include <jpeglib.h>
#include <png.h>
#include <setjmp.h>
namespace umr {
namespace {
struct PngInput {
  const std::byte *bytes;
  size_t size, pos = 0;
};
void read_png(png_structp p, png_bytep out, png_size_t count) {
  auto &in = *static_cast<PngInput *>(png_get_io_ptr(p));
  if (count > in.size - in.pos)
    png_error(p, "Truncated browser PNG");
  std::memcpy(out, in.bytes + in.pos, count);
  in.pos += count;
}
struct JpegError {
  jpeg_error_mgr base;
  jmp_buf jump;
  char message[JMSG_LENGTH_MAX];
};
void jpeg_error(j_common_ptr info) {
  auto *error = reinterpret_cast<JpegError *>(info->err);
  (*info->err->format_message)(info, error->message);
  longjmp(error->jump, 1);
}
ViserImage png_decode(std::span<const std::byte> bytes) {
  ViserImage out;
  std::vector<png_bytep> rows;
  PngInput input{bytes.data(), bytes.size()};
  auto png =
      png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
  if (!png)
    throw Error("MemoryError", "PNG allocation failed");
  auto info = png_create_info_struct(png);
  if (!info) {
    png_destroy_read_struct(&png, nullptr, nullptr);
    throw Error("MemoryError", "PNG info allocation failed");
  }
  if (setjmp(png_jmpbuf(png))) {
    png_destroy_read_struct(&png, &info, nullptr);
    throw Error("OSError", "Invalid browser PNG image");
  }
  png_set_read_fn(png, &input, read_png);
  png_read_info(png, info);
  auto width = png_get_image_width(png, info),
       height = png_get_image_height(png, info);
  int depth = png_get_bit_depth(png, info),
      color = png_get_color_type(png, info);
  if (depth != 8 ||
      (color != PNG_COLOR_TYPE_RGB && color != PNG_COLOR_TYPE_RGBA)) {
    png_destroy_read_struct(&png, &info, nullptr);
    throw Error("RuntimeError", "Unexpected browser PNG color format");
  }
  int channels = color == PNG_COLOR_TYPE_RGBA ? 4 : 3;
  if (!width || !height || width > INT_MAX || height > INT_MAX ||
      size_t(width) > SIZE_MAX / height / channels) {
    png_destroy_read_struct(&png, &info, nullptr);
    throw Error("MemoryError", "Browser PNG dimensions overflow");
  }
  out.width = width;
  out.height = height;
  out.channels = channels;
  try {
    out.pixels.resize(size_t(width) * height * channels);
    rows.resize(height);
  } catch (...) {
    png_destroy_read_struct(&png, &info, nullptr);
    throw;
  }
  for (size_t y = 0; y < height; ++y)
    rows[y] = out.pixels.data() + y * width * channels;
  png_set_interlace_handling(png);
  png_read_update_info(png, info);
  png_read_image(png, rows.data());
  png_read_end(png, info);
  png_destroy_read_struct(&png, &info, nullptr);
  return out;
}
ViserImage jpeg_decode(std::span<const std::byte> bytes) {
  jpeg_decompress_struct decoder{};
  JpegError error{};
  ViserImage out;
  decoder.err = jpeg_std_error(&error.base);
  error.base.error_exit = jpeg_error;
  if (setjmp(error.jump)) {
    jpeg_destroy_decompress(&decoder);
    throw Error("OSError", error.message);
  }
  jpeg_create_decompress(&decoder);
  jpeg_mem_src(&decoder, reinterpret_cast<const unsigned char *>(bytes.data()),
               bytes.size());
  jpeg_read_header(&decoder, TRUE);
  // Browser canvas JPEG is RGB. Preserve default IDCT/fancy upsampling, as PIL.
  if (decoder.jpeg_color_space == JCS_GRAYSCALE) {
    jpeg_destroy_decompress(&decoder);
    throw Error("RuntimeError", "Unexpected grayscale recording frame");
  }
  decoder.out_color_space = JCS_RGB;
  jpeg_start_decompress(&decoder);
  if (decoder.output_components != 3 || !decoder.output_width ||
      !decoder.output_height || decoder.output_width > INT_MAX ||
      decoder.output_height > INT_MAX ||
      size_t(decoder.output_width) > SIZE_MAX / decoder.output_height / 3) {
    jpeg_destroy_decompress(&decoder);
    throw Error("MemoryError", "Browser JPEG dimensions overflow");
  }
  out.width = decoder.output_width;
  out.height = decoder.output_height;
  out.channels = 3;
  try {
    out.pixels.resize(size_t(out.width) * out.height * 3);
  } catch (...) {
    jpeg_destroy_decompress(&decoder);
    throw;
  }
  while (decoder.output_scanline < decoder.output_height) {
    auto row =
        out.pixels.data() + size_t(decoder.output_scanline) * out.width * 3;
    jpeg_read_scanlines(&decoder, &row, 1);
  }
  jpeg_finish_decompress(&decoder);
  jpeg_destroy_decompress(&decoder);
  return out;
}
} // namespace
ViserImage decode_viser_render(std::span<const std::byte> bytes) {
  if (bytes.size() >= 8 &&
      png_sig_cmp(reinterpret_cast<png_const_bytep>(bytes.data()), 0, 8) == 0)
    return png_decode(bytes);
  if (bytes.size() >= 2 && bytes[0] == std::byte{255} &&
      bytes[1] == std::byte{216})
    return jpeg_decode(bytes);
  throw Error("OSError", "Cannot identify browser render image");
}
} // namespace umr
