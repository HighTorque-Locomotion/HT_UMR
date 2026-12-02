#include "umr/video_writer.hpp"
#include "umr/value.hpp"
#include <bit>
#include <boost/multiprecision/cpp_int.hpp>
#include <cmath>
#include <iostream>
namespace umr {
std::string video_fps_fraction(double fps) {
  using I = boost::multiprecision::cpp_int;
  if (!std::isfinite(fps))
    throw Error("ValueError",
                "Cannot convert nonfinite frame rate to a fraction");
  auto bits = std::bit_cast<uint64_t>(fps);
  bool negative = bits >> 63;
  int e = int((bits >> 52) & 2047);
  I numerator = bits & ((uint64_t(1) << 52) - 1), denominator = 1;
  if (e)
    numerator += I(1) << 52;
  int shift = e ? e - 1023 - 52 : -1074;
  if (shift >= 0)
    numerator <<= shift;
  else
    denominator <<= -shift;
  while (numerator != 0 && (numerator & 1) == 0 && denominator > 1) {
    numerator >>= 1;
    denominator >>= 1;
  }
  if (numerator == 0)
    return "0";
  I p = numerator, q = denominator;
  if (q > 1000000) {
    I pn2 = 0, pn1 = 1, qn2 = 1, qn1 = 0, a = p, b = q;
    while (b != 0) {
      I quotient = a / b, qn = qn2 + quotient * qn1;
      if (qn > 1000000)
        break;
      I pn = pn2 + quotient * pn1, remainder = a - quotient * b;
      pn2 = pn1;
      pn1 = pn;
      qn2 = qn1;
      qn1 = qn;
      a = b;
      b = remainder;
    }
    I k = (1000000 - qn2) / qn1, u = pn2 + k * pn1, v = qn2 + k * qn1;
    I error_u = boost::multiprecision::abs(u * q - p * v),
      error_p = boost::multiprecision::abs(pn1 * q - p * qn1);
    if (error_p * v <= error_u * qn1) {
      p = pn1;
      q = qn1;
    } else {
      p = u;
      q = v;
    }
  }
  if (negative)
    p = -p;
  return p.str() + (q == 1 ? "" : "/" + q.str());
}
VideoWriter::VideoWriter(const std::filesystem::path &ffmpeg,
                         const std::filesystem::path &output, int width,
                         int height, double fps)
    : frame_bytes_(size_t(width) * height * 3) {
  if (width <= 0 || height <= 0)
    throw Error("ValueError", "record dimensions must be positive");
  if (!output.parent_path().empty())
    std::filesystem::create_directories(output.parent_path());
  std::string extension = output.extension();
  for (char &c : extension)
    c = std::tolower(static_cast<unsigned char>(c));
  bool wmv = extension == ".wmv";
  std::vector<std::string> command{ffmpeg.string(),
                                   "-y",
                                   "-f",
                                   "rawvideo",
                                   "-vcodec",
                                   "rawvideo",
                                   "-s",
                                   std::to_string(width) + "x" +
                                       std::to_string(height),
                                   "-pix_fmt",
                                   "rgb24",
                                   "-r",
                                   video_fps_fraction(fps),
                                   "-i",
                                   "-",
                                   "-an",
                                   "-vcodec",
                                   wmv ? "msmpeg4" : "libx264",
                                   "-pix_fmt",
                                   "yuv420p",
                                   "-v",
                                   "warning",
                                   output.string()};
  process_ = std::make_unique<ChildProcess>(command);
  reader_ = std::thread([this] {
    try {
      std::string line;
      while (process_->read_line(line)) {
        log_ += line + '\n';
        std::cerr << line << '\n';
      }
    } catch (const std::exception &e) {
      log_ += e.what();
    }
  });
}
VideoWriter::~VideoWriter() {
  try {
    finish();
  } catch (...) {
  }
  if (reader_.joinable())
    reader_.join();
}
void VideoWriter::append(std::span<const std::byte> bytes) {
  if (finished_)
    throw Error("RuntimeError", "video writer is closed");
  if (bytes.size() != frame_bytes_)
    throw Error("ValueError", "video RGB frame shape mismatch");
  process_->write_bytes(bytes);
}
int VideoWriter::finish() {
  if (finished_)
    return process_->wait();
  finished_ = true;
  process_->close_input();
  int result = process_->wait();
  if (reader_.joinable())
    reader_.join();
  return result;
}
} // namespace umr
