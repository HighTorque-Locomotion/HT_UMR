#pragma once
#include "umr/process.hpp"
#include <memory>
#include <span>
#include <thread>
namespace umr {
std::string video_fps_fraction(double fps);
class VideoWriter {
  std::unique_ptr<ChildProcess> process_;
  std::thread reader_;
  std::string log_;
  size_t frame_bytes_;
  bool finished_ = false;

public:
  VideoWriter(const std::filesystem::path &ffmpeg,
              const std::filesystem::path &output, int width, int height,
              double fps);
  ~VideoWriter();
  void append(std::span<const std::byte>);
  int finish();
};
} // namespace umr
