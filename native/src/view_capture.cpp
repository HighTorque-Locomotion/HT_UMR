#include "umr/view_capture.hpp"
#include "umr/value.hpp"
#include <iostream>
#include <png.h>
namespace umr {
void write_view_png(const std::filesystem::path &path,
                    std::span<const std::byte> bytes, int width, int height) {
  if (width <= 0 || height <= 0 ||
      size_t(width) > SIZE_MAX / 3 / size_t(height) ||
      bytes.size() != size_t(width) * height * 3)
    throw Error("ValueError", "Invalid RGB snapshot dimensions");
  png_image image{};
  image.version = PNG_IMAGE_VERSION;
  image.width = width;
  image.height = height;
  image.format = PNG_FORMAT_RGB;
  if (!png_image_write_to_file(&image, path.c_str(), 0, bytes.data(), 0,
                               nullptr)) {
    std::string error = image.message;
    png_image_free(&image);
    throw Error("OSError", error);
  }
  png_image_free(&image);
}
bool VideoFrameQueue::can_accept() const {
  std::lock_guard lock(mutex_);
  return !stats_.closed && queue_.size() < capacity_;
}
bool VideoFrameQueue::submit(std::vector<std::byte> bytes) {
  std::lock_guard lock(mutex_);
  if (stats_.closed)
    return false;
  if (queue_.size() >= capacity_) {
    ++stats_.dropped;
    return false;
  }
  queue_.push_back({false, std::move(bytes)});
  ++stats_.submitted;
  ready_.notify_one();
  return true;
}
void VideoFrameQueue::drop_frame() {
  std::lock_guard lock(mutex_);
  ++stats_.dropped;
}
void VideoFrameQueue::mark_written() {
  std::lock_guard lock(mutex_);
  ++stats_.written;
}
void VideoFrameQueue::close_async() {
  std::lock_guard lock(mutex_);
  if (stats_.closed)
    return;
  stats_.closed = true;
  if (queue_.size() >= capacity_) {
    queue_.pop_front();
    ++stats_.dropped;
  }
  queue_.push_back({true, {}});
  ready_.notify_one();
}
VideoWork VideoFrameQueue::take() {
  std::unique_lock lock(mutex_);
  ready_.wait(lock, [&] { return !queue_.empty(); });
  auto item = std::move(queue_.front());
  queue_.pop_front();
  return item;
}
std::optional<VideoWork> VideoFrameQueue::try_take() {
  std::lock_guard lock(mutex_);
  if (queue_.empty())
    return {};
  auto item = std::move(queue_.front());
  queue_.pop_front();
  return item;
}
VideoQueueStats VideoFrameQueue::stats() const {
  std::lock_guard lock(mutex_);
  auto result = stats_;
  result.queued = queue_.size();
  return result;
}
AsyncViewVideoWriter::AsyncViewVideoWriter(const std::filesystem::path &ffmpeg,
                                           const std::filesystem::path &output,
                                           int width, int height, double fps) {
  worker_ = std::thread([this, ffmpeg, output, width, height, fps] {
    std::unique_ptr<VideoWriter> writer;
    try {
      while (true) {
        auto item = queue_.take();
        if (item.stop)
          break;
        if (!writer)
          writer = std::make_unique<VideoWriter>(ffmpeg, output, width, height,
                                                 std::max(fps, 1e-6));
        writer->append(item.bytes);
        queue_.mark_written();
      }
    } catch (const std::exception &e) {
      std::cerr << "[RetargetVis][WARN] recording writer failed: " << e.what()
                << '\n';
    }
    if (writer)
      try {
        writer->finish();
      } catch (const std::exception &e) {
        std::cerr << "[RetargetVis][WARN] closing recording writer failed: "
                  << e.what() << '\n';
      }
    auto stats = queue_.stats();
    std::cout << "[RetargetVis] saved recording " << output << " ("
              << stats.written << "/" << stats.submitted
              << " frames written, dropped=" << stats.dropped << ")\n";
  });
}
AsyncViewVideoWriter::~AsyncViewVideoWriter() {
  close_async();
  if (worker_.joinable())
    worker_.join();
}
} // namespace umr
