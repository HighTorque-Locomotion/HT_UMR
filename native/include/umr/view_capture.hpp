#pragma once
#include "umr/video_writer.hpp"
#include <condition_variable>
#include <deque>
#include <mutex>
#include <optional>
namespace umr {
void write_view_png(const std::filesystem::path &, std::span<const std::byte>,
                    int width, int height);
struct VideoQueueStats {
  size_t submitted = 0, written = 0, dropped = 0, queued = 0;
  bool closed = false;
};
struct VideoWork {
  bool stop = false;
  std::vector<std::byte> bytes;
};
class VideoFrameQueue {
  mutable std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<VideoWork> queue_;
  size_t capacity_;
  VideoQueueStats stats_;

public:
  explicit VideoFrameQueue(size_t capacity = 6)
      : capacity_(std::max(size_t(1), capacity)) {}
  bool can_accept() const;
  bool submit(std::vector<std::byte>);
  void drop_frame();
  void mark_written();
  void close_async();
  VideoWork take();
  std::optional<VideoWork> try_take();
  VideoQueueStats stats() const;
};
class AsyncViewVideoWriter {
  VideoFrameQueue queue_;
  std::thread worker_;

public:
  AsyncViewVideoWriter(const std::filesystem::path &ffmpeg,
                       const std::filesystem::path &output, int width,
                       int height, double fps);
  ~AsyncViewVideoWriter();
  bool can_accept() const { return queue_.can_accept(); }
  bool submit(std::vector<std::byte> bytes) {
    return queue_.submit(std::move(bytes));
  }
  void drop_frame() { queue_.drop_frame(); }
  void close_async() { queue_.close_async(); }
  VideoQueueStats stats() const { return queue_.stats(); }
};
} // namespace umr
