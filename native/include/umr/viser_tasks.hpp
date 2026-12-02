#pragma once
#include <condition_variable>
#include <deque>
#include <functional>
#include <future>
#include <mutex>
#include <thread>
#include <vector>
namespace umr {
// Browser callbacks use a bounded native worker pool (Viser defaults to 32).
// Queue order is FIFO; callback interleaving remains scheduler-dependent.
class ViserTasks {
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<std::packaged_task<void()>> queue_;
  std::vector<std::thread> workers_;
  size_t limit_, idle_ = 0;
  bool stopping_ = false;
  void work();

public:
  explicit ViserTasks(size_t limit = 32);
  ~ViserTasks();
  std::future<void> submit(std::function<void()>);
  void finish();
};
} // namespace umr
