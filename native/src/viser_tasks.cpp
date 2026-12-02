#include "umr/viser_tasks.hpp"
#include <stdexcept>
namespace umr {
ViserTasks::ViserTasks(size_t limit) : limit_(limit) {
  if (!limit_)
    throw std::invalid_argument("worker limit must be positive");
}
ViserTasks::~ViserTasks() { finish(); }
std::future<void> ViserTasks::submit(std::function<void()> fn) {
  std::packaged_task<void()> task(std::move(fn));
  auto future = task.get_future();
  std::lock_guard lock(mutex_);
  if (stopping_)
    throw std::runtime_error("cannot schedule new futures after shutdown");
  // Spawn before publishing the task, so thread-creation failure cannot leave
  // an untracked callback running after submit() throws.
  if (queue_.size() >= idle_ && workers_.size() < limit_)
    workers_.emplace_back([this] { work(); });
  queue_.push_back(std::move(task));
  ready_.notify_one();
  return future;
}
void ViserTasks::work() {
  for (;;) {
    std::packaged_task<void()> task;
    {
      std::unique_lock lock(mutex_);
      ++idle_;
      ready_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
      --idle_;
      if (queue_.empty())
        return;
      task = std::move(queue_.front());
      queue_.pop_front();
    }
    task();
  }
}
void ViserTasks::finish() {
  {
    std::lock_guard lock(mutex_);
    stopping_ = true;
    ready_.notify_all();
  }
  for (auto &worker : workers_)
    if (worker.joinable())
      worker.join();
}
} // namespace umr
