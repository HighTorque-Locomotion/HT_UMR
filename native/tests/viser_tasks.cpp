#include "umr/viser_tasks.hpp"
#include <atomic>
#include <iostream>
int main() try {
  umr::ViserTasks pool(4);
  std::atomic<int> running{0}, peak{0}, completed{0};
  std::promise<void> release;
  auto gate = release.get_future().share();
  std::vector<std::future<void>> jobs;
  for (int i = 0; i < 100; ++i)
    jobs.push_back(pool.submit([&] {
      auto n = ++running;
      auto p = peak.load();
      while (p < n && !peak.compare_exchange_weak(p, n)) {
      }
      gate.wait();
      --running;
      ++completed;
    }));
  while (running.load() != 4)
    std::this_thread::yield();
  release.set_value();
  for (auto &job : jobs)
    job.get();
  if (peak != 4 || completed != 100)
    throw std::runtime_error("worker bound/completion mismatch");
  auto error = pool.submit([] { throw std::runtime_error("callback"); });
  try {
    error.get();
    throw std::logic_error("missing callback failure");
  } catch (const std::runtime_error &e) {
    if (std::string(e.what()) != "callback")
      throw;
  }
  pool.finish();
  try {
    pool.submit([] {});
    throw std::logic_error("accepted after shutdown");
  } catch (const std::runtime_error &) {
  }
  std::cout << "bounded callback workers, queued completion, exceptions and "
               "shutdown passed\n";
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
