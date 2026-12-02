#include "umr/viser_render_requests.hpp"
#include <iostream>
int main() try {
  auto require = [](bool b) {
    if (!b)
      throw std::runtime_error("render request invariant failed");
  };
  umr::ViserRenderRequests requests;
  requests.connect(1);
  requests.connect(2);
  auto a = requests.begin(1, "a"), b = requests.begin(1, "b"),
       c = requests.begin(2, "c");
  require(!requests.complete(2, "a", {}));
  require(!requests.complete(1, "unknown", {}));
  require(a.wait_for(std::chrono::seconds(0)) == std::future_status::timeout);
  require(requests.complete(1, "b", {std::byte{42}}));
  require(b.get() == umr::WireBytes{std::byte{42}});
  require(!requests.complete(1, "b", {}));
  requests.disconnect(1);
  bool failed = false;
  try {
    a.get();
  } catch (const umr::Error &e) {
    failed = e.category == "RuntimeError";
  }
  require(failed);
  require(c.wait_for(std::chrono::seconds(0)) == std::future_status::timeout);
  requests.stop();
  failed = false;
  try {
    c.get();
  } catch (const umr::Error &e) {
    failed = e.category == "RuntimeError";
  }
  require(failed);
  std::cout << "render correlation, duplicate responses, disconnect and "
               "shutdown passed\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
