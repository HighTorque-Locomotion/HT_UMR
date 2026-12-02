#include "umr/viser_delivery.hpp"
#include <atomic>
#include <fstream>
#include <iostream>
#include <mutex>
#include <thread>
namespace {
double now() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
umr::Value pose(const std::string &name, int frame) {
  auto v = umr::parse_json(
      R"({"type":"SetPositionMessage","name":"","position":[0,0,0],"owner":""})");
  v.set("name", umr::Value::string(name));
  v.find("position")->items[0] = umr::Value::integer(std::to_string(frame));
  return v;
}
} // namespace
int main(int argc, char **argv) try {
  if (argc != 4)
    return 2;
  std::mutex lock;
  umr::ViserDelivery delivery;
  for (int i = 0; i < 400; ++i)
    delivery.broadcast.push(
        {pose("/history/" + std::to_string(i), i), {}, {}, {}});
  umr::ViserTransportCallbacks cb;
  cb.connected = [&](uint64_t id) {
    std::lock_guard guard(lock);
    delivery.connect(id, delivery.broadcast.replay_cursor());
    delivery.broadcast.push({pose("/live", 1234), {}, {}, {}});
  };
  cb.disconnected = [&](uint64_t id) {
    std::lock_guard guard(lock);
    delivery.disconnect(id);
  };
  cb.message = [&](uint64_t id, umr::Value m, std::vector<umr::WireBytes>) {
    std::lock_guard guard(lock);
    if (m.find("type")->text == "Flood") {
      for (int i = 0; i < 10000; ++i)
        delivery.broadcast.push({pose("/animated", i), {}, {}, {}});
    }
    auto ack = umr::parse_json(
        R"({"type":"SetCameraPositionMessage","position":[3,4,5],"initial":false})");
    delivery.send(id, {ack, {}, {}, {}});
  };
  umr::ViserTransport transport("127.0.0.1", 0, argv[1], cb);
  {
    std::ofstream port(argv[2]);
    port << transport.port();
  }
  auto until = now() + 60;
  while (!std::filesystem::exists(argv[3]) && now() < until) {
    {
      std::lock_guard guard(lock);
      delivery.pump(transport, now());
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  transport.stop();
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
