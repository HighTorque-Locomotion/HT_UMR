#include "umr/viser_transport.hpp"
#include <atomic>
#include <chrono>
#include <fstream>
#include <thread>
int main(int argc, char **argv) {
  if (argc == 5 && std::string(argv[4]) == "destroy-callback") {
    std::atomic_bool destroyed = false;
    std::unique_ptr<umr::ViserTransport> owner;
    umr::ViserTransportCallbacks callbacks;
    callbacks.message = [&](uint64_t, umr::Value, std::vector<umr::WireBytes>) {
      owner.reset();
      destroyed = true;
    };
    owner = std::make_unique<umr::ViserTransport>("127.0.0.1", 0, argv[1],
                                                  callbacks);
    {
      std::ofstream out(argv[2]);
      out << owner->port();
    }
    auto until = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (!destroyed && std::chrono::steady_clock::now() < until)
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    return destroyed ? 0 : 1;
  }
  if (argc != 4)
    return 2;
  umr::ViserTransport *server = nullptr;
  umr::ViserTransportCallbacks callbacks;
  callbacks.message = [&](uint64_t id, umr::Value message,
                          std::vector<umr::WireBytes> buffers) {
    auto messages = umr::Value::array();
    messages.items.push_back(message);
    server->send(id, messages, std::move(buffers));
  };
  umr::ViserTransport transport("127.0.0.1", 0, argv[1], callbacks);
  server = &transport;
  {
    std::ofstream out(argv[2]);
    out << transport.port();
  }
  auto until = std::chrono::steady_clock::now() + std::chrono::seconds(60);
  while (!std::filesystem::exists(argv[3]) &&
         std::chrono::steady_clock::now() < until)
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  transport.stop();
}
