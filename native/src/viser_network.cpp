#include "umr/viser_network.hpp"
#include <algorithm>
#include <arpa/inet.h>
#include <netdb.h>
#include <set>
#include <sys/socket.h>
#include <unistd.h>
namespace umr {
namespace {
std::string trim(std::string s) {
  // CPython str.strip uses Unicode whitespace, not the process locale.
  auto whitespace = [](uint32_t c) {
    return (c >= 9 && c <= 13) || (c >= 28 && c <= 32) || c == 0x85 ||
           c == 0xa0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200a) ||
           c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f ||
           c == 0x3000;
  };
  size_t first = s.size(), last = 0;
  for (size_t i = 0; i < s.size();) {
    size_t start = i;
    auto c = static_cast<unsigned char>(s[i++]);
    uint32_t cp = c;
    unsigned extra = 0;
    if (c >= 0xc2 && c <= 0xdf) {
      cp = c & 31;
      extra = 1;
    } else if (c >= 0xe0 && c <= 0xef) {
      cp = c & 15;
      extra = 2;
    } else if (c >= 0xf0 && c <= 0xf4) {
      cp = c & 7;
      extra = 3;
    }
    bool valid = i + extra <= s.size();
    for (unsigned n = 0; valid && n < extra; ++n) {
      auto next = static_cast<unsigned char>(s[i + n]);
      valid = (next & 192) == 128;
      cp = (cp << 6) | (next & 63);
    }
    valid = valid && !(extra == 1 && cp < 0x80) &&
            !(extra == 2 && cp < 0x800) && !(extra == 3 && cp < 0x10000);
    if (valid)
      i += extra;
    if (!valid || !whitespace(cp)) {
      first = std::min(first, start);
      last = i;
    }
  }
  return last ? s.substr(first, last - first) : "";
}
std::string address(sockaddr_in *a) {
  char text[INET_ADDRSTRLEN]{};
  return inet_ntop(AF_INET, &a->sin_addr, text, sizeof(text)) ? text : "";
}
std::vector<std::string> discover() {
  std::set<std::string> candidates;
  std::string preferred;
  int fd = socket(AF_INET, SOCK_DGRAM, 0);
  if (fd >= 0) {
    sockaddr_in remote{};
    remote.sin_family = AF_INET;
    remote.sin_port = htons(80);
    inet_pton(AF_INET, "192.0.2.1", &remote.sin_addr);
    if (connect(fd, reinterpret_cast<sockaddr *>(&remote), sizeof(remote)) ==
        0) {
      sockaddr_in local{};
      socklen_t size = sizeof(local);
      if (getsockname(fd, reinterpret_cast<sockaddr *>(&local), &size) == 0) {
        preferred = address(&local);
        candidates.insert(preferred);
      }
    }
    close(fd);
  }
  char host[256]{};
  if (gethostname(host, sizeof(host) - 1) == 0) {
    addrinfo hints{}, *results = nullptr;
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host, nullptr, &hints, &results) == 0) {
      for (auto *p = results; p; p = p->ai_next)
        candidates.insert(address(reinterpret_cast<sockaddr_in *>(p->ai_addr)));
      freeaddrinfo(results);
    }
  }
  std::vector<std::string> out;
  for (auto &text : candidates) {
    in_addr parsed{};
    if (inet_pton(AF_INET, text.c_str(), &parsed) != 1)
      continue;
    auto ip = ntohl(parsed.s_addr);
    if (ip == 0 || (ip >> 24) == 127 || (ip >> 16) == 0xa9fe ||
        (ip >> 28) == 14)
      continue;
    out.push_back(text);
  }
  std::stable_sort(out.begin(), out.end(), [&](auto &a, auto &b) {
    return std::pair{a != preferred, a} < std::pair{b != preferred, b};
  });
  return out;
}
} // namespace
Value viser_network_rows(std::string host, int port, const Value &forwarded) {
  host = trim(host);
  bool wildcard = host == "0.0.0.0" || host == "::" || host.empty();
  auto addresses = wildcard ? discover() : std::vector<std::string>{};
  auto display =
      addresses.empty() ? (wildcard ? "localhost" : host) : addresses.front();
  if (display.find(':') != std::string::npos && !display.starts_with('['))
    display = "[" + display + "]";
  auto out = Value::array();
  auto add = [&](const char *label, const std::string &url) {
    auto row = Value::array();
    row.items = {Value::string(label), Value::string(url)};
    out.items.push_back(row);
  };
  add(!addresses.empty() || !wildcard ? "Network" : "HTTP",
      "http://" + display + ":" + std::to_string(port));
  add("Websocket", "ws://" + display + ":" + std::to_string(port));
  if (forwarded.truth()) {
    auto url = trim(forwarded.text);
    if (url.find("://") == std::string::npos)
      url = "http://" + url;
    add("Forwarded", url);
  }
  return out;
}
} // namespace umr
