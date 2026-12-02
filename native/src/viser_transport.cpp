#include "umr/viser_transport.hpp"
#include <boost/asio.hpp>
#include <boost/beast.hpp>
#include <boost/beast/websocket.hpp>
#include <chrono>
#include <deque>
#include <fstream>
#include <iostream>
#include <map>
#include <thread>
#include <utility>
#include <zlib.h>
namespace umr {
namespace asio = boost::asio;
namespace beast = boost::beast;
namespace http = beast::http;
namespace ws = beast::websocket;
using tcp = asio::ip::tcp;
namespace {
double timestamp() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
std::string gzip(const std::string &input) {
  z_stream stream{};
  if (deflateInit2(&stream, 9, Z_DEFLATED, 31, 8, Z_DEFAULT_STRATEGY) != Z_OK)
    throw Error("RuntimeError", "gzip initialization failed");
  struct End {
    z_stream *p;
    ~End() { deflateEnd(p); }
  } end{&stream};
  std::string out(deflateBound(&stream, input.size()), '\0');
  stream.next_in = reinterpret_cast<Bytef *>(const_cast<char *>(input.data()));
  stream.avail_in = input.size();
  stream.next_out = reinterpret_cast<Bytef *>(out.data());
  stream.avail_out = out.size();
  if (deflate(&stream, Z_FINISH) != Z_STREAM_END)
    throw Error("RuntimeError", "gzip encoding failed");
  out.resize(stream.total_out);
  return out;
}
std::filesystem::path request_path(std::string path,
                                   std::string &decoded_path) {
  path.resize(path.find('?') == std::string::npos ? path.size()
                                                  : path.find('?'));
  std::string decoded;
  auto hex = [](char c) -> int {
    if (c >= '0' && c <= '9')
      return c - '0';
    if (c >= 'A' && c <= 'F')
      return c - 'A' + 10;
    if (c >= 'a' && c <= 'f')
      return c - 'a' + 10;
    return -1;
  };
  for (size_t i = 0; i < path.size(); ++i) {
    char c = path[i];
    if (c == '%' && i + 2 < path.size() && hex(path[i + 1]) >= 0 &&
        hex(path[i + 2]) >= 0) {
      c = char(hex(path[i + 1]) * 16 + hex(path[i + 2]));
      i += 2;
    }
    decoded += c == '\\' ? '/' : c;
  }
  decoded_path = decoded;
  std::filesystem::path result;
  size_t pos = 0;
  while (pos <= decoded.size()) {
    auto end = decoded.find('/', pos);
    if (end == std::string::npos)
      end = decoded.size();
    auto part = decoded.substr(pos, end - pos);
    if (part == ".." || part.find('\0') != std::string::npos)
      return {};
    if (!part.empty() && part != ".")
      result /= part;
    if (end == decoded.size())
      break;
    pos = end + 1;
  }
  return result.empty() ? std::filesystem::path("index.html") : result;
}
std::string mime(std::string ext) {
  for (auto &c : ext)
    c = std::tolower(static_cast<unsigned char>(c));
  static const std::map<std::string, std::string> types = {
      {".css", "text/css; charset=utf-8"},
      {".gif", "image/gif"},
      {".htm", "text/html; charset=utf-8"},
      {".html", "text/html; charset=utf-8"},
      {".jpg", "image/jpeg"},
      {".jpeg", "image/jpeg"},
      {".js", "application/javascript"},
      {".wasm", "application/wasm"},
      {".pdf", "application/pdf"},
      {".png", "image/png"},
      {".svg", "image/svg+xml"},
      {".xml", "text/xml; charset=utf-8"},
      {".json", "application/json"},
      {".txt", "text/plain"},
      {".ico", "image/vnd.microsoft.icon"}};
  auto p = types.find(ext);
  return p == types.end() ? "application/octet-stream" : p->second;
}
} // namespace
struct ViserTransport::Impl : std::enable_shared_from_this<Impl> {
  struct Connection;
  asio::io_context io;
  tcp::acceptor acceptor{io};
  std::filesystem::path root;
  ViserTransportCallbacks callbacks;
  std::map<uint64_t, std::shared_ptr<Connection>> clients;
  std::map<std::filesystem::path, std::string> files, compressed_files;
  std::vector<std::weak_ptr<Connection>> sessions;
  uint64_t next = 0;
  int bound_port = 0;
  std::thread thread;
  std::mutex thread_mutex, post_mutex;
  std::atomic_bool stopping = false;
  Impl(const std::string &host, int port, std::filesystem::path root,
       ViserTransportCallbacks callbacks)
      : root(std::move(root)), callbacks(std::move(callbacks)) {
    tcp::resolver resolver(io);
    auto addresses = resolver.resolve(host, std::to_string(port));
    if (addresses.empty())
      throw Error("OSError", "No address for viewer host");
    auto endpoint = addresses.begin()->endpoint();
    beast::error_code error;
    for (int attempt = 0; attempt < 1000; ++attempt) {
      if (port + attempt > 65535)
        throw Error("OverflowError", "Viewer port exceeds 65535");
      endpoint.port(port + attempt);
      acceptor.open(endpoint.protocol(), error);
      if (error)
        throw Error("OSError", error.message());
      acceptor.set_option(asio::socket_base::reuse_address(true), error);
      acceptor.bind(endpoint, error);
      if (!error) {
        acceptor.listen(asio::socket_base::max_listen_connections, error);
        if (!error)
          break;
      }
      acceptor.close();
      if (attempt == 999)
        throw Error("OSError", error.message());
    }
    bound_port = acceptor.local_endpoint().port();
  }
  void start() {
    accept();
    thread = std::thread([self = shared_from_this()] { self->io.run(); });
  }
  ~Impl() { stop(); }
  void accept();
  void remove(uint64_t id) {
    if (clients.erase(id) && callbacks.disconnected)
      try {
        callbacks.disconnected(id);
      } catch (const std::exception &e) {
        std::cerr << "[Viser] disconnect callback: " << e.what() << '\n';
      }
  }
  void stop();
};
struct ViserTransport::Impl::Connection
    : std::enable_shared_from_this<Connection> {
  Impl &server;
  ws::stream<tcp::socket> socket;
  beast::flat_buffer buffer;
  http::request<http::string_body> request;
  struct PendingWrite {
    std::shared_ptr<WireBytes> bytes;
    std::shared_ptr<std::promise<bool>> completion;
  };
  std::deque<PendingWrite> outgoing;
  uint64_t id = 0;
  bool live = false, closed = false;
  Connection(Impl &s, tcp::socket socket)
      : server(s), socket(std::move(socket)) {}
  void start() {
    http::async_read(socket.next_layer(), buffer, request,
                     [self = shared_from_this()](beast::error_code e, size_t) {
                       if (e)
                         return;
                       self->request_ready();
                     });
  }
  void fail() {
    if (closed)
      return;
    closed = true;
    for (auto &entry : outgoing)
      if (entry.completion)
        entry.completion->set_value(false);
    outgoing.clear();
    beast::error_code ignored;
    socket.next_layer().cancel(ignored);
    socket.next_layer().close(ignored);
    if (live) {
      live = false;
      server.remove(id);
    }
  }
  void close_internal_error() {
    if (closed)
      return;
    socket.async_close(
        ws::close_code::internal_error,
        [self = shared_from_this()](beast::error_code) { self->fail(); });
  }
  void request_ready() {
    if (closed)
      return;
    try {
      if (ws::is_upgrade(request)) {
        std::string protocols(request[http::field::sec_websocket_protocol]),
            selected;
        size_t pos = 0;
        while (pos < protocols.size()) {
          auto end = protocols.find(',', pos);
          if (end == std::string::npos)
            end = protocols.size();
          auto value = protocols.substr(pos, end - pos);
          auto first = value.find_first_not_of(" \t"),
               last = value.find_last_not_of(" \t");
          if (first != std::string::npos)
            value = value.substr(first, last - first + 1);
          if (value.starts_with("viser-v")) {
            selected = value;
            break;
          }
          pos = end + 1;
        }
        socket.set_option(
            ws::stream_base::decorator([selected](ws::response_type &r) {
              if (!selected.empty())
                r.set(http::field::sec_websocket_protocol, selected);
            }));
        socket.set_option(
            ws::stream_base::timeout::suggested(beast::role_type::server));
        socket.read_message_max(50 * 1024 * 1024);
        socket.binary(true);
        id = server.next++;
        socket.async_accept(request, [self = shared_from_this(),
                                      selected](beast::error_code e) {
          if (e || self->closed)
            return self->fail();
          if (selected != "viser-v1.1.1") {
            ws::close_reason reason;
            reason.code = ws::close_code::protocol_error;
            auto message = "Version mismatch. Client: " +
                           (selected.empty() ? std::string("unknown")
                                             : selected.substr(7)) +
                           ", Server: 1.1.1";
            if (message.size() > 123)
              reason.code = ws::close_code::internal_error;
            else
              reason.reason = message;
            self->socket.async_close(
                reason, [self](beast::error_code) { self->fail(); });
            return;
          }
          self->live = true;
          self->server.clients.emplace(self->id, self);
          try {
            if (self->server.callbacks.connected)
              self->server.callbacks.connected(self->id);
          } catch (const std::exception &e) {
            std::cerr << "[Viser] connect callback: " << e.what() << '\n';
            return self->fail();
          }
          self->read();
        });
        return;
      }
      auto response = std::make_shared<http::response<http::string_body>>(
          http::status::not_found, 11);
      response->reason("NOT FOUND");
      std::string decoded_path;
      auto relative = request_path(std::string(request.target()), decoded_path);
      auto path = server.root / relative;
      if (!relative.empty() && std::filesystem::is_regular_file(path)) {
        auto f = server.files.find(path);
        if (f == server.files.end()) {
          std::ifstream input(path, std::ios::binary);
          std::string bytes{std::istreambuf_iterator<char>(input), {}};
          f = server.files.emplace(path, std::move(bytes)).first;
        }
        bool compress =
            std::string(request[http::field::accept_encoding]).find("gzip") !=
            std::string::npos;
        response->result(http::status::ok);
        response->reason("OK");
        response->set(
            http::field::content_type,
            (std::filesystem::path(decoded_path).extension().empty() &&
                     path.extension() == ".html"
                 ? "text/html"
                 : mime(path.extension().string())));
        response->set(http::field::content_encoding,
                      compress ? "gzip" : "identity");
        if (compress) {
          auto p = server.compressed_files.find(path);
          if (p == server.compressed_files.end())
            p = server.compressed_files.emplace(path, gzip(f->second)).first;
          response->body() = p->second;
        } else
          response->body() = f->second;
      }
      response->prepare_payload();
      http::async_write(socket.next_layer(), *response,
                        [self = shared_from_this(), response](
                            beast::error_code, size_t) { self->fail(); });
    } catch (const std::exception &e) {
      std::cerr << "[Viser] request failed: " << e.what() << '\n';
      fail();
    }
  }
  void read() {
    socket.async_read(
        buffer, [self = shared_from_this()](beast::error_code e, size_t) {
          if (e)
            return self->fail();
          try {
            if (!self->socket.got_binary())
              return self->close_internal_error();
            auto text = beast::buffers_to_string(self->buffer.data());
            std::vector<WireBytes> buffers;
            auto value = decode_viser_message(
                {reinterpret_cast<const std::byte *>(text.data()), text.size()},
                buffers);
            self->buffer.consume(self->buffer.size());
            if (self->server.callbacks.message)
              self->server.callbacks.message(self->id, std::move(value),
                                             std::move(buffers));
            self->read();
          } catch (const std::exception &e) {
            std::cerr << "[Viser] message failed: " << e.what() << '\n';
            self->close_internal_error();
          }
        });
  }
  void send(std::shared_ptr<WireBytes> data,
            std::shared_ptr<std::promise<bool>> completion = {}) {
    if (closed) {
      if (completion)
        completion->set_value(false);
      return;
    }
    bool idle = outgoing.empty();
    outgoing.push_back({std::move(data), std::move(completion)});
    if (idle)
      write();
  }
  void write() {
    auto bytes = outgoing.front().bytes;
    socket.async_write(asio::buffer(*bytes), [self = shared_from_this(), bytes](
                                                 beast::error_code e, size_t) {
      if (e || self->closed)
        return self->fail();
      auto completion = self->outgoing.front().completion;
      self->outgoing.pop_front();
      if (completion)
        completion->set_value(true);
      if (!self->outgoing.empty())
        self->write();
    });
  }
};
void ViserTransport::Impl::accept() {
  acceptor.async_accept([this](beast::error_code e, tcp::socket socket) {
    if (!e && !stopping) {
      auto connection = std::make_shared<Connection>(*this, std::move(socket));
      std::erase_if(sessions, [](auto &session) { return session.expired(); });
      sessions.push_back(connection);
      connection->start();
    }
    if (!stopping)
      accept();
  });
}
void ViserTransport::Impl::stop() {
  {
    std::lock_guard posting(post_mutex);
    if (!stopping.exchange(true))
      asio::post(io, [self = shared_from_this()] {
        beast::error_code ignored;
        self->acceptor.close(ignored);
        auto copy = self->sessions;
        for (auto &session : copy)
          if (auto c = session.lock())
            c->fail();
      });
  }
  std::thread joining;
  {
    std::lock_guard lock(thread_mutex);
    if (thread.joinable()) {
      if (thread.get_id() == std::this_thread::get_id())
        thread.detach();
      else
        joining = std::move(thread);
    }
  }
  if (joining.joinable())
    joining.join();
}
ViserTransport::ViserTransport(const std::string &host, int port,
                               const std::filesystem::path &root,
                               ViserTransportCallbacks callbacks)
    : impl_(std::make_shared<Impl>(host, port, root, std::move(callbacks))) {
  impl_->start();
}
ViserTransport::~ViserTransport() { impl_->stop(); }
int ViserTransport::port() const { return impl_->bound_port; }
void ViserTransport::send(uint64_t client, Value messages,
                          std::vector<WireBytes> buffers) {
  (void)send_tracked(client, std::move(messages), std::move(buffers));
}
std::future<bool> ViserTransport::send_tracked(uint64_t client, Value messages,
                                               std::vector<WireBytes> buffers) {
  auto completion = std::make_shared<std::promise<bool>>();
  auto result = completion->get_future();
  auto bytes = std::make_shared<WireBytes>(
      encode_viser_window(messages, timestamp(), buffers));
  std::lock_guard posting(impl_->post_mutex);
  if (impl_->stopping) {
    completion->set_value(false);
    return result;
  }
  asio::post(impl_->io, [p = impl_, client, bytes, completion] {
    auto c = p->clients.find(client);
    if (c != p->clients.end())
      c->second->send(bytes, completion);
    else
      completion->set_value(false);
  });
  return result;
}
void ViserTransport::broadcast(Value messages, std::vector<WireBytes> buffers) {
  auto bytes = std::make_shared<WireBytes>(
      encode_viser_window(messages, timestamp(), buffers));
  std::lock_guard posting(impl_->post_mutex);
  if (impl_->stopping)
    return;
  asio::post(impl_->io, [p = impl_, bytes] {
    for (auto &[id, c] : p->clients)
      c->send(bytes);
  });
}
void ViserTransport::stop() { impl_->stop(); }
void ViserTransport::close_client(uint64_t client) {
  std::lock_guard posting(impl_->post_mutex);
  if (impl_->stopping)
    return;
  asio::post(impl_->io, [p = impl_, client] {
    auto c = p->clients.find(client);
    if (c != p->clients.end())
      c->second->close_internal_error();
  });
}
} // namespace umr
