#include "umr/viser_capture_protocol.hpp"
#include <algorithm>
namespace umr {
namespace {
template <size_t N> Value vector(std::array<double, N> a) {
  auto out = Value::array();
  for (auto x : a)
    out.items.push_back(Value::floating(x));
  return out;
}
} // namespace
Value viser_render_request(const std::string &uuid, const std::string &format,
                           int width, int height, ViserPoint position,
                           std::array<double, 4> wxyz, double fov) {
  auto m = Value::object();
  m.set("format", Value::string("image/" + format));
  m.set("height", Value::integer(std::to_string(height)));
  m.set("width", Value::integer(std::to_string(width)));
  m.set("quality", Value::integer("80"));
  m.set("wxyz", vector(wxyz));
  m.set("position", vector(position));
  m.set("fov", Value::floating(fov));
  m.set("render_uuid", Value::string(uuid));
  m.set("type", Value::string("GetRenderRequestMessage"));
  return m;
}
Value viser_download_messages(const std::string &uuid,
                              const std::string &filename,
                              std::span<const std::byte> bytes,
                              size_t chunk_size) {
  if (!chunk_size)
    throw Error("ZeroDivisionError", "Download chunk size is zero");
  auto out = Value::array();
  auto m = Value::object();
  m.set("save_immediately", Value::logical(true));
  m.set("transfer_uuid", Value::string(uuid));
  m.set("filename", Value::string(filename));
  m.set("mime_type", Value::string(filename.ends_with(".png") ? "image/png"
                                   : filename.ends_with(".mp4")
                                       ? "video/mp4"
                                       : "application/octet-stream"));
  m.set("part_count",
        Value::integer(std::to_string(bytes.size() / chunk_size +
                                      bool(bytes.size() % chunk_size))));
  m.set("size_bytes", Value::integer(std::to_string(bytes.size())));
  m.set("type", Value::string("FileTransferStartDownload"));
  out.items.push_back(m);
  for (size_t pos = 0, index = 0; pos < bytes.size();
       pos += std::min(chunk_size, bytes.size() - pos), ++index) {
    auto part = Value::object();
    part.set("source_component_uuid", {});
    part.set("transfer_uuid", Value::string(uuid));
    part.set("part_index", Value::integer(std::to_string(index)));
    part.set("content", Value::binary(std::string(
                            reinterpret_cast<const char *>(bytes.data() + pos),
                            std::min(chunk_size, bytes.size() - pos))));
    part.set("type", Value::string("FileTransferPart"));
    out.items.push_back(part);
  }
  return out;
}
Value viser_notification(const std::string &uuid, const std::string &title,
                         const std::string &body, bool success) {
  auto m = Value::object();
  m.set("uuid", Value::string(uuid));
  auto props = Value::object();
  props.set("title", Value::string(title));
  props.set("body", Value::string(body));
  props.set("loading", Value::logical(false));
  props.set("with_close_button", Value::logical(true));
  props.set("auto_close_seconds", success ? Value::floating(3.) : Value{});
  props.set("color", parse_json(success ? "[54,76,96]" : "[170,64,64]"));
  m.set("props", props);
  m.set("type", Value::string("NotificationShowMessage"));
  return m;
}
} // namespace umr
