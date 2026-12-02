#include "umr/viser_wire.hpp"
#include <fstream>
#include <iostream>
int main(int argc, char **argv) try {
  if (argc != 4)
    return 2;
  std::ifstream in(argv[2], std::ios::binary);
  std::string text{std::istreambuf_iterator<char>(in), {}};
  std::ofstream out(argv[3], std::ios::binary);
  std::string mode = argv[1];
  if (mode == "decode") {
    std::vector<umr::WireBytes> buffers;
    auto value = umr::decode_viser_message(
        {reinterpret_cast<const std::byte *>(text.data()), text.size()},
        buffers);
    auto result = umr::Value::object();
    result.set("value", value);
    auto b = umr::Value::array();
    for (auto &data : buffers) {
      auto a = umr::Value::array();
      for (auto v : data)
        a.items.push_back(umr::Value::integer(
            std::to_string(std::to_integer<unsigned char>(v))));
      b.items.push_back(a);
    }
    result.set("buffers", b);
    out << result.json();
  } else {
    auto value = umr::parse_json(text);
    umr::WireBytes bytes;
    if (mode == "binary") {
      std::string data;
      for (auto &b : value.find("bytes")->items)
        data += char(std::stoi(b.text));
      auto payload = umr::Value::binary(data);
      if (value.find("nested")->truth()) {
        auto m = umr::Value::object();
        m.set("type", umr::Value::string("FileTransferPart"));
        m.set("content", payload);
        payload = m;
      }
      bytes = umr::encode_viser_metadata(payload);
    } else if (mode == "window") {
      std::vector<umr::WireBytes> buffers;
      for (auto &b : value.find("buffers")->items) {
        umr::WireBytes data;
        for (auto &v : b.items)
          data.push_back(std::byte(std::stoi(v.text)));
        buffers.push_back(std::move(data));
      }
      bytes = umr::encode_viser_window(*value.find("messages"),
                                       value.find("timestamp")->real, buffers);
    } else
      bytes = umr::encode_viser_metadata(value);
    out.write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
