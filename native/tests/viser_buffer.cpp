#include "umr/viser_buffer.hpp"
#include <fstream>
#include <iostream>
int main(int argc, char **argv) try {
  if (argc == 1) {
    auto require = [](bool ok) {
      if (!ok)
        throw std::runtime_error("buffer invariant failed");
    };
    umr::ViserMessageBuffer b;
    b.push(
        {umr::parse_json(
             R"({"type":"SetPositionMessage","name":"/a","position":[1,2,3]})"),
         {},
         {},
         {}});
    auto cursor = b.replay_cursor();
    b.atomic_start();
    b.atomic_start();
    require(b.replay_window(cursor, 1).empty() && cursor.last == -1);
    b.atomic_end();
    require(b.replay_window(cursor, 1).empty());
    b.atomic_end();
    auto w = b.replay_window(cursor, 1);
    require(w.size() == 2 && !cursor.pending);
    auto props =
        std::make_shared<umr::Value>(umr::parse_json(R"({"label":"old"})"));
    auto data = std::make_shared<std::vector<umr::WireBytes>>();
    data->push_back({std::byte{12}, std::byte{34}});
    auto m = umr::parse_json(
        R"({"type":"GuiButtonMessage","uuid":"x","props":{},"array":{"__binary_index":0,"dtype":"|u1"}})");
    b.push({m, data, {}, props});
    props->set("label", umr::Value::string("new"));
    auto flattened = umr::flatten_viser_window(b.replay_window(cursor, 1));
    require(flattened.first.items[0].find("props")->find("label")->text ==
            "new");
    require(flattened.second == *data);
    std::cout << "nested atomic, replay marker, live props and binary lifetime "
                 "passed\n";
    return 0;
  }
  if (argc != 3)
    return 2;
  std::ifstream in(argv[1]);
  auto request =
      umr::parse_json(std::string{std::istreambuf_iterator<char>(in), {}});
  umr::ViserMessageBuffer buffer;
  auto out = umr::Value::array();
  umr::ViserReplayCursor cursor;
  for (auto &e : request.items) {
    if (auto message = e.find("message")) {
      std::optional<uint64_t> excluded;
      if (auto p = e.find("exclude"))
        excluded = std::stoull(p->text);
      buffer.push({*message, {}, excluded});
    } else if (auto op = e.find("op")) {
      if (op->text == "gc") {
        std::optional<int64_t> floor;
        if (auto p = e.find("floor"); p && p->kind != umr::Value::Kind::Null)
          floor = std::stoll(p->text);
        buffer.collect_garbage(floor, e.find("force")->truth());
      } else if (op->text == "connect")
        cursor = buffer.replay_cursor();
      else if (op->text == "atomic_start")
        buffer.atomic_start();
      else if (op->text == "atomic_end")
        buffer.atomic_end();
      else if (op->text == "window") {
        auto row = umr::Value::object();
        auto messages = umr::Value::array();
        for (auto &envelope :
             buffer.replay_window(cursor, 7, e.find("persistent")->truth()))
          messages.items.push_back(envelope.message);
        row.set("messages", messages);
        row.set("cursor", umr::Value::integer(std::to_string(cursor.last)));
        out.items.push_back(row);
        continue;
      }
    } else
      buffer.remove_entity_state(e.find("entity")->text, e.find("id")->text);
    out.items.push_back(buffer.audit());
  }
  std::ofstream file(argv[2]);
  file << out.json();
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
