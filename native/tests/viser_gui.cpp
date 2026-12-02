#include "umr/viser_gui.hpp"
#include "umr/viser_buffer.hpp"
#include <fstream>
#include <iostream>
int main(int argc, char **argv) try {
  if (argc != 3)
    return 2;
  std::ifstream in(argv[1]);
  auto v = umr::parse_json(std::string{std::istreambuf_iterator<char>(in), {}});
  auto previous = v.find("preceding_panels");
  for (int i = 0; previous && i < std::stoi(previous->text); ++i) {
    umr::ViserGui discarded;
    discarded.playback_panel("previous", 1, 30., false, false, false);
    discarded.keyboard_shortcuts();
  }
  umr::ViserGui gui;
  gui.playback_panel(v.find("title")->text, std::stoi(v.find("frames")->text),
                     v.find("fps")->real, v.find("playing")->truth(),
                     v.find("loop")->truth(), v.find("follow")->truth());
  gui.keyboard_shortcuts();
  umr::ViserMessageBuffer buffer;
  auto publish = [&] {
    for (auto &m : gui.messages.items) {
      umr::ViserEnvelope e{m, {}, {}, {}};
      if (m.find("props"))
        e.live_props = gui.creation_props(m.find("uuid")->text);
      buffer.push(std::move(e));
    }
    gui.messages.items.clear();
  };
  bool buffered = v.find("buffered") && v.find("buffered")->truth();
  if (buffered)
    publish();
  if (auto updates = v.find("updates"))
    for (auto &u : updates->items)
      gui.update(u.find("key")->text, u.find("property")->text,
                 *u.find("value"));
  std::ofstream out(argv[2]);
  if (buffered) {
    publish();
    auto cursor = buffer.replay_cursor();
    auto messages =
        umr::flatten_viser_window(buffer.replay_window(cursor, 7)).first;
    messages.items.pop_back();
    out << messages.json();
  } else
    out << gui.messages.json();
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
