#pragma once
#include "umr/value.hpp"
#include <map>
#include <memory>
#include <string>
namespace umr {
std::string viser_uuid4();
class ViserGui {
  std::map<std::string, std::shared_ptr<Value>> handles_;

public:
  Value messages = Value::array();
  std::map<std::string, std::string> ids;
  std::string add(const std::string &key, const std::string &kind,
                  Value props = Value::object(), Value value = {},
                  const std::string &container = "root");
  bool update(const std::string &key, const std::string &property, Value value);
  void playback_panel(const std::string &title, int frames, double fps,
                      bool playing, bool loop, bool follow);
  void keyboard_shortcuts();
  void result_folder_panel(const std::string &title,
                           const std::string &directory, bool loop,
                           bool follow);
  void result_scrollbar();
  bool receive(const std::string &key, Value value, Value &echo);
  std::shared_ptr<const Value> creation_props(const std::string &uuid) const;
};
} // namespace umr
