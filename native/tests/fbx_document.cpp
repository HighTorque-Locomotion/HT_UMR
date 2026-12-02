#include "umr/fbx_document.hpp"
#include <iostream>
int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  auto d = umr::read_fbx_document(argv[1]);
  auto out = umr::Value::object();
  out.set("version", umr::Value::integer(std::to_string(d.version)));
  auto objects = d.find("Objects");
  auto list = umr::Value::array();
  for (auto &n : objects->children) {
    auto v = umr::Value::object();
    v.set("kind", umr::Value::string(n.name));
    if (n.properties.size()) {
      v.set("id", umr::Value::integer(std::to_string(n.properties[0].integer)));
    }
    if (n.properties.size() > 1)
      v.set("name", umr::Value::string(n.properties[1].text));
    if (n.properties.size() > 2)
      v.set("type", umr::Value::string(n.properties[2].text));
    auto children = umr::Value::array();
    for (auto &c : n.children) {
      auto p = umr::Value::object();
      p.set("name", umr::Value::string(c.name));
      if (!c.properties.empty()) {
        p.set("numbers", umr::Value::integer(
                             std::to_string(c.properties[0].numbers.size())));
        p.set("integers", umr::Value::integer(
                              std::to_string(c.properties[0].integers.size())));
      }
      children.items.push_back(p);
    }
    v.set("children", children);
    if (auto properties = n.find("Properties70")) {
      auto props = umr::Value::object();
      for (auto &prop : properties->children)
        if (prop.name == "P" && prop.properties.size() >= 4) {
          auto values = umr::Value::array();
          for (size_t i = 4; i < prop.properties.size(); ++i) {
            auto &a = prop.properties[i];
            values.items.push_back(
                a.type == 'S' ? umr::Value::string(a.text)
                : a.type == 'D' || a.type == 'F'
                    ? umr::Value::floating(a.real)
                    : umr::Value::integer(std::to_string(a.integer)));
          }
          props.set(prop.properties[0].text, values);
        }
      v.set("properties", props);
    }

    list.items.push_back(v);
  }
  out.set("objects", list);
  std::cout << out.json() << "\n";
}
