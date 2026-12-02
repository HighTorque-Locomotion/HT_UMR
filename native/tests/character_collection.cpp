#include "umr/character.hpp"
#include "umr/unicode.hpp"
#include "umr/value.hpp"
#include <iostream>
int main(int argc, char **argv) {
  try {
    if (argc != 4)
      return 2;
    auto collection = umr::read_character_collection(argv[2], argv[1]);
    umr::Cache out;
    std::vector<std::string> names;
    for (size_t i = 0; i < collection.size(); ++i) {
      names.push_back(collection[i].first);
      auto &s = collection[i].second;
      auto prefix = std::to_string(i) + "/";
      out.emplace_back(prefix + "frames", umr::tensor_array(s.frames));
      out.emplace_back(prefix + "fps", umr::tensor_array(at::scalar_tensor(
                                           s.fps, at::kDouble)));
      out.emplace_back(
          prefix + "loop_mode",
          umr::tensor_array(at::scalar_tensor(s.loop_mode, at::kLong)));
      out.emplace_back(prefix + "source_file",
                       umr::unicode_scalar(s.source.string()));
    }
    out.emplace_back("names", umr::unicode_strings(names));
    umr::save_cache(argv[3], out);
    std::cout << "{\"ok\":true}\n";
  } catch (const umr::Error &e) {
    auto v = umr::Value::object();
    v.set("error", umr::Value::string(e.category));
    std::cout << v.json() << '\n';
  } catch (const std::exception &e) {
    auto v = umr::Value::object();
    v.set("error", umr::Value::string("RuntimeError"));
    v.set("message", umr::Value::string(e.what()));
    std::cout << v.json() << '\n';
  }
}
