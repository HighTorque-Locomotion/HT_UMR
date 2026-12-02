#include "umr/view_capture.hpp"
#include "umr/array.hpp"
#include "umr/value.hpp"
#include <fstream>
#include <iostream>
int main(int argc, char **argv) try {
  if (argc == 4 && std::string(argv[1]) == "png") {
    auto a = umr::read_npy(argv[2]);
    if (a.dtype != "|u1" || a.shape.size() != 3 || a.shape[2] != 3 || a.fortran)
      return 2;
    umr::write_view_png(argv[3], {a.data, a.nbytes}, a.shape[1], a.shape[0]);
    return 0;
  }
  if (argc != 3)
    return 2;
  std::ifstream in(argv[1]);
  std::string text{std::istreambuf_iterator<char>(in), {}};
  auto request = umr::parse_json(text);
  umr::VideoFrameQueue queue(std::stoul(request.find("capacity")->text));
  auto result = umr::Value::array();
  for (auto &event : request.find("events")->items) {
    auto row = umr::Value::object();
    auto kind = event.find("kind")->text;
    if (kind == "submit")
      row.set("accepted", umr::Value::logical(queue.submit(
                              {std::byte(std::stoi(event.find("id")->text))})));
    else if (kind == "take") {
      auto item = queue.try_take();
      if (!item)
        row.set("take", umr::Value::string("empty"));
      else if (item->stop)
        row.set("take", umr::Value::string("stop"));
      else
        row.set("take", umr::Value::integer(std::to_string(
                            std::to_integer<unsigned char>(item->bytes[0]))));
    } else if (kind == "close")
      queue.close_async();
    else if (kind == "written")
      queue.mark_written();
    else if (kind == "drop")
      queue.drop_frame();
    auto s = queue.stats();
    for (auto &[k, v] :
         std::vector<std::pair<std::string, size_t>>{{"submitted", s.submitted},
                                                     {"written", s.written},
                                                     {"dropped", s.dropped},
                                                     {"queued", s.queued}})
      row.set(k, umr::Value::integer(std::to_string(v)));
    row.set("closed", umr::Value::logical(s.closed));
    row.set("can_accept", umr::Value::logical(queue.can_accept()));
    result.items.push_back(row);
  }
  std::ofstream out(argv[2]);
  out << result.json();
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
