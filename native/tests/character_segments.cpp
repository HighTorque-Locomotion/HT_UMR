#include "umr/character_segments.hpp"
#include "umr/array.hpp"
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
template <class T>
umr::Array array(const std::vector<T> &v, const char *dtype,
                 std::vector<size_t> shape) {
  std::vector<std::byte> b(v.size() * sizeof(T));
  std::memcpy(b.data(), v.data(), b.size());
  return umr::make_array(dtype, shape, false, std::move(b));
}
int main(int argc, char **argv) try {
  if (argc != 6)
    return 2;
  std::ifstream file(argv[1]);
  std::ostringstream s;
  s << file.rdbuf();
  auto config = umr::parse_json(s.str());
  std::vector<int> parts;
  std::vector<umr::Float3> points;
  for (auto &[k, a] : umr::load_cache(argv[2]))
    if (k == "parts") {
      parts.resize(a.shape.at(0));
      std::memcpy(parts.data(), a.data, a.nbytes);
    } else {
      points.resize(a.shape.at(0));
      std::memcpy(points.data(), a.data, a.nbytes);
    }
  auto segments = umr::character_segments(config);
  auto selected =
      umr::sample_character_slots(parts, segments, std::stoull(argv[4]));
  std::vector<double> pc(parts.size(), 0), nc(parts.size(), 0);
  for (size_t i = 0; i < parts.size(); ++i)
    for (auto &g : segments)
      if (parts[i] == g.id) {
        pc[i] = g.point_cost;
        nc[i] = g.normal_cost;
      }
  auto contact = umr::character_self_contacts(points, parts, selected, .1,
                                              std::stoi(argv[5]));
  umr::save_cache(
      argv[3],
      {{"selected", array(selected, "<i4", {selected.size()})},
       {"point_costs", array(pc, "<f8", {pc.size()})},
       {"normal_costs", array(nc, "<f8", {nc.size()})},
       {"slot_pairs", array(contact.pairs, "<i4", {contact.pairs.size(), 2})},
       {"distances",
        array(contact.distances, "<f4", {contact.distances.size()})}});
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
