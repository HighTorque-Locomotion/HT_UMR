#include "umr/composite_racket.hpp"
#include "umr/smplx.hpp"
#include <cstring>
#include <iostream>
#include <map>
template <class T> std::vector<T> vector(const umr::Array &a) {
  auto t = umr::array_tensor(a).contiguous();
  std::vector<T> v(t.nbytes() / sizeof(T));
  std::memcpy(v.data(), t.data_ptr(), t.nbytes());
  return v;
}
template <class T>
umr::Array array(const std::vector<T> &v, const char *d,
                 std::vector<size_t> s) {
  std::vector<std::byte> b(v.size() * sizeof(T));
  std::memcpy(b.data(), v.data(), b.size());
  return umr::make_array(d, s, false, std::move(b));
}
int main(int argc, char **argv) {
  if (argc != 7)
    return 2;
  try {
    auto raw = umr::load_cache(argv[1]);
    std::map<std::string, umr::Array> a(raw.begin(), raw.end());
    auto slots = vector<umr::Float3>(a.at("slots")),
         vertices = vector<umr::Float3>(a.at("body_vertices")),
         source = vector<umr::Float3>(a.at("source")),
         normals = vector<umr::Float3>(a.at("normals")),
         tn = vector<umr::Float3>(a.at("tpose_normals")),
         targets = vector<umr::Float3>(a.at("normal_targets")),
         rn = vector<umr::Float3>(a.at("robot_normals"));
    auto parts = vector<int>(a.at("parts")),
         frames = vector<int32_t>(a.at("frames"));
    auto state = umr::bind_composite_racket(
        slots, vertices, vector<umr::Face>(a.at("body_faces")), source, normals,
        parts, tn, frames, argv[5], .123456, .789123, argv[2], argv[3],
        argv[4]);
    umr::transport_composite_normals(targets, rn, state);
    std::vector<int32_t> contact_ids;
    for (size_t i = 0; i < state.slot_ids.size(); i += 2)
      contact_ids.push_back(state.slot_ids[i]);
    auto contacts = umr::composite_racket_contacts(source, slots.size(),
                                                   contact_ids, state, .05);
    if (!contacts.frame(0).robot_slots)
      return 4;
    size_t f = frames.size(), n = slots.size(), r = state.slot_ids.size();
    umr::Cache out{
        {"source", array(source, "<f4", {f, n, 3})},
        {"normals", array(normals, "<f4", {f, n, 3})},
        {"parts", array(parts, "<i4", {n})},
        {"tpose_normals", array(tn, "<f4", {n, 3})},
        {"normal_targets", array(targets, "<f4", {f, n, 3})},
        {"racket_slot_ids", array(state.slot_ids, "<i4", {r})},
        {"racket_face_ids", array(state.face_ids, "<i4", {r})},
        {"racket_bary", array(state.bary, "<f4", {r, 3})},
        {"racket_template_triangles",
         array(state.template_triangles, "<f4", {r, 3, 3})},
        {"racket_motion_triangles",
         array(state.motion_triangles, "<f4", {f, r, 3, 3})},
        {"trajectory_frame_ids", array(state.frame_ids, "<i4", {f})}};
    for (auto &[key, v] : contacts.arrays)
      out.emplace_back("contact_" + key, v);
    umr::save_cache(argv[6], out);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
