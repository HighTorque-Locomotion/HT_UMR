#include "umr/nr_source.hpp"
#include "umr/unicode.hpp"
#include <cstring>
int main(int argc, char **argv) {
  if (argc != 4)
    return 2;
  auto asset = umr::load_cache(argv[1]);
  auto b = umr::read_nr_bvh(argv[2]);
  std::vector<int32_t> frames{0, int32_t(b.frames - 1), -1, 1};
  auto out = umr::nr_bvh_tracks(b, frames);
  auto world = umr::nr_bone_world_matrices(asset, b, frames);
  auto add = [&](std::string key, const auto &v, const char *d,
                 std::vector<size_t> shape) {
    std::vector<std::byte> bytes(v.size() * sizeof(v[0]));
    std::memcpy(bytes.data(), v.data(), bytes.size());
    out.emplace_back(key, umr::make_array(d, shape, false, std::move(bytes)));
  };
  for (auto &[k, a] : asset)
    if (k == "positions") {
      std::vector<int32_t> ids(a.shape[0]);
      for (size_t i = 0; i < ids.size(); ++i)
        ids[i] = i;
      auto skinned = umr::nr_skin_vertices(asset, world, frames.size(), ids);
      add("vertices", skinned, "<f4", {frames.size(), ids.size(), 3});
    }
  std::vector<umr::Face> faces{{0, 1, 2}, {5, 6, 7}, {0, 0, 0}, {72, 3, 1}};
  umr::MeshBinding binding;
  binding.face_ids = {0, 1, 2, 3};
  binding.bary = {
      {.2f, .3f, .5f}, {1, 0, 0}, {.4f, .4f, .2f}, {-.2f, .8f, .4f}};
  auto surface = umr::nr_skin_surface(asset, b, frames, faces, binding, 2);
  add("surface_points", surface.points, "<f4", {frames.size(), 4, 3});
  add("surface_normals", surface.normals, "<f4", {frames.size(), 4, 3});
  add("surface_joints", surface.joints, "<f4",
      {frames.size(), world.size() / frames.size() / 16, 3});
  std::vector<umr::Float3> reference;
  for (auto &[k, a] : asset)
    if (k == "positions") {
      reference.resize(a.shape[0]);
      std::memcpy(reference.data(), a.data, a.nbytes);
      for (auto &p : reference)
        for (auto &x : p)
          x *= .01f;
    }
  auto targets = umr::nr_transport_vectors(
      asset, b, frames, reference, faces, binding,
      {{1, .2f, -.3f}, {0, 0, 0}, {.2f, .4f, .8f}, {-.7f, .4f, .1f}}, 2);
  add("surface_targets", targets, "<f4", {frames.size(), 4, 3});
  size_t bones = 0;
  for (auto &[k, a] : asset)
    if (k == "bone_parents")
      bones = a.shape[0];
  add("world", world, "<f8", {frames.size(), bones, 4, 4});
  add("values", b.values, "<f8", {b.frames, b.width});
  std::vector<std::string> names;
  std::vector<int32_t> parents, starts;
  std::vector<double> offsets;
  for (auto &n : b.nodes) {
    names.push_back(n.name);
    parents.push_back(n.parent);
    starts.push_back(n.channel_start);
    offsets.insert(offsets.end(), n.offset.begin(), n.offset.end());
  }
  out.emplace_back("names", umr::unicode_strings(names));
  add("parents", parents, "<i4", {parents.size()});
  add("starts", starts, "<i4", {starts.size()});
  add("offsets", offsets, "<f8", {names.size(), 3});
  add("frame_time", std::vector<double>{b.frame_time}, "<f8", {});
  umr::save_result_npz(argv[3], out, false);
}
