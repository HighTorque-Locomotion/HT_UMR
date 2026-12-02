#include "umr/mesh_process.hpp"
#include "umr/array.hpp"
#include <cstring>
int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  auto a = umr::read_collision_obj(argv[1]);
  umr::Cache out;
  auto save = [&](std::string key, const auto &values, std::string dtype,
                  size_t cols) {
    std::vector<std::byte> bytes(values.size() * sizeof(values[0]));
    std::memcpy(bytes.data(), values.data(), bytes.size());
    out.emplace_back(key, umr::make_array(dtype, {values.size(), cols}, false,
                                          std::move(bytes)));
  };
  save("vertices", a.mesh.vertices, "<f8", 3);
  save("faces", a.mesh.faces, "<i4", 3);
  if (!a.uv.empty())
    save("uv", a.uv, "<f8", 2);
  if (!a.normals.empty())
    save("normals", a.normals, "<f8", 3);
  umr::save_cache(argv[2], out);
}
