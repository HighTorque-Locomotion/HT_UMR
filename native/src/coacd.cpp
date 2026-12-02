#include "umr/coacd.hpp"
#include "umr/value.hpp"
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <mutex>
namespace umr {
namespace {
struct MeshABI {
  double *vertices;
  uint64_t vertex_count;
  int32_t *faces;
  uint64_t face_count;
};
struct MeshArrayABI {
  MeshABI *meshes;
  uint64_t count;
};
struct Library {
  void *handle;
  using Run = MeshArrayABI (*)(MeshABI *, double, int, int, int, int, int, int,
                               int, bool, bool, bool, int, bool, double, int,
                               unsigned);
  Run run;
  void (*free_array)(MeshArrayABI);
  Library() {
    std::filesystem::path path;
    if (auto p = std::getenv("UMR_COACD_LIBRARY"))
      path = p;
    else
      path = std::filesystem::canonical("/proc/self/exe").parent_path() /
             "../lib/lib_coacd.so";
    handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle)
      throw Error("OSError", std::string("Cannot load native CoACD library: ") +
                                 dlerror());
    run = reinterpret_cast<Run>(dlsym(handle, "CoACD_run"));
    free_array = reinterpret_cast<decltype(free_array)>(
        dlsym(handle, "CoACD_freeMeshArray"));
    if (!run || !free_array) {
      dlclose(handle);
      throw Error("OSError", "Native CoACD C ABI is missing");
    }
  }
  ~Library() { dlclose(handle); }
};
} // namespace
std::vector<ConvexMesh> decompose_coacd(const ConvexMesh &mesh,
                                        const CoacdOptions &o) {
  static Library library;
  static std::mutex mutex;
  std::lock_guard lock(mutex);
  MeshABI input{const_cast<double *>(
                    reinterpret_cast<const double *>(mesh.vertices.data())),
                mesh.vertices.size(),
                const_cast<int32_t *>(
                    reinterpret_cast<const int32_t *>(mesh.faces.data())),
                mesh.faces.size()};
  auto result = library.run(
      &input, o.threshold, o.max_convex_hull, o.preprocess_mode,
      o.preprocess_resolution, o.resolution, o.mcts_nodes, o.mcts_iterations,
      o.mcts_max_depth, o.pca, o.merge, o.decimate, o.max_ch_vertex, o.extrude,
      o.extrude_margin, o.apx_mode, o.seed);
  struct Guard {
    Library &library;
    MeshArrayABI result;
    ~Guard() { library.free_array(result); }
  } guard{library, result};
  std::vector<ConvexMesh> out;
  out.reserve(result.count);
  for (size_t i = 0; i < result.count; ++i) {
    auto &m = result.meshes[i];
    ConvexMesh part;
    part.vertices.resize(m.vertex_count);
    part.faces.resize(m.face_count);
    for (size_t j = 0; j < m.vertex_count; ++j)
      for (size_t k = 0; k < 3; ++k)
        part.vertices[j][k] = m.vertices[j * 3 + k];
    for (size_t j = 0; j < m.face_count; ++j)
      for (size_t k = 0; k < 3; ++k)
        part.faces[j][k] = m.faces[j * 3 + k];
    out.push_back(std::move(part));
  }
  return out;
}
} // namespace umr
