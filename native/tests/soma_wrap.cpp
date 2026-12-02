#include "umr/soma_wrap.hpp"
#include "umr/segments.hpp"
#include "umr/smplx.hpp"
int main(int argc, char **argv) {
  if (argc != 5)
    return 2;
  namespace fs = std::filesystem;
  auto root = fs::path(argv[3]).parent_path();
  auto parts = umr::load_smplx_face_parts(root / "assets/smplx_parts_segm.pkl");
  auto directory = fs::path(argv[1]) / "SMPLX";
  auto labels = umr::soma_wrap_labels(directory, parts);
  umr::Cache out;
  auto add = [&](auto key, const auto &v, const char *dtype,
                 std::vector<size_t> shape) {
    std::vector<std::byte> b(v.size() * sizeof(v[0]));
    std::memcpy(b.data(), v.data(), b.size());
    out.emplace_back(key, umr::make_array(dtype, shape, false, std::move(b)));
  };
  for (auto name : {"base", "wrap"}) {
    auto mesh = umr::read_segment_obj(directory / (std::string(name) == "base"
                                                       ? "base_body.obj"
                                                       : "SOMA_wrap.obj"));
    add(std::string(name) + "_vertices", mesh.vertices, "<f4",
        {mesh.vertices.size(), 3});
    add(std::string(name) + "_faces", mesh.faces, "<i4",
        {mesh.faces.size(), 3});
  }
  add("mid", labels.vertices, "<i4", {labels.vertices.size()});
  add("errors", labels.errors, "<f4", {labels.errors.size()});
  auto arrays = umr::load_cache_fields(fs::path(argv[2]) / "SOMA_neutral.npz",
                                       {"lod_mid_to_low"});
  auto ids = umr::array_tensor(arrays.at(0).second).to(at::kLong).contiguous();
  std::vector<int> low;
  for (int64_t i = 0; i < ids.numel(); ++i)
    low.push_back(labels.vertices.at(ids.data_ptr<int64_t>()[i]));
  add("low", low, "<i4", {low.size()});
  umr::save_cache(argv[4], out);
}
