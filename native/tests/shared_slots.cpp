#include "umr/shared_slots.hpp"
#include "umr/config.hpp"
#include "umr/smplx.hpp"
#include <fstream>
int main(int argc, char **argv) {
  if (argc != 8)
    return 2;
  std::ifstream file(argv[1]);
  std::string json{std::istreambuf_iterator<char>(file), {}};
  auto config = umr::parse_json(json);
  auto slots = umr::load_slots(argv[2], argv[3], "target_points");
  auto arrays = umr::load_cache(argv[6]);
  std::map<std::string, umr::Array> a(arrays.begin(), arrays.end());
  auto v = umr::array_tensor(a.at("vertices")).contiguous(),
       f = umr::array_tensor(a.at("faces")).contiguous();
  std::vector<umr::Float3> vertices(v.numel() / 3);
  std::vector<umr::Face> faces(f.numel() / 3);
  std::memcpy(vertices.data(), v.data_ptr(), v.nbytes());
  std::memcpy(faces.data(), f.data_ptr(), f.nbytes());
  auto result = umr::transfer_shared_slots(
      config, std::filesystem::current_path(), argv[2], "target_points", slots,
      vertices, faces, "smplx", argv[5], 24);
  umr::save_cache(argv[7],
                  {{"points", umr::tensor_array(at::from_blob(
                                  result->data(), {int64_t(result->size()), 3},
                                  at::kFloat))}});
}
