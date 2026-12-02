#include "umr/three_math.hpp"
#include "umr/array.hpp"
#include <cstring>
int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  auto cache = umr::load_cache(argv[1]);
  const double *angles = nullptr, *a = nullptr, *b = nullptr;
  size_t n = 0;
  for (auto &[k, v] : cache) {
    if (k == "angles") {
      angles = reinterpret_cast<const double *>(v.data);
      n = v.shape[0];
    }
    if (k == "a")
      a = reinterpret_cast<const double *>(v.data);
    if (k == "b")
      b = reinterpret_cast<const double *>(v.data);
  }
  umr::Cache out;
  std::vector<double> product, inv, det, rot, quat;
  std::string orders[] = {"XYZ", "ZXY", "ZYX", "YXZ", "YZX", "XZY"};
  for (size_t i = 0; i < n; ++i) {
    umr::three::Matrix x, y;
    std::memcpy(x.data(), a + i * 16, 128);
    std::memcpy(y.data(), b + i * 16, 128);
    auto m = umr::three::multiply(x, y);
    product.insert(product.end(), m.begin(), m.end());
    m = umr::three::inverse(x);
    inv.insert(inv.end(), m.begin(), m.end());
    det.push_back(umr::three::determinant(x));
    m = umr::three::rotation(
        {angles[i * 3], angles[i * 3 + 1], angles[i * 3 + 2]}, orders[i % 6]);
    rot.insert(rot.end(), m.begin(), m.end());
    auto q = umr::three::quaternion(m);
    quat.insert(quat.end(), q.begin(), q.end());
  }
  auto add = [&](const char *k, const std::vector<double> &v, size_t width) {
    std::vector<std::byte> bytes(v.size() * 8);
    std::memcpy(bytes.data(), v.data(), bytes.size());
    out.emplace_back(
        k, umr::make_array("<f8", {n, width}, false, std::move(bytes)));
  };
  add("product", product, 16);
  add("inverse", inv, 16);
  add("determinant", det, 1);
  add("rotation", rot, 16);
  add("quaternion", quat, 4);
  umr::save_result_npz(argv[2], out, false);
}
