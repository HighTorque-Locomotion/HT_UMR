#include "umr/chunk_store.hpp"
#include "umr/array.hpp"
#include <cstring>
#include <filesystem>
#include <iostream>
umr::Array block(double first, size_t frames) {
  std::vector<std::byte> raw(frames * 2 * sizeof(double));
  for (size_t i = 0; i < frames * 2; ++i) {
    double x = first + i;
    std::memcpy(raw.data() + i * sizeof(double), &x, sizeof(double));
  }
  return umr::make_array("<f8", {frames, 2}, false, std::move(raw));
}
int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  std::filesystem::path path = argv[1];
  {
    umr::ChunkStore store(path, 5);
    store.write("positions", 0, 2, block(0, 2));
    store.write("positions", 2, 5, block(4, 3));
    auto a = store.array("positions");
    store.finish({{"positions", a},
                  {"metadata", umr::make_array("|u1", {2}, false,
                                               {std::byte{7}, std::byte{9}})}});
  }
  auto loaded = umr::load_cache(path);
  if (loaded.size() != 2 || loaded[0].second.shape != std::vector<size_t>{5, 2})
    return 3;
  for (size_t i = 0; i < 10; ++i) {
    double x;
    std::memcpy(&x, loaded[0].second.data + i * sizeof(double), sizeof(double));
    if (x != double(i))
      return 4;
  }
  auto bad = path.string() + ".incomplete.npycache";
  bool caught = false;
  try {
    umr::ChunkStore store(bad, 5);
    store.write("positions", 0, 2, block(0, 2));
    store.finish({});
  } catch (const std::exception &) {
    caught = true;
  }
  if (!caught || std::filesystem::exists(bad))
    return 5;
  {
    std::vector<std::byte> raw(12 * sizeof(double));
    for (size_t i = 0; i < 12; ++i) {
      double x = i;
      std::memcpy(raw.data() + i * sizeof(double), &x, sizeof(double));
    }
    umr::ChunkStore store(path.string() + ".fortran.npycache", 2);
    store.write("f", 0, 2,
                umr::make_array("<f8", {2, 2, 3}, true, std::move(raw)));
    store.finish({{"f", store.array("f")}});
  }
  {
    umr::ChunkStore store(path.string() + ".zero.npycache", 2);
    store.write("zero", 0, 2, umr::make_array("<f8", {2, 0, 3}, false, {}));
    store.finish({});
  }
  {
    umr::ChunkStore store(path.string() + ".changed.npycache", 4);
    store.write("x", 0, 2, block(0, 2));
    bool shape = false, dtype = false;
    try {
      store.write(
          "x", 2, 4,
          umr::make_array("<f8", {2, 3}, false, std::vector<std::byte>(48)));
    } catch (const std::exception &) {
      shape = true;
    }
    try {
      store.write(
          "x", 2, 4,
          umr::make_array("<f4", {2, 2}, false, std::vector<std::byte>(16)));
    } catch (const std::exception &) {
      dtype = true;
    }
    if (!shape || !dtype)
      return 6;
    store.write("x", 2, 4, block(4, 2));
    store.finish({{"x", store.array("x")}});
  }
  return 0;
}
