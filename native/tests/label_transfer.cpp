#include "umr/label_transfer.hpp"
#include <cstring>
int main(int argc, char **argv) {
  if (argc != 4 && argc != 5)
    return 2;
  auto root = umr::read_pickle(argv[1]);
  auto labels = root->find("labels");
  std::vector<int> ids(labels->array->nbytes / 4);
  std::memcpy(ids.data(), labels->array->data, labels->array->nbytes);
  auto result = argc == 5 ? umr::load_smpl_transfer_labels(argv[4], ids)
                          : umr::transfer_vertex_labels(root->find("mtx"), ids,
                                                        std::stoull(argv[2]));
  std::vector<std::byte> bytes(result.size() * 4);
  std::memcpy(bytes.data(), result.data(), bytes.size());
  umr::write_npy(argv[3], umr::make_array("<i4", {result.size()}, false,
                                          std::move(bytes)));
}
