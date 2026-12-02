#include "umr/nr_fbx.hpp"
int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  umr::save_result_npz(argv[2], umr::load_nr_fbx(argv[1]), true);
}
