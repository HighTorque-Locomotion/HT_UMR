#include "umr/pickle.hpp"
int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  umr::save_cache(argv[2],
                  umr::pickle_array_fields(umr::read_pickle(argv[1]), {}));
}
