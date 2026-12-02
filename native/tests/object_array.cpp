#include "umr/pickle.hpp"
int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  umr::save_result_npz(
      argv[1],
      {{"names",
        umr::object_string_array({"left_hip", "right_hip", "中文关节", ""})}},
      true);
}
