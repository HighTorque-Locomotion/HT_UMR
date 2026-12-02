#include "umr/process.hpp"
#include <cassert>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <thread>
#include <unistd.h>
int main(int argc, char **argv) {
  if (argc > 1) {
    std::string mode = argv[1];
    if (mode == "closed-stdio") {
      auto self = umr::native_executable();
      close(0);
      close(1);
      close(2);
      umr::ChildProcess p({self, "echo"});
      p.write_line("closed streams");
      p.close_input();
      std::string line;
      assert(p.read_line(line) && line == "closed streams");
      assert(!p.read_line(line));
      assert(p.wait() == 0);
      return 0;
    }
    if (mode == "echo") {
      std::string line;
      while (std::getline(std::cin, line))
        std::cout << line << std::endl;
      return 0;
    }
    if (mode == "error") {
      std::cerr << "error-tail";
      return 7;
    }
    if (mode == "env") {
      std::cout << getenv("UMR_NATIVE_PROCESS_TEST") << '\n'
                << std::filesystem::current_path().string() << '\n';
      return 0;
    }
    if (mode == "sleep") {
      sleep(60);
      return 0;
    }
  }
  auto self = umr::native_executable();
  std::string line;
  {
    umr::ChildProcess p({self, "echo"});
    p.write_line(std::string(100000, 'x'));
    assert(p.read_line(line) && line == std::string(100000, 'x'));
    p.close_input();
    assert(!p.read_line(line));
    assert(p.wait() == 0);
  }
  {
    umr::ChildProcess p({self, "error"});
    p.close_input();
    assert(p.read_line(line) && line == "error-tail");
    assert(!p.read_line(line));
    assert(p.wait() == 7);
  }
  {
    umr::ChildProcess p(
        {self, "env"},
        {{"UMR_NATIVE_PROCESS_TEST", "literal $(not a shell) `text`"}}, "/tmp");
    p.close_input();
    assert(p.read_line(line) && line == "literal $(not a shell) `text`");
    assert(p.read_line(line) && line == "/tmp");
    assert(p.wait() == 0);
  }
  {
    umr::ChildProcess p({self, "sleep"});
    assert(p.running());
    p.terminate();
    assert(p.wait() == -9);
    bool threw = false;
    try {
      p.write_line("dead");
    } catch (...) {
      threw = true;
    }
    assert(threw);
  }
  bool missing = false;
  try {
    umr::ChildProcess p({"/definitely/missing/umr-native"});
  } catch (...) {
    missing = true;
  }
  assert(missing);
  // An unrelated live child must not retain another child's stdin pipe.
  {
    umr::ChildProcess first({self, "echo"});
    umr::ChildProcess second({self, "sleep"});
    first.close_input();
    assert(!first.read_line(line));
    assert(first.wait() == 0);
    second.terminate();
    second.wait();
  }
  {
    umr::ChildProcess p({self, "closed-stdio"});
    p.close_input();
    assert(!p.read_line(line));
    assert(p.wait() == 0);
  }
  std::cout << "native_process_cases=7 passed\n";
}
