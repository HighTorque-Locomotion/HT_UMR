#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "umr/process.hpp"
#include "umr/value.hpp"
#include <array>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
extern char **environ;
namespace umr {
std::filesystem::path native_ffmpeg() {
  if (auto configured = std::getenv("IMAGEIO_FFMPEG_EXE");
      configured && *configured)
    return configured;
  auto bundled =
      std::filesystem::path(native_executable()).parent_path() / "ffmpeg";
  if (std::filesystem::is_regular_file(bundled))
    return bundled;
  return "ffmpeg";
}
namespace {
void close_fd(int &fd) {
  if (fd >= 0) {
    ::close(fd);
    fd = -1;
  }
}
int result_code(int status) {
  return WIFEXITED(status)     ? WEXITSTATUS(status)
         : WIFSIGNALED(status) ? -WTERMSIG(status)
                               : -1;
}
void check(int code, const char *what) {
  if (code)
    throw Error("OSError", std::string(what) + ": " + std::strerror(code));
}
} // namespace
ChildProcess::ChildProcess(const std::vector<std::string> &command,
                           const std::map<std::string, std::string> &overrides,
                           const std::filesystem::path &cwd) {
  if (command.empty())
    throw Error("ValueError", "Empty native child command");
  int in[2] = {-1, -1}, out[2] = {-1, -1};
  posix_spawn_file_actions_t actions;
  check(posix_spawn_file_actions_init(&actions), "spawn actions");
  try {
    if (pipe2(in, O_CLOEXEC) || pipe2(out, O_CLOEXEC))
      throw Error("OSError", std::strerror(errno));
    for (int *fd : {&in[0], &in[1], &out[0], &out[1]})
      if (*fd <= STDERR_FILENO) {
        int promoted = fcntl(*fd, F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
        if (promoted < 0)
          throw Error("OSError", std::strerror(errno));
        close_fd(*fd);
        *fd = promoted;
      }
    check(posix_spawn_file_actions_adddup2(&actions, in[0], STDIN_FILENO),
          "spawn stdin");
    check(posix_spawn_file_actions_adddup2(&actions, out[1], STDOUT_FILENO),
          "spawn stdout");
    check(posix_spawn_file_actions_adddup2(&actions, out[1], STDERR_FILENO),
          "spawn stderr");
    for (int fd : {in[0], in[1], out[0], out[1]})
      check(posix_spawn_file_actions_addclose(&actions, fd), "spawn close");
    if (!cwd.empty())
      check(posix_spawn_file_actions_addchdir_np(&actions, cwd.c_str()),
            "spawn cwd");
    std::map<std::string, std::string> environment;
    for (char **p = environ; *p; ++p) {
      std::string s = *p;
      auto split = s.find('=');
      if (split != std::string::npos)
        environment[s.substr(0, split)] = s.substr(split + 1);
    }
    for (auto &[key, value] : overrides)
      environment[key] = value;
    std::vector<std::string> storage;
    for (auto &[key, value] : environment)
      storage.push_back(key + "=" + value);
    std::vector<char *> argv, env;
    for (auto &s : command)
      argv.push_back(const_cast<char *>(s.c_str()));
    argv.push_back(nullptr);
    for (auto &s : storage)
      env.push_back(s.data());
    env.push_back(nullptr);
    check(posix_spawnp(&pid_, argv[0], &actions, nullptr, argv.data(),
                       env.data()),
          "spawn child");
    input_ = in[1];
    in[1] = -1;
    output_ = out[0];
    out[0] = -1;
  } catch (...) {
    for (int *fd : {&in[0], &in[1], &out[0], &out[1]})
      close_fd(*fd);
    posix_spawn_file_actions_destroy(&actions);
    throw;
  }
  for (int *fd : {&in[0], &in[1], &out[0], &out[1]})
    close_fd(*fd);
  posix_spawn_file_actions_destroy(&actions);
}
ChildProcess::~ChildProcess() {
  close_input();
  try {
    for (int i = 0; i < 100 && running(); ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    if (running())
      terminate();
    wait();
  } catch (...) {
  }
  close_fd(output_);
}
void ChildProcess::write_line(const std::string &line) {
  std::string data = line + '\n';
  write_bytes({reinterpret_cast<const std::byte *>(data.data()), data.size()});
}
void ChildProcess::write_bytes(std::span<const std::byte> data) {
  // Block SIGPIPE only in this calling thread; do not mutate the application's
  // signal disposition or turn a dead child into a fatal parent signal.
  sigset_t set, old, pending;
  sigemptyset(&set);
  sigaddset(&set, SIGPIPE);
  pthread_sigmask(SIG_BLOCK, &set, &old);
  sigpending(&pending);
  bool had = sigismember(&pending, SIGPIPE);
  size_t offset = 0;
  int failure = 0;
  while (offset < data.size()) {
    auto n = ::write(input_, data.data() + offset, data.size() - offset);
    if (n < 0) {
      if (errno == EINTR)
        continue;
      failure = errno;
      break;
    }
    offset += n;
  }
  if (failure == EPIPE && !had) {
    timespec zero{};
    sigtimedwait(&set, nullptr, &zero);
  }
  pthread_sigmask(SIG_SETMASK, &old, nullptr);
  if (failure)
    throw Error("BrokenPipeError", std::strerror(failure));
}
bool ChildProcess::read_line(std::string &line) {
  for (;;) {
    auto end = buffered_.find('\n');
    if (end != std::string::npos) {
      line = buffered_.substr(0, end);
      buffered_.erase(0, end + 1);
      return true;
    }
    std::array<char, 8192> data;
    auto n = ::read(output_, data.data(), data.size());
    if (n < 0) {
      if (errno == EINTR)
        continue;
      throw Error("OSError", std::strerror(errno));
    }
    if (!n) {
      if (buffered_.empty())
        return false;
      line = std::move(buffered_);
      buffered_.clear();
      return true;
    }
    buffered_.append(data.data(), n);
  }
}
void ChildProcess::close_input() { close_fd(input_); }
bool ChildProcess::running() {
  if (pid_ < 0)
    return false;
  int status;
  pid_t done;
  do {
    done = waitpid(pid_, &status, WNOHANG);
  } while (done < 0 && errno == EINTR);
  if (done == 0)
    return true;
  if (done < 0)
    throw Error("OSError", std::strerror(errno));
  status_ = result_code(status);
  pid_ = -1;
  return false;
}
int ChildProcess::wait() {
  if (pid_ >= 0) {
    int status;
    pid_t done;
    do {
      done = waitpid(pid_, &status, 0);
    } while (done < 0 && errno == EINTR);
    if (done < 0)
      throw Error("OSError", std::strerror(errno));
    status_ = result_code(status);
    pid_ = -1;
  }
  return status_;
}
void ChildProcess::terminate() {
  if (pid_ >= 0 && kill(pid_, SIGKILL) && errno != ESRCH)
    throw Error("OSError", std::strerror(errno));
}
std::string native_executable() {
  std::vector<char> buf(1024);
  for (;;) {
    auto n = readlink("/proc/self/exe", buf.data(), buf.size());
    if (n < 0)
      throw Error("OSError", std::strerror(errno));
    if (size_t(n) < buf.size())
      return std::string(buf.data(), n);
    buf.resize(buf.size() * 2);
  }
}
} // namespace umr
