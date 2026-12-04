// Offline-only fault injector. Never linked into production.
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <new>
#include <cstring>
static std::atomic<bool> armed{false};
static std::atomic<bool> fired{false};
void* operator new(std::size_t n) {
  if (armed.exchange(false)) {
    fired.store(true);
    std::fputs("[FaultProbe] cpp_new_bad_alloc candidate_buffer_growth\n", stderr);
    throw std::bad_alloc();
  }
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
extern "C" int Index_Intersects_id_v(void* index, int64_t n, uint32_t d,
    uint64_t length, uint64_t stride_i, uint64_t stride_j, void* lo,
    void* hi, void* ids, void* counts, int64_t* nr) {
  using Function = int(*)(void*,int64_t,uint32_t,uint64_t,uint64_t,uint64_t,
                           void*,void*,void*,void*,int64_t*);
  static auto real = reinterpret_cast<Function>(dlsym(RTLD_NEXT, "Index_Intersects_id_v"));
  if (!real) { std::fputs("[FaultProbe] missing real symbol\n",stderr); std::abort(); }
  const char* mode = std::getenv("UMR_PROXIMITY_FAULT");
  if (mode && !std::strcmp(mode,"rtree_error") && !fired.exchange(true)) {
    *nr = 0;
    std::fputs("[FaultProbe] rtree_vector_error\n",stderr);
    return 1;
  }
  const int result = real(index,n,d,length,stride_i,stride_j,lo,hi,ids,counts,nr);
  if (mode && !std::strcmp(mode,"bad_alloc") && !fired.load() && result==0 && *nr<n) {
    std::fputs("[FaultProbe] arm_cpp_new candidate_buffer_growth\n",stderr);
    armed.store(true);
  }
  return result;
}
