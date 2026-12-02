#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <dlfcn.h>
#include <errno.h>
size_t fwrite(const void*data,size_t size,size_t count,FILE*file){
 const char*pattern=getenv("UMR_TEST_FAIL_FILE");if(pattern){char link[64],path[4096];snprintf(link,sizeof(link),"/proc/self/fd/%d",fileno(file));ssize_t n=readlink(link,path,sizeof(path)-1);if(n>=0){path[n]=0;if(strstr(path,pattern)){errno=ENOSPC;return 0;}}}
 size_t(*original)(const void*,size_t,size_t,FILE*)=dlsym(RTLD_NEXT,"fwrite");return original(data,size,count,file);
}
