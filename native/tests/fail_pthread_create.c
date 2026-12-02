// Offline fault injection only: never linked into the production binary.
#define _GNU_SOURCE
#include <pthread.h>
#include <dlfcn.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <errno.h>
#include <unistd.h>
static atomic_int calls;
int pthread_create(pthread_t *thread,const pthread_attr_t *attr,void *(*start)(void*),void *arg){
 int n=atomic_fetch_add(&calls,1)+1;const char*raw=getenv("UMR_TEST_FAIL_THREAD");
 if(raw&&n==atoi(raw)){static const char marker[]="UMR_TEST_THREAD_FAILURE\n";write(2,marker,sizeof(marker)-1);return EAGAIN;}
 int (*original)(pthread_t*,const pthread_attr_t*,void*(*)(void*),void*)=dlsym(RTLD_NEXT,"pthread_create");
 return original(thread,attr,start,arg);
}
