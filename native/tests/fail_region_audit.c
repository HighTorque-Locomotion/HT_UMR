#define _GNU_SOURCE
#include <unistd.h>
#include <sys/uio.h>
#include <dlfcn.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>
static int fail(int fd){char link[64],path[4096];snprintf(link,sizeof(link),"/proc/self/fd/%d",fd);ssize_t n=readlink(link,path,sizeof(path)-1);if(n<0)return 0;path[n]=0;return strstr(path,"region_audit.json")!=NULL;}
ssize_t write(int fd,const void*p,size_t n){if(fail(fd)){errno=ENOSPC;return -1;}ssize_t(*fn)(int,const void*,size_t)=dlsym(RTLD_NEXT,"write");return fn(fd,p,n);}
ssize_t writev(int fd,const struct iovec*p,int n){if(fail(fd)){errno=ENOSPC;return -1;}ssize_t(*fn)(int,const struct iovec*,int)=dlsym(RTLD_NEXT,"writev");return fn(fd,p,n);}
