#ifndef SCIPY_SLU_CONFIG_H
#define SCIPY_SLU_CONFIG_H

#include <stdlib.h>

/*
 * Support routines
 */
void umr_superlu_abort(char *msg);
void *umr_superlu_malloc(size_t size);
void umr_superlu_free(void *ptr);

#define USER_ABORT  umr_superlu_abort
#define USER_MALLOC umr_superlu_malloc
#define USER_FREE   umr_superlu_free

#define SCIPY_FIX 1

/*
 * Fortran configuration
 */
#if defined(NO_APPEND_FORTRAN)
#if defined(UPPERCASE_FORTRAN)
#define UpCase 1
#else
#define NoChange 1
#endif
#else
#if defined(UPPERCASE_FORTRAN)
#error Uppercase and trailing slash in Fortran names not supported
#else
#define Add_ 1
#endif
#endif

#endif
