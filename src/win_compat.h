#ifndef SO4_WIN_COMPAT_H
#define SO4_WIN_COMPAT_H

#include "platform_compat.h"

#if defined(_MSC_VER)

#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef HANDLE             pthread_t;
typedef CRITICAL_SECTION   pthread_mutex_t;
typedef CONDITION_VARIABLE pthread_cond_t;
typedef void*              pthread_attr_t;

static __inline int pthread_mutex_init(pthread_mutex_t* m, const void* a) { (void)a; InitializeCriticalSection(m); return 0; }
static __inline int pthread_mutex_lock(pthread_mutex_t* m) { EnterCriticalSection(m); return 0; }
static __inline int pthread_mutex_unlock(pthread_mutex_t* m) { LeaveCriticalSection(m); return 0; }
static __inline int pthread_mutex_destroy(pthread_mutex_t* m) { DeleteCriticalSection(m); return 0; }

static __inline int pthread_cond_init(pthread_cond_t* c, const void* a) { (void)a; InitializeConditionVariable(c); return 0; }
static __inline int pthread_cond_destroy(pthread_cond_t* c) { (void)c; return 0; }
static __inline int pthread_cond_signal(pthread_cond_t* c) { WakeConditionVariable(c); return 0; }
static __inline int pthread_cond_broadcast(pthread_cond_t* c) { WakeAllConditionVariable(c); return 0; }
static __inline int pthread_cond_wait(pthread_cond_t* c, pthread_mutex_t* m) { SleepConditionVariableCS(c, m, INFINITE); return 0; }

#pragma warning(push)
#pragma warning(disable: 4054 4055)
static __inline int pthread_create(pthread_t* t, const pthread_attr_t* a, void* (*fn)(void*), void* arg) {
  (void)a;
  *t = CreateThread(NULL, 0, (LPTHREAD_START_ROUTINE)fn, arg, 0, NULL);
  return (*t == NULL) ? 1 : 0;
}
#pragma warning(pop)

static __inline int pthread_join(pthread_t t, void** ret) {
  (void)ret;
  if (!t) return 1;
  WaitForSingleObject(t, INFINITE);
  CloseHandle(t);
  return 0;
}

#ifndef CLOCK_MONOTONIC
#define CLOCK_MONOTONIC 0
#endif
static __inline int clock_gettime(int clk, struct timespec* ts) {
  (void)clk;
  LARGE_INTEGER freq, cnt;
  QueryPerformanceFrequency(&freq);
  QueryPerformanceCounter(&cnt);
  double secs = (double)cnt.QuadPart / (double)freq.QuadPart;
  ts->tv_sec = (time_t)secs;
  ts->tv_nsec = (long)((secs - (double)ts->tv_sec) * 1e9);
  return 0;
}

/* C11 aligned_alloc is absent from the MSVC UCRT. Route the engine's
   malloc/calloc/aligned_alloc through _aligned_* so that every free()
   in this translation unit pairs with the same allocator family. */
static __inline void* so4_win_malloc(size_t n) { return _aligned_malloc(n ? n : 1, 16); }
static __inline void* so4_win_calloc(size_t c, size_t s) {
  size_t t = c * s;
  void* p = _aligned_malloc(t ? t : 1, 16);
  if (p) memset(p, 0, t);
  return p;
}
static __inline void* so4_win_aligned_alloc(size_t a, size_t n) { return _aligned_malloc(n ? n : 1, a ? a : 16); }
static __inline void  so4_win_free(void* p) { if (p) _aligned_free(p); }

#define malloc         so4_win_malloc
#define calloc         so4_win_calloc
#define aligned_alloc  so4_win_aligned_alloc
#define free           so4_win_free

#else
#include <pthread.h>
#endif

#endif
