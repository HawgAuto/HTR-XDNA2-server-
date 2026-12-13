// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B SSD-Backed PLE Gather + Bounded O(1) Hot-Row LRU Cache for HTR-XDNA NPU Engine.
// Adapted directly from HawgAuto/HTR-vllm htr_runtime/native-source/ple-gather/ple_gather_v25.c
// with Strix Halo APU defaults (NOWAIT_MAX=256, SPIN_ITERS=0, MAX_THREADS=16, default 2 GiB hot LRU).
#ifdef _WIN32
#include "platform_compat.h"
#include "win_compat.h"
#include <windows.h>
#include <io.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <math.h>
#ifndef MADV_HUGEPAGE
#define MADV_HUGEPAGE 0
#endif
#define madvise(addr, len, advice) ((void)(addr), (void)(len), (void)(advice), 0)
#define posix_fadvise(...) 0
#else
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <linux/futex.h>
#include <linux/io_uring.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <unistd.h>
#include <math.h>
#endif
#if defined(__AVX512BW__) && defined(__AVX512F__)
#include <immintrin.h>
#endif

#ifndef RWF_NOWAIT
#define RWF_NOWAIT 0x00000008
#endif

// -----------------------------------------------------------------------------
// Platform file layer.
//
// The gather engine only needs three things from a "file": positional reads,
// duplication (several logical parts may share one physical shard), and close.
// Everything above this layer is single-source and platform independent.
//
// Windows: hold the raw HANDLE. Going through the CRT (_open_osfhandle/_dup)
// loses the FILE_FLAG_OVERLAPPED contract on duplicated descriptors, which made
// ReadFile return 0 bytes at valid offsets (silent short read -> rc=-1).
// POSIX: a plain int fd; pread() is positional and shares nothing mutable.
// -----------------------------------------------------------------------------
#ifdef _WIN32
typedef HANDLE ple_file_t;
#define PLE_FILE_INVALID INVALID_HANDLE_VALUE

static ple_file_t ple_file_open(const char *path) {
  wchar_t wpath[32768];
  int n = MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath,
                              (int)(sizeof(wpath) / sizeof(wpath[0])));
  if (n <= 0) return PLE_FILE_INVALID;
  return CreateFileW(wpath, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
                     OPEN_EXISTING, FILE_FLAG_OVERLAPPED, NULL);
}

static ple_file_t ple_file_dup(ple_file_t f) {
  HANDLE d = INVALID_HANDLE_VALUE;
  if (!DuplicateHandle(GetCurrentProcess(), f, GetCurrentProcess(), &d,
                       0, FALSE, DUPLICATE_SAME_ACCESS))
    return PLE_FILE_INVALID;
  return d;
}

static void ple_file_close(ple_file_t f) {
  if (f != PLE_FILE_INVALID) CloseHandle(f);
}

static int64_t ple_file_pread(ple_file_t f, void *buf, size_t len, int64_t off) {
  if (f == PLE_FILE_INVALID) return -1;

  /* Several gather threads issue concurrent overlapped ReadFile calls on the
     same shard HANDLE. With hEvent == NULL the completion is signalled on the
     file handle itself, so GetOverlappedResult can pick up another thread's
     completion and report 0 bytes at a valid offset. Give every thread its own
     event and reset it before each call. */
  static __declspec(thread) HANDLE t_event = NULL;
  if (!t_event) {
    t_event = CreateEventW(NULL, TRUE, FALSE, NULL);
    if (!t_event) { errno = ENOMEM; return -1; }
  }

  size_t total = 0;
  while (total < len) {
    OVERLAPPED ov;
    memset(&ov, 0, sizeof(ov));
    const int64_t o = off + (int64_t)total;
    ov.Offset = (DWORD)(o & 0xFFFFFFFFu);
    ov.OffsetHigh = (DWORD)((o >> 32) & 0xFFFFFFFFu);
    ov.hEvent = t_event;
    ResetEvent(t_event);
    DWORD got = 0;
    DWORD want = (DWORD)((len - total) > 0xFFFFFFFFu ? 0xFFFFFFFFu : (len - total));
    SetLastError(0);
    BOOL ok = ReadFile(f, (char *)buf + total, want, &got, &ov);
    DWORD e = GetLastError();
    if (!ok && e == ERROR_IO_PENDING) {
      if (!GetOverlappedResult(f, &ov, &got, TRUE)) {
        e = GetLastError();
        if (e != ERROR_HANDLE_EOF) {
          fprintf(stderr, "[ple] OVL-FAIL h=%p off=%lld want=%lu err=%lu\n",
                  (void *)f, (long long)o, (unsigned long)want, (unsigned long)e);
          errno = EIO;
          return -1;
        }
        got = 0;
      }
      ok = TRUE;
    }
    if (!ok) {
      if (e != ERROR_HANDLE_EOF) {
        fprintf(stderr, "[ple] READ-FAIL h=%p off=%lld want=%lu err=%lu\n",
                (void *)f, (long long)o, (unsigned long)want, (unsigned long)e);
        errno = EIO;
        return -1;
      }
      got = 0;
    }
    if (got == 0) {
      /* A real read can never complete with 0 bytes inside the file: reaching
         here means the request was not satisfied, so surface it as an error
         instead of silently turning it into a bogus short read. */
      LARGE_INTEGER sz; sz.QuadPart = -1;
      GetFileSizeEx(f, &sz);
      if (sz.QuadPart > 0 && o < sz.QuadPart) {
        fprintf(stderr, "[ple] ZERO-READ h=%p off=%lld want=%lu filesize=%lld\n",
                (void *)f, (long long)o, (unsigned long)want, (long long)sz.QuadPart);
        errno = EIO;
        return -1;
      }
      return (int64_t)total;
    }
    total += got;
    if (got < want) return (int64_t)total;
  }
  return (int64_t)total;
}
#else
typedef int ple_file_t;
#define PLE_FILE_INVALID (-1)

static ple_file_t ple_file_open(const char *path) {
  int fd = open(path, O_RDONLY | O_CLOEXEC);
  if (fd >= 0) (void)posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
  return fd;
}

static ple_file_t ple_file_dup(ple_file_t f) { return dup(f); }

static void ple_file_close(ple_file_t f) {
  if (f != PLE_FILE_INVALID) close(f);
}

static int64_t ple_file_pread(ple_file_t f, void *buf, size_t len, int64_t off) {
  ssize_t r;
  do {
    r = pread(f, buf, len, (off_t)off);
  } while (r < 0 && errno == EINTR);
  return (int64_t)r;
}
#endif

/* Common positional reader: fills the whole [done, len) range or reports the
   exact position where the file ended early, so a short read can never hide
   behind a bare -1 again. Used by every platform and every gather mode. */
static int read_rest(ple_file_t f, char *dst, int64_t len, int64_t off, int64_t done) {
  while (done < len) {
    int64_t r = ple_file_pread(f, dst + done, (size_t)(len - done), off + done);
    if (r < 0) return errno ? (int)errno : -1;
    if (r == 0) {
      fprintf(stderr,
              "[ple] short read off=%lld want=%lld done=%lld (EOF before row end)\n",
              (long long)(off + done), (long long)len, (long long)done);
      return -1;
    }
    done += r;
  }
  return 0;
}

#define PLE_MAXT 64
#define PLE_RC_NIL UINT32_MAX
#define PLE_RC_PART_MAX 256
#define PLE_RC_STAT_N 18
#define PLE_RC_MAX_BUDGET (64ULL << 30)
#define PLE_DEFAULT_CACHE_BYTES (2ULL << 30)

// -----------------------------------------------------------------------------
// Tunables (Strix Halo APU optimal defaults: zero spin watts, 16-thread cap)
// -----------------------------------------------------------------------------
static int g_nowait_max = -1;
static int g_spin_iters = -1;
static int g_max_threads_cap = -1;
static int g_mode = -1;

static int get_nowait_max(void) {
  int v = g_nowait_max;
  if (v < 0) {
    const char *e = getenv("PLE_GATHER_NOWAIT_MAX");
    v = (e && *e) ? atoi(e) : 256;
    if (v < 0) v = 0;
    g_nowait_max = v;
  }
  return v;
}

static int get_spin_iters(void) {
  int v = g_spin_iters;
  if (v < 0) {
    const char *e = getenv("PLE_GATHER_SPIN_ITERS");
    v = (e && *e) ? atoi(e) : 0;
    if (v < 0) v = 0;
    g_spin_iters = v;
  }
  return v;
}

static int get_max_threads_cap(void) {
  int v = g_max_threads_cap;
  if (v < 0) {
    const char *e = getenv("PLE_GATHER_MAX_THREADS");
    v = (e && *e) ? atoi(e) : 16;
    if (v < 1) v = 1;
    if (v > PLE_MAXT) v = PLE_MAXT;
    g_max_threads_cap = v;
  }
  return v;
}

// -----------------------------------------------------------------------------
// Persistent Worker Pool (futex-based, zero idle CPU burn)
// -----------------------------------------------------------------------------
typedef struct { int64_t id; int64_t pos; } idpos_t;

typedef struct {
  int kind; // 0 = cold pread, 1 = parallel scatter memcpy
  int do_willneed; // Wave 68: parallel batched POSIX_FADV_WILLNEED per worker (16 NVMe queues!)
  const ple_file_t *fds;
  const int64_t *offs, *lens, *outs;
  char *out;
  const int32_t *items;
  const int64_t *done0;
  int64_t n;
  const idpos_t *sc_ip;
  const int64_t *sc_uidx;
  const char *sc_ubuf;
  int64_t sc_rb;
  const uint16_t *sc_fp8g_lut;
  const uint16_t *sc_lm4_lut;
  // kind == 2: direct UMA-resident mmap gather (zero io_uring, zero LRU!)
  const int64_t *uma_ids;
  const uint8_t * const *uma_pmap;
  int64_t uma_stride;
  int uma_nparts;
  int64_t uma_total_rows;
} job_t;

typedef struct {
  _Atomic uint32_t gen;
  char pad[60];
} slot_t;

static job_t g_job;
static slot_t g_slot[PLE_MAXT];
static _Atomic int32_t g_left;
static _Atomic int32_t g_err;
static pthread_t g_th[PLE_MAXT];
static uint32_t g_seen0[PLE_MAXT];
static int g_pool = 0;
static int g_nparts = 1;
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static _Atomic uint64_t g_io_stat[4]; // [0]=calls, [1]=total_runs, [2]=cold_runs, [3]=pool_dispatches

#ifdef _WIN32
static CRITICAL_SECTION g_futex_mu;
static CONDITION_VARIABLE g_futex_cv;
BOOL WINAPI DllMain(HINSTANCE hInst, DWORD dwReason, LPVOID lpReserved) {
  (void)hInst; (void)lpReserved;
  if (dwReason == DLL_PROCESS_ATTACH) {
    InitializeCriticalSection(&g_futex_mu);
    InitializeConditionVariable(&g_futex_cv);
    InitializeCriticalSection(&g_mu);
  }
  return TRUE;
}
#endif

static char *g_scratch = NULL;
static size_t g_scratch_cap = 0;
static idpos_t *g_ip_buf = NULL;
static size_t g_ip_cap = 0;
static int64_t *g_uidx_buf = NULL;
static size_t g_uidx_cap = 0;
static int32_t *g_cold_items = NULL;
static int64_t *g_cold_done0 = NULL;
static size_t g_cold_cap = 0;

static char *ensure_scratch(size_t need) {
  if (need <= g_scratch_cap) return g_scratch;
  size_t cap = g_scratch_cap ? g_scratch_cap * 2 : (4ULL << 20);
  while (cap < need) cap *= 2;
  char *p = (char *)realloc(g_scratch, cap);
  if (!p) return NULL;
  g_scratch = p;
  g_scratch_cap = cap;
  return g_scratch;
}

static int ensure_ip_uidx(size_t n) {
  if (n > g_ip_cap) {
    size_t cap = g_ip_cap ? g_ip_cap * 2 : 1024;
    while (cap < n) cap *= 2;
    idpos_t *p = (idpos_t *)realloc(g_ip_buf, cap * sizeof(idpos_t));
    if (!p) return ENOMEM;
    g_ip_buf = p; g_ip_cap = cap;
  }
  if (n > g_uidx_cap) {
    size_t cap = g_uidx_cap ? g_uidx_cap * 2 : 1024;
    while (cap < n) cap *= 2;
    int64_t *p = (int64_t *)realloc(g_uidx_buf, cap * sizeof(int64_t));
    if (!p) return ENOMEM;
    g_uidx_buf = p; g_uidx_cap = cap;
  }
  return 0;
}

static int ensure_cold(size_t n) {
  if (n <= g_cold_cap) return 0;
  size_t cap = g_cold_cap ? g_cold_cap * 2 : 1024;
  while (cap < n) cap *= 2;
  int32_t *pi = (int32_t *)realloc(g_cold_items, cap * sizeof(int32_t));
  if (!pi) return ENOMEM;
  g_cold_items = pi;
  int64_t *pd = (int64_t *)realloc(g_cold_done0, cap * sizeof(int64_t));
  if (!pd) return ENOMEM;
  g_cold_done0 = pd;
  g_cold_cap = cap;
  return 0;
}

#ifdef _WIN32
static long fwait(_Atomic uint32_t *addr, uint32_t val) {
  EnterCriticalSection(&g_futex_mu);
  while (atomic_load_explicit(addr, memory_order_acquire) == val)
    SleepConditionVariableCS(&g_futex_cv, &g_futex_mu, INFINITE);
  LeaveCriticalSection(&g_futex_mu);
  return 0;
}

static long fwake(_Atomic uint32_t *addr, int n) {
  (void)addr; (void)n;
  EnterCriticalSection(&g_futex_mu);
  WakeAllConditionVariable(&g_futex_cv);
  LeaveCriticalSection(&g_futex_mu);
  return 0;
}
#else
static long fwait(_Atomic uint32_t *addr, uint32_t val) {
  return syscall(SYS_futex, (uint32_t *)addr, FUTEX_WAIT_PRIVATE, val, NULL, NULL, 0);
}

static long fwake(_Atomic uint32_t *addr, int n) {
  return syscall(SYS_futex, (uint32_t *)addr, FUTEX_WAKE_PRIVATE, n, NULL, NULL, 0);
}
#endif



static inline void ple_dequant_fp8g_row_bf16(char *dst_bf16, const char *src_u8, const uint16_t lut[256]) {
  uint16_t *d = (uint16_t *)dst_bf16;
  const uint8_t *s = (const uint8_t *)src_u8;
  for (int j = 0; j < 128; ++j) {
    d[j] = lut[s[j]];
  }
}

// 4-bit Empirical Lloyd-Max (LM4) dequant: 64 B (1 cacheline) -> 128 BF16 (256 B).
// Split-32 nibble layout (zero lane shuffles on AVX-512BW):
//   src[ 0..31] low nibble -> elem[ 0..31], high nibble -> elem[32..63]
//   src[32..63] low nibble -> elem[64..95], high nibble -> elem[96..127]
static inline void ple_dequant_lm4_row_bf16(char *dst_bf16, const char *src_u8, const uint16_t lut16[16]) {
#if defined(__AVX512BW__) && defined(__AVX512F__)
  const __m512i lut_z = _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)lut16));
  const __m512i mask0f = _mm512_set1_epi16(0x000F);
  const __m512i w0 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(src_u8 + 0)));
  const __m512i w1 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(src_u8 + 32)));
  _mm512_storeu_si512((__m512i *)(dst_bf16 +   0), _mm512_permutexvar_epi16(_mm512_and_si512(w0, mask0f), lut_z));
  _mm512_storeu_si512((__m512i *)(dst_bf16 +  64), _mm512_permutexvar_epi16(_mm512_srli_epi16(w0, 4), lut_z));
  _mm512_storeu_si512((__m512i *)(dst_bf16 + 128), _mm512_permutexvar_epi16(_mm512_and_si512(w1, mask0f), lut_z));
  _mm512_storeu_si512((__m512i *)(dst_bf16 + 192), _mm512_permutexvar_epi16(_mm512_srli_epi16(w1, 4), lut_z));
#else
  uint16_t *d = (uint16_t *)dst_bf16;
  const uint8_t *s = (const uint8_t *)src_u8;
  for (int j = 0; j < 32; ++j) {
    uint8_t b0 = s[j];
    d[j]      = lut16[b0 & 0x0Fu];
    d[j + 32] = lut16[b0 >> 4];
    uint8_t b1 = s[j + 32];
    d[j + 64] = lut16[b1 & 0x0Fu];
    d[j + 96] = lut16[b1 >> 4];
  }
#endif
}

static uint16_t ple_f32_to_bf16_rne(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
  uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return (uint16_t)(u >> 16);
}

static void run_part(int part) {
  const int64_t b = g_job.n * part / g_nparts;
  const int64_t e = g_job.n * (part + 1) / g_nparts;
  if (g_job.kind == 0) {
    if (g_job.do_willneed) {
      for (int64_t k0 = b; k0 < e; k0 += 12) {
        int64_t k1 = k0 + 12; if (k1 > e) k1 = e;
        for (int64_t k = k0; k < k1; k++) {
          const int32_t i = g_job.items[k];
          posix_fadvise(g_job.fds[i], (off_t)(g_job.offs[i] + g_job.done0[k]),
                        (off_t)(g_job.lens[i] - g_job.done0[k]), POSIX_FADV_WILLNEED);
        }
        for (int64_t k = k0; k < k1; k++) {
          const int32_t i = g_job.items[k];
          const int r = read_rest(g_job.fds[i], g_job.out + g_job.outs[i],
                                  g_job.lens[i], g_job.offs[i], g_job.done0[k]);
          if (r) atomic_store_explicit(&g_err, r, memory_order_relaxed);
        }
      }
    } else {
      for (int64_t k = b; k < e; k++) {
        const int32_t i = g_job.items[k];
        const int r = read_rest(g_job.fds[i], g_job.out + g_job.outs[i],
                                g_job.lens[i], g_job.offs[i], g_job.done0[k]);
        if (r) atomic_store_explicit(&g_err, r, memory_order_relaxed);
      }
    }
  } else if (g_job.kind == 2) {
    const int64_t *ids = g_job.uma_ids;
    const uint8_t * const *pmap = g_job.uma_pmap;
    const int64_t stride = g_job.uma_stride;
    const int64_t rb = g_job.sc_rb;
    const int64_t total_rows = g_job.uma_total_rows;
    const int nparts = g_job.uma_nparts;
    const uint16_t *lut = g_job.sc_fp8g_lut;
    const uint16_t *lm4 = g_job.sc_lm4_lut;
    const int64_t out_rb = (lut || lm4) ? 256 : rb;
    for (int64_t i = b; i < e; i++) {
      if (i + 4 < e) {
        int64_t pid = ids[i + 4];
        if (pid >= 0 && pid < total_rows) {
          int pp = (int)(pid / stride);
          if (pp < nparts) {
            const uint8_t *psrc = pmap[pp] + (pid - (int64_t)pp * stride) * rb;
            __builtin_prefetch(psrc, 0, 0);
            if (rb > 64) __builtin_prefetch(psrc + 64, 0, 0);
          }
        }
      }
      int64_t id = ids[i];
      if (id < 0 || id >= total_rows) {
        memset(g_job.out + i * out_rb, 0, (size_t)out_rb);
        continue;
      }
      int pt = (int)(id / stride);
      if (pt >= nparts) {
        memset(g_job.out + i * out_rb, 0, (size_t)out_rb);
        continue;
      }
      const uint8_t *src = pmap[pt] + (id - (int64_t)pt * stride) * rb;
      if (lm4) {
        ple_dequant_lm4_row_bf16(g_job.out + i * 256, (const char *)src, lm4);
      } else if (lut) {
        ple_dequant_fp8g_row_bf16(g_job.out + i * 256, (const char *)src, lut);
      } else {
        memcpy(g_job.out + i * rb, src, (size_t)rb);
      }
    }
  } else {
    const int64_t rb = g_job.sc_rb;
    const uint16_t *lut = g_job.sc_fp8g_lut;
    const uint16_t *lm4 = g_job.sc_lm4_lut;
    if (lm4) {
      for (int64_t i = b; i < e; i++) {
        int64_t ui = g_job.sc_uidx[i];
        if (ui >= 0) ple_dequant_lm4_row_bf16(g_job.out + g_job.sc_ip[i].pos * 256, g_job.sc_ubuf + ui * 64, lm4);
      }
    } else if (lut) {
      for (int64_t i = b; i < e; i++) {
        int64_t ui = g_job.sc_uidx[i];
        if (ui >= 0) ple_dequant_fp8g_row_bf16(g_job.out + g_job.sc_ip[i].pos * 256, g_job.sc_ubuf + ui * 128, lut);
      }
    } else {
      for (int64_t i = b; i < e; i++) {
        int64_t ui = g_job.sc_uidx[i];
        if (ui >= 0) memcpy(g_job.out + g_job.sc_ip[i].pos * rb, g_job.sc_ubuf + ui * rb, (size_t)rb);
      }
    }
  }
}

static void *worker(void *arg) {
  const int id = (int)(intptr_t)arg;
  slot_t *s = &g_slot[id];
  uint32_t seen = g_seen0[id];
  for (;;) {
    uint32_t g;
    int spins = 0;
    while ((g = atomic_load_explicit(&s->gen, memory_order_acquire)) == seen) {
      if (spins < get_spin_iters()) { ++spins; __builtin_ia32_pause(); continue; }
      fwait(&s->gen, seen);
    }
    seen = g;
    run_part(id + 1);
    if (atomic_fetch_sub_explicit(&g_left, 1, memory_order_acq_rel) == 1)
      fwake((_Atomic uint32_t *)&g_left, 1);
  }
  return NULL;
}

static void ensure_pool(int want) {
  if (want > PLE_MAXT) want = PLE_MAXT;
  while (g_pool < want) {
    g_seen0[g_pool] = atomic_load_explicit(&g_slot[g_pool].gen, memory_order_acquire);
    if (pthread_create(&g_th[g_pool], NULL, worker, (void *)(intptr_t)g_pool) != 0) break;
    pthread_detach(g_th[g_pool]);
    ++g_pool;
  }
}

static void dispatch_pool(int k) {
  if (k > PLE_MAXT) k = PLE_MAXT;
  if (k > 0) ensure_pool(k);
  if (k > g_pool) k = g_pool;
  g_nparts = k + 1;
  atomic_store_explicit(&g_err, 0, memory_order_relaxed);
  atomic_store_explicit(&g_left, k, memory_order_release);
  if (k > 0) {
    atomic_fetch_add_explicit(&g_io_stat[3], 1, memory_order_relaxed);
    for (int t = 0; t < k; t++) {
      atomic_fetch_add_explicit(&g_slot[t].gen, 1, memory_order_release);
      fwake(&g_slot[t].gen, 1);
    }
  }
  run_part(0);
  int spins = 0;
  int32_t left;
  while ((left = atomic_load_explicit(&g_left, memory_order_acquire)) != 0) {
    if (spins < get_spin_iters()) { ++spins; __builtin_ia32_pause(); continue; }
    fwait((_Atomic uint32_t *)&g_left, (uint32_t)left);
  }
}

#ifndef _WIN32
// Wave 72C: Persistent 1-thread io_uring (QD=256) for cold PLE batches (nc >= 32)!
// Zero extra worker threads -> zero CPU contention with 16 OMP cores during Wave 69A async PLE!
#define PLE_URING_QD 256
typedef struct {
  int init;
  int fd;
  void *sq_ptr, *cq_ptr;
  size_t sring_sz, cring_sz;
  struct io_uring_sqe *sqes;
  size_t sqes_sz;
  unsigned *sq_head, *sq_tail, *sq_mask, *sq_arr;
  unsigned *cq_head, *cq_tail, *cq_mask;
  struct io_uring_cqe *cqes;
} ple_uring_t;
static ple_uring_t g_uring = {0, -1, NULL, NULL, 0, 0, NULL, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL};

static int ple_uring_ensure(void) {
  if (g_uring.init) return (g_uring.fd >= 0) ? 0 : -1;
  g_uring.init = 1;
  struct io_uring_params p;
  memset(&p, 0, sizeof(p));
  int fd = (int)syscall(__NR_io_uring_setup, (unsigned)(PLE_URING_QD * 2), &p);
  if (fd < 0) return -1;
  size_t sring_sz = p.sq_off.array + p.sq_entries * sizeof(unsigned);
  size_t cring_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
  if (p.features & IORING_FEAT_SINGLE_MMAP) {
    if (cring_sz > sring_sz) sring_sz = cring_sz;
    cring_sz = sring_sz;
  }
  void *sq_ptr = mmap(0, sring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
  if (sq_ptr == MAP_FAILED) { close(fd); return -1; }
  void *cq_ptr = (p.features & IORING_FEAT_SINGLE_MMAP) ? sq_ptr
                 : mmap(0, cring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
  if (cq_ptr == MAP_FAILED) { munmap(sq_ptr, sring_sz); close(fd); return -1; }
  size_t sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
  struct io_uring_sqe *sqes = (struct io_uring_sqe *)mmap(0, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
  if (sqes == MAP_FAILED) { if (cq_ptr != sq_ptr) munmap(cq_ptr, cring_sz); munmap(sq_ptr, sring_sz); close(fd); return -1; }
  g_uring.fd = fd; g_uring.sq_ptr = sq_ptr; g_uring.cq_ptr = cq_ptr;
  g_uring.sring_sz = sring_sz; g_uring.cring_sz = cring_sz;
  g_uring.sqes = sqes; g_uring.sqes_sz = sqes_sz;
  g_uring.sq_head = (unsigned *)((char *)sq_ptr + p.sq_off.head);
  g_uring.sq_tail = (unsigned *)((char *)sq_ptr + p.sq_off.tail);
  g_uring.sq_mask = (unsigned *)((char *)sq_ptr + p.sq_off.ring_mask);
  g_uring.sq_arr  = (unsigned *)((char *)sq_ptr + p.sq_off.array);
  g_uring.cq_head = (unsigned *)((char *)cq_ptr + p.cq_off.head);
  g_uring.cq_tail = (unsigned *)((char *)cq_ptr + p.cq_off.tail);
  g_uring.cq_mask = (unsigned *)((char *)cq_ptr + p.cq_off.ring_mask);
  g_uring.cqes    = (struct io_uring_cqe *)((char *)cq_ptr + p.cq_off.cqes);
  return 0;
}

static int ple_uring_read_cold(
    const ple_file_t *fds, const int64_t *offs, const int64_t *lens, const int64_t *outs,
    char *out, const int32_t *items, const int64_t *done0, int64_t nc
) {
  if (ple_uring_ensure() != 0) return -1;
  int64_t next_sub = 0, done = 0;
  int inflight = 0, err = 0;
  unsigned tail = *g_uring.sq_tail, mask = *g_uring.sq_mask;
  unsigned cmask = *g_uring.cq_mask;
  while (done < nc) {
    unsigned sub_this = 0;
    while (next_sub < nc && inflight < PLE_URING_QD) {
      int32_t i = items[next_sub];
      int64_t d0 = done0[next_sub];
      unsigned idx = tail & mask;
      struct io_uring_sqe *sqe = &g_uring.sqes[idx];
      memset(sqe, 0, sizeof(*sqe));
      sqe->opcode = IORING_OP_READ;
      sqe->fd = fds[i];
      sqe->off = (uint64_t)(offs[i] + d0);
      sqe->addr = (uint64_t)(uintptr_t)(out + outs[i] + d0);
      sqe->len = (uint32_t)(lens[i] - d0);
      sqe->user_data = (uint64_t)next_sub;
      g_uring.sq_arr[idx] = idx;
      tail++; next_sub++; inflight++; sub_this++;
    }
    if (sub_this > 0) __atomic_store_n(g_uring.sq_tail, tail, __ATOMIC_RELEASE);
    unsigned min_c = (next_sub < nc) ? 16u : (unsigned)inflight;
    if ((int)min_c > inflight) min_c = (unsigned)inflight;
    int r = (int)syscall(__NR_io_uring_enter, g_uring.fd, sub_this, min_c, IORING_ENTER_GETEVENTS, NULL, 0);
    if (r < 0 && errno != EINTR) { err = errno; break; }
    unsigned ch = *g_uring.cq_head;
    unsigned ct = __atomic_load_n(g_uring.cq_tail, __ATOMIC_ACQUIRE);
    while (ch != ct) {
      struct io_uring_cqe *cqe = &g_uring.cqes[ch & cmask];
      int64_t k = (int64_t)cqe->user_data;
      int32_t i = items[k];
      int64_t d0 = done0[k];
      int64_t want = lens[i] - d0;
      if (cqe->res < 0) {
        if (!err) err = -cqe->res;
      } else if (cqe->res < want) {
        int rr = read_rest(fds[i], out + outs[i], lens[i], offs[i], d0 + cqe->res);
        if (rr && !err) err = rr;
      }
      inflight--; done++; ch++;
    }
    __atomic_store_n(g_uring.cq_head, ch, __ATOMIC_RELEASE);
  }
  return err;
}
#endif

static int ple_gather_locked(const ple_file_t *fds, const int64_t *offs, const int64_t *lens,
                             const int64_t *outs, char *out, int64_t n, int nthreads) {
  int cap = get_max_threads_cap();
  if (nthreads > cap) nthreads = cap;
  atomic_fetch_add_explicit(&g_io_stat[0], 1, memory_order_relaxed);
  atomic_fetch_add_explicit(&g_io_stat[1], (uint64_t)n, memory_order_relaxed);
  int32_t stack_items[256];
  int64_t stack_done[256];
  int32_t *items = stack_items;
  int64_t *done0 = stack_done;
  if (n > 256) {
    int er = ensure_cold((size_t)n);
    if (er) return er;
    items = g_cold_items;
    done0 = g_cold_done0;
  }
  #ifdef _WIN32
  // Windows: no io_uring/NOWAIT. Read every miss directly through the worker
  // pool (parallel blocking positional reads via ReadFile/OVERLAPPED).
  int64_t nc = 0;
  int err = 0;
  for (int64_t i = 0; i < n; i++) { items[nc] = (int32_t)i; done0[nc] = 0; ++nc; }
  if (nc) {
    atomic_fetch_add_explicit(&g_io_stat[2], (uint64_t)nc, memory_order_relaxed);
    int k = nthreads - 1;
    if (k > nc - 1) k = (int)(nc - 1);
    g_job.kind = 0;
    g_job.do_willneed = 0;
    g_job.fds = fds; g_job.offs = offs; g_job.lens = lens; g_job.outs = outs; g_job.out = out;
    g_job.items = items; g_job.done0 = done0; g_job.n = nc;
    dispatch_pool(k);
    err = atomic_load_explicit(&g_err, memory_order_relaxed);
  }
  return err;
#else
  int64_t nc = 0;
  int err = 0;
  const int big = (n > get_nowait_max()) && (g_mode < 0);
  for (int64_t i = 0; i < n && !err; i++) {
    int64_t done = 0;
    while (!big && done < lens[i]) {
      struct iovec v = {out + outs[i] + done, (size_t)(lens[i] - done)};
      ssize_t r = preadv2(fds[i], &v, 1, (off_t)(offs[i] + done), RWF_NOWAIT);
      if (r < 0 && errno == EINTR) continue;
      if (r > 0) { done += r; continue; }
      if (r < 0 && errno != EAGAIN && errno != EOPNOTSUPP && errno != ENOSYS) { err = errno; }
      break;
    }
    if (!err && done < lens[i]) { items[nc] = (int32_t)i; done0[nc] = done; ++nc; }
  }
  if (!err && nc) {
    atomic_fetch_add_explicit(&g_io_stat[2], (uint64_t)nc, memory_order_relaxed);
    int mode = g_mode;
    if (mode < 0) {
      const char *e = getenv("PLE_GATHER_V2_MODE");
      mode = (e && *e) ? atoi(e) : -2;
    }
    if (mode == -2) mode = (nc >= 1) ? 4 : (big ? 3 : 1);
    if (mode == 4) {
      int ur = ple_uring_read_cold(fds, offs, lens, outs, out, items, done0, nc);
      if (ur >= 0) return ur;
      mode = big ? 3 : 1; // clean fallback if io_uring unavailable
    }
    if (mode == 1 || mode == 2) {
      for (int64_t c = 0; c < nc; c++) {
        const int32_t i = items[c];
        posix_fadvise(fds[i], (off_t)(offs[i] + done0[c]),
                      (off_t)(lens[i] - done0[c]), POSIX_FADV_WILLNEED);
      }
    }
    if (mode == 1) {
      for (int64_t c = 0; c < nc && !err; c++) {
        const int32_t i = items[c];
        err = read_rest(fds[i], out + outs[i], lens[i], offs[i], done0[c]);
      }
      return err;
    }
    int k = nthreads - 1;
    if (k > nc - 1) k = (int)(nc - 1);
    g_job.kind = 0;
    g_job.do_willneed = (mode == 3) ? 1 : 0;
    g_job.fds = fds; g_job.offs = offs; g_job.lens = lens; g_job.outs = outs; g_job.out = out;
    g_job.items = items; g_job.done0 = done0; g_job.n = nc;
    dispatch_pool(k);
    err = atomic_load_explicit(&g_err, memory_order_relaxed);
  }
  return err;
#endif
}

static int cmp_idpos(const void *a, const void *b) {
  const idpos_t *x = (const idpos_t *)a, *y = (const idpos_t *)b;
  if (x->id != y->id) return x->id < y->id ? -1 : 1;
  return x->pos < y->pos ? -1 : (x->pos > y->pos ? 1 : 0);
}

// -----------------------------------------------------------------------------
// Bounded O(1) Hot-Row LRU Cache Context (per-instance, clean lifecycle!)
// -----------------------------------------------------------------------------
typedef struct {
  int64_t id;
  uint32_t hash_next;
  uint32_t prev;
  uint32_t next;
  uint32_t hits; /* Q4.3b BraidKV: occupies existing 4B struct-tail padding (sizeof==24B unchanged) */
} ple_rc_entry_t;

typedef struct qwen4_ple_ssd {
  ple_file_t pfd[PLE_RC_PART_MAX];
  int64_t pbase[PLE_RC_PART_MAX];
  int64_t prows[PLE_RC_PART_MAX];
  int nparts;
  int64_t shard_stride;
  int64_t row_bytes;
  int64_t total_rows;

  // Bounded O(1) Hot-Row LRU Cache
  uint64_t stats[PLE_RC_STAT_N];
  // stats[0]=budget_bytes, [1]=cap_rows, [2]=used_rows, [3]=arena_bytes,
  // [4]=calls, [5]=lookups, [6]=hits, [7]=misses, [8]=evictions,
  // [9]=disk_runs, [10]=disk_bytes, [11]=unique_total
  void *arena;
  size_t arena_bytes;
  ple_rc_entry_t *entries;
  uint32_t *buckets;
  char *data;
  uint32_t cap;
  uint32_t nb;
  uint32_t used;
  uint32_t head;
  uint32_t tail;
  int use_rc;

  // Global-scaled FP8G E4M3FN decode LUT (row_bytes == 128 -> 256 B BF16 out)
  int is_fp8g;
  float fp8g_scale;
  uint16_t fp8g_bf16_lut[256];

  // 4-bit Empirical Lloyd-Max (LM4) decode LUT (row_bytes == 64 -> 256 B BF16 out)
  int is_lm4;
  uint16_t lm4_bf16_lut[16] __attribute__((aligned(32)));

  // UMA-resident read-only file mmap (HTR_PLE_UMA=1: zero SSD I/O, zero 2 GiB LRU anon RAM!)
  int uma_active;
  void *uma_maps[PLE_RC_PART_MAX];
  size_t uma_map_lens[PLE_RC_PART_MAX];
  int uma_n_maps;
  const uint8_t *pmap[PLE_RC_PART_MAX];
#ifndef _WIN32
  pthread_t uma_warm_thr;
  int uma_warm_started;
  _Atomic int uma_warm_stop;
#endif

  // Reusable ngram id scratch buffer
  int64_t *id_scratch;
  size_t id_scratch_cap;
} qwen4_ple_ssd_t;

static inline uint64_t rc_hash64(uint64_t x) {
  x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27; x *= 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

static inline uint32_t rc_bucket(const qwen4_ple_ssd_t *c, int64_t id) {
  return (uint32_t)rc_hash64((uint64_t)id) & (c->nb - 1u);
}

static void rc_unlink(qwen4_ple_ssd_t *c, uint32_t s) {
  uint32_t p = c->entries[s].prev, n = c->entries[s].next;
  if (p != PLE_RC_NIL) c->entries[p].next = n; else c->head = n;
  if (n != PLE_RC_NIL) c->entries[n].prev = p; else c->tail = p;
  c->entries[s].prev = c->entries[s].next = PLE_RC_NIL;
}

static void rc_push_head(qwen4_ple_ssd_t *c, uint32_t s) {
  c->entries[s].prev = PLE_RC_NIL;
  c->entries[s].next = c->head;
  if (c->head != PLE_RC_NIL) c->entries[c->head].prev = s; else c->tail = s;
  c->head = s;
}

static uint32_t rc_lookup(qwen4_ple_ssd_t *c, int64_t id) {
  uint32_t b = rc_bucket(c, id);
  for (uint32_t s = c->buckets[b]; s != PLE_RC_NIL; s = c->entries[s].hash_next) {
    if (c->entries[s].id == id) {
      if (c->entries[s].hits < 65535u) c->entries[s].hits++;
      if (s != c->head) { rc_unlink(c, s); rc_push_head(c, s); }
      return s;
    }
  }
  return PLE_RC_NIL;
}

static void rc_insert(qwen4_ple_ssd_t *c, int64_t id, const char *row) {
  if (!c->use_rc || c->cap == 0) return;
  uint32_t existing = rc_lookup(c, id);
  if (existing != PLE_RC_NIL) return;
  uint32_t s;
  if (c->used < c->cap) {
    s = c->used++;
    c->stats[2] = c->used;
  } else {
    /* Q4.3b BraidKV 4-slot tail marginal-stall/frequency-aware eviction (aged LFU-LRU). */
    uint32_t best = c->tail;
    uint32_t best_h = c->entries[best].hits;
    if (best_h > 1u) {
      uint32_t cur = c->entries[best].prev;
      for (int step = 0; step < 3 && cur != PLE_RC_NIL; ++step) {
        uint32_t h = c->entries[cur].hits;
        if (h < best_h) {
          best = cur;
          best_h = h;
          if (best_h <= 1u) break;
        }
        cur = c->entries[cur].prev;
      }
      /* Age skipped hot tail entries so historically-hot-now-cold rows eventually decay. */
      uint32_t age = c->tail;
      for (int step = 0; step < 4 && age != PLE_RC_NIL; ++step) {
        if (age != best && c->entries[age].hits > 1u) {
          c->entries[age].hits >>= 1;
        }
        age = c->entries[age].prev;
      }
    }
    s = best;
    rc_unlink(c, s);
    uint32_t ob = rc_bucket(c, c->entries[s].id);
    uint32_t *pp = &c->buckets[ob];
    while (*pp != PLE_RC_NIL) {
      if (*pp == s) { *pp = c->entries[s].hash_next; break; }
      pp = &c->entries[*pp].hash_next;
    }
    c->stats[8]++;
  }
  c->entries[s].id = id;
  c->entries[s].hits = 1u;
  uint32_t b = rc_bucket(c, id);
  c->entries[s].hash_next = c->buckets[b];
  c->buckets[b] = s;
  memcpy(c->data + (size_t)s * (size_t)c->row_bytes, row, (size_t)c->row_bytes);
  rc_push_head(c, s);
}

static int rc_alloc_arena(qwen4_ple_ssd_t *c, uint64_t budget) {
  if (c->arena) {
#ifdef _WIN32
    VirtualFree(c->arena, 0, MEM_RELEASE);
#else
    munmap(c->arena, c->arena_bytes);
#endif
    c->arena = NULL;
  }
  c->arena_bytes = 0; c->entries = NULL; c->buckets = NULL; c->data = NULL;
  c->cap = 0; c->nb = 0; c->used = 0; c->head = PLE_RC_NIL; c->tail = PLE_RC_NIL;
  c->use_rc = 0;
  memset(c->stats, 0, sizeof(c->stats));
  c->stats[0] = budget;
  if (budget == 0) return 0;
  if (budget > PLE_RC_MAX_BUDGET) budget = PLE_RC_MAX_BUDGET;

  // Pick maximum cap such that entries + buckets + data <= budget
  uint64_t per_row = (uint64_t)c->row_bytes + sizeof(ple_rc_entry_t) + 8ULL; // ~2x load factor buckets
  uint64_t cap = budget / per_row;
  if (cap > (uint64_t)c->total_rows) cap = (uint64_t)c->total_rows;
  if (cap > 64000000ULL) cap = 64000000ULL;
  if (cap < 64) return 0;

  uint64_t nb = 128;
  while (nb < cap * 2 && nb < (1ULL << 27)) nb <<= 1;

  // Shrink cap if exact layout slightly exceeds budget
  for (;;) {
    size_t b_ent = (size_t)cap * sizeof(ple_rc_entry_t);
    size_t b_bkt = (size_t)nb * sizeof(uint32_t);
    size_t off_bkt = (b_ent + (size_t)63) & ~(size_t)63;
    size_t off_dat = (off_bkt + b_bkt + (size_t)63) & ~(size_t)63;
    size_t tot = ((off_dat + (size_t)cap * (size_t)c->row_bytes) + (size_t)4095) & ~(size_t)4095;
    if (tot <= budget || cap <= 64) {
#ifdef _WIN32
      void *a = VirtualAlloc(NULL, tot, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
      if (!a) return ENOMEM;
#else
      void *a = mmap(NULL, tot, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (a == MAP_FAILED) return ENOMEM;
      madvise(a, tot, MADV_HUGEPAGE);
#endif
      c->arena = a;
      c->arena_bytes = tot;
      c->entries = (ple_rc_entry_t *)a;
      c->buckets = (uint32_t *)((char *)a + off_bkt);
      c->data    = (char *)a + off_dat;
      memset(c->buckets, 0xFF, b_bkt); // PLE_RC_NIL
      c->cap = (uint32_t)cap;
      c->nb  = (uint32_t)nb;
      c->used = 0;
      c->head = PLE_RC_NIL;
      c->tail = PLE_RC_NIL;
      c->use_rc = 1;
      c->stats[1] = cap;
      c->stats[3] = tot;
      return 0;
    }
    cap = (cap * 95) / 100;
  }
}

// -----------------------------------------------------------------------------
// Public C API
// -----------------------------------------------------------------------------

#ifndef _WIN32
static uint64_t ple_linux_mem_available_bytes(void) {
  FILE *f = fopen("/proc/meminfo", "r");
  if (!f) return 0;
  char line[256];
  uint64_t kb = 0;
  while (fgets(line, sizeof(line), f)) {
    if (strncmp(line, "MemAvailable:", 13) == 0) {
      unsigned long long v = 0;
      if (sscanf(line + 13, "%llu", &v) == 1) kb = (uint64_t)v;
      break;
    }
  }
  fclose(f);
  return kb * 1024ULL;
}

static void *ple_uma_warm_fn(void *arg) {
  qwen4_ple_ssd_t *c = (qwen4_ple_ssd_t *)arg;
  const size_t step = 64ULL * 1024ULL * 1024ULL;
  for (int i = 0; i < c->uma_n_maps; ++i) {
    if (atomic_load_explicit(&c->uma_warm_stop, memory_order_acquire)) break;
    uint8_t *base = (uint8_t *)c->uma_maps[i];
    size_t len = c->uma_map_lens[i];
    for (size_t off = 0; off < len; off += step) {
      if (atomic_load_explicit(&c->uma_warm_stop, memory_order_acquire)) break;
      size_t chunk = (len - off < step) ? (len - off) : step;
      (void)madvise(base + off, chunk, MADV_WILLNEED);
    }
  }
  return NULL;
}
#endif

qwen4_ple_ssd_t *qwen4_ple_open(
    const char **shard_paths,
    const int64_t *base_offsets,
    const int64_t *shard_rows,
    int nparts,
    int64_t shard_stride,
    int64_t row_bytes,
    int64_t total_rows,
    uint64_t cache_bytes_override
) {
  if (!shard_paths || !base_offsets || !shard_rows || nparts < 1 || nparts > PLE_RC_PART_MAX)
    return NULL;
  if (shard_stride < 1 || row_bytes < 1 || total_rows < 1) return NULL;

  qwen4_ple_ssd_t *c = (qwen4_ple_ssd_t *)calloc(1, sizeof(qwen4_ple_ssd_t));
  if (!c) return NULL;
  for (int i = 0; i < PLE_RC_PART_MAX; i++) c->pfd[i] = PLE_FILE_INVALID;

  c->nparts = nparts;
  c->shard_stride = shard_stride;
  c->row_bytes = row_bytes;
  c->total_rows = total_rows;

  // Deduplicate open() calls when multiple PLE shards live in the same safetensors file!
  for (int i = 0; i < nparts; i++) {
    ple_file_t f = PLE_FILE_INVALID;
    for (int j = 0; j < i; j++) {
      if (strcmp(shard_paths[i], shard_paths[j]) == 0) {
        f = ple_file_dup(c->pfd[j]);
        break;
      }
    }
    if (f == PLE_FILE_INVALID) f = ple_file_open(shard_paths[i]);
    if (f == PLE_FILE_INVALID) {
      fprintf(stderr, "[ple] open failed: %s\n", shard_paths[i]);
      for (int k = 0; k < i; k++) ple_file_close(c->pfd[k]);
      free(c);
      return NULL;
    }
    c->pfd[i] = f;
    c->pbase[i] = base_offsets[i];
    c->prows[i] = shard_rows[i];
  }

#ifndef _WIN32
  {
    int want_uma = -1;
    const char *ev = getenv("HTR_PLE_UMA");
    if (ev && *ev) want_uma = (atoi(ev) != 0) ? 1 : 0;
    if (want_uma < 0) {
      // Auto-enable zero-I/O read-only UMA mmap for compact FP8G PLE (19.07 GiB) when >= 48 GiB RAM is free!
      uint64_t avail = ple_linux_mem_available_bytes();
      uint64_t need = (uint64_t)total_rows * (uint64_t)row_bytes;
      if (row_bytes <= 128 && avail >= need + (28ULL << 30)) want_uma = 1;
      else want_uma = 0;
    }
    if (want_uma) {
      int ok = 1;
      int unique_idx[PLE_RC_PART_MAX];
      for (int i = 0; i < nparts && ok; ++i) {
        int found = -1;
        for (int j = 0; j < i; ++j) {
          if (strcmp(shard_paths[i], shard_paths[j]) == 0) { found = unique_idx[j]; break; }
        }
        if (found >= 0) {
          unique_idx[i] = found;
          size_t end_off = (size_t)base_offsets[i] + (size_t)shard_rows[i] * (size_t)row_bytes;
          if (end_off > c->uma_map_lens[found]) { ok = 0; break; }
          c->pmap[i] = (const uint8_t *)c->uma_maps[found] + (size_t)base_offsets[i];
        } else {
          struct stat st;
          if (fstat(c->pfd[i], &st) != 0 || st.st_size <= 0) { ok = 0; break; }
          size_t mlen = (size_t)st.st_size;
          void *addr = mmap(NULL, mlen, PROT_READ, MAP_SHARED, c->pfd[i], 0);
          if (addr == MAP_FAILED) { ok = 0; break; }
          (void)madvise(addr, mlen, MADV_RANDOM);
          int mi = c->uma_n_maps++;
          c->uma_maps[mi] = addr;
          c->uma_map_lens[mi] = mlen;
          unique_idx[i] = mi;
          size_t end_off = (size_t)base_offsets[i] + (size_t)shard_rows[i] * (size_t)row_bytes;
          if (end_off > mlen) { ok = 0; break; }
          c->pmap[i] = (const uint8_t *)addr + (size_t)base_offsets[i];
        }
      }
      if (ok) {
        c->uma_active = 1;
        c->stats[0] = 0;
        c->stats[1] = (uint64_t)total_rows;
        c->stats[2] = (uint64_t)total_rows;
        c->stats[3] = 0;
        atomic_init(&c->uma_warm_stop, 0);
        const char *warm_ev = getenv("HTR_PLE_UMA_WARM");
        if (warm_ev && atoi(warm_ev) != 0) {
          if (pthread_create(&c->uma_warm_thr, NULL, ple_uma_warm_fn, c) == 0) {
            c->uma_warm_started = 1;
          }
        }
      } else {
        for (int k = 0; k < c->uma_n_maps; ++k) munmap(c->uma_maps[k], c->uma_map_lens[k]);
        c->uma_n_maps = 0;
        c->uma_active = 0;
      }
    }
  }
#endif
  if (!c->uma_active) {
    uint64_t budget = cache_bytes_override;
    if (budget == UINT64_MAX) {
      const char *e = getenv("HTR_PLE_ROW_CACHE_BYTES");
      if (e && *e) {
        budget = strtoull(e, NULL, 10);
      } else {
        budget = PLE_DEFAULT_CACHE_BYTES;
      }
    }
    if (rc_alloc_arena(c, budget) != 0) {
      for (int i = 0; i < nparts; i++) ple_file_close(c->pfd[i]);
      free(c);
      return NULL;
    }
  }
  return c;
}

void qwen4_ple_close(qwen4_ple_ssd_t *c) {
  if (!c) return;
#ifndef _WIN32
  if (c->uma_warm_started) {
    atomic_store_explicit(&c->uma_warm_stop, 1, memory_order_release);
    pthread_join(c->uma_warm_thr, NULL);
    c->uma_warm_started = 0;
  }
  for (int i = 0; i < c->uma_n_maps; ++i) {
    if (c->uma_maps[i]) munmap(c->uma_maps[i], c->uma_map_lens[i]);
  }
#endif
  for (int i = 0; i < c->nparts; i++) {
    ple_file_close(c->pfd[i]);
  }
  if (c->arena) {
#ifdef _WIN32
    VirtualFree(c->arena, 0, MEM_RELEASE);
#else
    munmap(c->arena, c->arena_bytes);
#endif
  }
  free(c->id_scratch);
  free(c);
}


void qwen4_ple_set_fp8g(qwen4_ple_ssd_t *c, float global_scale) {
  if (!c) return;
  c->is_fp8g = (global_scale > 0.0f && c->row_bytes == 128) ? 1 : 0;
  c->fp8g_scale = global_scale;
  if (!c->is_fp8g) return;
  for (int b = 0; b < 256; ++b) {
    float sign = (b & 0x80) ? -1.0f : 1.0f;
    int exp = (b >> 3) & 0x0F;
    int mant = b & 0x07;
    float v = 0.0f;
    if (exp == 15 && mant == 7) {
      v = 0.0f;
    } else if (exp == 0) {
      v = sign * ((float)mant / 8.0f) * (1.0f / 64.0f);
    } else {
      float p = ldexpf(1.0f + (float)mant / 8.0f, exp - 7);
      v = sign * p;
    }
    c->fp8g_bf16_lut[b] = ple_f32_to_bf16_rne(v * global_scale);
  }
  c->is_lm4 = 0;
}

void qwen4_ple_set_lm4(qwen4_ple_ssd_t *c, const uint16_t centroids_bf16[16]) {
  if (!c) return;
  c->is_lm4 = (centroids_bf16 != NULL && c->row_bytes == 64) ? 1 : 0;
  if (!c->is_lm4) return;
  c->is_fp8g = 0;
  memcpy(c->lm4_bf16_lut, centroids_bf16, 16 * sizeof(uint16_t));
}

int qwen4_ple_gather_ids(
    qwen4_ple_ssd_t *c,
    const int64_t *ids,
    int64_t n,
    char *out,
    int max_threads,
    int min_runs_per_thread
) {
  if (!c || n < 0 || !out) return -2;
  if (n == 0) return 0;
  for (int64_t i = 0; i < n; i++) {
    if (ids[i] < 0 || ids[i] >= c->total_rows) return -3;
  }

  if (c->uma_active) {
    const int64_t rb = c->row_bytes;
    const int64_t stride = c->shard_stride;
    const int64_t total_rows = c->total_rows;
    const int nparts = c->nparts;
    const uint16_t *lut = c->is_fp8g ? c->fp8g_bf16_lut : NULL;
    const uint16_t *lm4 = c->is_lm4 ? c->lm4_bf16_lut : NULL;
    const int64_t out_rb = (lut || lm4) ? 256 : rb;
    c->stats[4]++;
    c->stats[5] += (uint64_t)n;
    c->stats[6] += (uint64_t)n;
    if (n >= 256) {
      pthread_mutex_lock(&g_mu);
      int k_u = get_max_threads_cap() - 1;
      if (k_u > 15) k_u = 15;
      if (k_u > (int)(n / 64) - 1) k_u = (int)(n / 64) - 1;
      if (k_u > 0) {
        g_job.kind = 2;
        g_job.out = out;
        g_job.n = n;
        g_job.sc_rb = rb;
        g_job.sc_fp8g_lut = lut;
        g_job.sc_lm4_lut = lm4;
        g_job.uma_ids = ids;
        g_job.uma_pmap = c->pmap;
        g_job.uma_stride = stride;
        g_job.uma_nparts = nparts;
        g_job.uma_total_rows = total_rows;
        dispatch_pool(k_u);
        pthread_mutex_unlock(&g_mu);
        return 0;
      }
      pthread_mutex_unlock(&g_mu);
    }
    for (int64_t i = 0; i < n; ++i) {
      if (i + 4 < n) {
        int64_t pid = ids[i + 4];
        int pp = (int)(pid / stride);
        if (pp < nparts) {
          const uint8_t *psrc = c->pmap[pp] + (pid - (int64_t)pp * stride) * rb;
          __builtin_prefetch(psrc, 0, 0);
          if (rb > 64) __builtin_prefetch(psrc + 64, 0, 0);
        }
      }
      int64_t id = ids[i];
      int pt = (int)(id / stride);
      if (pt >= nparts) {
        memset(out + i * out_rb, 0, (size_t)out_rb);
        continue;
      }
      const uint8_t *src = c->pmap[pt] + (id - (int64_t)pt * stride) * rb;
      if (lm4) {
        ple_dequant_lm4_row_bf16(out + i * 256, (const char *)src, lm4);
      } else if (lut) {
        ple_dequant_fp8g_row_bf16(out + i * 256, (const char *)src, lut);
      } else {
        memcpy(out + i * rb, src, (size_t)rb);
      }
    }
    return 0;
  }

  pthread_mutex_lock(&g_mu);
  c->stats[4]++;

  idpos_t sbuf[64];
  int64_t suidx[64];
  idpos_t *ip = sbuf;
  int64_t *uidx = suidx;
  if (n > 64) {
    int er = ensure_ip_uidx((size_t)n);
    if (er) { pthread_mutex_unlock(&g_mu); return er; }
    ip = g_ip_buf;
    uidx = g_uidx_buf;
  }

  for (int64_t i = 0; i < n; i++) { ip[i].id = ids[i]; ip[i].pos = i; }
  if (n <= 64) {
    for (int64_t i = 1; i < n; i++) {
      idpos_t v = ip[i];
      int64_t j = i - 1;
      while (j >= 0 && (ip[j].id > v.id || (ip[j].id == v.id && ip[j].pos > v.pos))) {
        ip[j + 1] = ip[j];
        --j;
      }
      ip[j + 1] = v;
    }
  } else {
    qsort(ip, (size_t)n, sizeof(idpos_t), cmp_idpos);
  }

  int64_t u_total = 0;
  for (int64_t i = 0; i < n; i++) {
    if (i == 0 || ip[i].id != ip[i - 1].id) ++u_total;
  }
  c->stats[11] += (uint64_t)u_total;

  const int64_t rb = c->row_bytes;
  // Metadata layout: 6 x int64 arrays + 2 x ple_file_t arrays, all
  // pointer-aligned (ple_file_t is HANDLE/8B on Windows, int/4B on POSIX).
  // The row payload starts on an 8-byte boundary after that.
  size_t meta_bytes = (size_t)u_total * (sizeof(int64_t) * 6 + sizeof(ple_file_t) * 2);
  meta_bytes = (meta_bytes + 7u) & ~(size_t)7u;
  size_t need = meta_bytes + (size_t)u_total * (size_t)rb;
  char *mem = ensure_scratch(need);
  if (!mem) { pthread_mutex_unlock(&g_mu); return ENOMEM; }

  int64_t *uoff = (int64_t *)mem;
  int64_t *roffs = uoff + u_total;
  int64_t *rlens = roffs + u_total;
  int64_t *routs = rlens + u_total;
  int64_t *ush = routs + u_total;
  int64_t *miss_ids = ush + u_total;
  ple_file_t *ufd = (ple_file_t *)(miss_ids + u_total);
  ple_file_t *rfds = ufd + u_total;
  char *ubuf = mem + meta_bytes;

  int64_t u_miss = 0, nr = 0;
  int err = 0;
  int64_t cur_slot = -1;
  uint32_t cur_rc_slot = PLE_RC_NIL;

  for (int64_t i = 0; i < n && !err; i++) {
    if (i == 0 || ip[i].id != ip[i - 1].id) {
      int64_t id = ip[i].id;
      if (c->use_rc) {
        c->stats[5]++;
        cur_rc_slot = rc_lookup(c, id);
      } else {
        cur_rc_slot = PLE_RC_NIL;
      }
      if (cur_rc_slot != PLE_RC_NIL) {
        c->stats[6]++;
        cur_slot = -1;
      } else {
        if (c->use_rc) c->stats[7]++;
        int64_t k = u_miss++;
        cur_slot = k;
        miss_ids[k] = id;
        const int64_t s = id / c->shard_stride;
        const int64_t rin = id - s * c->shard_stride;
        if (s >= c->nparts || rin >= c->prows[s]) { err = -4; break; }
        uoff[k] = c->pbase[s] + rin * rb;
        ufd[k] = c->pfd[s];
        ush[k] = s;
        if (k > 0 && ush[k] == ush[k - 1] && uoff[k] == uoff[k - 1] + rb) {
          rlens[nr - 1] += rb;
        } else {
          rfds[nr] = ufd[k]; roffs[nr] = uoff[k]; rlens[nr] = rb; routs[nr] = k * rb; ++nr;
        }
      }
    }
    if (cur_rc_slot != PLE_RC_NIL) {
      if (c->is_lm4) {
        ple_dequant_lm4_row_bf16(out + ip[i].pos * 256, c->data + (size_t)cur_rc_slot * 64, c->lm4_bf16_lut);
      } else if (c->is_fp8g) {
        ple_dequant_fp8g_row_bf16(out + ip[i].pos * 256, c->data + (size_t)cur_rc_slot * 128, c->fp8g_bf16_lut);
      } else {
        memcpy(out + ip[i].pos * rb, c->data + (size_t)cur_rc_slot * (size_t)rb, (size_t)rb);
      }
      uidx[i] = -1;
    } else {
      uidx[i] = cur_slot;
    }
  }

  if (!err && nr > 0) {
    int nt = (int)(nr / (min_runs_per_thread > 0 ? min_runs_per_thread : 4));
    if (nt > max_threads) nt = max_threads;
    int cap = get_max_threads_cap();
    if (nt > cap) nt = cap;
    if (nt < 1) nt = 1;
    err = ple_gather_locked(rfds, roffs, rlens, routs, ubuf, nr, nt);
    if (!err) {
      c->stats[9] += (uint64_t)nr;
      uint64_t dbytes = 0;
      for (int64_t r = 0; r < nr; r++) dbytes += (uint64_t)rlens[r];
      c->stats[10] += dbytes;
    }
  }

  if (!err && u_miss > 0) {
    if (c->use_rc) {
      for (int64_t k = 0; k < u_miss; k++) {
        rc_insert(c, miss_ids[k], ubuf + k * rb);
      }
    }
    if (n >= 256) {
      int k_sc = get_max_threads_cap() - 1;
      if (k_sc > 15) k_sc = 15;
      if (k_sc > (int)(n / 64) - 1) k_sc = (int)(n / 64) - 1;
      if (k_sc > 0) {
        g_job.kind = 1;
        g_job.out = out;
        g_job.n = n;
        g_job.sc_ip = ip;
        g_job.sc_uidx = uidx;
        g_job.sc_ubuf = ubuf;
        g_job.sc_rb = rb;
        g_job.sc_fp8g_lut = c->is_fp8g ? c->fp8g_bf16_lut : NULL;
        g_job.sc_lm4_lut = c->is_lm4 ? c->lm4_bf16_lut : NULL;
        dispatch_pool(k_sc);
      } else if (c->is_lm4) {
        for (int64_t i = 0; i < n; i++)
          if (uidx[i] >= 0) ple_dequant_lm4_row_bf16(out + ip[i].pos * 256, ubuf + uidx[i] * 64, c->lm4_bf16_lut);
      } else if (c->is_fp8g) {
        for (int64_t i = 0; i < n; i++)
          if (uidx[i] >= 0) ple_dequant_fp8g_row_bf16(out + ip[i].pos * 256, ubuf + uidx[i] * 128, c->fp8g_bf16_lut);
      } else {
        for (int64_t i = 0; i < n; i++)
          if (uidx[i] >= 0) memcpy(out + ip[i].pos * rb, ubuf + uidx[i] * rb, (size_t)rb);
      }
    } else if (c->is_lm4) {
      for (int64_t i = 0; i < n; i++) {
        if (uidx[i] >= 0) ple_dequant_lm4_row_bf16(out + ip[i].pos * 256, ubuf + uidx[i] * 64, c->lm4_bf16_lut);
      }
    } else if (c->is_fp8g) {
      for (int64_t i = 0; i < n; i++) {
        if (uidx[i] >= 0) ple_dequant_fp8g_row_bf16(out + ip[i].pos * 256, ubuf + uidx[i] * 128, c->fp8g_bf16_lut);
      }
    } else {
      for (int64_t i = 0; i < n; i++) {
        if (uidx[i] >= 0) memcpy(out + ip[i].pos * rb, ubuf + uidx[i] * rb, (size_t)rb);
      }
    }
  }

  pthread_mutex_unlock(&g_mu);
  return err;
}

// Exact bit-for-bit match to Qwen4ExpNGramEmbedding.compute_ngram_ids() (ngram_size=3, heads_per_ngram=8)
void qwen4_ple_compute_ngram_ids(
    const int64_t *tokens,
    int num_tokens,
    const int64_t prev2[2],
    int64_t eos_token_id,
    const int64_t multipliers[3],
    const int64_t vocab_sizes[16],
    const int64_t offsets[16],
    int64_t *out_ids // [num_tokens * 16]
) {
  // Build virtual context [prev2[0], prev2[1], tokens[0..num_tokens-1]]
  // Track previous_eos strictly before each position i in 0..(num_tokens+1)
  int64_t last_eos = -1;
  int64_t m0 = multipliers[0], m1 = multipliers[1], m2 = multipliers[2];

  // Process first 2 context positions to advance last_eos
  for (int i = 0; i < 2; i++) {
    int64_t tok = prev2 ? prev2[i] : eos_token_id;
    if (tok == eos_token_id) last_eos = i;
  }

  for (int t = 0; t < num_tokens; t++) {
    int i = t + 2;
    int64_t pos_in_seg = i - last_eos - 1;
    int64_t s0 = tokens[t];
    int64_t raw_m1 = (t >= 1) ? tokens[t - 1] : (prev2 ? prev2[1] : eos_token_id);
    int64_t raw_m2 = (t >= 2) ? tokens[t - 2] : (t == 1 ? (prev2 ? prev2[1] : eos_token_id) : (prev2 ? prev2[0] : eos_token_id));
    int64_t s1 = (pos_in_seg >= 1) ? raw_m1 : eos_token_id;
    int64_t s2 = (pos_in_seg >= 2) ? raw_m2 : eos_token_id;

    uint64_t u0 = (uint64_t)s0 * (uint64_t)m0;
    uint64_t u1 = (uint64_t)s1 * (uint64_t)m1;
    uint64_t u2 = (uint64_t)s2 * (uint64_t)m2;
    int64_t mix2 = (int64_t)(u0 ^ u1);
    int64_t mix3 = (int64_t)(u0 ^ u1 ^ u2);

    int64_t *dst = out_ids + (size_t)t * 16;
    for (int h = 0; h < 8; h++) {
      int64_t sz = vocab_sizes[h];
      int64_t r = mix2 % sz;
      if (r < 0) r += sz;
      dst[h] = r + offsets[h];
    }
    for (int h = 8; h < 16; h++) {
      int64_t sz = vocab_sizes[h];
      int64_t r = mix3 % sz;
      if (r < 0) r += sz;
      dst[h] = r + offsets[h];
    }

    if (s0 == eos_token_id) last_eos = i;
  }
}

int qwen4_ple_lookup_tokens_bf16(
    qwen4_ple_ssd_t *c,
    const int64_t *tokens,
    int num_tokens,
    const int64_t prev2[2],
    int64_t eos_token_id,
    const int64_t multipliers[3],
    const int64_t vocab_sizes[16],
    const int64_t offsets[16],
    uint16_t *out_bf16 // [num_tokens, 2048]
) {
  if (!c || num_tokens <= 0) return 0;
  size_t n_ids = (size_t)num_tokens * 16;
  if (n_ids > c->id_scratch_cap) {
    size_t cap = c->id_scratch_cap ? c->id_scratch_cap * 2 : 4096;
    while (cap < n_ids) cap *= 2;
    int64_t *p = (int64_t *)realloc(c->id_scratch, cap * sizeof(int64_t));
    if (!p) return ENOMEM;
    c->id_scratch = p;
    c->id_scratch_cap = cap;
  }
  qwen4_ple_compute_ngram_ids(tokens, num_tokens, prev2, eos_token_id,
                              multipliers, vocab_sizes, offsets, c->id_scratch);
  return qwen4_ple_gather_ids(c, c->id_scratch, (int64_t)n_ids, (char *)out_bf16, 16, 4);
}

void qwen4_ple_get_stats(const qwen4_ple_ssd_t *c, uint64_t out18[PLE_RC_STAT_N]) {
  if (!c || !out18) return;
  memcpy(out18, c->stats, sizeof(c->stats));
  out18[13] = atomic_load_explicit(&g_io_stat[0], memory_order_relaxed);
  out18[14] = atomic_load_explicit(&g_io_stat[1], memory_order_relaxed);
  out18[15] = atomic_load_explicit(&g_io_stat[2], memory_order_relaxed);
  out18[16] = atomic_load_explicit(&g_io_stat[3], memory_order_relaxed);
}
