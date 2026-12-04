// Minimalist C20 zero-copy XDNA2 HAL runtime linking directly to libiree.so (v0.3.0)
// Talks straight to /dev/accel/accel0 via libamdf (ZERO XRT, ZERO CLI overhead, ZERO GPU touch!)

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "platform_compat.h"
#include "iree/async/frontier_tracker.h"
#include "iree/async/util/proactor_pool.h"
#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/hal/driver/amd/registration/driver_module.h"

typedef struct xdna_ctx_t {
  iree_hal_device_t* device;
  iree_hal_device_group_t* device_group;
  iree_hal_queue_t* queue;
  const iree_hal_executable_target_t* target;
  iree_hal_pool_t* pool;
  iree_hal_semaphore_t* sem;
  uint64_t sem_val;
} xdna_ctx_t;

typedef struct xdna_exec_t {
  iree_hal_executable_t* executable;
  iree_hal_executable_function_t function;
} xdna_exec_t;

typedef struct xdna_buf_t {
  iree_hal_buffer_t* buffer;
  iree_hal_buffer_mapping_t mapping;
  void* host_ptr;
  size_t byte_length;
  int mapped;
} xdna_buf_t;

static int check_status(iree_status_t status, const char* where) {
  if (iree_status_is_ok(status)) return 0;
  fprintf(stderr, "[xdna_hal] %s failed: ", where);
  iree_status_fprint(stderr, status);
  fprintf(stderr, "\n");
  iree_status_ignore(status);
  return -1;
}

void* xdna_open(const char* uri) {
  xdna_ctx_t* ctx = (xdna_ctx_t*)calloc(1, sizeof(xdna_ctx_t));
  if (!ctx) return NULL;

  iree_hal_driver_registry_t* registry = NULL;
  iree_hal_driver_t* driver = NULL;
  iree_async_proactor_pool_t* proactor_pool = NULL;
  iree_async_frontier_tracker_t* tracker = NULL;

  if (check_status(iree_hal_driver_registry_allocate(iree_allocator_system(), &registry), "registry_alloc")) goto fail;
  if (check_status(iree_hal_amd_driver_module_register(registry), "amd_register")) goto fail;
  if (check_status(iree_hal_driver_registry_acquire_driver(registry, IREE_SV("xdna"), &driver), "acquire_driver")) goto fail;
  if (check_status(iree_async_proactor_pool_create(1, NULL, iree_async_proactor_pool_options_default(), iree_allocator_system(), &proactor_pool), "proactor_pool")) goto fail;

  iree_hal_device_create_params_t params = iree_hal_device_create_params_default();
  params.proactor_pool = proactor_pool;
  params.event_sink = iree_hal_device_event_sink_stderr();

  iree_string_view_t uri_sv = iree_make_cstring_view(uri ? uri : "xdna://0?columns=8");
  if (check_status(iree_hal_driver_create_device_by_uri(driver, uri_sv, &params, iree_allocator_system(), &ctx->device), "create_device_by_uri")) goto fail;

  iree_hal_driver_release(driver); driver = NULL;
  iree_hal_driver_registry_free(registry); registry = NULL;
  iree_async_proactor_pool_release(proactor_pool); proactor_pool = NULL;

  ctx->queue = iree_hal_device_queue(ctx->device, 0, 0);
  if (!ctx->queue) { fprintf(stderr, "[xdna_hal] null queue\n"); goto fail; }

  const iree_hal_device_executable_spec_t* exec_spec =
      iree_hal_device_spec_executables(iree_hal_device_spec(ctx->device));
  if (!exec_spec || exec_spec->target_count < 1) {
    fprintf(stderr, "[xdna_hal] no executable target\n");
    goto fail;
  }
  ctx->target = &exec_spec->targets[0];

  if (check_status(iree_async_frontier_tracker_create(iree_async_frontier_tracker_options_default(), iree_allocator_system(), &tracker), "tracker")) goto fail;
  if (check_status(iree_hal_device_group_create_from_device(ctx->device, tracker, iree_allocator_system(), &ctx->device_group), "device_group")) goto fail;
  iree_async_frontier_tracker_release(tracker); tracker = NULL;

  const iree_hal_pool_family_access_t family_access = {
      .family = iree_hal_queue_family(ctx->queue),
      .usage = IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_STORAGE | IREE_HAL_BUFFER_USAGE_DISPATCH,
      .interfaces = (UINT64_C(1) << IREE_HAL_BUFFER_INTERFACE_XDNA_SHIM_DMA),
  };
  const iree_hal_pool_scope_t scope = {
      .family_count = 1,
      .families = &family_access,
      .host = {
          .access = IREE_HAL_MEMORY_ACCESS_ALL,
          .modes = IREE_HAL_MAPPING_MODE_SCOPED | IREE_HAL_MAPPING_MODE_PERSISTENT,
      },
  };
  iree_hal_slab_pool_options_t pool_opts;
  iree_hal_slab_pool_options_initialize(&pool_opts);
  if (check_status(iree_hal_slab_pool_create(ctx->device_group, scope, &pool_opts, iree_allocator_system(), &ctx->pool), "slab_pool")) goto fail;

  if (check_status(iree_hal_semaphore_create(ctx->device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0, IREE_HAL_SEMAPHORE_FLAG_NONE, &ctx->sem), "semaphore")) goto fail;
  ctx->sem_val = 0;
  return ctx;

fail:
  if (tracker) iree_async_frontier_tracker_release(tracker);
  if (proactor_pool) iree_async_proactor_pool_release(proactor_pool);
  if (driver) iree_hal_driver_release(driver);
  if (registry) iree_hal_driver_registry_free(registry);
  if (ctx->sem) iree_hal_semaphore_release(ctx->sem);
  if (ctx->pool) iree_hal_pool_release(ctx->pool);
  if (ctx->device_group) iree_hal_device_group_release(ctx->device_group);
  if (ctx->device) iree_hal_device_release(ctx->device);
  free(ctx);
  return NULL;
}

void xdna_close(void* handle) {
  xdna_ctx_t* ctx = (xdna_ctx_t*)handle;
  if (!ctx) return;
  if (ctx->sem) iree_hal_semaphore_release(ctx->sem);
  if (ctx->pool) iree_hal_pool_release(ctx->pool);
  if (ctx->device_group) iree_hal_device_group_release(ctx->device_group);
  if (ctx->device) iree_hal_device_release(ctx->device);
  free(ctx);
}

void* xdna_load_elf(void* handle, const char* elf_path, const char* func_name) {
  xdna_ctx_t* ctx = (xdna_ctx_t*)handle;
  if (!ctx || !elf_path || !func_name) return NULL;
  FILE* f = fopen(elf_path, "rb");
  if (!f) { perror("[xdna_hal] fopen"); return NULL; }
  fseek(f, 0, SEEK_END);
  long sz = ftell(f);
  fseek(f, 0, SEEK_SET);
  uint8_t* data = (uint8_t*)malloc((size_t)sz);
  if (!data || (long)fread(data, 1, (size_t)sz, f) != sz) {
    fclose(f); free(data); return NULL;
  }
  fclose(f);

  xdna_exec_t* ex = (xdna_exec_t*)calloc(1, sizeof(xdna_exec_t));
  iree_hal_executable_load_params_t params;
  iree_hal_executable_load_params_initialize(&params);
  params.executable_data = iree_make_const_byte_span(data, (iree_host_size_t)sz);

  int rc = check_status(
      iree_hal_executable_load(iree_hal_device_queue_family(ctx->device, 0),
                               ctx->target, &params, &ex->executable),
      "executable_load");
  free(data);
  if (rc != 0) { free(ex); return NULL; }

  if (check_status(
          iree_hal_executable_lookup_function_by_name(
              ex->executable, iree_make_cstring_view(func_name), &ex->function),
          "lookup_function") != 0) {
    iree_hal_executable_release(ex->executable);
    free(ex);
    return NULL;
  }
  return ex;
}

void xdna_free_elf(void* exec_handle) {
  xdna_exec_t* ex = (xdna_exec_t*)exec_handle;
  if (!ex) return;
  if (ex->executable) iree_hal_executable_release(ex->executable);
  free(ex);
}

void* xdna_alloc(void* handle, size_t byte_length) {
  xdna_ctx_t* ctx = (xdna_ctx_t*)handle;
  if (!ctx || byte_length == 0) return NULL;
  // Align up to 64 bytes
  size_t alloc_len = (byte_length + 63u) & ~((size_t)63u);
  xdna_buf_t* b = (xdna_buf_t*)calloc(1, sizeof(xdna_buf_t));
  b->byte_length = alloc_len;

  if (check_status(
          iree_hal_pool_allocate_buffer(
              ctx->pool, iree_hal_make_pool_reservation_request(alloc_len, 1),
              iree_infinite_timeout(), &b->buffer),
          "pool_allocate_buffer") != 0) {
    free(b);
    return NULL;
  }
  // Try persistent map; fallback to scoped on read/write
  if (iree_status_is_ok(iree_hal_buffer_map_range(
          iree_hal_buffer_allocated_buffer(b->buffer),
          IREE_HAL_MAPPING_MODE_PERSISTENT, IREE_HAL_MEMORY_ACCESS_ALL,
          IREE_HAL_BUFFER_MAP_FLAG_NONE, iree_hal_buffer_byte_offset(b->buffer),
          alloc_len, &b->mapping))) {
    b->host_ptr = b->mapping.contents.data;
    b->mapped = 1;
  }
  return b;
}

void* xdna_buf_ptr(void* buf_handle) {
  xdna_buf_t* b = (xdna_buf_t*)buf_handle;
  return b ? b->host_ptr : NULL;
}

int xdna_buf_write(void* buf_handle, size_t offset, const void* src, size_t len) {
  xdna_buf_t* b = (xdna_buf_t*)buf_handle;
  if (!b) return -1;
  if (b->mapped) {
    memcpy((uint8_t*)b->host_ptr + offset, src, len);
    return check_status(iree_hal_buffer_mapping_flush_range(&b->mapping, offset, len), "flush");
  }
  return check_status(iree_hal_buffer_map_write(b->buffer, offset, src, len), "map_write");
}

int xdna_buf_write_omp(void* buf_handle, size_t offset, const void* src, size_t len) {
  xdna_buf_t* b = (xdna_buf_t*)buf_handle;
  if (!b) return -1;
  if (b->mapped) {
    uint8_t* dst = (uint8_t*)b->host_ptr + offset;
    const uint8_t* s = (const uint8_t*)src;
    const size_t chunk = 16u * 1024u * 1024u;
    size_t n_chunks = (len + chunk - 1u) / chunk;
    #pragma omp parallel for schedule(static)
    for (size_t c = 0; c < n_chunks; ++c) {
      size_t off = c * chunk;
      size_t sz = (off + chunk <= len) ? chunk : (len - off);
      memcpy(dst + off, s + off, sz);
    }
    return check_status(iree_hal_buffer_mapping_flush_range(&b->mapping, offset, len), "flush");
  }
  return xdna_buf_write(buf_handle, offset, src, len);
}

int xdna_buf_read(void* buf_handle, size_t offset, void* dst, size_t len) {
  xdna_buf_t* b = (xdna_buf_t*)buf_handle;
  if (!b) return -1;
  if (b->mapped) {
    if (check_status(iree_hal_buffer_mapping_invalidate_range(&b->mapping, offset, len), "invalidate") != 0) return -1;
    memcpy(dst, (uint8_t*)b->host_ptr + offset, len);
    return 0;
  }
  return check_status(iree_hal_buffer_map_read(b->buffer, offset, dst, len), "map_read");
}

void xdna_free(void* buf_handle) {
  xdna_buf_t* b = (xdna_buf_t*)buf_handle;
  if (!b) return;
  if (b->mapped) iree_status_ignore(iree_hal_buffer_unmap_range(&b->mapping));
  if (b->buffer) iree_hal_buffer_release(b->buffer);
  free(b);
}

uint64_t xdna_dispatch_async(void* handle, void* exec_handle,
                             void** bufs, const size_t* offsets, const size_t* lengths,
                             int n_bufs, uint64_t wait_val) {
  xdna_ctx_t* ctx = (xdna_ctx_t*)handle;
  xdna_exec_t* ex = (xdna_exec_t*)exec_handle;
  if (!ctx || !ex || n_bufs <= 0 || n_bufs > 16) return 0;

  iree_hal_buffer_ref_t refs[16];
  for (int i = 0; i < n_bufs; ++i) {
    xdna_buf_t* b = (xdna_buf_t*)bufs[i];
    if (!b) return 0;
    size_t off = offsets ? offsets[i] : 0;
    size_t len = lengths ? lengths[i] : b->byte_length;
    refs[i] = iree_hal_make_buffer_ref(b->buffer, off, len);
  }

  uint64_t next_val = ++ctx->sem_val;
  iree_hal_semaphore_list_t wait_list = wait_val ? (iree_hal_semaphore_list_t){1, &ctx->sem, &wait_val}
                                                 : (iree_hal_semaphore_list_t){0, NULL, NULL};
  iree_hal_semaphore_list_t sig_list = {1, &ctx->sem, &next_val};
  iree_hal_buffer_ref_list_t bind_list = {(iree_host_size_t)n_bufs, refs};

  if (check_status(
          iree_hal_queue_dispatch(
              ctx->queue, wait_list, sig_list, ex->executable, ex->function,
              iree_hal_make_static_dispatch_config(1, 1, 1),
              iree_const_byte_span_empty(), bind_list, NULL,
              IREE_HAL_DISPATCH_FLAG_NONE),
          "queue_dispatch_async") != 0) {
    return 0;
  }
  return next_val;
}

int xdna_wait(void* handle, uint64_t wait_val) {
  xdna_ctx_t* ctx = (xdna_ctx_t*)handle;
  if (!ctx || wait_val == 0) return 0;
  return check_status(
      iree_hal_semaphore_wait(ctx->sem, wait_val, iree_infinite_timeout(),
                              IREE_ASYNC_WAIT_FLAG_NONE),
      "semaphore_wait");
}

int xdna_dispatch(void* handle, void* exec_handle,
                  void** bufs, const size_t* offsets, const size_t* lengths,
                  int n_bufs) {
  uint64_t v = xdna_dispatch_async(handle, exec_handle, bufs, offsets, lengths, n_bufs, 0);
  if (!v) return -1;
  return xdna_wait(handle, v);
}

#include <math.h>

// Fast in-place AVX2/AVX-512-friendly RHT128 + bfp16ebs8 encoder for M in [1..8], K = 2048.
// Writes directly to x_buf->host_ptr, flushes, and returns x_sum[0..M-1].
static void prep_x_rht128_bfp16_2048(
    xdna_buf_t* x_buf,
    const float* x_in,       // [M, 2048]
    const float* signs,      // [2048]
    const float* H128_T,     // [128, 128]
    int M,
    float* x_sum_out         // [M]
) {
  // Fast O(N log N) Walsh-Hadamard Transform (FWHT128): 7 butterfly stages = 896 ops vs 16384!
  (void)H128_T;
  const float inv_sqrt128 = 0.08838834764831844f; // 1.0 / sqrt(128.0)
  SO4_ALIGNED(64) float xt[8][2048];
  for (int m = 0; m < M; ++m) {
    const float* xm = x_in + (size_t)m * 2048;
    float sum_m = 0.0f;
    for (int blk = 0; blk < 16; ++blk) {
      int base = blk * 128;
      float* a = xt[m] + base;
      for (int i = 0; i < 128; ++i) a[i] = xm[base + i] * signs[base + i];
      for (int h = 1; h < 128; h <<= 1) {
        for (int i = 0; i < 128; i += (h << 1)) {
          for (int j = i; j < i + h; ++j) {
            float u = a[j];
            float v = a[j + h];
            a[j] = u + v;
            a[j + h] = u - v;
          }
        }
      }
      for (int i = 0; i < 128; ++i) {
        float val = a[i] * inv_sqrt128;
        a[i] = val;
        sum_m += val;
      }
    }
    x_sum_out[m] = sum_m;
  }

  uint8_t* dst_u8 = (uint8_t*)x_buf->host_ptr;
  // Layout: [256 k_blks, 8 rows, 9 bytes] -> byte 0 = exp, bytes 1..8 = int8 mantissas
  // Zero inactive rows m in [M..7] once cleanly.
  for (int kb = 0; kb < 256; ++kb) {
    uint8_t* blk_ptr = dst_u8 + (size_t)kb * 72;
    int k0 = kb * 8;
    for (int m = 0; m < M; ++m) {
      const float* v = xt[m] + k0;
      float amax = 0.0f;
      for (int i = 0; i < 8; ++i) {
        float a = fabsf(v[i]);
        if (a > amax) amax = a;
      }
      uint8_t* rptr = blk_ptr + m * 9;
      if (amax < 1e-36f) {
        rptr[0] = 0;
        memset(rptr + 1, 0, 8);
      } else {
        int p_exp = 0;
        float m_frac = frexpf(amax, &p_exp);
        if (m_frac >= (127.5f / 128.0f)) p_exp += 1;
        int e = p_exp + 126;
        if (e < 6) e = 6;
        if (e > 255) e = 255;
        rptr[0] = (uint8_t)e;
        float inv_scale = ldexpf(1.0f, 133 - e);
        int8_t* mptr = (int8_t*)(rptr + 1);
        for (int i = 0; i < 8; ++i) {
          float q = rintf(v[i] * inv_scale);
          if (q > 127.0f) q = 127.0f;
          if (q < -128.0f) q = -128.0f;
          mptr[i] = (int8_t)q;
        }
      }
    }
    if (M < 8) {
      memset(blk_ptr + M * 9, 0, (size_t)(8 - M) * 9);
    }
  }
  if (x_buf->mapped) {
    iree_status_ignore(iree_hal_buffer_mapping_flush_range(&x_buf->mapping, 0, 18432));
  }
}

// Fast fused unpack + scale + bias_corr for 16-tile output layout!
// Raw layout: [8 cols, 2 half, ng_h, 4 nb, 8 m, 8 n_local]
// Output:     y_out[m, col * (N/8) + g * 64 + nb * 16 + half * 8 + n_local]
static void unpack_y16t_scale_bias(
    xdna_buf_t* y_buf,
    int M, int N,
    const float* scale,
    const float* bias_corr,
    const float* x_sum,
    float* y_out
) {
  size_t y_bytes = (size_t)8 * (size_t)N * sizeof(float);
  if (y_buf->mapped) {
    iree_status_ignore(iree_hal_buffer_mapping_invalidate_range(&y_buf->mapping, 0, y_bytes));
  }
  const float* src = (const float*)y_buf->host_ptr;
  int ng_h = N / 512;
  int col_stride_n = N / 8;
  // Total per-half floats = ng_h * 4 * 64 = ng_h * 256
  int half_stride_f = ng_h * 256;
  int col_stride_f = 2 * half_stride_f;

  // Sequential read over y_buf->host_ptr (hardware-prefetch friendly for WC/DMA BO!)
  for (int col = 0; col < 8; ++col) {
    int n_col_base = col * col_stride_n;
    const float* csrc = src + (size_t)col * col_stride_f;
    for (int h = 0; h < 2; ++h) {
      const float* hsrc = csrc + (size_t)h * half_stride_f;
      for (int g = 0; g < ng_h; ++g) {
        for (int nb = 0; nb < 4; ++nb) {
          const float* blk_base = hsrc + (size_t)(g * 4 + nb) * 64;
          int n0 = n_col_base + g * 64 + nb * 16 + h * 8;
          const float* sc = scale + n0;
          const float* bc = bias_corr + n0;
          for (int m = 0; m < M; ++m) {
            const float* blk = blk_base + (size_t)m * 8;
            float xm_sum = x_sum[m];
            float* dst = y_out + (size_t)m * N + n0;
            for (int nl = 0; nl < 8; ++nl) {
              dst[nl] = blk[nl] * sc[nl] + xm_sum * bc[nl];
            }
          }
        }
      }
    }
  }
}

int xdna_prep_x_rht128(void* x_buf_h, const float* x_in, const float* signs,
                       const float* H128_T, int M, float* x_sum_out) {
  xdna_buf_t* xb = (xdna_buf_t*)x_buf_h;
  if (!xb || !xb->mapped || M < 1 || M > 8) return -1;
  prep_x_rht128_bfp16_2048(xb, x_in, signs, H128_T, M, x_sum_out);
  return 0;
}

int xdna_dispatch_w4_16t_prepared(
    void* ctx_h, void* exec_h,
    void* x_buf_h, void* w_buf_h, size_t w_off, size_t w_len, void* y_buf_h,
    int M, int N,
    const float* scale, const float* bias_corr, const float* x_sum,
    float* y_out
) {
  void* bufs[3] = {x_buf_h, w_buf_h, y_buf_h};
  size_t offs[3] = {0, w_off, 0};
  size_t lens[3] = {18432, w_len, (size_t)8 * (size_t)N * sizeof(float)};
  int rc = xdna_dispatch(ctx_h, exec_h, bufs, offs, lens, 3);
  if (rc != 0) return rc;
  unpack_y16t_scale_bias((xdna_buf_t*)y_buf_h, M, N, scale, bias_corr, x_sum, y_out);
  return 0;
}

int xdna_linear_w4_16t(
    void* ctx_h, void* exec_h,
    void* x_buf_h, void* w_buf_h, size_t w_off, size_t w_len, void* y_buf_h,
    const float* x_in, const float* signs, const float* H128_T,
    const float* scale, const float* bias_corr,
    int M, int N, float* y_out
) {
  float x_sum[8];
  xdna_buf_t* xb = (xdna_buf_t*)x_buf_h;
  if (!xb || !xb->mapped || M < 1 || M > 8) return -1;
  prep_x_rht128_bfp16_2048(xb, x_in, signs, H128_T, M, x_sum);
  return xdna_dispatch_w4_16t_prepared(
      ctx_h, exec_h, x_buf_h, w_buf_h, w_off, w_len, y_buf_h,
      M, N, scale, bias_corr, x_sum, y_out);
}

// Generalized FWHT128 + bfp16ebs8 encoder for any K multiple of 128 (2048 or 7680)
static void prep_x_rht128_bfp16_k(
    xdna_buf_t* x_buf,
    const float* x_in,       // [M, K]
    const float* signs,      // [K]
    int M, int K,
    float* x_sum_out         // [M]
) {
  const float inv_sqrt128 = 0.08838834764831844f;
  int n_hblks = K / 128;
  int k_blks = K / 8;
  SO4_ALIGNED(64) float xt[8][7680];
  for (int m = 0; m < M; ++m) {
    const float* xm = x_in + (size_t)m * K;
    float sum_m = 0.0f;
    for (int blk = 0; blk < n_hblks; ++blk) {
      int base = blk * 128;
      float* a = xt[m] + base;
      for (int i = 0; i < 128; ++i) a[i] = xm[base + i] * signs[base + i];
      for (int h = 1; h < 128; h <<= 1) {
        for (int i = 0; i < 128; i += (h << 1)) {
          for (int j = i; j < i + h; ++j) {
            float u = a[j];
            float v = a[j + h];
            a[j] = u + v;
            a[j + h] = u - v;
          }
        }
      }
      for (int i = 0; i < 128; ++i) {
        float val = a[i] * inv_sqrt128;
        a[i] = val;
        sum_m += val;
      }
    }
    x_sum_out[m] = sum_m;
  }

  uint8_t* dst_u8 = (uint8_t*)x_buf->host_ptr;
  for (int kb = 0; kb < k_blks; ++kb) {
    uint8_t* blk_ptr = dst_u8 + (size_t)kb * 72;
    int k0 = kb * 8;
    for (int m = 0; m < M; ++m) {
      const float* v = xt[m] + k0;
      float amax = 0.0f;
      for (int i = 0; i < 8; ++i) {
        float a = fabsf(v[i]);
        if (a > amax) amax = a;
      }
      uint8_t* rptr = blk_ptr + m * 9;
      if (amax < 1e-36f) {
        rptr[0] = 0;
        memset(rptr + 1, 0, 8);
      } else {
        int p_exp = 0;
        float m_frac = frexpf(amax, &p_exp);
        if (m_frac >= (127.5f / 128.0f)) p_exp += 1;
        int e = p_exp + 126;
        if (e < 6) e = 6;
        if (e > 255) e = 255;
        rptr[0] = (uint8_t)e;
        float inv_scale = ldexpf(1.0f, 133 - e);
        int8_t* mptr = (int8_t*)(rptr + 1);
        for (int i = 0; i < 8; ++i) {
          float q = rintf(v[i] * inv_scale);
          if (q > 127.0f) q = 127.0f;
          if (q < -128.0f) q = -128.0f;
          mptr[i] = (int8_t)q;
        }
      }
    }
    if (M < 8) {
      memset(blk_ptr + M * 9, 0, (size_t)(8 - M) * 9);
    }
  }
  size_t x_bytes = (size_t)k_blks * 72;
  if (x_buf->mapped) {
    iree_status_ignore(iree_hal_buffer_mapping_flush_range(&x_buf->mapping, 0, x_bytes));
  }
}

int xdna_linear_w4_16t_k(
    void* ctx_h, void* exec_h,
    void* x_buf_h, void* w_buf_h, size_t w_off, size_t w_len, void* y_buf_h,
    const float* x_in, const float* signs,
    const float* scale, const float* bias_corr,
    int M, int N, int K, float* y_out
) {
  float x_sum[8];
  xdna_buf_t* xb = (xdna_buf_t*)x_buf_h;
  if (!xb || !xb->mapped || M < 1 || M > 8 || (K != 2048 && K != 7680)) return -1;
  prep_x_rht128_bfp16_k(xb, x_in, signs, M, K, x_sum);
  void* bufs[3] = {x_buf_h, w_buf_h, y_buf_h};
  size_t offs[3] = {0, w_off, 0};
  size_t lens[3] = {(size_t)(K / 8) * 72, w_len, (size_t)8 * (size_t)N * sizeof(float)};
  int rc = xdna_dispatch(ctx_h, exec_h, bufs, offs, lens, 3);
  if (rc != 0) return rc;
  unpack_y16t_scale_bias((xdna_buf_t*)y_buf_h, M, N, scale, bias_corr, x_sum, y_out);
  return 0;
}
