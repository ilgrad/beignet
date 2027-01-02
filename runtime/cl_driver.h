/*
 * Copyright © 2012 Intel Corporation
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with this library. If not, see <http://www.gnu.org/licenses/>.
 *
 * Author: Benjamin Segovia <benjamin.segovia@intel.com>
 */

#ifndef __CL_DRIVER_H__
#define __CL_DRIVER_H__

/* The GPU as the rest of the runtime sees it: an open device (cl_driver), its
 * memory (cl_buffer) and one kernel execution (cl_gpgpu). */

#include "CL/cl.h"
#include "CL/cl_intel.h"

#include <intel_bufmgr.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>

#define GEN_MAX_SURFACES 256
#define GEN_MAX_SAMPLERS 16

struct _cl_context_prop;
struct _cl_mem_image;
struct cl_image_view;
struct _cl_mem_gl_image;

typedef enum { CL_NO_TILE, CL_TILE_X, CL_TILE_Y } cl_image_tiling_t;

typedef drm_intel_bo *cl_buffer;
typedef struct intel_gpgpu *cl_gpgpu;

/**************************************************************************
 * Device
 **************************************************************************/
typedef struct intel_driver {
  drm_intel_bufmgr *bufmgr;
  drm_intel_context *ctx;
  int fd;
  int device_id;      /* PCI id */
  bool gen75;         /* Haswell */
  bool atomics_in_l3; /* Haswell: let the L3 cache do the atomics */
  pthread_mutex_t submit_lock;
  drm_intel_bo *in_flight[2]; /* the last batches, the oldest one first */
} *cl_driver;

/* Open the first Intel GPU, NULL without one */
extern cl_driver cl_driver_new(void);
extern void cl_driver_delete(cl_driver);

/* PCI id of the GPU, INVALID_CHIP_ID without one */
extern int cl_driver_get_device_id(void);

/* Ask the kernel for what differs between two GPUs with the same PCI id */
extern void cl_driver_update_device_info(cl_device_id device);

/**************************************************************************
 * Buffers
 **************************************************************************/
/* Use the memory of the application. NULL if the kernel refuses it */
extern cl_buffer cl_buffer_alloc_userptr(cl_driver, void *data, size_t size);

/* Returns 0 or an error; the stride is in bytes */
extern int cl_buffer_set_tiling(cl_buffer, cl_image_tiling_t, size_t stride);

/* dim 0: width of a tile in bytes, 1: its height in rows, 2: vertical alignment */
extern uint32_t cl_buffer_get_tiling_align(cl_image_tiling_t, int dim);

/* Buffers of other libraries: by GEM name (libva) or DMA-BUF file descriptor */
extern cl_buffer cl_buffer_from_name(cl_driver, unsigned int name);
extern cl_buffer cl_buffer_from_fd(cl_driver, int fd, int size);
/* The tiling that the other library selected */
extern cl_image_tiling_t cl_buffer_get_tiling(cl_buffer);

#ifdef HAS_GL_EGL
extern cl_buffer cl_buffer_alloc_from_texture(cl_context, unsigned int target, int miplevel, unsigned int texture,
                                              struct _cl_mem_gl_image *);
extern void cl_buffer_release_from_texture(cl_context, struct _cl_mem_gl_image *);
#endif

/**************************************************************************
 * Execution of a kernel. The functions with an int return 0 or -1.
 **************************************************************************/
typedef struct cl_gpgpu_kernel {
  cl_buffer bo;       /* machine code */
  uint32_t curbe_sz;  /* bytes of constants per thread */
  uint32_t thread_n;  /* threads per work group */
  uint32_t slm_sz;    /* bytes of local memory */
  bool use_slm;       /* local memory or a barrier */
  bool use_blocks;    /* messages that read or write blocks of a buffer */
  bool large_buffers; /* the code comes from gbe_kernel_get_code_for_large_buffers() */
} cl_gpgpu_kernel;

/* The constants of all threads of a work group must fit into this many bytes */
extern uint32_t cl_gpgpu_max_curbe_size(uint32_t device_id);

extern cl_gpgpu cl_gpgpu_new(cl_driver, uint32_t max_threads, const cl_gpgpu_kernel *, bool profiling);
extern void cl_gpgpu_delete(cl_gpgpu);

/* Bind the arguments to entries of the binding table (bti). A kernel that
 * needs the address of a buffer finds it at curbe_offset of its constants */
extern void cl_gpgpu_bind_buf(cl_gpgpu, cl_buffer, int32_t curbe_offset, uint32_t offset, size_t size, uint8_t bti);
extern void cl_gpgpu_bind_view(cl_gpgpu, cl_buffer, uint32_t offset, size_t size, uint8_t bti);
extern void cl_gpgpu_bind_all_memory(cl_gpgpu, uint8_t bti);
extern void cl_gpgpu_bind_image(cl_gpgpu, uint32_t bti, const struct _cl_mem_image *, const struct cl_image_view *);
/* The same for motion estimation. Only on Gen7, does nothing on Haswell */
extern void cl_gpgpu_bind_image_layers(cl_gpgpu, uint32_t bti, const struct _cl_mem_image *,
                                       const struct cl_image_view *);
extern void cl_gpgpu_bind_image_words(cl_gpgpu, uint32_t bti, const struct _cl_mem_image *,
                                      const struct cl_image_view *);
extern void cl_gpgpu_bind_media_image(cl_gpgpu, uint32_t bti, const struct _cl_mem_image *);
extern void cl_gpgpu_bind_samplers(cl_gpgpu, const uint32_t *samplers, size_t n);
extern void cl_gpgpu_bind_vme(cl_gpgpu, cl_accelerator_intel);

/* Memory of the kernel: __constant data (NULL if it cannot be allocated),
 * private arrays (size per work item), spilled registers (size per thread) */
extern cl_buffer cl_gpgpu_alloc_constant_buffer(cl_gpgpu, uint32_t size, uint8_t bti);
/* Copy an argument into it, as late as possible: commands before this one may still write it */
extern int cl_gpgpu_copy_constant(cl_gpgpu, cl_buffer src, size_t src_offset, size_t offset, size_t size);
extern int cl_gpgpu_set_stack(cl_gpgpu, uint32_t size, uint32_t simd_width, uint8_t bti);
extern int cl_gpgpu_set_scratch(cl_gpgpu, uint32_t size);

/* The output of printf(): the formats belong to cl_gpgpu from now on */
extern int cl_gpgpu_set_printf(cl_gpgpu, void *printf_info, uint32_t size, uint8_t bti);
extern void cl_gpgpu_print(cl_gpgpu);

/* Write the constants of all threads. Everything must be bound before */
extern void cl_gpgpu_upload_curbes(cl_gpgpu, const void *data, uint32_t size);
/* Write the commands */
extern int cl_gpgpu_walker(cl_gpgpu, uint32_t simd_width, const size_t global_wk_sz[3], const size_t local_wk_sz[3]);
/* Start them, wait for the end. 0 is success */
extern int cl_gpgpu_flush(cl_gpgpu);
extern int cl_gpgpu_finish(cl_gpgpu);

/* Nanoseconds: now, and at the start (0) and the end (1) of a kernel */
extern uint64_t cl_driver_get_timestamp(cl_driver);
extern uint64_t cl_gpgpu_get_timestamp(cl_gpgpu, int index);

#endif /* __CL_DRIVER_H__ */
