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

/* Runs one kernel on the GPU. Everything that the hardware reads is in one
 * buffer, the batch: the commands and behind them the state (struct gpu_state).
 * Addresses of buffers are relocated: the Linux kernel writes them when it starts
 * the batch. See the PRM of Ivy Bridge, volume 2 part 2 (media and GPGPU). */

#include "cl_accelerator_intel.h"
#include "cl_driver.h"
#include "cl_image.h"
#include "cl_mem.h"
#include "cl_sampler.h"
#include "cl_utils.h"
#include "gbe.h"
#include "gen_devices.h"
#include "intel/intel_defines.h"
#include "intel/intel_structs.h"

#include <i915_drm.h>
#include <stdlib.h>
#include <assert.h>
#include <errno.h>
#include <stdalign.h>
#include <stddef.h>
#include <stdio.h>
#include <pthread.h>
#include <string.h>
#include <time.h>

/* Large enough for the commands of one kernel */
#define COMMANDS_SIZE 4096 /* the state begins here, at the start of a page */
#define MAX_BUFFERS 128
#define TIMESTAMP_ADDR 0x2358
#define TIMESTAMP_NS 80

struct gpu_state {
  /* The address of this buffer is the surface state base address */
  uint32_t binding_table[GEN_MAX_SURFACES];
  union {
    gen7_surface_state_t surface;
    gen7_media_surface_state_t media;
  } surfaces[GEN_MAX_SURFACES];
  alignas(32) gen7_interface_descriptor_t descriptor;
  alignas(32) union {
    gen7_sampler_state_t samplers[GEN_MAX_SAMPLERS];
    gen7_vme_state_t vme;
  };
  alignas(32) float border_color[4];
  alignas(64) char curbe[]; /* the constants of every thread */
};

struct intel_gpgpu {
  cl_driver drv;
  cl_gpgpu_kernel ker;
  uint32_t max_threads;
  uint32_t scratch_size; /* per thread */
  drm_intel_bo *batch;
  uint32_t batch_used;
  uint32_t lost_batches; /* of the whole context, when this one was submitted */
  drm_intel_bo *timestamps;
  drm_intel_bo *constants;
  drm_intel_bo *stack;
  drm_intel_bo *scratch;
  drm_intel_bo *printf_output;
  void *printf_info;
  /* Buffers with an address in the constants */
  uint32_t buffer_n;
  struct {
    drm_intel_bo *bo;
    uint32_t offset;
    uint32_t curbe_offset;
  } buffers[MAX_BUFFERS];
  /* Copies for the constants */
  uint32_t copy_n;
  struct {
    drm_intel_bo *src;
    size_t src_offset, offset, size;
  } copies[MAX_BUFFERS];
};

static struct gpu_state *state(cl_gpgpu gpgpu) {
  return (struct gpu_state *)((char *)gpgpu->batch->virtual + COMMANDS_SIZE);
}

/* To map a buffer that the GPU does not use yet. With a common cache no call of Linux is necessary */
static int map_new(cl_gpgpu gpgpu, drm_intel_bo *bo) {
  if (IS_BAYTRAIL_T(gpgpu->drv->device_id)) return drm_intel_bo_map(bo, true);
  bo->virtual = drm_intel_gem_bo_map__cpu(bo);
  return bo->virtual ? 0 : -1;
}

static void unmap_new(cl_gpgpu gpgpu, drm_intel_bo *bo) {
  if (IS_BAYTRAIL_T(gpgpu->drv->device_id)) drm_intel_bo_unmap(bo);
}

static uint32_t cache_control(cl_gpgpu gpgpu) { return gpgpu->drv->gen75 ? HSW_CACHE_LLC_L3 : GEN7_CACHE_LLC_L3; }

/* Bytes of constants for all threads. The hardware takes 64 bytes at once */
static uint32_t curbe_size(const cl_gpgpu_kernel *ker) { return ALIGN(ker->thread_n * ker->curbe_sz, 64); }

uint32_t cl_gpgpu_max_curbe_size(uint32_t device_id) {
  return (IS_BAYTRAIL_T(device_id) || IS_IVB_GT1(device_id) ? 992 : 2016) * 32;
}

cl_gpgpu cl_gpgpu_new(cl_driver drv, uint32_t max_threads, const cl_gpgpu_kernel *ker, bool profiling) {
  const uint32_t state_size = sizeof(struct gpu_state) + curbe_size(ker);
  cl_gpgpu gpgpu = CALLOC(struct intel_gpgpu);
  if (gpgpu == NULL) return NULL;
  gpgpu->drv = drv;
  gpgpu->ker = *ker;
  gpgpu->max_threads = max_threads;
  gpgpu->batch = drm_intel_bo_alloc(drv->bufmgr, "batch", COMMANDS_SIZE + ALIGN(state_size, 4096), 4096);
  if (profiling) gpgpu->timestamps = drm_intel_bo_alloc(drv->bufmgr, "timestamps", 4096, 4096);
  if (gpgpu->batch == NULL || (profiling && gpgpu->timestamps == NULL) || map_new(gpgpu, gpgpu->batch) != 0) {
    cl_gpgpu_delete(gpgpu);
    return NULL;
  }
  memset(state(gpgpu), 0, state_size);
  return gpgpu;
}

void cl_gpgpu_delete(cl_gpgpu gpgpu) {
  if (gpgpu == NULL) return;
  drm_intel_bo_unreference(gpgpu->batch);
  drm_intel_bo_unreference(gpgpu->timestamps);
  drm_intel_bo_unreference(gpgpu->constants);
  drm_intel_bo_unreference(gpgpu->stack);
  drm_intel_bo_unreference(gpgpu->scratch);
  drm_intel_bo_unreference(gpgpu->printf_output);
  gbe_release_printfset(gpgpu->printf_info);
  for (uint32_t i = 0; i < gpgpu->copy_n; i++) drm_intel_bo_unreference(gpgpu->copies[i].src);
  free(gpgpu);
}

/**************************************************************************
 * State
 **************************************************************************/

/* An address inside the state. "delta" may have bits of other fields */
static void state_reloc(cl_gpgpu gpgpu, size_t offset, drm_intel_bo *target, uint32_t delta, uint32_t read,
                        uint32_t write) {
  *(uint32_t *)((char *)state(gpgpu) + offset) = target->offset64 + delta;
  drm_intel_bo_emit_reloc(gpgpu->batch, COMMANDS_SIZE + offset, target, delta, read, write);
}

static size_t bind(cl_gpgpu gpgpu, uint32_t bti) {
  assert(bti < GEN_MAX_SURFACES);
  const size_t offset = offsetof(struct gpu_state, surfaces) + bti * sizeof(gen7_surface_state_t);
  state(gpgpu)->binding_table[bti] = offset;
  return offset;
}

/* Messages that read or write blocks take the size as a number of 16 bytes, but only its lowest 28 bits, and the end must
 * stay below 4 GB. The next size that is right for them and for the other messages: */
static size_t size_for_blocks(size_t size) {
  const size_t part = 256 << 20, blocks = ALIGN(size, 16) / 16, rest = size % part;
  if (size <= part / 2 || (rest >= blocks && rest <= part / 2)) return size;
  return size - rest + blocks + (rest < blocks ? 0 : part);
}

/* Without a bo the surface starts at address 0 */
static void bind_buffer(cl_gpgpu gpgpu, drm_intel_bo *bo, uint32_t offset, size_t size, uint32_t bti, uint32_t format) {
  assert(size != 0 && size <= 2ul << 30);
  const size_t last =
      (bo && format == I965_SURFACEFORMAT_RAW && gpgpu->ker.use_blocks ? size_for_blocks(size) : size) - 1;
  assert(format != I965_SURFACEFORMAT_RAW || size % 4 == 0);
  const size_t place = bind(gpgpu, bti);
  gen7_surface_state_t *ss = &state(gpgpu)->surfaces[bti].surface;
  memset(ss, 0, sizeof(*ss));
  ss->ss0.surface_type = I965_SURFACE_BUFFER;
  ss->ss0.surface_format = format;
  ss->ss2.width = last & 0x7f;
  ss->ss2.height = last >> 7 & 0x3fff;
  ss->ss3.depth = last >> 21 & 0x3ff;
  ss->ss5.cache_control = cache_control(gpgpu);
  if (gpgpu->drv->gen75 && format != I965_SURFACEFORMAT_RAW) ss->ss7 = HSW_CHANNELS_RGBA;
  if (bo)
    state_reloc(gpgpu, place + offsetof(gen7_surface_state_t, ss1), bo, offset, I915_GEM_DOMAIN_RENDER,
                I915_GEM_DOMAIN_RENDER);
}

void cl_gpgpu_bind_all_memory(cl_gpgpu gpgpu, uint8_t bti) {
  /* With the last 16 bytes the limit for blocks would be 4 GB, see size_for_blocks() */
  bind_buffer(gpgpu, NULL, 0, (2ul << 30) - 16, bti, I965_SURFACEFORMAT_RAW);
}

void cl_gpgpu_bind_buf(cl_gpgpu gpgpu, cl_buffer bo, int32_t curbe_offset, uint32_t offset, size_t size, uint8_t bti) {
  if (curbe_offset >= 0) {
    assert(gpgpu->buffer_n < MAX_BUFFERS);
    gpgpu->buffers[gpgpu->buffer_n].bo = bo;
    gpgpu->buffers[gpgpu->buffer_n].offset = offset;
    gpgpu->buffers[gpgpu->buffer_n].curbe_offset = curbe_offset;
    gpgpu->buffer_n++;
  }
  bind_buffer(gpgpu, bo, offset, size, bti, I965_SURFACEFORMAT_RAW);
}

/* To read 4 numbers at any address with the sampler, see gbe_kernel_get_code_for_large_buffers() */
void cl_gpgpu_bind_view(cl_gpgpu gpgpu, cl_buffer bo, uint32_t offset, size_t size, uint8_t bti) {
  assert(gpgpu->ker.large_buffers || size <= GBE_MAX_VIEW_SIZE);
  bind_buffer(gpgpu, bo, offset, size, bti,
              gpgpu->ker.large_buffers ? I965_SURFACEFORMAT_RAW : I965_SURFACEFORMAT_R32G32B32A32_UINT);
}

static uint32_t surface_type(cl_mem_object_type type) {
  switch (type) {
  case CL_MEM_OBJECT_IMAGE1D:
  case CL_MEM_OBJECT_IMAGE1D_ARRAY: return I965_SURFACE_1D;
  case CL_MEM_OBJECT_IMAGE3D: return I965_SURFACE_3D;
  default: return I965_SURFACE_2D;
  }
}

/* "skip" is a number of bytes in a row, whole tiles */
static void bind_image(cl_gpgpu gpgpu, uint32_t bti, const struct _cl_mem_image *image, bool is_array, uint32_t type,
                       uint32_t format, uint32_t width, uint32_t skip) {
  uint32_t offset = image->offset + image->base.offset;
  const size_t place = bind(gpgpu, bti);
  gen7_surface_state_t *ss = &state(gpgpu)->surfaces[bti].surface;
  memset(ss, 0, sizeof(*ss));
  ss->ss0.surface_type = type;
  ss->ss0.surface_format = format;
  ss->ss0.surface_array = ss->ss0.surface_array_spacing = is_array;
  ss->ss0.tiled_surface = image->tiling != CL_NO_TILE;
  ss->ss0.tile_walk = image->tiling == CL_TILE_Y ? I965_TILEWALK_YMAJOR : I965_TILEWALK_XMAJOR;
  ss->ss0.render_cache_rw_mode = 1;
  if (image->tiling != CL_NO_TILE) {
    /* The address selects a tile, the rest of the offset are rows */
    ss->ss5.y_offset = offset % 4096 / image->row_pitch / 2;
    offset -= offset % 4096;
    skip *= image->tiling == CL_TILE_Y ? 32 : 8; /* rows of a tile */
  }
  ss->ss2.width = width - 1;
  ss->ss2.height = image->h - 1;
  ss->ss3.depth = image->depth - 1;
  ss->ss3.pitch = image->row_pitch - 1;
  ss->ss4.rt_view_extent = image->depth - 1;
  ss->ss5.cache_control = cache_control(gpgpu);
  if (gpgpu->drv->gen75) ss->ss7 = HSW_CHANNELS_RGBA;
  state_reloc(gpgpu, place + offsetof(gen7_surface_state_t, ss1), image->base.bo, offset + skip, I915_GEM_DOMAIN_RENDER,
              I915_GEM_DOMAIN_RENDER);
}

void cl_gpgpu_bind_image(cl_gpgpu gpgpu, uint32_t bti, const struct _cl_mem_image *image, const cl_image_view *view) {
  bind_image(gpgpu, bti, image, IS_IMAGE_ARRAY(view), surface_type(view->image_type), view->intel_fmt, view->w, 0);
}

/* The sampler of Gen7 selects wrong layers of a 1D array with integers,
 * clamping and the nearest filter, but not of a 2D array */
void cl_gpgpu_bind_image_layers(cl_gpgpu gpgpu, uint32_t bti, const struct _cl_mem_image *image,
                                const cl_image_view *view) {
  bind_image(gpgpu, bti, image, IS_IMAGE_ARRAY(view), I965_SURFACE_2D, view->intel_fmt, view->w, 0);
}

/* The data port writes all formats, but reads only one number of up to 32 bits.
 * (The manual has 32 bits only. Mesa too reads 8 and 16 bits, the other bits
 * are not defined then.) Larger pixels are 2 or 4 numbers, and a row with more
 * of them than a surface can have goes on in the second surface */
void cl_gpgpu_bind_image_words(cl_gpgpu gpgpu, uint32_t bti, const struct _cl_mem_image *image,
                               const cl_image_view *view) {
  const uint32_t type = surface_type(view->image_type), width = view->w * MAX(view->bpp / 4, 1);
  const uint32_t format = view->bpp == 1   ? I965_SURFACEFORMAT_R8_UINT
                          : view->bpp == 2 ? I965_SURFACEFORMAT_R16_UINT
                                           : I965_SURFACEFORMAT_R32_UINT;
  bind_image(gpgpu, bti, image, IS_IMAGE_ARRAY(view), type, format, MIN(width, MAX_SURFACE_WIDTH), 0);
  if (width > MAX_SURFACE_WIDTH)
    bind_image(gpgpu, bti + 1, image, IS_IMAGE_ARRAY(view), type, format, width - MAX_SURFACE_WIDTH,
               MAX_SURFACE_WIDTH * 4);
}

void cl_gpgpu_bind_media_image(cl_gpgpu gpgpu, uint32_t bti, const struct _cl_mem_image *image) {
  if (gpgpu->drv->gen75) return;
  const size_t place = bind(gpgpu, bti);
  gen7_media_surface_state_t *ss = &state(gpgpu)->surfaces[bti].media;
  memset(ss, 0, sizeof(*ss));
  ss->ss1.width = image->w - 1;
  ss->ss1.height = image->h - 1;
  ss->ss2.tile_mode = image->tiling == CL_TILE_X ? 2 : image->tiling == CL_TILE_Y ? 3 : 0;
  ss->ss2.surface_pitch = image->row_pitch - 1;
  ss->ss2.surface_object_control_state = cache_control(gpgpu);
  ss->ss2.surface_format = 12; /* Y8_UNORM */
  state_reloc(gpgpu, place + offsetof(gen7_media_surface_state_t, ss0), image->base.bo,
              image->offset + image->base.offset, I915_GEM_DOMAIN_RENDER, I915_GEM_DOMAIN_RENDER);
}

static uint32_t wrap_mode(uint32_t address) {
  switch (address) {
  case CLK_ADDRESS_CLAMP: return GEN_TEXCOORDMODE_CLAMP_BORDER;
  case CLK_ADDRESS_CLAMP_TO_EDGE: return GEN_TEXCOORDMODE_CLAMP;
  case CLK_ADDRESS_MIRRORED_REPEAT: return GEN_TEXCOORDMODE_MIRROR;
  default: return GEN_TEXCOORDMODE_WRAP;
  }
}

void cl_gpgpu_bind_samplers(cl_gpgpu gpgpu, const uint32_t *samplers, size_t n) {
  assert(n <= GEN_MAX_SAMPLERS);
  for (size_t i = 0; i < n; i++) {
    const bool linear = (samplers[i] & __CLK_FILTER_MASK) == CLK_FILTER_LINEAR;
    gen7_sampler_state_t *ss = &state(gpgpu)->samplers[i];
    memset(ss, 0, sizeof(*ss));
    ss->ss0.min_filter = ss->ss0.mag_filter = linear ? GEN_MAPFILTER_LINEAR : GEN_MAPFILTER_NEAREST;
    ss->ss0.lod_preclamp = 1; /* as in OpenGL */
    ss->ss3.non_normalized_coord = (samplers[i] & __CLK_NORMALIZED_MASK) == CLK_NORMALIZED_COORDS_FALSE;
    ss->ss3.s_wrap_mode = ss->ss3.t_wrap_mode = ss->ss3.r_wrap_mode = wrap_mode(samplers[i] & __CLK_ADDRESS_MASK);
    ss->ss3.address_round = linear ? GEN_ADDRESS_ROUNDING_ENABLE_ALL : 0;
    state_reloc(gpgpu, offsetof(struct gpu_state, samplers[i].ss2), gpgpu->batch,
                COMMANDS_SIZE + offsetof(struct gpu_state, border_color), I915_GEM_DOMAIN_SAMPLER, 0);
  }
}

void cl_gpgpu_bind_vme(cl_gpgpu gpgpu, cl_accelerator_intel accel) {
  /* Steps of the search around the predicted vector: a byte is x | y << 4,
   * F is -1. The lowest byte is the first of the four steps in a word. */
  static const uint32_t radius_4_4[] = {0x000F1001};
  static const uint32_t radius_16_12[] = {0x01010101, 0x10010101, 0x0F0F0F0F, 0x100F0F0F, 0x01010101, 0x10010101,
                                          0x0F0F0F0F, 0x100F0F0F, 0x01010101, 0x10010101, 0x0F0F0F0F, 0x000F0F0F};
  gen7_vme_state_t *vme = &state(gpgpu)->vme;
  memset(vme, 0, sizeof(*vme));
  switch (accel->desc.me.search_path_type) {
  case CL_ME_SEARCH_PATH_RADIUS_4_4_INTEL: memcpy(vme->search_path, radius_4_4, sizeof(radius_4_4)); break;
  case CL_ME_SEARCH_PATH_RADIUS_16_12_INTEL: memcpy(vme->search_path, radius_16_12, sizeof(radius_16_12)); break;
  }
}

cl_buffer cl_gpgpu_alloc_constant_buffer(cl_gpgpu gpgpu, uint32_t size, uint8_t bti) {
  gpgpu->constants = drm_intel_bo_alloc(gpgpu->drv->bufmgr, "constants", size, 64);
  if (gpgpu->constants) cl_gpgpu_bind_view(gpgpu, gpgpu->constants, 0, size, bti);
  return gpgpu->constants;
}

int cl_gpgpu_copy_constant(cl_gpgpu gpgpu, cl_buffer src, size_t src_offset, size_t offset, size_t size) {
  if (gpgpu->copy_n == MAX_BUFFERS) return -1;
  drm_intel_bo_reference(src);
  gpgpu->copies[gpgpu->copy_n].src = src;
  gpgpu->copies[gpgpu->copy_n].src_offset = src_offset;
  gpgpu->copies[gpgpu->copy_n].offset = offset;
  gpgpu->copies[gpgpu->copy_n].size = size;
  gpgpu->copy_n++;
  return 0;
}

static int copy_constants(cl_gpgpu gpgpu) {
  int err = 0;
  if (gpgpu->copy_n == 0) return 0;
  if (map_new(gpgpu, gpgpu->constants) != 0) return -1;
  for (uint32_t i = 0; i < gpgpu->copy_n && err == 0; i++) {
    drm_intel_bo *src = gpgpu->copies[i].src;
    err = drm_intel_bo_map(src, false); /* waits for the kernels that write it */
    if (err == 0) {
      memcpy((char *)gpgpu->constants->virtual + gpgpu->copies[i].offset,
             (char *)src->virtual + gpgpu->copies[i].src_offset, gpgpu->copies[i].size);
      drm_intel_bo_unmap(src);
    }
  }
  unmap_new(gpgpu, gpgpu->constants);
  return err;
}

int cl_gpgpu_set_stack(cl_gpgpu gpgpu, uint32_t size, uint32_t simd_width, uint8_t bti) {
  if (size == 0) return 0;
  size *= simd_width * gpgpu->max_threads;
  /* The numbers of the threads have gaps on Haswell, where some units are off */
  if (gpgpu->drv->gen75) size *= 4;
  gpgpu->stack = drm_intel_bo_alloc(gpgpu->drv->bufmgr, "stack", size, 64);
  if (gpgpu->stack == NULL) return -1;
  bind_buffer(gpgpu, gpgpu->stack, 0, size, bti, I965_SURFACEFORMAT_RAW);
  return 0;
}

int cl_gpgpu_set_scratch(cl_gpgpu gpgpu, uint32_t size) {
  if (size == 0) return 0;
  gpgpu->scratch_size = size;
  size *= gpgpu->max_threads * (gpgpu->drv->gen75 ? 2 : 1);
  gpgpu->scratch = drm_intel_bo_alloc(gpgpu->drv->bufmgr, "scratch", size, 4096);
  return gpgpu->scratch ? 0 : -1;
}

int cl_gpgpu_set_printf(cl_gpgpu gpgpu, void *printf_info, uint32_t size, uint8_t bti) {
  drm_intel_bo *bo = drm_intel_bo_alloc(gpgpu->drv->bufmgr, "printf", size, 4096);
  gpgpu->printf_info = printf_info;
  gpgpu->printf_output = bo;
  if (bo == NULL || drm_intel_bo_map(bo, true) != 0) return -1;
  memset(bo->virtual, 0, size);
  *(uint32_t *)bo->virtual = sizeof(uint32_t); /* bytes used, this number included */
  drm_intel_bo_unmap(bo);
  bind_buffer(gpgpu, bo, 0, size, bti, I965_SURFACEFORMAT_RAW);
  return 0;
}

void cl_gpgpu_print(cl_gpgpu gpgpu) {
  drm_intel_bo *bo = gpgpu->printf_output;
  if (bo == NULL || drm_intel_bo_map(bo, false) != 0) /* waits for the kernel */
    return;
  gbe_output_printf(gpgpu->printf_info, bo->virtual);
  drm_intel_bo_unmap(bo);
}

void cl_gpgpu_upload_curbes(cl_gpgpu gpgpu, const void *data, uint32_t size) {
  assert(size == gpgpu->ker.thread_n * gpgpu->ker.curbe_sz);
  memcpy(state(gpgpu)->curbe, data, size);
  for (uint32_t thread = 0; thread < gpgpu->ker.thread_n; thread++)
    for (uint32_t i = 0; i < gpgpu->buffer_n; i++)
      state_reloc(gpgpu,
                  offsetof(struct gpu_state, curbe) + thread * gpgpu->ker.curbe_sz + gpgpu->buffers[i].curbe_offset,
                  gpgpu->buffers[i].bo, gpgpu->buffers[i].offset, I915_GEM_DOMAIN_RENDER, I915_GEM_DOMAIN_RENDER);
}

static void write_descriptor(cl_gpgpu gpgpu) {
  const cl_gpgpu_kernel *ker = &gpgpu->ker;
  gen7_interface_descriptor_t *desc = &state(gpgpu)->descriptor;
  desc->desc4.curbe_read_len = ker->curbe_sz / 32;
  if (ker->use_slm) {
    uint32_t slm = 4096; /* the hardware has powers of two from 4 to 64 KB */
    while (slm < ker->slm_sz) slm *= 2;
    desc->desc5.group_threads_num = ker->thread_n;
    desc->desc5.barrier_enable = 1;
    desc->desc5.slm_sz = slm / 4096;
  }
  state_reloc(gpgpu, offsetof(struct gpu_state, descriptor.desc0), ker->bo, 0, I915_GEM_DOMAIN_INSTRUCTION, 0);
  state_reloc(gpgpu, offsetof(struct gpu_state, descriptor.desc2), gpgpu->batch,
              COMMANDS_SIZE + offsetof(struct gpu_state, samplers), I915_GEM_DOMAIN_SAMPLER, 0);
}

/**************************************************************************
 * Commands
 **************************************************************************/
static void emit(cl_gpgpu gpgpu, uint32_t value) {
  assert(gpgpu->batch_used + 4 <= COMMANDS_SIZE);
  *(uint32_t *)((char *)gpgpu->batch->virtual + gpgpu->batch_used) = value;
  gpgpu->batch_used += 4;
}

static void emit_reloc(cl_gpgpu gpgpu, drm_intel_bo *bo, uint32_t delta, uint32_t read, uint32_t write) {
  drm_intel_bo_emit_reloc(gpgpu->batch, gpgpu->batch_used, bo, delta, read, write);
  emit(gpgpu, bo->offset64 + delta);
}

static void emit_register(cl_gpgpu gpgpu, uint32_t reg, uint32_t value) {
  emit(gpgpu, CMD_LOAD_REGISTER_IMM | (3 - 2));
  emit(gpgpu, reg);
  emit(gpgpu, value);
}

static void emit_pipe_control(cl_gpgpu gpgpu, uint32_t flags) {
  emit(gpgpu, CMD_PIPE_CONTROL | (5 - 2));
  emit(gpgpu, flags);
  emit(gpgpu, 0);
  emit(gpgpu, 0);
  emit(gpgpu, 0);
}

/* Wait for the kernels before and write the caches to memory */
static void emit_flush(cl_gpgpu gpgpu) {
  const uint32_t render = PIPE_CONTROL_RENDER_FLUSH | PIPE_CONTROL_TEXTURE_INVALIDATE | PIPE_CONTROL_CS_STALL;
  if (gpgpu->drv->gen75) {
    emit_pipe_control(gpgpu, PIPE_CONTROL_DC_FLUSH | PIPE_CONTROL_CS_STALL);
    emit_pipe_control(gpgpu, render);
  } else
    emit_pipe_control(gpgpu, PIPE_CONTROL_DC_FLUSH | render);
}

static void emit_timestamp(cl_gpgpu gpgpu, int index) {
  if (gpgpu->timestamps == NULL) return;
  emit(gpgpu, CMD_PIPE_CONTROL | (5 - 2));
  emit(gpgpu, PIPE_CONTROL_WRITE_TIMESTAMP);
  emit_reloc(gpgpu, gpgpu->timestamps, PIPE_CONTROL_GLOBAL_GTT | index * sizeof(uint64_t), I915_GEM_DOMAIN_INSTRUCTION,
             I915_GEM_DOMAIN_INSTRUCTION);
  emit(gpgpu, 0);
  emit(gpgpu, 0);
}

/* Divide the L3 cache, local memory is a part of it */
static void emit_l3_config(cl_gpgpu gpgpu, bool use_slm) {
  if (IS_BAYTRAIL_T(gpgpu->drv->device_id)) {
    emit_register(gpgpu, GEN7_L3SQCREG1, 0x00D30000);
    /* KB of local memory, URB, data, read only: 64, 96, 16, 16 or 0, 128, 32, 32 */
    emit_register(gpgpu, GEN7_L3CNTLREG2, use_slm ? 0x01020021 : 0x02040040);
    emit_register(gpgpu, GEN7_L3CNTLREG3, 0);
  } else {
    if (gpgpu->drv->gen75 && gpgpu->drv->atomics_in_l3) {
      emit_register(gpgpu, HSW_SCRATCH1, 0);
      emit_register(gpgpu, HSW_ROW_CHICKEN3, 1 << 6 << 16);
    }
    emit_register(gpgpu, GEN7_L3SQCREG1, gpgpu->drv->gen75 ? 0x08800000 : 0x00A00000);
    emit_register(gpgpu, GEN7_L3CNTLREG2, use_slm ? 0x010000A1 : 0x02000030);
    emit_register(gpgpu, GEN7_L3CNTLREG3, use_slm ? 0x00040810 : 0x00040410);
  }
  emit_flush(gpgpu);
}

static void emit_base_address(cl_gpgpu gpgpu) {
  const uint32_t cache = cache_control(gpgpu);
  const uint32_t instruction = I915_GEM_DOMAIN_INSTRUCTION;
  emit(gpgpu, CMD_STATE_BASE_ADDRESS | (10 - 2));
  emit(gpgpu, cache << 8 | cache << 4 | BASE_ADDRESS_MODIFY); /* general */
  emit_reloc(gpgpu, gpgpu->batch, COMMANDS_SIZE | cache << 8 | cache << 4 | BASE_ADDRESS_MODIFY, instruction,
             instruction);                       /* surfaces */
  emit(gpgpu, cache << 8 | BASE_ADDRESS_MODIFY); /* dynamic: samplers, descriptor, constants */
  emit(gpgpu, cache << 8 | BASE_ADDRESS_MODIFY); /* indirect objects */
  emit(gpgpu, cache << 8 | BASE_ADDRESS_MODIFY); /* instructions */
  emit(gpgpu, BASE_ADDRESS_MODIFY);              /* upper bounds, 0 is none */
  emit(gpgpu, 0xfffff000 | BASE_ADDRESS_MODIFY); /* without this one the border color may be wrong */
  emit(gpgpu, BASE_ADDRESS_MODIFY);
  emit(gpgpu, BASE_ADDRESS_MODIFY);
}

static void emit_vfe_state(cl_gpgpu gpgpu) {
  emit(gpgpu, CMD_MEDIA_VFE_STATE | (8 - 2));
  if (gpgpu->scratch) {
    /* Ivy Bridge: KB - 1. Haswell: 2 KB << value */
    uint32_t size = gpgpu->scratch_size / 1024 - 1;
    if (gpgpu->drv->gen75) {
      assert((gpgpu->scratch_size & (gpgpu->scratch_size - 1)) == 0);
      for (size = 0; 2048u << size < gpgpu->scratch_size; size++);
    }
    emit_reloc(gpgpu, gpgpu->scratch, size, I915_GEM_DOMAIN_RENDER, I915_GEM_DOMAIN_RENDER);
  } else
    emit(gpgpu, 0);
  emit(gpgpu, (gpgpu->max_threads - 1) << 16 | VFE_RESET_GATEWAY_TIMER | VFE_BYPASS_GATEWAY | VFE_GPGPU_MODE);
  emit(gpgpu, 0);
  emit(gpgpu, curbe_size(&gpgpu->ker) / 32);
  emit(gpgpu, 0);
  emit(gpgpu, 0);
  emit(gpgpu, 0);
}

/* Load a part of the state: constants or the descriptor */
static void emit_load(cl_gpgpu gpgpu, uint32_t command, uint32_t offset, uint32_t size) {
  emit(gpgpu, command | (4 - 2));
  emit(gpgpu, 0);
  emit(gpgpu, size);
  emit_reloc(gpgpu, gpgpu->batch, COMMANDS_SIZE + offset, I915_GEM_DOMAIN_INSTRUCTION, 0);
}

static void emit_walker(cl_gpgpu gpgpu, uint32_t simd_width, const size_t global_wk_sz[3],
                        const size_t local_wk_sz[3]) {
  const size_t rest = local_wk_sz[0] * local_wk_sz[1] * local_wk_sz[2] % simd_width;
  assert(simd_width == 8 || simd_width == 16);
  assert(gpgpu->ker.thread_n <= 64);
  emit(gpgpu, CMD_GPGPU_WALKER | (11 - 2));
  emit(gpgpu, 0);
  emit(gpgpu, (simd_width == 16) << 30 | (gpgpu->ker.thread_n - 1));
  for (int dim = 0; dim < 3; dim++) {
    emit(gpgpu, 0); /* only the first row would begin with another number */
    emit(gpgpu, global_wk_sz[dim] / local_wk_sz[dim]);
  }
  emit(gpgpu, (1u << (rest ? rest : simd_width)) - 1); /* active lanes of the last thread in a group */
  emit(gpgpu, ~0u);

  emit(gpgpu, CMD_MEDIA_STATE_FLUSH | (2 - 2));
  emit(gpgpu, 0);
}

int cl_gpgpu_walker(cl_gpgpu gpgpu, uint32_t simd_width, const size_t global_wk_sz[3], const size_t local_wk_sz[3]) {
  write_descriptor(gpgpu);
  emit_flush(gpgpu);
  emit_l3_config(gpgpu, gpgpu->ker.use_slm);
  emit(gpgpu, CMD_PIPELINE_SELECT | PIPELINE_SELECT_GPGPU);
  emit_base_address(gpgpu);
  emit_vfe_state(gpgpu);
  if (gpgpu->ker.curbe_sz)
    emit_load(gpgpu, CMD_MEDIA_CURBE_LOAD, offsetof(struct gpu_state, curbe), curbe_size(&gpgpu->ker));
  emit_load(gpgpu, CMD_MEDIA_INTERFACE_DESCRIPTOR_LOAD, offsetof(struct gpu_state, descriptor),
            sizeof(gen7_interface_descriptor_t));
  emit_timestamp(gpgpu, 0);
  emit_walker(gpgpu, simd_width, global_wk_sz, local_wk_sz);
  if (!gpgpu->drv->gen75) emit_flush(gpgpu);
  emit_timestamp(gpgpu, 1);
  if (gpgpu->drv->gen75) {
    /* Without local memory again, for 3D */
    emit_flush(gpgpu);
    emit_l3_config(gpgpu, false);
  }
  if (gpgpu->batch_used % 8 == 0) emit(gpgpu, MI_NOOP); /* the length must be a multiple of 8 */
  emit(gpgpu, MI_BATCH_BUFFER_END);
  unmap_new(gpgpu, gpgpu->batch);
  return 0;
}

/* How many batches did Linux drop, because it had to reset the GPU? */
static uint32_t lost_batches(cl_driver drv, uint32_t *hung) {
  uint32_t resets, pending = 0;
  *hung = 0;
  drm_intel_get_reset_stats(drv->ctx, &resets, hung, &pending);
  return *hung + pending;
}

int cl_gpgpu_flush(cl_gpgpu gpgpu) {
  if (copy_constants(gpgpu) != 0) return -1;

  /* Linux resets the GPU, and this may freeze the computer, if all the work in its queue lasts longer than 2.5 to 5
   * seconds. So wait until only one launch is left. The GPU stays busy: to prepare a launch takes less time. */
  cl_driver drv = gpgpu->drv;
  pthread_mutex_lock(&drv->submit_lock);
  if (drv->in_flight[0]) drm_intel_bo_wait_rendering(drv->in_flight[0]);
  uint32_t hung;
  gpgpu->lost_batches = lost_batches(drv, &hung);
  if (hung) {
    /* It may hang again, and the programs that draw the desktop do not survive many resets */
    pthread_mutex_unlock(&drv->submit_lock);
    fprintf(stderr, "beignet: a kernel of this program made Linux reset the GPU, so no other one starts\n");
    return -1;
  }
  const int err = drm_intel_gem_bo_context_exec(gpgpu->batch, drv->ctx, gpgpu->batch_used, I915_EXEC_RENDER);
  if (err == 0) {
    drm_intel_bo_unreference(drv->in_flight[0]);
    drv->in_flight[0] = drv->in_flight[1];
    drv->in_flight[1] = gpgpu->batch;
    drm_intel_bo_reference(gpgpu->batch);
  }
  pthread_mutex_unlock(&drv->submit_lock);
  if (err == 0) return 0;
  fprintf(stderr, "beignet: the kernel driver did not accept the commands: %s\n", strerror(errno));
  return -1;
}

int cl_gpgpu_finish(cl_gpgpu gpgpu) {
  cl_driver drv = gpgpu->drv;
  drm_intel_bo_wait_rendering(gpgpu->batch);
  pthread_mutex_lock(&drv->submit_lock);
  for (size_t i = 0; i < ELEMENTS(drv->in_flight); i++)
    if (drv->in_flight[i] == gpgpu->batch) {
      drm_intel_bo_unreference(drv->in_flight[i]);
      drv->in_flight[i] = NULL;
    }
  pthread_mutex_unlock(&drv->submit_lock);
  uint32_t hung;
  if (lost_batches(drv, &hung) == gpgpu->lost_batches) return 0;
  fprintf(stderr, "beignet: Linux has reset the GPU, the results of this kernel are lost. Did it run for too long?\n");
  return -1;
}

/* The GPU counts with 32 bits, that is less than 6 minutes. The clock of the
 * processor tells the rest: which of the possible times is the nearest one. */
static uint64_t whole_time(uint32_t ticks) {
  static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
  static uint64_t last_ticks, last_host; /* a pair from the same moment, always a recent one */
  struct timespec now;

  clock_gettime(CLOCK_MONOTONIC, &now);
  const uint64_t host = now.tv_sec * 1000000000ull + now.tv_nsec;
  pthread_mutex_lock(&lock);
  if (last_host == 0) {
    last_ticks = (1ull << 32) + ticks; /* the first time is not 0 and there is a time before */
    last_host = host;
  }
  const uint64_t expected = last_ticks + (host - last_host) / TIMESTAMP_NS;
  const uint64_t whole = expected + (int32_t)(ticks - (uint32_t)expected);
  if (host - last_host > 60000000000ull && whole + 1000000000 / TIMESTAMP_NS > expected) {
    last_ticks = whole;
    last_host = host;
  }
  pthread_mutex_unlock(&lock);
  return whole * TIMESTAMP_NS;
}

/**************************************************************************
 * Time. Only 32 bits of the counter are the same everywhere
 **************************************************************************/
uint64_t cl_driver_get_timestamp(cl_driver drv) {
  uint64_t ticks = 0;
  drm_intel_reg_read(drv->bufmgr, TIMESTAMP_ADDR | I915_REG_READ_8B_WA, &ticks);
  return whole_time(ticks);
}

uint64_t cl_gpgpu_get_timestamp(cl_gpgpu gpgpu, int index) {
  uint64_t ticks = 0;
  if (gpgpu->timestamps == NULL || drm_intel_gem_bo_map_gtt(gpgpu->timestamps) != 0) return 0;
  ticks = ((const uint64_t *)gpgpu->timestamps->virtual)[index];
  drm_intel_gem_bo_unmap_gtt(gpgpu->timestamps);
  return whole_time(ticks);
}
