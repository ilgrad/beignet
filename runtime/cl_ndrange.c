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

#include "cl_ndrange.h"
#include "cl_command_queue.h"
#include "cl_context.h"
#include "cl_device_id.h"
#include "cl_image.h"
#include "cl_kernel.h"
#include "cl_mem.h"
#include "cl_program.h"
#include "cl_utils.h"

#include <assert.h>
#include <stdlib.h>
#include <string.h>

/* Where a buffer begins inside of its bo */
static size_t buffer_offset(cl_mem mem) {
  return mem->offset + (mem->type == CL_MEM_SUBBUFFER_TYPE ? ((struct _cl_mem_buffer *)mem)->sub_offset : 0);
}

static void bind_buffers(cl_kernel k, cl_gpgpu gpgpu) {
  for (cl_uint i = 0; i < k->arg_n; ++i) {
    const cl_mem mem = k->args[i].mem;
    if (mem == NULL || gbe_kernel_get_arg_type(k->opaque, i) != GBE_ARG_GLOBAL_PTR) continue;
    /* The kernel may use the buffer without its address (offset -1) */
    cl_gpgpu_bind_buf(gpgpu, mem->bo, gbe_kernel_get_curbe_offset(k->opaque, GBE_CURBE_KERNEL_ARGUMENT, i),
                      buffer_offset(mem), mem->size, gbe_kernel_get_arg_bti(k->opaque, i));
    const uint8_t view = gbe_kernel_get_arg_view(k->opaque, i);
    if (view) cl_gpgpu_bind_view(gpgpu, mem->bo, buffer_offset(mem), mem->size, view);
  }
  const uint32_t variables = gbe_kernel_get_variables_bti(k->opaque);
  if (variables)
    cl_gpgpu_bind_buf(gpgpu, k->program->variables, gbe_kernel_get_curbe_offset(k->opaque, GBE_CURBE_VARIABLES, 0), 0,
                      k->program->variables->size, variables);
  const uint32_t everything = gbe_kernel_get_global_memory_bti(k->opaque);
  if (everything) cl_gpgpu_bind_all_memory(gpgpu, everything);
}

static cl_int bind_images(cl_kernel k, cl_gpgpu gpgpu) {
  for (size_t i = 0; i < k->image_sz; i++) {
    const struct ImageInfo *info = &k->images[i];
    const cl_argument *arg = &k->args[info->arg_idx];
    const struct _cl_mem_image *image = cl_mem_image(arg->mem);
    cl_image_view view = arg->view;
    /* The sampler needs 4 times as long to put one number into all channels. The kernels of the driver that copy images
     * have a format of their own */
    if (cl_image_is_gray(&image->fmt) && view.intel_fmt == image->intel_fmt && !info->more_channels)
      view.intel_fmt = cl_image_get_intel_format(&(cl_image_format){CL_R, image->fmt.image_channel_data_type});
    const bool is_gray = image->fmt.image_channel_order == CL_R && image->fmt.image_channel_data_type == CL_UNORM_INT8;
    const struct {
      int32_t slot;
      uint32_t value;
    } values[] = {
        {info->wSlot, image->image_type == CL_MEM_OBJECT_IMAGE1D_BUFFER
                          ? ((const struct _cl_mem_buffer1d_image *)image)->size
                          : view.w},
        {info->hSlot, image->h},
        {info->depthSlot, image->depth},
        {info->channelOrderSlot, image->fmt.image_channel_order},
        {info->dataTypeSlot, image->fmt.image_channel_data_type},
    };
    /* For get_image_width() and so on */
    for (size_t j = 0; j < ELEMENTS(values); j++)
      if (values[j].slot >= 0) memcpy(k->curbe + values[j].slot, &values[j].value, sizeof(values[j].value));

    if (k->vme) {
      if (!is_gray) return CL_IMAGE_FORMAT_NOT_SUPPORTED;
      cl_gpgpu_bind_media_image(gpgpu, info->idx, image);
    } else
      cl_gpgpu_bind_image(gpgpu, info->idx, image, &view);
    if (info->layers) cl_gpgpu_bind_image_layers(gpgpu, info->layers, image, &view);
    if (info->words) {
      if (!cl_image_can_be_read_and_written(&image->fmt)) return CL_IMAGE_FORMAT_NOT_SUPPORTED;
      cl_gpgpu_bind_image_words(gpgpu, info->words, image, &view);
    }
  }
  return CL_SUCCESS;
}

/* Where the __constant arguments begin in the buffer of bind_constants() */
static size_t constants_start(cl_kernel k) {
  const size_t program_size = gbe_program_get_global_constant_size(k->program->opaque);
  return program_size ? ALIGN(program_size, 4) : 8; /* 0 is the null pointer */
}

static size_t constants_size(cl_kernel k) {
  size_t size = constants_start(k);
  for (cl_uint i = 0; i < k->arg_n; ++i)
    if (k->args[i].mem && gbe_kernel_get_arg_type(k->opaque, i) == GBE_ARG_CONSTANT_PTR)
      size = ALIGN(size, gbe_kernel_get_arg_align(k->opaque, i)) + k->args[i].mem->size;
  return size;
}

/* The sampler needs buffers that are not too large and start at a multiple of 16 */
static bool has_large_buffers(cl_kernel k) {
  for (cl_uint i = 0; i < k->arg_n; ++i) {
    const cl_mem mem = k->args[i].mem;
    if (mem && gbe_kernel_get_arg_type(k->opaque, i) == GBE_ARG_GLOBAL_PTR && gbe_kernel_get_arg_view(k->opaque, i) &&
        (mem->size > GBE_MAX_VIEW_SIZE || buffer_offset(mem) % 16 != 0))
      return true;
  }
  return constants_size(k) > GBE_MAX_VIEW_SIZE;
}

/* One buffer has the __constant data of the program and copies of all
 * __constant arguments. The kernel gets their offsets */
static cl_int bind_constants(cl_kernel k, cl_gpgpu gpgpu) {
  const gbe_program program = k->program->opaque;
  const size_t start = constants_start(k);
  size_t size = constants_size(k);

  if (gbe_program_get_global_constant_size(program) == 0 && size == start) return CL_SUCCESS;

  const cl_buffer bo = cl_gpgpu_alloc_constant_buffer(gpgpu, size, BTI_CONSTANT);
  if (bo == NULL || drm_intel_bo_map(bo, true) != 0) return CL_OUT_OF_RESOURCES;
  gbe_program_get_global_constant_data(program, bo->virtual);
  const uint32_t *places;
  const size_t n = gbe_program_get_constant_addresses(program, &places);
  const cl_int err = cl_program_add_addresses(k->program, bo, places, n);
  if (err != CL_SUCCESS) return err;
  drm_intel_bo_unmap(bo);

  size = start;
  for (cl_uint i = 0; i < k->arg_n; ++i) {
    const cl_mem mem = k->args[i].mem;
    if (mem == NULL || gbe_kernel_get_arg_type(k->opaque, i) != GBE_ARG_CONSTANT_PTR) continue;
    const int32_t curbe_offset = gbe_kernel_get_curbe_offset(k->opaque, GBE_CURBE_KERNEL_ARGUMENT, i);
    size = ALIGN(size, gbe_kernel_get_arg_align(k->opaque, i));
    if (curbe_offset >= 0) {
      const uint32_t offset = size;
      memcpy(k->curbe + curbe_offset, &offset, sizeof(offset));
      if (cl_gpgpu_copy_constant(gpgpu, mem->bo, buffer_offset(mem), size, mem->size) != 0)
        return CL_OUT_OF_HOST_MEMORY;
    }
    size += mem->size;
  }
  return CL_SUCCESS;
}

/* Values for get_global_size() and so on */
static void set_sizes(cl_kernel k, const cl_ndrange *range, size_t thread_n) {
  const struct {
    enum gbe_curbe_type type;
    size_t value;
  } values[] = {
      {GBE_CURBE_LOCAL_SIZE_X, range->part_local_sz[0]},
      {GBE_CURBE_LOCAL_SIZE_Y, range->part_local_sz[1]},
      {GBE_CURBE_LOCAL_SIZE_Z, range->part_local_sz[2]},
      {GBE_CURBE_ENQUEUED_LOCAL_SIZE_X, range->local_sz[0]},
      {GBE_CURBE_ENQUEUED_LOCAL_SIZE_Y, range->local_sz[1]},
      {GBE_CURBE_ENQUEUED_LOCAL_SIZE_Z, range->local_sz[2]},
      {GBE_CURBE_GLOBAL_SIZE_X, range->global_sz[0]},
      {GBE_CURBE_GLOBAL_SIZE_Y, range->global_sz[1]},
      {GBE_CURBE_GLOBAL_SIZE_Z, range->global_sz[2]},
      {GBE_CURBE_GLOBAL_OFFSET_X, range->global_off[0]},
      {GBE_CURBE_GLOBAL_OFFSET_Y, range->global_off[1]},
      {GBE_CURBE_GLOBAL_OFFSET_Z, range->global_off[2]},
      {GBE_CURBE_GROUP_NUM_X, (range->global_sz[0] + range->local_sz[0] - 1) / range->local_sz[0]},
      {GBE_CURBE_GROUP_NUM_Y, (range->global_sz[1] + range->local_sz[1] - 1) / range->local_sz[1]},
      {GBE_CURBE_GROUP_NUM_Z, (range->global_sz[2] + range->local_sz[2] - 1) / range->local_sz[2]},
      {GBE_CURBE_GROUP_OFFSET_X, range->part_group_off[0]},
      {GBE_CURBE_GROUP_OFFSET_Y, range->part_group_off[1]},
      {GBE_CURBE_GROUP_OFFSET_Z, range->part_group_off[2]},
      {GBE_CURBE_THREAD_NUM, thread_n},
      {GBE_CURBE_WORK_DIM, range->work_dim},
  };
  for (size_t i = 0; i < ELEMENTS(values); i++) {
    const int32_t offset = gbe_kernel_get_curbe_offset(k->opaque, values[i].type, 0);
    const uint32_t value = values[i].value;
    if (offset >= 0) memcpy(k->curbe + offset, &value, sizeof(value));
  }
}

/* Give every __local argument its place, returns the size of all local memory */
static size_t set_local_offsets(cl_kernel k) {
  size_t size = gbe_kernel_get_slm_size(k->opaque);

  for (cl_uint i = 0; i < k->arg_n; ++i) {
    if (gbe_kernel_get_arg_type(k->opaque, i) != GBE_ARG_LOCAL_PTR) continue;
    const int32_t curbe_offset = gbe_kernel_get_curbe_offset(k->opaque, GBE_CURBE_KERNEL_ARGUMENT, i);
    if (curbe_offset < 0) /* not used */
      continue;
    /* Address 0 is NULL. Only an argument that wants all of the memory gets it */
    if (size == 0 && k->args[i].local_sz < LOCAL_MEM_SIZE) size = 4;
    const uint32_t offset = ALIGN(size, gbe_kernel_get_arg_align(k->opaque, i));
    memcpy(k->curbe + curbe_offset, &offset, sizeof(offset));
    size = offset + k->args[i].local_sz;
  }
  return size;
}

/* The constants of all threads: a copy of the curbe plus what is different in each thread */
static char *make_curbes(cl_kernel k, const size_t local_sz[3], size_t simd, size_t thread_n) {
  const int32_t id_offsets[] = {gbe_kernel_get_curbe_offset(k->opaque, GBE_CURBE_LOCAL_ID_X, 0),
                                gbe_kernel_get_curbe_offset(k->opaque, GBE_CURBE_LOCAL_ID_Y, 0),
                                gbe_kernel_get_curbe_offset(k->opaque, GBE_CURBE_LOCAL_ID_Z, 0)};
  const int32_t ip_offset = gbe_kernel_get_curbe_offset(k->opaque, GBE_CURBE_BLOCK_IP, 0);
  const int32_t dw_ip_offset = gbe_kernel_get_curbe_offset(k->opaque, GBE_CURBE_DW_BLOCK_IP, 0);
  const int32_t thread_offset = gbe_kernel_get_curbe_offset(k->opaque, GBE_CURBE_THREAD_ID, 0);
  const uint32_t *order = gbe_kernel_get_lane_order(k->opaque);
  const size_t items = local_sz[0] * local_sz[1] * local_sz[2];
  char *curbes = malloc(thread_n * k->curbe_sz);

  for (size_t thread = 0; curbes && thread < thread_n; ++thread) {
    char *curbe = curbes + thread * k->curbe_sz;
    memcpy(curbe, k->curbe, k->curbe_sz);
    if (thread_offset >= 0) *(uint32_t *)(curbe + thread_offset) = thread;
    for (size_t lane = 0; lane < simd; ++lane) {
      const size_t id = thread * simd + lane;
      /* The lanes after the last item start behind the end of the program */
      const uint16_t block = id < items ? 0 : 0xffff;
      size_t rest = id;
      for (int i = 0; i < 3; rest /= local_sz[order[i++]])
        if (id_offsets[order[i]] >= 0) ((uint32_t *)(curbe + id_offsets[order[i]]))[lane] = rest % local_sz[order[i]];
      if (ip_offset >= 0) ((uint16_t *)(curbe + ip_offset))[lane] = block;
      if (dw_ip_offset >= 0) ((uint32_t *)(curbe + dw_ip_offset))[lane] = block;
    }
  }
  return curbes;
}

/* Nobody knows how much a kernel prints: 16 numbers per work item and printf(), 1 to 16 MB */
static int set_printf(cl_kernel k, cl_gpgpu gpgpu, const size_t global_sz[3]) {
  const uint32_t n = gbe_kernel_get_printf_num(k->opaque);
  const size_t size = global_sz[0] * global_sz[1] * global_sz[2] * n * 16 * sizeof(uint32_t);
  return n == 0 ? 0
                : cl_gpgpu_set_printf(gpgpu, gbe_dup_printfset(k->opaque), MIN(MAX(size, MB), 16 * MB),
                                      gbe_kernel_get_printf_bti(k->opaque));
}

static size_t threads_per_group(cl_kernel k, const size_t local_sz[3]) {
  const uint32_t simd = gbe_kernel_get_simd_width(k->opaque);
  return (local_sz[0] * local_sz[1] * local_sz[2] + simd - 1) / simd;
}

double cl_ndrange_threads(const cl_ndrange *range, cl_kernel k) {
  double threads = threads_per_group(k, range->local_sz);
  for (int d = 0; d < 3; d++) threads *= (range->global_sz[d] + range->local_sz[d] - 1) / range->local_sz[d];
  return threads;
}

/* The work groups of the next kind: how many, their size and the number of the first one */
static bool get_groups(const cl_ndrange *range, size_t n[3], size_t size[3], size_t first[3]) {
  for (int d = 0; d < 3; d++) {
    const size_t global = range->global_sz[d], local = range->local_sz[d];
    const bool rest = range->kind >> d & 1;
    size[d] = rest ? global % local : local;
    n[d] = rest ? size[d] > 0 : global / local;
    first[d] = rest ? global / local : 0;
  }
  return n[0] > 0 && n[1] > 0 && n[2] > 0;
}

size_t cl_ndrange_next(cl_ndrange *range, cl_kernel k, size_t max_threads) {
  size_t n[3], size[3], first[3], part[3] = {1, 1, 1};
  size_t *const next = range->next;

  while (!get_groups(range, n, size, first)) range->kind++;
  const size_t threads = threads_per_group(k, size);
  const size_t max_groups = MAX(max_threads / threads, 1);

  /* Whole slices, else whole rows, else a part of a row */
  if (next[0] > 0 || max_groups < n[0])
    part[0] = MIN(n[0] - next[0], max_groups);
  else {
    part[0] = n[0];
    if (next[1] > 0 || max_groups / n[0] < n[1])
      part[1] = MIN(n[1] - next[1], max_groups / n[0]);
    else {
      part[1] = n[1];
      part[2] = MIN(n[2] - next[2], max_groups / n[0] / n[1]);
    }
  }
  for (int d = 0; d < 3; d++) {
    range->part_group_off[d] = first[d] + next[d];
    range->part_global_sz[d] = part[d] * size[d];
    range->part_local_sz[d] = size[d];
  }

  next[0] += part[0];
  if (next[0] == n[0]) next[0] = 0, next[1] += part[1];
  if (next[1] == n[1]) next[1] = 0, next[2] += part[2];
  if (next[2] == n[2]) {
    next[2] = 0;
    do range->kind++;
    while (!cl_ndrange_at_end(range) && !get_groups(range, n, size, first));
  }
  return threads * part[0] * part[1] * part[2];
}

cl_gpgpu cl_ndrange_new(cl_command_queue queue, cl_kernel k, const cl_ndrange *range, bool with_time, cl_int *err) {
  const cl_device_id device = queue->ctx->device;
  const size_t *const local_sz = range->part_local_sz;
  const size_t items = local_sz[0] * local_sz[1] * local_sz[2];
  const uint32_t simd = gbe_kernel_get_simd_width(k->opaque);
  const uint32_t scratch_size = gbe_kernel_get_scratch_size(k->opaque);
  const bool large_buffers = has_large_buffers(k);
  cl_gpgpu_kernel kernel = {.bo = large_buffers ? cl_kernel_get_large_bo(k) : k->bo,
                            .large_buffers = large_buffers,
                            .use_blocks = large_buffers || gbe_kernel_use_blocks(k->opaque),
                            .curbe_sz = k->curbe_sz,
                            .thread_n = (items + simd - 1) / simd,
                            .use_slm = gbe_kernel_use_slm(k->opaque)};
  cl_gpgpu gpgpu;
  char *curbes;

  for (cl_uint i = 0; i < k->arg_n; ++i)
    if (!k->args[i].is_set) {
      *err = CL_INVALID_KERNEL_ARGS;
      return NULL;
    }
  if (items > cl_get_kernel_max_wg_sz(k)) {
    *err = CL_INVALID_WORK_GROUP_SIZE;
    return NULL;
  }
  set_sizes(k, range, kernel.thread_n);
  kernel.slm_sz = set_local_offsets(k);
  *err = CL_OUT_OF_RESOURCES;
  if (kernel.bo == NULL || kernel.slm_sz > LOCAL_MEM_SIZE || scratch_size > device->scratch_mem_size) return NULL;

  gpgpu = cl_gpgpu_new(queue->ctx->drv, device->max_compute_unit * device->max_thread_per_unit, &kernel, with_time);
  if (gpgpu == NULL) return NULL;
  bind_buffers(k, gpgpu);
  *err = bind_images(k, gpgpu);
  if (*err == CL_SUCCESS) *err = bind_constants(k, gpgpu);
  if (*err != CL_SUCCESS) goto error;
  if (k->vme)
    cl_gpgpu_bind_vme(gpgpu, k->accel);
  else
    cl_gpgpu_bind_samplers(gpgpu, k->samplers, k->sampler_sz);

  *err = CL_OUT_OF_RESOURCES;
  if (set_printf(k, gpgpu, range->part_global_sz) != 0 || cl_gpgpu_set_scratch(gpgpu, scratch_size) != 0 ||
      cl_gpgpu_set_stack(gpgpu, gbe_kernel_get_stack_size(k->opaque), simd, BTI_PRIVATE) != 0)
    goto error;
  curbes = make_curbes(k, local_sz, simd, kernel.thread_n);
  if (curbes == NULL) goto error;
  cl_gpgpu_upload_curbes(gpgpu, curbes, kernel.thread_n * k->curbe_sz);
  free(curbes);
  if (cl_gpgpu_walker(gpgpu, simd, range->part_global_sz, local_sz) != 0) goto error;
  *err = CL_SUCCESS;
  return gpgpu;

error:
  cl_gpgpu_delete(gpgpu);
  return NULL;
}
