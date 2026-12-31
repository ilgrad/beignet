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

#include "cl_mem.h"
#include "cl_image.h"
#include "cl_context.h"
#include "cl_utils.h"
#include "cl_device_id.h"
#include "cl_driver.h"
#include "cl_kernel.h"
#include "cl_ndrange.h"
#include "cl_command_queue.h"
#include "cl_enqueue.h"
#include "cl_event.h"
#include "ocl_pipe_layout.h"

#include "CL/cl.h"
#include "CL/cl_intel.h"
#include <emmintrin.h>
#include <i915_drm.h>
#include <stdlib.h>
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <math.h>

/* The groups of flags of which an object has one at most */
#define ACCESS_FLAGS (CL_MEM_READ_WRITE | CL_MEM_WRITE_ONLY | CL_MEM_READ_ONLY)
#define HOST_ACCESS_FLAGS (CL_MEM_HOST_WRITE_ONLY | CL_MEM_HOST_READ_ONLY | CL_MEM_HOST_NO_ACCESS)
#define HOST_PTR_FLAGS (CL_MEM_USE_HOST_PTR | CL_MEM_ALLOC_HOST_PTR | CL_MEM_COPY_HOST_PTR)

static bool has_one_at_most(cl_mem_flags flags) { return (flags & (flags - 1)) == 0; }

/* "more": flags beside those that every object can have */
static bool are_flags_valid(cl_mem_flags flags, cl_mem_flags more) {
  return !(flags & ~(ACCESS_FLAGS | HOST_ACCESS_FLAGS | HOST_PTR_FLAGS | more)) &&
         has_one_at_most(flags & ACCESS_FLAGS) && has_one_at_most(flags & HOST_ACCESS_FLAGS) &&
         !(flags & CL_MEM_USE_HOST_PTR && flags & (CL_MEM_ALLOC_HOST_PTR | CL_MEM_COPY_HOST_PTR));
}

/* What the program may do with an object that uses the memory of another object */
static bool is_access_allowed(cl_mem_flags parent, cl_mem_flags flags) {
  return !(parent & CL_MEM_WRITE_ONLY && flags & (CL_MEM_READ_WRITE | CL_MEM_READ_ONLY)) &&
         !(parent & CL_MEM_READ_ONLY && flags & (CL_MEM_READ_WRITE | CL_MEM_WRITE_ONLY)) &&
         !(parent & CL_MEM_HOST_WRITE_ONLY && flags & CL_MEM_HOST_READ_ONLY) &&
         !(parent & CL_MEM_HOST_READ_ONLY && flags & CL_MEM_HOST_WRITE_ONLY) &&
         !(parent & CL_MEM_HOST_NO_ACCESS && flags & (CL_MEM_HOST_READ_ONLY | CL_MEM_HOST_WRITE_ONLY));
}

/* Without own flags for the access the object has those of the parent */
static cl_mem_flags add_parent_access(cl_mem_flags parent, cl_mem_flags flags) {
  if (!(flags & ACCESS_FLAGS)) flags |= parent & ACCESS_FLAGS;
  if (!(flags & HOST_ACCESS_FLAGS)) flags |= parent & HOST_ACCESS_FLAGS;
  return flags;
}

cl_mem_object_type cl_get_mem_object_type(cl_mem mem) {
  return IS_IMAGE(mem)                   ? cl_mem_image(mem)->image_type
         : mem->type == CL_MEM_PIPE_TYPE ? CL_MEM_OBJECT_PIPE
                                         : CL_MEM_OBJECT_BUFFER;
}

/* The page with the first byte of the memory. The GPU gets whole pages */
static void *page_of(void *ptr) { return (void *)((uintptr_t)ptr & ~(uintptr_t)(getpagesize() - 1)); }

/* Allocate and initialize the structure itself */
cl_mem cl_mem_allocate(enum cl_mem_type type, cl_context ctx, cl_mem_flags flags) {
  static const size_t sizes[] = {
      [CL_MEM_BUFFER_TYPE] = sizeof(struct _cl_mem_buffer),
      [CL_MEM_SUBBUFFER_TYPE] = sizeof(struct _cl_mem_buffer),
      [CL_MEM_PIPE_TYPE] = sizeof(struct _cl_mem_pipe),
      [CL_MEM_IMAGE_TYPE] = sizeof(struct _cl_mem_image),
      [CL_MEM_GL_IMAGE_TYPE] = sizeof(struct _cl_mem_gl_image),
      [CL_MEM_BUFFER1D_IMAGE_TYPE] = sizeof(struct _cl_mem_buffer1d_image),
  };
  cl_mem mem = calloc(1, sizes[type]);

  if (mem == NULL) return NULL;
  CL_OBJECT_INIT_BASE(mem, CL_OBJECT_MEM_MAGIC);
  list_init(&mem->dstr_cb_head);
  mem->type = type;
  mem->flags = flags;
  if (type == CL_MEM_BUFFER_TYPE) pthread_mutex_init(&((struct _cl_mem_buffer *)mem)->sub_lock, NULL);
  cl_context_add_mem(ctx, mem);
  return mem;
}

/* Let the GPU use the memory of the application if that is possible */
static void use_host_memory(cl_mem mem, cl_context ctx, size_t size, void *host_ptr) {
  const size_t page = getpagesize();

  if (!ctx->device->host_unified_memory) return;
  if (mem->flags & CL_MEM_USE_HOST_PTR) {
    if ((uintptr_t)host_ptr % CACHELINE_SIZE != 0 || size % CACHELINE_SIZE != 0) return;
    mem->offset = (char *)host_ptr - (char *)page_of(host_ptr);
    mem->bo = cl_buffer_alloc_userptr(ctx->drv, page_of(host_ptr), ALIGN(mem->offset + size, page));
    if (mem->bo == NULL) mem->offset = 0;
  } else if (mem->flags & CL_MEM_ALLOC_HOST_PTR) {
    mem->host_ptr = aligned_alloc(page, ALIGN(size, page));
    if (mem->host_ptr) mem->bo = cl_buffer_alloc_userptr(ctx->drv, mem->host_ptr, ALIGN(size, page));
    if (mem->bo == NULL) {
      free(mem->host_ptr);
      mem->host_ptr = NULL;
    }
  }
  mem->is_userptr = mem->bo != NULL;
}

cl_int cl_mem_is_valid(cl_mem mem, cl_context ctx) {
  cl_int err = CL_INVALID_MEM_OBJECT;
  list_node *pos;

  CL_OBJECT_LOCK(ctx);
  list_for_each (pos, &ctx->mem_objects)
    if (list_entry(pos, _cl_base_object, node) == (cl_base_object)mem) {
      err = CL_OBJECT_IS_MEM(mem) ? CL_SUCCESS : CL_INVALID_MEM_OBJECT;
      break;
    }
  CL_OBJECT_UNLOCK(ctx);
  return err;
}

cl_mem cl_mem_new_buffer(cl_context ctx, cl_mem_flags flags, size_t sz, void *data, cl_int *errcode_ret) {
  /* Possible mem type combination:
       CL_MEM_ALLOC_HOST_PTR
       CL_MEM_ALLOC_HOST_PTR | CL_MEM_COPY_HOST_PTR
       CL_MEM_USE_HOST_PTR
       CL_MEM_COPY_HOST_PTR   */

  cl_int err = CL_SUCCESS;
  cl_mem mem = NULL;

  if (UNLIKELY(sz == 0)) {
    err = CL_INVALID_BUFFER_SIZE;
    goto error;
  }

  INVALID_VALUE_IF(!are_flags_valid(flags, 0));
  if ((data != NULL) != ((flags & (CL_MEM_COPY_HOST_PTR | CL_MEM_USE_HOST_PTR)) != 0)) {
    err = CL_INVALID_HOST_PTR;
    goto error;
  }

  if (UNLIKELY(sz > ctx->device->max_mem_alloc_size)) {
    err = CL_INVALID_BUFFER_SIZE;
    goto error;
  }

  /* HSW: Byte scattered Read/Write has limitation that
     the buffer size must be a multiple of 4 bytes. */
  const size_t data_size = sz;
  sz = ALIGN(sz, 4);

  TRY_ALLOC(mem, cl_mem_allocate(CL_MEM_BUFFER_TYPE, ctx, flags));
  mem->size = sz;
  use_host_memory(mem, ctx, sz, data);
  if (mem->bo == NULL) mem->bo = drm_intel_bo_alloc(ctx->drv->bufmgr, "buffer", sz, 64);
  if (mem->bo == NULL) {
    err = CL_MEM_OBJECT_ALLOCATION_FAILURE;
    goto error;
  }

  if (flags & CL_MEM_COPY_HOST_PTR && mem->is_userptr)
    memcpy(mem->host_ptr, data, data_size);
  else if (data && !mem->is_userptr) {
    memcpy(cl_mem_map(mem, 1), data, data_size);
    cl_mem_unmap(mem);
  }
  if (flags & CL_MEM_USE_HOST_PTR) mem->host_ptr = data;

exit:
  if (errcode_ret) *errcode_ret = err;
  return mem;
error:
  cl_mem_delete(mem);
  mem = NULL;
  goto exit;
}

cl_mem cl_mem_new_pipe(cl_context ctx, cl_mem_flags flags, cl_uint packet_size, cl_uint max_packets,
                       cl_int *errcode_ret) {
  cl_int err = CL_SUCCESS;
  cl_mem mem = NULL;
  const uint64_t size = PIPE_PACKETS_OFFSET + (uint64_t)packet_size * max_packets;

  INVALID_VALUE_IF(flags & ~(cl_mem_flags)(CL_MEM_READ_WRITE | CL_MEM_HOST_NO_ACCESS));
  if (packet_size == 0 || packet_size > PIPE_MAX_PACKET_SIZE || max_packets == 0) {
    err = CL_INVALID_PIPE_SIZE;
    goto error;
  }
  if (size <= ctx->device->max_mem_alloc_size) {
    TRY_ALLOC(mem, cl_mem_allocate(CL_MEM_PIPE_TYPE, ctx, flags ? flags : CL_MEM_READ_WRITE | CL_MEM_HOST_NO_ACCESS));
    mem->size = ALIGN(size, 4);
    mem->bo = drm_intel_bo_alloc(ctx->drv->bufmgr, "pipe", mem->size, 64);
  }
  cl_uint *numbers = mem && mem->bo ? cl_mem_map(mem, 1) : NULL;
  if (numbers == NULL) {
    err = CL_MEM_OBJECT_ALLOCATION_FAILURE;
    goto error;
  }
  numbers[PIPE_READ_POSITION] = numbers[PIPE_WRITE_POSITION] = 0;
  numbers[PIPE_MAX_PACKETS] = max_packets;
  cl_mem_unmap(mem);
  ((struct _cl_mem_pipe *)mem)->packet_size = packet_size;
  ((struct _cl_mem_pipe *)mem)->max_packets = max_packets;

exit:
  if (errcode_ret) *errcode_ret = err;
  return mem;
error:
  cl_mem_delete(mem);
  mem = NULL;
  goto exit;
}

cl_mem cl_mem_new_sub_buffer(cl_mem buffer, cl_mem_flags flags, cl_buffer_create_type create_type,
                             const void *create_info, cl_int *errcode_ret) {
  cl_int err = CL_SUCCESS;
  cl_mem mem = NULL;
  struct _cl_mem_buffer *sub_buf = NULL;

  if (buffer->type != CL_MEM_BUFFER_TYPE) {
    err = CL_INVALID_MEM_OBJECT;
    goto error;
  }

  const cl_buffer_region *info = create_info;
  INVALID_VALUE_IF(create_type != CL_BUFFER_CREATE_TYPE_REGION || !info || flags & HOST_PTR_FLAGS ||
                   !are_flags_valid(flags, 0) || !is_access_allowed(buffer->flags, flags));
  flags = add_parent_access(buffer->flags, flags) | (buffer->flags & HOST_PTR_FLAGS);
  if (!info->size) {
    err = CL_INVALID_BUFFER_SIZE;
    goto error;
  }
  INVALID_VALUE_IF(info->origin > buffer->size || info->size > buffer->size - info->origin);

  if (info->origin % (MEM_BASE_ADDR_ALIGN / 8)) {
    err = CL_MISALIGNED_SUB_BUFFER_OFFSET;
    goto error;
  }

  TRY_ALLOC(mem, cl_mem_allocate(CL_MEM_SUBBUFFER_TYPE, buffer->ctx, flags));
  sub_buf = (struct _cl_mem_buffer *)mem;
  mem->offset = buffer->offset;
  mem->is_userptr = buffer->is_userptr;
  sub_buf->parent = (struct _cl_mem_buffer *)buffer;

  cl_mem_add_ref(buffer);
  /* Append the buffer in the parent buffer list */
  pthread_mutex_lock(&((struct _cl_mem_buffer *)buffer)->sub_lock);
  sub_buf->sub_next = ((struct _cl_mem_buffer *)buffer)->subs;
  if (((struct _cl_mem_buffer *)buffer)->subs != NULL) ((struct _cl_mem_buffer *)buffer)->subs->sub_prev = sub_buf;
  ((struct _cl_mem_buffer *)buffer)->subs = sub_buf;
  pthread_mutex_unlock(&((struct _cl_mem_buffer *)buffer)->sub_lock);

  mem->bo = buffer->bo;
  mem->size = info->size;
  sub_buf->sub_offset = info->origin;
  if (buffer->flags & CL_MEM_USE_HOST_PTR || buffer->flags & CL_MEM_COPY_HOST_PTR ||
      buffer->flags & CL_MEM_ALLOC_HOST_PTR) {
    mem->host_ptr = buffer->host_ptr;
  }

exit:
  if (errcode_ret) *errcode_ret = err;
  return mem;
error:
  cl_mem_delete(mem);
  mem = NULL;
  goto exit;
}

/* Move a buffer with all its sub-buffers to other memory */
static void replace_memory(struct _cl_mem_buffer *buffer, cl_buffer bo) {
  drm_intel_bo_reference(bo);
  drm_intel_bo_unreference(buffer->base.bo);
  buffer->base.bo = bo;
  buffer->base.offset = 0;
  buffer->base.is_userptr = 0;
  pthread_mutex_lock(&buffer->sub_lock);
  for (struct _cl_mem_buffer *sub = buffer->subs; sub; sub = sub->sub_next) {
    sub->base.bo = bo;
    sub->base.offset = 0;
    sub->base.is_userptr = 0;
  }
  pthread_mutex_unlock(&buffer->sub_lock);
}

/* Copy a row between the memory of the program and an image with tiles of the kind X. Such a tile is a page with 8 rows
   of 512 bytes. "swizzled": the hardware exchanges the cache lines of a pair in every second and third row of four. */
static void copy_tiled_row(char *tiles, size_t pitch, size_t row, size_t x, char *ptr, size_t size, cl_bool write,
                           cl_bool swizzled) {
  char *first = tiles + row / 8 * 8 * pitch + row % 8 * 512;
  const size_t flip = swizzled && ((row ^ row >> 1) & 1) ? 64 : 0, unit = flip ? 64 : 512;

  for (size_t n; size; x += n, ptr += n, size -= n) {
    n = unit - x % unit;
    if (n > size) n = size;
    char *tile = first + x / 512 * 4096 + (x % 512 ^ flip);
    if (!write)
      memcpy(ptr, tile, n);
    else if ((x | n) % 16)
      memcpy(tile, ptr, n);
    else /* past the cache, which would read the old pixels first */
      for (size_t i = 0; i < n; i += 16)
        _mm_stream_si128((__m128i *)(tile + i), _mm_loadu_si128((const __m128i *)(ptr + i)));
  }
}

cl_int cl_mem_transfer_image(struct _cl_mem_image *image, const size_t *origin, const size_t *region, void *ptr,
                             size_t row_pitch, size_t slice_pitch, cl_bool write) {
  cl_mem mem = &image->base;
  uint32_t tiling, swizzle;
  drm_intel_bo_get_tiling(mem->bo, &tiling, &swizzle);
  const cl_bool swizzled = swizzle == I915_BIT_6_SWIZZLE_9_10;
  /* The graphics aperture makes images linear, but the processor reads it without its cache, at 170 MB/s */
  const cl_bool tiled =
      image->tiling == CL_TILE_X && !image->offset && (swizzled || swizzle == I915_BIT_6_SWIZZLE_NONE);
  char *base = tiled ? cl_mem_map(mem, write) : cl_mem_map_auto(mem, write);
  if (base == NULL) return CL_MAP_FAILURE;

  const size_t slice_rows = image->slice_pitch / image->row_pitch, x = image->bpp * origin[0];
  size_t size = image->bpp * region[0], rows = region[1];
  if (!tiled && size == row_pitch && size == image->row_pitch) { /* no gaps */
    size *= rows;
    rows = 1;
  }
  for (size_t z = 0; z < region[2]; z++)
    for (size_t y = 0; y < rows; y++) {
      const size_t row = (origin[2] + z) * slice_rows + origin[1] + y;
      char *host = (char *)ptr + z * slice_pitch + y * row_pitch;
      if (tiled)
        copy_tiled_row(base, image->row_pitch, row, x, host, size, write, swizzled);
      else {
        char *linear = base + image->offset + row * image->row_pitch + x;
        memcpy(write ? linear : host, write ? host : linear, size);
      }
    }
  _mm_sfence();
  return cl_mem_unmap_auto(mem);
}

/* The data of a new image */
static cl_int set_image_data(struct _cl_mem_image *image, size_t row_pitch, size_t slice_pitch, void *ptr) {
  const size_t origin[3] = {0, 0, 0}, region[3] = {image->w, image->h, image->depth};
  return cl_mem_transfer_image(image, origin, region, ptr, row_pitch, slice_pitch, CL_TRUE);
}

/* An image with memory of its own */
static cl_mem new_image_mem(enum cl_mem_type type, cl_context ctx, cl_mem_flags flags, size_t size,
                            cl_image_tiling_t tiling) {
  cl_mem mem = cl_mem_allocate(type, ctx, flags);

  if (mem == NULL) return NULL;
  mem->size = size;
  mem->bo = drm_intel_bo_alloc(ctx->drv->bufmgr, "image", size, tiling == CL_NO_TILE ? 64 : 4096);
  if (mem->bo == NULL) {
    cl_mem_delete(mem);
    return NULL;
  }
  return mem;
}

static cl_mem _cl_mem_new_image(cl_context ctx, cl_mem_flags flags, const cl_image_format *fmt,
                                const cl_mem_object_type image_type, size_t w, size_t h, size_t depth, size_t pitch,
                                size_t slice_pitch,
                                void *data,    //pointer from application
                                cl_mem buffer, //for image2D from buffer
                                cl_int *errcode_ret) {
  cl_int err = CL_SUCCESS;
  cl_mem mem = NULL;
  uint32_t bpp = 0, intel_fmt = INTEL_UNSUPPORTED_FORMAT;
  size_t sz = 0, aligned_pitch = 0, aligned_slice_pitch = 0, aligned_h = 0;
  size_t origin_width = w; // for image1d buffer work around.
  cl_image_tiling_t tiling = CL_NO_TILE;
  const bool is_view_of_buffer = buffer != NULL && !IS_IMAGE(buffer);

  /* Check flags consistency */
  if (UNLIKELY((flags & (CL_MEM_COPY_HOST_PTR | CL_MEM_USE_HOST_PTR)) && data == NULL)) {
    err = CL_INVALID_HOST_PTR;
    goto error;
  }

  /* Get the size of each pixel */
  if (UNLIKELY((err = cl_image_byte_per_pixel(fmt, &bpp)) != CL_SUCCESS)) goto error;

  /* Only a sub-set of the formats are supported */
  intel_fmt = cl_image_get_intel_format(fmt);
  if (UNLIKELY(intel_fmt == INTEL_UNSUPPORTED_FORMAT ||
               (fmt->image_channel_order == CL_DEPTH && !cl_image_can_have_depth(image_type)))) {
    err = CL_IMAGE_FORMAT_NOT_SUPPORTED;
    goto error;
  }

  const bool is_1d_array = image_type == CL_MEM_OBJECT_IMAGE1D_ARRAY;
  const bool has_slices =
      is_1d_array || image_type == CL_MEM_OBJECT_IMAGE2D_ARRAY || image_type == CL_MEM_OBJECT_IMAGE3D;
  err = CL_INVALID_IMAGE_SIZE;
  if (image_type == CL_MEM_OBJECT_IMAGE1D_BUFFER) {
    /* w is the size of the whole buffer here, the caller checked the size of the image. It can be larger than an image
     * may be, so it becomes a 2D image */
    h = (w + IMAGE_MAX_SIZE - 1) / IMAGE_MAX_SIZE;
    w = MIN(w, IMAGE_MAX_SIZE);
  } else if (image_type == CL_MEM_OBJECT_IMAGE1D || is_1d_array)
    h = 1;
  else if (!is_view_of_buffer)
    tiling = CL_TILE_X;
  if (!has_slices) depth = 1;
  if (w == 0 || h == 0 || depth == 0 || w > IMAGE_MAX_SIZE || h > IMAGE_MAX_SIZE || depth > IMAGE_MAX_LAYERS)
    goto error;

  if (data) {
    if (pitch == 0) pitch = bpp * w;
    if (has_slices && slice_pitch == 0) slice_pitch = pitch * h;
    if (pitch < bpp * w || (has_slices && slice_pitch < pitch * h) ||
        (image_type == CL_MEM_OBJECT_IMAGE1D && slice_pitch % pitch != 0))
      goto error;
  } else if ((pitch != 0 && (buffer == NULL || pitch < bpp * w)) ||
             (slice_pitch != 0 && image_type != CL_MEM_OBJECT_IMAGE2D))
    goto error;
  err = CL_SUCCESS;

  if (fmt->image_channel_order == CL_NV12_INTEL) {
    h += h / 2;
  }

  if (is_view_of_buffer) { /* the rows lie as the program put them */
    aligned_pitch = MAX(w * bpp, pitch);
    aligned_h = h;
  } else {
    aligned_pitch = tiling == CL_NO_TILE ? w * bpp : ALIGN(w * bpp, cl_buffer_get_tiling_align(tiling, 0));
    aligned_h = ALIGN(h, cl_buffer_get_tiling_align(tiling, 1));
  }

  sz = aligned_pitch * aligned_h * depth;
  if (is_view_of_buffer) {
    if (buffer->size < sz) {
      err = CL_INVALID_IMAGE_SIZE;
      goto error;
    }
    sz = buffer->size;
  }

  if (image_type == CL_MEM_OBJECT_IMAGE1D_BUFFER) {
    mem = new_image_mem(CL_MEM_BUFFER1D_IMAGE_TYPE, ctx, flags, sz, tiling);
    if (mem) ((struct _cl_mem_buffer1d_image *)mem)->size = origin_width;
  } else if (buffer != NULL) {
    /* The image uses the memory of the buffer or of the NV12 image */
    if (buffer->is_userptr && (uintptr_t)buffer->host_ptr % IMAGE_BASE_ADDRESS_ALIGNMENT != 0) {
      err = CL_INVALID_IMAGE_FORMAT_DESCRIPTOR;
      goto error;
    }
    mem = cl_mem_allocate(CL_MEM_IMAGE_TYPE, ctx, flags);
    if (mem) {
      mem->size = sz;
      mem->bo = buffer->bo;
      drm_intel_bo_reference(mem->bo);
    }
  } else
    mem = new_image_mem(CL_MEM_IMAGE_TYPE, ctx, flags, sz, tiling);
  if (mem == NULL) {
    err = CL_MEM_OBJECT_ALLOCATION_FAILURE;
    goto error;
  }

  if (buffer == NULL) cl_buffer_set_tiling(mem->bo, tiling, aligned_pitch);
  aligned_slice_pitch = has_slices ? aligned_pitch * ALIGN(h, cl_buffer_get_tiling_align(tiling, 2)) : 0;

  cl_mem_image_init(cl_mem_image(mem), w, h, image_type, depth, *fmt, intel_fmt, bpp, aligned_pitch,
                    aligned_slice_pitch, tiling, 0);

  if (pitch) cl_mem_image(mem)->host_row_pitch = pitch;
  if (slice_pitch && aligned_slice_pitch) cl_mem_image(mem)->host_slice_pitch = slice_pitch;
  if (flags & CL_MEM_USE_HOST_PTR) mem->host_ptr = data;
  if (data && (flags & (CL_MEM_COPY_HOST_PTR | CL_MEM_USE_HOST_PTR) || fmt->image_channel_order == CL_NV12_INTEL))
    err = set_image_data(cl_mem_image(mem), pitch, slice_pitch, data);
  if (err != CL_SUCCESS) goto error;

exit:
  if (errcode_ret) *errcode_ret = err;
  return mem;
error:
  cl_mem_delete(mem);
  mem = NULL;
  goto exit;
}

/* The brightness (image_depth 0) or the colours (1) of an NV12 image */
static cl_mem _cl_mem_new_image_from_nv12_image(cl_context ctx, cl_mem_flags flags, const cl_image_format *image_format,
                                                const cl_image_desc *image_desc, cl_int *errcode_ret) {
  cl_mem parent = image_desc->mem_object;
  const struct _cl_mem_image *nv12 = cl_mem_image(parent);
  const bool colours = image_desc->image_depth == 1;

  *errcode_ret = CL_INVALID_IMAGE_DESCRIPTOR;
  if (nv12->fmt.image_channel_order != CL_NV12_INTEL || image_desc->image_depth > 1 ||
      (image_format->image_channel_order != CL_R && image_format->image_channel_order != CL_RG) ||
      image_format->image_channel_data_type != CL_UNORM_INT8)
    return NULL;
  *errcode_ret = CL_INVALID_VALUE;
  if (flags & HOST_PTR_FLAGS ||
      (!(parent->flags & CL_MEM_ACCESS_FLAGS_UNRESTRICTED_INTEL) &&
       (!is_access_allowed(parent->flags, flags) || (flags & ACCESS_FLAGS && parent->flags & CL_MEM_NO_ACCESS_INTEL))))
    return NULL;

  const size_t height = colours ? nv12->h / 3 : nv12->h * 2 / 3;
  cl_mem image = _cl_mem_new_image(ctx, flags, image_format, image_desc->image_type, colours ? nv12->w / 2 : nv12->w,
                                   height, 0, nv12->row_pitch, 0, NULL, parent, errcode_ret);
  if (image == NULL) return NULL;
  if (colours) cl_mem_image(image)->offset = nv12->row_pitch * height * 2;
  cl_mem_image(image)->nv12_image = parent;
  cl_mem_add_ref(parent);
  return image;
}

/* An image for the memory of a buffer or of a part of a buffer */
static cl_mem _cl_mem_new_image_from_buffer(cl_context ctx, cl_mem_flags flags, const cl_image_format *image_format,
                                            const cl_image_desc *image_desc, cl_int *errcode_ret) {
  cl_mem image, buffer = image_desc->buffer;
  uint32_t bpp;

  *errcode_ret = cl_image_byte_per_pixel(image_format, &bpp);
  if (*errcode_ret != CL_SUCCESS) return NULL;
  *errcode_ret = CL_INVALID_IMAGE_DESCRIPTOR;
  if (!buffer || flags & HOST_PTR_FLAGS || image_desc->image_width > IMAGE_MAX_BUFFER_SIZE ||
      image_desc->image_width * bpp > buffer->size)
    return NULL;
  *errcode_ret = CL_INVALID_VALUE;
  if (!is_access_allowed(buffer->flags, flags)) return NULL;

  flags = add_parent_access(buffer->flags, flags);

  struct _cl_mem_buffer *whole = (struct _cl_mem_buffer *)buffer;
  const size_t offset = whole->sub_offset;
  if (buffer->type == CL_MEM_SUBBUFFER_TYPE) whole = whole->parent;

  if (image_desc->image_type == CL_MEM_OBJECT_IMAGE2D) {
    image = _cl_mem_new_image(ctx, flags, image_format, CL_MEM_OBJECT_IMAGE2D, image_desc->image_width,
                              image_desc->image_height, 1, image_desc->image_row_pitch, image_desc->image_slice_pitch,
                              NULL, buffer, errcode_ret);
    if (image == NULL) return NULL;
  } else {
    /* The GPU reads at least two rows of an image, so it cannot simply use the memory of the buffer. The buffer moves
     * into the memory of the new image. The program must not have mapped it */
    assert(image_desc->image_type == CL_MEM_OBJECT_IMAGE1D_BUFFER);
    image = _cl_mem_new_image(ctx, flags, image_format, CL_MEM_OBJECT_IMAGE1D_BUFFER, whole->base.size / bpp, 0, 0, 0,
                              0, NULL, NULL, errcode_ret);
    if (image == NULL) return NULL;
    memcpy(cl_mem_map(image, 1), (const char *)cl_mem_map(buffer, 0) + whole->base.offset, whole->base.size);
    cl_mem_unmap(image);
    cl_mem_unmap(buffer);
    replace_memory(whole, image->bo);

    struct _cl_mem_buffer1d_image *of_buffer = (struct _cl_mem_buffer1d_image *)image;
    of_buffer->descbuffer = buffer;
    of_buffer->size = image_desc->image_width; /* it can be smaller than the buffer */
    cl_mem_image(image)->host_row_pitch = image_desc->image_width * bpp;
    if (cl_mem_image(image)->h == 1) cl_mem_image(image)->w = image_desc->image_width;
  }

  if (buffer->flags & CL_MEM_USE_HOST_PTR) image->host_ptr = (char *)buffer->host_ptr + offset;
  cl_mem_image(image)->offset = offset;
  cl_mem_add_ref(buffer);
  cl_mem_image(image)->buffer_1d = buffer;
  return image;
}

cl_mem cl_mem_new_image(cl_context context, cl_mem_flags flags, const cl_image_format *image_format,
                        const cl_image_desc *image_desc, void *host_ptr, cl_int *errcode_ret) {
  if (!are_flags_valid(flags, CL_MEM_ACCESS_FLAGS_UNRESTRICTED_INTEL | CL_MEM_NO_ACCESS_INTEL)) {
    *errcode_ret = CL_INVALID_VALUE;
    return NULL;
  }
  switch (image_desc->image_type) {
  case CL_MEM_OBJECT_IMAGE1D:
  case CL_MEM_OBJECT_IMAGE3D:
    return _cl_mem_new_image(context, flags, image_format, image_desc->image_type, image_desc->image_width,
                             image_desc->image_height, image_desc->image_depth, image_desc->image_row_pitch,
                             image_desc->image_slice_pitch, host_ptr, NULL, errcode_ret);
  case CL_MEM_OBJECT_IMAGE2D:
    if (image_desc->buffer) {
      if (IS_IMAGE(image_desc->buffer)) {
        return _cl_mem_new_image_from_nv12_image(context, flags, image_format, image_desc, errcode_ret);
      } else
        return _cl_mem_new_image_from_buffer(context, flags, image_format, image_desc, errcode_ret);
    } else
      return _cl_mem_new_image(context, flags, image_format, image_desc->image_type, image_desc->image_width,
                               image_desc->image_height, image_desc->image_depth, image_desc->image_row_pitch,
                               image_desc->image_slice_pitch, host_ptr, NULL, errcode_ret);
  case CL_MEM_OBJECT_IMAGE1D_ARRAY:
  case CL_MEM_OBJECT_IMAGE2D_ARRAY:
    return _cl_mem_new_image(context, flags, image_format, image_desc->image_type, image_desc->image_width,
                             image_desc->image_height, image_desc->image_array_size, image_desc->image_row_pitch,
                             image_desc->image_slice_pitch, host_ptr, NULL, errcode_ret);
  case CL_MEM_OBJECT_IMAGE1D_BUFFER:
    return _cl_mem_new_image_from_buffer(context, flags, image_format, image_desc, errcode_ret);
    break;
  case CL_MEM_OBJECT_BUFFER:
  default: assert(0);
  }
  return NULL;
}

/* Tell the user that the object is gone. Only once, whoever comes first */
static void run_destructor_callbacks(cl_mem mem) {
  if (__atomic_exchange_n(&mem->dstr_cb_done, true, __ATOMIC_SEQ_CST) || list_empty(&mem->dstr_cb_head)) return;
  /* They may free host_ptr */
  if (mem->is_userptr) drm_intel_bo_wait_rendering(mem->bo);
  while (!list_empty(&mem->dstr_cb_head)) {
    cl_mem_dstr_cb cb = list_entry(mem->dstr_cb_head.head_node.n, _cl_mem_dstr_cb, node);
    list_node_del(&cb->node);
    cb->pfn_notify(mem, cb->user_data);
    free(cb);
  }
}

void cl_mem_add_kernel_ref(cl_mem mem) {
  cl_mem_add_ref(mem);
  __atomic_fetch_add(&mem->kernel_refs, 1, __ATOMIC_SEQ_CST);
}

void cl_mem_delete_kernel_ref(cl_mem mem) {
  if (mem) __atomic_fetch_sub(&mem->kernel_refs, 1, __ATOMIC_SEQ_CST);
  cl_mem_delete(mem);
}

void cl_mem_delete(cl_mem mem) {
  if (UNLIKELY(mem == NULL)) return;
  const cl_int kernel_refs = __atomic_load_n(&mem->kernel_refs, __ATOMIC_SEQ_CST);
  const cl_int left = CL_OBJECT_DEC_REF(mem) - 1;
  if (left > 0) {
    /* The arguments of kernels do not count for the user, they only keep the memory. The kernel that has the last
     * reference cannot go away before this thread is done, so mem is still valid */
    if (left == kernel_refs) run_destructor_callbacks(mem);
    return;
  }
#ifdef HAS_GL_EGL
  if (UNLIKELY(IS_GL_IMAGE(mem))) {
    cl_mem_gl_delete(cl_mem_gl_image(mem));
  }
#endif

  run_destructor_callbacks(mem);

  if (IS_IMAGE(mem)) {
    cl_mem_delete(cl_mem_image(mem)->buffer_1d);
    cl_mem_delete(cl_mem_image(mem)->nv12_image);
  }

  /* Someone still mapped, unmap */
  while (mem->map_ref > 0) cl_mem_end_map(mem, &mem->mapped_ptr[--mem->map_ref]);

  free(mem->mapped_ptr);
  free(mem->properties.list);

  /* Iff we are sub, do nothing for bo release. */
  if (mem->type == CL_MEM_SUBBUFFER_TYPE) {
    struct _cl_mem_buffer *buffer = (struct _cl_mem_buffer *)mem;
    /* Remove it from the parent's list */
    assert(buffer->parent);
    pthread_mutex_lock(&buffer->parent->sub_lock);
    if (buffer->sub_prev) buffer->sub_prev->sub_next = buffer->sub_next;
    if (buffer->sub_next) buffer->sub_next->sub_prev = buffer->sub_prev;
    if (buffer->parent->subs == buffer) buffer->parent->subs = buffer->sub_next;
    pthread_mutex_unlock(&buffer->parent->sub_lock);
    cl_mem_delete((cl_mem)(buffer->parent));
  } else
    drm_intel_bo_unreference(mem->bo);

  /* Remove it from the list */
  cl_context_remove_mem(mem->ctx, mem);

  if (mem->flags & CL_MEM_ALLOC_HOST_PTR && mem->type != CL_MEM_SUBBUFFER_TYPE) free(mem->host_ptr);

  CL_OBJECT_DESTROY_BASE(mem);
  free(mem);
}

void cl_mem_add_ref(cl_mem mem) {
  assert(mem);
  CL_OBJECT_INC_REF(mem);
}

/**************************************************************************
 * Copy and fill with kernels, see kernels/
 **************************************************************************/

/* Run a kernel for all points of the region. The kernels ignore the work items behind it.
 * Smaller groups would take longer to start than to run */
static cl_int run_kernel(cl_command_queue queue, cl_event event, cl_kernel ker, size_t w, size_t h, size_t d) {
  cl_ndrange range = {
      .work_dim = 3, .local_sz = {h == 1 ? 64 : 16, h == 1 ? 1 : 4, d == 1 ? 1 : 4}, .global_sz = {w, h, d}};
  cl_int err;

  for (int i = 0; i < 3; i++) {
    range.global_sz[i] = ALIGN(range.global_sz[i], range.local_sz[i]);
    range.part_global_sz[i] = range.global_sz[i];
    range.part_local_sz[i] = range.local_sz[i];
  }
  event->exec_data.gpgpu = cl_ndrange_new(queue, ker, &range, &err);
  event->exec_data.type = EnqueueNDRangeKernel;
  event->exec_data.queue = queue;
  cl_kernel_delete(ker);
  return err;
}

/* Give numbers to the arguments from "first" */
#define set_int_args(ker, first, ...) \
  set_int_arg_list(ker, first, ELEMENTS(((const cl_int[]){__VA_ARGS__})), (const cl_int[]){__VA_ARGS__})
static void set_int_arg_list(cl_kernel ker, cl_uint first, size_t n, const cl_int *values) {
  for (size_t i = 0; i < n; i++) cl_kernel_set_arg(ker, first + i, sizeof(cl_int), &values[i]);
}

cl_int cl_mem_copy(cl_command_queue queue, cl_event event, cl_mem src_buf, cl_mem dst_buf, size_t src_offset,
                   size_t dst_offset, size_t cb) {
  static const cl_uint masks[4] = {0xffffffff, 0xff, 0xffff, 0xffffff};
  const int src_byte = src_offset % 4, dst_byte = dst_offset % 4;
  enum cl_internal_kernel index;
  cl_kernel ker;

  if (cb == 0) return CL_SUCCESS;

  if (cb % 4 == 0 && src_byte == 0 && dst_byte == 0) {
    const bool by_16 = cb % 16 == 0 && src_offset % 16 == 0 && dst_offset % 16 == 0;
    ker = cl_context_get_internal_kernel(queue->ctx, by_16 ? CL_INTERNAL_COPY_BUF_ALIGN16 : CL_INTERNAL_COPY_BUF_ALIGN4,
                                         NULL);
    if (ker == NULL) return CL_OUT_OF_RESOURCES;
    const int unit = by_16 ? 16 : 4;
    cl_kernel_set_arg(ker, 0, sizeof(cl_mem), &src_buf);
    cl_kernel_set_arg(ker, 2, sizeof(cl_mem), &dst_buf);
    set_int_args(ker, 1, src_offset / unit);
    set_int_args(ker, 3, dst_offset / unit, cb / unit);
    return run_kernel(queue, event, ker, cb / unit, 1, 1);
  }

  /* Write whole numbers of 4 bytes. The masks are for the first and the last one */
  const int dw_num = (dst_byte + cb + 3) / 4;
  const cl_uint last_mask = masks[(dst_offset + cb) % 4];
  cl_uint first_mask = dst_byte == 0 ? 0 : masks[dst_byte];
  if (cb < 4 && dw_num == 1) first_mask |= ~last_mask;

  index = src_byte == dst_byte  ? CL_INTERNAL_COPY_BUF_UNALIGN_SAME_OFFSET
          : src_byte > dst_byte ? CL_INTERNAL_COPY_BUF_UNALIGN_DST_OFFSET
                                : CL_INTERNAL_COPY_BUF_UNALIGN_SRC_OFFSET;
  ker = cl_context_get_internal_kernel(queue->ctx, index, NULL);
  if (ker == NULL) return CL_OUT_OF_RESOURCES;
  cl_kernel_set_arg(ker, 0, sizeof(cl_mem), &src_buf);
  cl_kernel_set_arg(ker, 2, sizeof(cl_mem), &dst_buf);
  set_int_args(ker, 1, src_offset / 4);
  set_int_args(ker, 3, dst_offset / 4, dw_num, first_mask, last_mask);
  /* With different offsets a number is made of two numbers of the source */
  if (src_byte > dst_byte)
    set_int_args(ker, 7, (src_byte - dst_byte) * 8, masks[src_byte - dst_byte]);
  else if (src_byte < dst_byte)
    set_int_args(ker, 7, (dst_byte - src_byte) * 8, masks[4 - (dst_byte - src_byte)],
                 src_byte == 0 && (src_offset + cb) % 4 == 0);
  return run_kernel(queue, event, ker, dw_num, 1, 1);
}

static float linear_to_srgb(float value) {
  return value <= 0.0031308f ? 12.92f * value : 1.055f * powf(value, 1.0f / 2.4f) - 0.055f;
}

cl_int cl_image_fill(cl_command_queue queue, cl_event event, const void *pattern, struct _cl_mem_image *image,
                     const size_t *origin, const size_t *region) {
  const uint32_t saved_format = image->intel_fmt;
  enum cl_internal_kernel index;
  cl_kernel ker;
  cl_int err;

  switch (image->image_type) {
  case CL_MEM_OBJECT_IMAGE1D: index = CL_INTERNAL_FILL_IMAGE_1D; break;
  case CL_MEM_OBJECT_IMAGE1D_ARRAY: index = CL_INTERNAL_FILL_IMAGE_1D_ARRAY; break;
  case CL_MEM_OBJECT_IMAGE1D_BUFFER: index = CL_INTERNAL_FILL_IMAGE_1D_BUFFER; break;
  case CL_MEM_OBJECT_IMAGE2D: index = CL_INTERNAL_FILL_IMAGE_2D; break;
  case CL_MEM_OBJECT_IMAGE2D_ARRAY: index = CL_INTERNAL_FILL_IMAGE_2D_ARRAY; break;
  case CL_MEM_OBJECT_IMAGE3D: index = CL_INTERNAL_FILL_IMAGE_3D; break;
  default: return CL_IMAGE_FORMAT_NOT_SUPPORTED;
  }
  ker = cl_context_get_internal_kernel(queue->ctx, index, NULL);
  if (ker == NULL) return CL_OUT_OF_RESOURCES;

  cl_kernel_set_arg(ker, 0, sizeof(cl_mem), &image);
  /* The color of a depth image is one float */
  cl_float4 color = {};
  memcpy(&color, pattern, image->fmt.image_channel_order == CL_DEPTH ? sizeof(float) : sizeof(color));
  cl_kernel_set_arg(ker, 1, sizeof(color), &color);
  if (image->fmt.image_channel_order >= CL_sRGBA) {
    /* The GPU cannot write sRGB */
    static const cl_image_format rgba = {CL_RGBA, CL_UNORM_INT8};
    float srgb[4] = {linear_to_srgb(color.s[0]), linear_to_srgb(color.s[1]), linear_to_srgb(color.s[2]), color.s[3]};
    if (image->fmt.image_channel_order != CL_sRGBA) {
      const float red = srgb[0];
      srgb[0] = srgb[2];
      srgb[2] = red;
    }
    cl_kernel_set_arg(ker, 1, sizeof(srgb), srgb);
    image->intel_fmt = cl_image_get_intel_format(&rgba);
  }
  set_int_args(ker, 2, region[0], region[1], region[2], origin[0], origin[1], origin[2]);
  err = run_kernel(queue, event, ker, region[0], region[1], region[2]);
  image->intel_fmt = saved_format;
  return err;
}

cl_int cl_mem_fill(cl_command_queue queue, cl_event event, const void *pattern, size_t pattern_size, cl_mem buffer,
                   size_t offset, size_t size) {
  enum cl_internal_kernel index;
  const char *second_half = NULL, *name = NULL;
  char repeated[16];
  cl_kernel ker;

  assert(offset % pattern_size == 0 && size % pattern_size == 0);
  if (size == 0) return CL_SUCCESS;

  /* 16 bytes at once are the fastest */
  const size_t wide = size % 16 == 0 && offset % 16 == 0 ? 16 : size % 4 == 0 && offset % 4 == 0 ? 4 : 1;
  if (pattern_size < wide) {
    for (size_t i = 0; i < wide; i++) repeated[i] = ((const char *)pattern)[i % pattern_size];
    pattern = repeated;
    pattern_size = wide;
  }
  switch (pattern_size) {
  case 1: index = CL_INTERNAL_FILL_BUF_UNALIGN; break;
  case 2: index = CL_INTERNAL_FILL_BUF_ALIGN2; break;
  case 4: index = CL_INTERNAL_FILL_BUF_ALIGN4; break;
  case 128: /* two float16 */
    index = CL_INTERNAL_FILL_BUF_ALIGN128;
    pattern_size = 64;
    size /= 2;
    second_half = (const char *)pattern + 64;
    break;
  default:
    index = CL_INTERNAL_FILL_BUF_ALIGN8;
    name = pattern_size == 8    ? "__cl_fill_region_align8_2"
           : pattern_size == 16 ? "__cl_fill_region_align8_4"
           : pattern_size == 32 ? "__cl_fill_region_align8_8"
                                : "__cl_fill_region_align8_16";
  }
  ker = cl_context_get_internal_kernel(queue->ctx, index, name);
  if (ker == NULL) return CL_OUT_OF_RESOURCES;

  size /= pattern_size;
  cl_kernel_set_arg(ker, 0, sizeof(cl_mem), &buffer);
  cl_kernel_set_arg(ker, 1, pattern_size, pattern);
  set_int_args(ker, 2, offset / pattern_size, size);
  if (second_half) cl_kernel_set_arg(ker, 4, pattern_size, second_half);
  return run_kernel(queue, event, ker, size, 1, 1);
}

cl_int cl_mem_copy_buffer_rect(cl_command_queue queue, cl_event event, cl_mem src_buf, cl_mem dst_buf,
                               const size_t *src_origin, const size_t *dst_origin, const size_t *region,
                               size_t src_row_pitch, size_t src_slice_pitch, size_t dst_row_pitch,
                               size_t dst_slice_pitch) {
  const size_t src_offset = src_origin[2] * src_slice_pitch + src_origin[1] * src_row_pitch + src_origin[0];
  const size_t dst_offset = dst_origin[2] * dst_slice_pitch + dst_origin[1] * dst_row_pitch + dst_origin[0];
  cl_kernel ker;

  /* No gaps between the rows and the slices */
  if (region[0] == src_row_pitch && region[0] == dst_row_pitch && region[1] * src_row_pitch == src_slice_pitch &&
      region[1] * dst_row_pitch == dst_slice_pitch)
    return cl_mem_copy(queue, event, src_buf, dst_buf, src_offset, dst_offset, region[0] * region[1] * region[2]);

  const size_t unit =
      (region[0] | src_offset | dst_offset | src_row_pitch | src_slice_pitch | dst_row_pitch | dst_slice_pitch) % 4 == 0
          ? 4
          : 1;
  ker = cl_context_get_internal_kernel(queue->ctx,
                                       unit == 4 ? CL_INTERNAL_COPY_BUF_RECT_ALIGN4 : CL_INTERNAL_COPY_BUF_RECT, NULL);
  if (ker == NULL) return CL_OUT_OF_RESOURCES;
  cl_kernel_set_arg(ker, 0, sizeof(cl_mem), &src_buf);
  cl_kernel_set_arg(ker, 1, sizeof(cl_mem), &dst_buf);
  set_int_args(ker, 2, region[0] / unit, region[1], region[2], src_offset / unit, dst_offset / unit,
               src_row_pitch / unit, src_slice_pitch / unit, dst_row_pitch / unit, dst_slice_pitch / unit);
  return run_kernel(queue, event, ker, region[0] / unit, region[1], region[2]);
}

/* The kernels that copy images know 2D and 3D images. The
 * others have the same layout in memory */
static cl_mem_object_type get_image_type_for_copy_kernel(const struct _cl_mem_image *image) {
  switch (image->image_type) {
  case CL_MEM_OBJECT_IMAGE1D: return CL_MEM_OBJECT_IMAGE2D;
  case CL_MEM_OBJECT_IMAGE1D_ARRAY:
  case CL_MEM_OBJECT_IMAGE2D_ARRAY: return CL_MEM_OBJECT_IMAGE3D;
  default: return image->image_type;
  }
}

/* For a copy an image looks like one with other pixels, of 1, 2, 4, 8 or 16 bytes */
struct pixel_view {
  cl_mem_object_type type;
  uint32_t intel_fmt, bpp;
  size_t w;
};

static struct pixel_view get_view(const struct _cl_mem_image *image) {
  return (struct pixel_view){image->image_type, image->intel_fmt, image->bpp, image->w};
}

static void set_view(struct _cl_mem_image *image, struct pixel_view view) {
  image->image_type = view.type;
  image->intel_fmt = view.intel_fmt;
  image->bpp = view.bpp;
  image->w = view.w;
}

static struct pixel_view view_as_pixels(const struct _cl_mem_image *image, size_t size, size_t *channels) {
  *channels = size > 4 ? 4 : 1;
  const size_t channel_size = size / *channels;
  const cl_image_format format = {*channels == 4 ? CL_RGBA : CL_R, channel_size == 4   ? CL_UNSIGNED_INT32
                                                                   : channel_size == 2 ? CL_UNSIGNED_INT16
                                                                                       : CL_UNSIGNED_INT8};
  return (struct pixel_view){get_image_type_for_copy_kernel(image), cl_image_get_intel_format(&format), size,
                             image->w * image->bpp / size};
}

/* The sampler of Gen7 reads wrong pixels beyond this */
#define MAX_SAMPLED_WIDTH 8192

/* The largest pixels that all these numbers of bytes are multiples of. "width" is the widest image */
static size_t get_copied_size(size_t bytes, size_t width, size_t bpp) {
  return bytes % 16 == 0 ? 16 : bytes % 4 == 0 && width <= MAX_SAMPLED_WIDTH * 4 ? 4 : bpp;
}

cl_int cl_mem_kernel_copy_image(cl_command_queue queue, cl_event event, struct _cl_mem_image *src_image,
                                struct _cl_mem_image *dst_image, const size_t *src_origin, const size_t *dst_origin,
                                const size_t *region) {
  static const enum cl_internal_kernel kernels[2][2] = {
      {CL_INTERNAL_COPY_IMAGE_2D_TO_2D, CL_INTERNAL_COPY_IMAGE_2D_TO_3D},
      {CL_INTERNAL_COPY_IMAGE_3D_TO_2D, CL_INTERNAL_COPY_IMAGE_3D_TO_3D}};
  if (src_image->image_type == CL_MEM_OBJECT_IMAGE1D_BUFFER)
    return cl_mem_copy_buffer_to_image(queue, event, src_image->buffer_1d, dst_image, src_origin[0] * src_image->bpp,
                                       dst_origin, region);
  if (dst_image->image_type == CL_MEM_OBJECT_IMAGE1D_BUFFER)
    return cl_mem_copy_image_to_buffer(queue, event, src_image, dst_image->buffer_1d, src_origin,
                                       dst_origin[0] * dst_image->bpp, region);

  const size_t bpp = src_image->bpp, src_width = src_image->w * bpp, dst_width = dst_image->w * bpp;
  const size_t size =
      get_copied_size(src_width | dst_width | src_origin[0] * bpp | dst_origin[0] * bpp | region[0] * bpp,
                      MAX(src_width, dst_width), bpp);
  const struct pixel_view src_view = get_view(src_image), dst_view = get_view(dst_image);
  size_t channels;
  const struct pixel_view src_pixels = view_as_pixels(src_image, size, &channels);
  const struct pixel_view dst_pixels = view_as_pixels(dst_image, size, &channels);
  cl_kernel ker;
  cl_int err = CL_OUT_OF_RESOURCES;

  set_view(src_image, src_pixels);
  set_view(dst_image, dst_pixels);
  ker = cl_context_get_internal_kernel(
      queue->ctx, kernels[src_pixels.type == CL_MEM_OBJECT_IMAGE3D][dst_pixels.type == CL_MEM_OBJECT_IMAGE3D], NULL);
  if (ker) {
    cl_kernel_set_arg(ker, 0, sizeof(cl_mem), &src_image);
    cl_kernel_set_arg(ker, 1, sizeof(cl_mem), &dst_image);
    set_int_args(ker, 2, region[0] * bpp / size, region[1], region[2], src_origin[0] * bpp / size, src_origin[1],
                 src_origin[2], dst_origin[0] * bpp / size, dst_origin[1], dst_origin[2]);
    err = run_kernel(queue, event, ker, region[0] * bpp / size, region[1], region[2]);
  }
  set_view(src_image, src_view);
  set_view(dst_image, dst_view);
  return err;
}

/* Copy between an image and a buffer: "kernels" for whole pixels at any offset, for 4 and for 16 bytes at once */
static cl_int copy_image_and_buffer(cl_command_queue queue, cl_event event, struct _cl_mem_image *image, cl_mem buffer,
                                    const size_t *origin, size_t offset, const size_t *region,
                                    const enum cl_internal_kernel kernels[2][3]) {
  const struct pixel_view view = get_view(image);
  const size_t bpp = image->bpp, width = image->w * bpp;
  const size_t all = width | origin[0] * bpp | region[0] * bpp | offset;
  const size_t size = get_copied_size(all, width, bpp);
  const int i = all % 16 == 0 ? 2 : all % 4 == 0 && size == 4 ? 1 : 0;
  size_t channels;
  const struct pixel_view pixels = view_as_pixels(image, size, &channels);
  cl_kernel ker;
  cl_int err = CL_OUT_OF_RESOURCES;

  set_view(image, pixels);
  ker = cl_context_get_internal_kernel(queue->ctx, kernels[pixels.type == CL_MEM_OBJECT_IMAGE3D][i], NULL);
  if (ker) {
    cl_kernel_set_arg(ker, 0, sizeof(cl_mem), &image);
    cl_kernel_set_arg(ker, 1, sizeof(cl_mem), &buffer);
    set_int_args(ker, 2, region[0] * bpp / size, region[1], region[2], origin[0] * bpp / size, origin[1], origin[2],
                 i ? offset / size : offset);
    if (i == 0) set_int_args(ker, 9, channels, size / channels);
    err = run_kernel(queue, event, ker, region[0] * bpp / size, region[1], region[2]);
  }
  set_view(image, view);
  return err;
}

cl_int cl_mem_copy_image_to_buffer(cl_command_queue queue, cl_event event, struct _cl_mem_image *image, cl_mem buffer,
                                   const size_t *src_origin, const size_t dst_offset, const size_t *region) {
  if (image->image_type == CL_MEM_OBJECT_IMAGE1D_BUFFER)
    return cl_mem_copy(queue, event, image->buffer_1d, buffer, src_origin[0] * image->bpp, dst_offset,
                       region[0] * image->bpp);
  static const enum cl_internal_kernel kernels[2][3] = {
      {CL_INTERNAL_COPY_IMAGE_2D_TO_BUFFER, CL_INTERNAL_COPY_IMAGE_2D_TO_BUFFER_ALIGN4,
       CL_INTERNAL_COPY_IMAGE_2D_TO_BUFFER_ALIGN16},
      {CL_INTERNAL_COPY_IMAGE_3D_TO_BUFFER, CL_INTERNAL_COPY_IMAGE_3D_TO_BUFFER_ALIGN4,
       CL_INTERNAL_COPY_IMAGE_3D_TO_BUFFER_ALIGN16}};
  return copy_image_and_buffer(queue, event, image, buffer, src_origin, dst_offset, region, kernels);
}

cl_int cl_mem_copy_buffer_to_image(cl_command_queue queue, cl_event event, cl_mem buffer, struct _cl_mem_image *image,
                                   const size_t src_offset, const size_t *dst_origin, const size_t *region) {
  if (image->image_type == CL_MEM_OBJECT_IMAGE1D_BUFFER)
    return cl_mem_copy(queue, event, buffer, image->buffer_1d, src_offset, dst_origin[0] * image->bpp,
                       region[0] * image->bpp);
  static const enum cl_internal_kernel kernels[2][3] = {
      {CL_INTERNAL_COPY_BUFFER_TO_IMAGE_2D, CL_INTERNAL_COPY_BUFFER_TO_IMAGE_2D_ALIGN4,
       CL_INTERNAL_COPY_BUFFER_TO_IMAGE_2D_ALIGN16},
      {CL_INTERNAL_COPY_BUFFER_TO_IMAGE_3D, CL_INTERNAL_COPY_BUFFER_TO_IMAGE_3D_ALIGN4,
       CL_INTERNAL_COPY_BUFFER_TO_IMAGE_3D_ALIGN16}};
  return copy_image_and_buffer(queue, event, image, buffer, dst_origin, src_offset, region, kernels);
}

void *cl_mem_map(cl_mem mem, int write) {
  drm_intel_bo_map(mem->bo, write);
  assert(mem->bo->virtual);
  return mem->bo->virtual;
}

cl_int cl_mem_unmap(cl_mem mem) {
  drm_intel_bo_unmap(mem->bo);
  return CL_SUCCESS;
}

void *cl_mem_map_gtt(cl_mem mem) {
  drm_intel_gem_bo_map_gtt(mem->bo);
  assert(mem->bo->virtual);
  mem->mapped_gtt = 1;
  return mem->bo->virtual;
}

void *cl_mem_get_address(cl_mem mem) { return mem->is_userptr ? mem->host_ptr : drm_intel_gem_bo_map__cpu(mem->bo); }

cl_int cl_mem_unmap_gtt(cl_mem mem) {
  drm_intel_gem_bo_unmap_gtt(mem->bo);
  return CL_SUCCESS;
}

void *cl_mem_map_auto(cl_mem mem, int write) {
  //if mem is not created from userptr, the offset should be always zero.
  if (!mem->is_userptr) assert(mem->offset == 0);

  if (IS_IMAGE(mem) && cl_mem_image(mem)->tiling != CL_NO_TILE)
    return cl_mem_map_gtt(mem);
  else {
    if (mem->is_userptr) {
      drm_intel_bo_wait_rendering(mem->bo);
      return mem->host_ptr;
    } else
      return cl_mem_map(mem, write);
  }
}

cl_int cl_mem_unmap_auto(cl_mem mem) {
  if (mem->mapped_gtt == 1) {
    drm_intel_gem_bo_unmap_gtt(mem->bo);
    mem->mapped_gtt = 0;
  } else if (!mem->is_userptr)
    drm_intel_bo_unmap(mem->bo);
  return CL_SUCCESS;
}

cl_mem cl_mem_new_shared_buffer(cl_context ctx, cl_buffer bo, size_t size, cl_int *err) {
  cl_mem mem = bo ? cl_mem_allocate(CL_MEM_BUFFER_TYPE, ctx, 0) : NULL;

  *err = bo == NULL ? CL_MEM_OBJECT_ALLOCATION_FAILURE : mem == NULL ? CL_OUT_OF_HOST_MEMORY : CL_SUCCESS;
  if (mem) {
    mem->bo = bo;
    mem->size = size ? size : bo->size;
  } else
    drm_intel_bo_unreference(bo);
  return mem;
}

cl_mem cl_mem_new_shared_image(cl_context ctx, cl_buffer bo, const cl_image_format *fmt, size_t width, size_t height,
                               size_t row_pitch, size_t offset, cl_int *err) {
  const uint32_t intel_fmt = cl_image_get_intel_format(fmt);
  uint32_t bpp;
  cl_mem mem = NULL;

  *err = cl_image_byte_per_pixel(fmt, &bpp);
  if (*err == CL_SUCCESS && intel_fmt == INTEL_UNSUPPORTED_FORMAT) *err = CL_IMAGE_FORMAT_NOT_SUPPORTED;
  if (*err == CL_SUCCESS && bo == NULL) *err = CL_MEM_OBJECT_ALLOCATION_FAILURE;
  if (*err == CL_SUCCESS && (mem = cl_mem_allocate(CL_MEM_IMAGE_TYPE, ctx, 0)) == NULL) *err = CL_OUT_OF_HOST_MEMORY;
  if (mem) {
    mem->bo = bo;
    mem->size = bo->size;
    cl_mem_image_init(cl_mem_image(mem), width, height, CL_MEM_OBJECT_IMAGE2D, 1, *fmt, intel_fmt, bpp, row_pitch, 0,
                      cl_buffer_get_tiling(bo), offset);
  } else
    drm_intel_bo_unreference(bo);
  return mem;
}

cl_int cl_mem_record_map(cl_mem mem, const cl_mapped_ptr *map) {
  cl_int err = CL_SUCCESS;

  CL_OBJECT_LOCK(mem);
  if (mem->map_ref == mem->mapped_ptr_sz) {
    const int sz = mem->mapped_ptr_sz ? 2 * mem->mapped_ptr_sz : 4;
    cl_mapped_ptr *more = realloc(mem->mapped_ptr, sz * sizeof(cl_mapped_ptr));
    if (more) {
      mem->mapped_ptr = more;
      mem->mapped_ptr_sz = sz;
    } else
      err = CL_OUT_OF_HOST_MEMORY;
  }
  if (err == CL_SUCCESS) mem->mapped_ptr[mem->map_ref++] = *map;
  CL_OBJECT_UNLOCK(mem);
  return err;
}

cl_int cl_mem_record_map_mem(cl_mem mem, void *ptr, void **mem_ptr, size_t offset, size_t size) {
  if (mem->type == CL_MEM_SUBBUFFER_TYPE) offset += ((struct _cl_mem_buffer *)mem)->sub_offset;
  assert(!(mem->flags & CL_MEM_USE_HOST_PTR) || mem->host_ptr);
  *mem_ptr = (char *)(mem->flags & CL_MEM_USE_HOST_PTR ? mem->host_ptr : ptr) + offset;
  return cl_mem_record_map(mem, &(cl_mapped_ptr){.ptr = *mem_ptr, .v_ptr = (char *)ptr + offset, .size = size});
}

bool cl_mem_take_map(cl_mem mem, const void *ptr, cl_mapped_ptr *map) {
  bool found = false;

  CL_OBJECT_LOCK(mem);
  for (int i = 0; i < mem->map_ref && !found; i++)
    if (mem->mapped_ptr[i].ptr == ptr) {
      *map = mem->mapped_ptr[i];
      mem->mapped_ptr[i] = mem->mapped_ptr[--mem->map_ref];
      found = true;
    }
  CL_OBJECT_UNLOCK(mem);
  return found;
}

cl_int cl_mem_end_map(cl_mem mem, const cl_mapped_ptr *map) {
  cl_int err = CL_SUCCESS;
  if (!map->transfer)
    err = cl_mem_unmap_auto(mem);
  else if (map->write)
    err = cl_mem_transfer_image(cl_mem_image(mem), map->origin, map->region, map->ptr, map->row_pitch, map->slice_pitch,
                                CL_TRUE);
  free(map->copy);
  return err;
}

cl_int cl_mem_set_destructor_callback(cl_mem memobj, void(CL_CALLBACK *pfn_notify)(cl_mem, void *), void *user_data) {
  cl_mem_dstr_cb cb = calloc(1, sizeof(_cl_mem_dstr_cb));
  if (cb == NULL) {
    return CL_OUT_OF_HOST_MEMORY;
  }

  memset(cb, 0, sizeof(_cl_mem_dstr_cb));
  list_node_init(&cb->node);
  cb->pfn_notify = pfn_notify;
  cb->user_data = user_data;

  CL_OBJECT_LOCK(memobj);
  list_add(&memobj->dstr_cb_head, &cb->node);
  CL_OBJECT_UNLOCK(memobj);
  return CL_SUCCESS;
}
