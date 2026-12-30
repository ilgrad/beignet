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

#include "CL/cl.h"
#include "CL/cl_intel.h"
#include <stdlib.h>
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <math.h>

#define MAX_TILING_SIZE (128 * MB)

cl_mem_object_type cl_get_mem_object_type(cl_mem mem) {
  switch (mem->type) {
  case CL_MEM_BUFFER_TYPE:
  case CL_MEM_SUBBUFFER_TYPE: return CL_MEM_OBJECT_BUFFER;
  case CL_MEM_IMAGE_TYPE:
  case CL_MEM_GL_IMAGE_TYPE: {
    struct _cl_mem_image *image = cl_mem_image(mem);
    return image->image_type;
  }
  default: return CL_MEM_OBJECT_BUFFER;
  }
}

/* The page with the first byte of the memory. The GPU gets whole pages */
static void *page_of(void *ptr) { return (void *)((uintptr_t)ptr & ~(uintptr_t)(getpagesize() - 1)); }

/* Allocate and initialize the structure itself */
cl_mem cl_mem_allocate(enum cl_mem_type type, cl_context ctx, cl_mem_flags flags) {
  static const size_t sizes[] = {
      [CL_MEM_BUFFER_TYPE] = sizeof(struct _cl_mem_buffer),
      [CL_MEM_SUBBUFFER_TYPE] = sizeof(struct _cl_mem_buffer),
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

  if (UNLIKELY(((flags & CL_MEM_READ_WRITE) && (flags & (CL_MEM_READ_ONLY | CL_MEM_WRITE_ONLY))) ||
               ((flags & CL_MEM_READ_ONLY) && (flags & (CL_MEM_WRITE_ONLY))) ||
               ((flags & CL_MEM_ALLOC_HOST_PTR) && (flags & CL_MEM_USE_HOST_PTR)) ||
               ((flags & CL_MEM_COPY_HOST_PTR) && (flags & CL_MEM_USE_HOST_PTR)) ||
               ((flags & CL_MEM_HOST_READ_ONLY) && (flags & CL_MEM_HOST_NO_ACCESS)) ||
               ((flags & CL_MEM_HOST_READ_ONLY) && (flags & CL_MEM_HOST_WRITE_ONLY)) ||
               ((flags & CL_MEM_HOST_WRITE_ONLY) && (flags & CL_MEM_HOST_NO_ACCESS)) ||
               ((flags & (~(CL_MEM_READ_WRITE | CL_MEM_WRITE_ONLY | CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR |
                            CL_MEM_COPY_HOST_PTR | CL_MEM_USE_HOST_PTR | CL_MEM_HOST_WRITE_ONLY |
                            CL_MEM_HOST_READ_ONLY | CL_MEM_HOST_NO_ACCESS))) != 0))) {
    err = CL_INVALID_VALUE;
    goto error;
  }

  /* This flag is valid only if host_ptr is not NULL */
  if (UNLIKELY((((flags & CL_MEM_COPY_HOST_PTR) || (flags & CL_MEM_USE_HOST_PTR)) && data == NULL)) ||
      (!(flags & (CL_MEM_COPY_HOST_PTR | CL_MEM_USE_HOST_PTR)) && (data != NULL))) {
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
  else if (data && !mem->is_userptr)
    drm_intel_bo_subdata(mem->bo, 0, data_size, data);
  if (flags & CL_MEM_USE_HOST_PTR) mem->host_ptr = data;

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

  if (flags && (((buffer->flags & CL_MEM_WRITE_ONLY) && (flags & (CL_MEM_READ_WRITE | CL_MEM_READ_ONLY))) ||
                ((buffer->flags & CL_MEM_READ_ONLY) && (flags & (CL_MEM_READ_WRITE | CL_MEM_WRITE_ONLY))) ||
                (flags & (CL_MEM_USE_HOST_PTR | CL_MEM_ALLOC_HOST_PTR | CL_MEM_COPY_HOST_PTR)) ||
                ((flags & CL_MEM_HOST_READ_ONLY) && (flags & CL_MEM_HOST_NO_ACCESS)) ||
                ((flags & CL_MEM_HOST_READ_ONLY) && (flags & CL_MEM_HOST_WRITE_ONLY)) ||
                ((flags & CL_MEM_HOST_WRITE_ONLY) && (flags & CL_MEM_HOST_NO_ACCESS)))) {
    err = CL_INVALID_VALUE;
    goto error;
  }

  if ((flags & (CL_MEM_WRITE_ONLY | CL_MEM_READ_ONLY | CL_MEM_READ_WRITE)) == 0) {
    flags |= buffer->flags & (CL_MEM_WRITE_ONLY | CL_MEM_READ_ONLY | CL_MEM_READ_WRITE);
  }
  flags |= buffer->flags & (CL_MEM_USE_HOST_PTR | CL_MEM_ALLOC_HOST_PTR | CL_MEM_COPY_HOST_PTR);
  if ((flags & (CL_MEM_HOST_WRITE_ONLY | CL_MEM_HOST_READ_ONLY | CL_MEM_HOST_NO_ACCESS)) == 0) {
    flags |= buffer->flags & (CL_MEM_HOST_WRITE_ONLY | CL_MEM_HOST_READ_ONLY | CL_MEM_HOST_NO_ACCESS);
  }

  if (create_type != CL_BUFFER_CREATE_TYPE_REGION) {
    err = CL_INVALID_VALUE;
    goto error;
  }

  if (!create_info) {
    err = CL_INVALID_VALUE;
    goto error;
  }

  cl_buffer_region *info = (cl_buffer_region *)create_info;

  if (!info->size) {
    err = CL_INVALID_BUFFER_SIZE;
    goto error;
  }

  if (info->origin > buffer->size || info->origin + info->size > buffer->size) {
    err = CL_INVALID_VALUE;
    goto error;
  }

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

void cl_mem_copy_image_region(const size_t *origin, const size_t *region, void *dst, size_t dst_row_pitch,
                              size_t dst_slice_pitch, const void *src, size_t src_row_pitch, size_t src_slice_pitch,
                              const struct _cl_mem_image *image, cl_bool offset_dst, cl_bool offset_src) {
  if (offset_dst) {
    size_t dst_offset = image->bpp * origin[0] + dst_row_pitch * origin[1] + dst_slice_pitch * origin[2];
    dst = (char *)dst + dst_offset;
  }
  if (offset_src) {
    size_t src_offset = image->bpp * origin[0] + src_row_pitch * origin[1] + src_slice_pitch * origin[2];
    src = (char *)src + src_offset;
  }
  if (!origin[0] && region[0] == image->w && dst_row_pitch == src_row_pitch &&
      (region[2] == 1 || (!origin[1] && region[1] == image->h && dst_slice_pitch == src_slice_pitch))) {
    memcpy(dst, src, region[2] == 1 ? src_row_pitch * region[1] : src_slice_pitch * region[2]);
  } else {
    cl_uint y, z;
    for (z = 0; z < region[2]; z++) {
      const char *src_ptr = src;
      char *dst_ptr = dst;
      for (y = 0; y < region[1]; y++) {
        memcpy(dst_ptr, src_ptr, image->bpp * region[0]);
        src_ptr += src_row_pitch;
        dst_ptr += dst_row_pitch;
      }
      src = (char *)src + src_slice_pitch;
      dst = (char *)dst + dst_slice_pitch;
    }
  }
}

static void cl_mem_copy_image(struct _cl_mem_image *image, size_t row_pitch, size_t slice_pitch, void *host_ptr) {
  char *dst_ptr = cl_mem_map_auto((cl_mem)image, 1);
  size_t origin[3] = {0, 0, 0};
  size_t region[3] = {image->w, image->h, image->depth};

  cl_mem_copy_image_region(origin, region, dst_ptr, image->row_pitch, image->slice_pitch, host_ptr, row_pitch,
                           slice_pitch, image, CL_FALSE, CL_FALSE); //offset is 0
  cl_mem_unmap_auto((cl_mem)image);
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

static cl_mem _cl_new_image_copy_from_host_ptr(cl_context ctx, cl_mem_flags flags, const cl_image_format *fmt,
                                               const cl_mem_object_type image_type, size_t w, size_t h, size_t depth,
                                               size_t pitch, size_t slice_pitch, size_t sz, size_t aligned_pitch,
                                               uint32_t intel_fmt, uint32_t bpp, cl_image_tiling_t tiling,
                                               void *data, //pointer from application
                                               cl_int *errcode_ret) {
  cl_int err = CL_SUCCESS;
  cl_mem mem = NULL;
  size_t origin[3] = {0, 0, 0};
  size_t region[3] = {w, h, depth};
  size_t aligned_slice_pitch = 0;

  if (ctx->image_queue == NULL) {
    ctx->image_queue = cl_create_command_queue(ctx, 0, errcode_ret);
    if (ctx->image_queue == NULL) return NULL;
  }

  // Map host ptr to OCL buffer
  cl_mem buf = clCreateBuffer(ctx, CL_MEM_USE_HOST_PTR, sz, data, &err);
  if (err != CL_SUCCESS) {
    *errcode_ret = err;
    return NULL;
  }

  mem = new_image_mem(CL_MEM_IMAGE_TYPE, ctx, flags, sz, tiling);
  if (mem == NULL) {
    *errcode_ret = CL_MEM_OBJECT_ALLOCATION_FAILURE;
    clReleaseMemObject(buf);
    return NULL;
  }

  cl_buffer_set_tiling(mem->bo, tiling, aligned_pitch);

  if (image_type == CL_MEM_OBJECT_IMAGE2D)
    aligned_slice_pitch = 0;
  else
    aligned_slice_pitch = aligned_pitch * ALIGN(h, cl_buffer_get_tiling_align(tiling, 2));

  cl_mem_image_init(cl_mem_image(mem), w, h, image_type, depth, *fmt, intel_fmt, bpp, aligned_pitch,
                    aligned_slice_pitch, tiling, 0);

  err = clEnqueueCopyBufferToImage(ctx->image_queue, buf, mem, 0, origin, region, 0, NULL, NULL);
  if (err == CL_SUCCESS) err = clFinish(ctx->image_queue);
  clReleaseMemObject(buf);
  if (err != CL_SUCCESS) {
    *errcode_ret = err;
    clReleaseMemObject(mem);
    return NULL;
  }

  if (flags & CL_MEM_USE_HOST_PTR && data) {
    mem->host_ptr = data;
    cl_mem_image(mem)->host_row_pitch = pitch;
    cl_mem_image(mem)->host_slice_pitch = slice_pitch;
  }
  return mem;
}

static cl_mem _cl_mem_new_image(cl_context ctx, cl_mem_flags flags, const cl_image_format *fmt,
                                const cl_mem_object_type orig_image_type, size_t w, size_t h, size_t depth,
                                size_t pitch, size_t slice_pitch,
                                void *data,    //pointer from application
                                cl_mem buffer, //for image2D from buffer
                                cl_int *errcode_ret) {
  cl_int err = CL_SUCCESS;
  cl_bool is_ker_copy = 0;
  cl_mem mem = NULL;
  cl_mem_object_type image_type = orig_image_type;
  uint32_t bpp = 0, intel_fmt = INTEL_UNSUPPORTED_FORMAT;
  size_t sz = 0, aligned_pitch = 0, aligned_slice_pitch = 0, aligned_h = 0;
  size_t origin_width = w; // for image1d buffer work around.
  cl_image_tiling_t tiling = CL_NO_TILE;

  /* Check flags consistency */
  if (UNLIKELY((flags & (CL_MEM_COPY_HOST_PTR | CL_MEM_USE_HOST_PTR)) && data == NULL)) {
    err = CL_INVALID_HOST_PTR;
    goto error;
  }

  /* Get the size of each pixel */
  if (UNLIKELY((err = cl_image_byte_per_pixel(fmt, &bpp)) != CL_SUCCESS)) goto error;

  /* Only a sub-set of the formats are supported */
  intel_fmt = cl_image_get_intel_format(fmt);
  if (UNLIKELY(intel_fmt == INTEL_UNSUPPORTED_FORMAT)) {
    err = CL_IMAGE_FORMAT_NOT_SUPPORTED;
    goto error;
  }

  /* See if the user parameters match */
#define DO_IMAGE_ERROR           \
  do {                           \
    err = CL_INVALID_IMAGE_SIZE; \
    goto error;                  \
  } while (0);

  if (UNLIKELY(w == 0)) DO_IMAGE_ERROR;
  if (UNLIKELY(h == 0 && (image_type != CL_MEM_OBJECT_IMAGE1D && image_type != CL_MEM_OBJECT_IMAGE1D_ARRAY &&
                          image_type != CL_MEM_OBJECT_IMAGE1D_BUFFER)))
    DO_IMAGE_ERROR;

  if (image_type == CL_MEM_OBJECT_IMAGE1D) {
    size_t min_pitch = bpp * w;
    if (data && pitch == 0) pitch = min_pitch;

    h = 1;
    depth = 1;
    if (UNLIKELY(w > IMAGE_MAX_SIZE)) DO_IMAGE_ERROR;
    if (UNLIKELY(data && min_pitch > pitch)) DO_IMAGE_ERROR;
    if (UNLIKELY(data && (slice_pitch % pitch != 0))) DO_IMAGE_ERROR;
    if (UNLIKELY(!data && pitch != 0)) DO_IMAGE_ERROR;
    if (UNLIKELY(!data && slice_pitch != 0)) DO_IMAGE_ERROR;
    tiling = CL_NO_TILE;
  } else if (image_type == CL_MEM_OBJECT_IMAGE2D || image_type == CL_MEM_OBJECT_IMAGE1D_BUFFER) {

    if (image_type == CL_MEM_OBJECT_IMAGE1D_BUFFER) {
      /* w is the size of the whole buffer here, the caller checked the size
         of the image. This is an image1d buffer which exceeds normal image size restrication
         We have to use a 2D image to simulate this 1D image. */
      h = (w + IMAGE_MAX_SIZE - 1) / IMAGE_MAX_SIZE;
      w = w > IMAGE_MAX_SIZE ? IMAGE_MAX_SIZE : w;
      tiling = CL_NO_TILE;
    } else if (image_type == CL_MEM_OBJECT_IMAGE2D && buffer != NULL && !IS_IMAGE(buffer)) {
      tiling = CL_NO_TILE;
    } else {
      tiling = CL_TILE_X;
    }

    size_t min_pitch = bpp * w;
    if (data && pitch == 0) pitch = min_pitch;

    if (UNLIKELY(w > IMAGE_MAX_SIZE)) DO_IMAGE_ERROR;
    if (UNLIKELY(h > IMAGE_MAX_SIZE)) DO_IMAGE_ERROR;
    if (UNLIKELY(data && min_pitch > pitch)) DO_IMAGE_ERROR;
    if (UNLIKELY(!data && pitch != 0 && buffer == NULL)) DO_IMAGE_ERROR;

    depth = 1;
  } else if (image_type == CL_MEM_OBJECT_IMAGE3D || image_type == CL_MEM_OBJECT_IMAGE1D_ARRAY ||
             image_type == CL_MEM_OBJECT_IMAGE2D_ARRAY) {
    if (image_type == CL_MEM_OBJECT_IMAGE1D_ARRAY) {
      h = 1;
      tiling = CL_NO_TILE;
    } else
      tiling = CL_TILE_X;

    size_t min_pitch = bpp * w;
    if (data && pitch == 0) pitch = min_pitch;
    size_t min_slice_pitch = pitch * h;
    if (data && slice_pitch == 0) slice_pitch = min_slice_pitch;
    if (UNLIKELY(w > IMAGE_MAX_SIZE)) DO_IMAGE_ERROR;
    if (UNLIKELY(h > IMAGE_MAX_SIZE)) DO_IMAGE_ERROR;
    if (image_type == CL_MEM_OBJECT_IMAGE3D && (UNLIKELY(depth > IMAGE_MAX_LAYERS)))
      DO_IMAGE_ERROR
    else if (UNLIKELY(depth > IMAGE_MAX_LAYERS))
      DO_IMAGE_ERROR;
    if (UNLIKELY(data && min_pitch > pitch)) DO_IMAGE_ERROR;
    if (UNLIKELY(data && min_slice_pitch > slice_pitch)) DO_IMAGE_ERROR;
    if (UNLIKELY(!data && pitch != 0)) DO_IMAGE_ERROR;
    if (UNLIKELY(!data && slice_pitch != 0)) DO_IMAGE_ERROR;

  } else
    assert(0);

#undef DO_IMAGE_ERROR
  if (fmt->image_channel_order == CL_NV12_INTEL) {
    h += h / 2;
  }

  /* Tiling requires to align both pitch and height */
  if (tiling == CL_NO_TILE) {
    aligned_pitch = w * bpp;
    //no need align the height if 2d image from buffer.
    //the pitch should be same with buffer's pitch as they share same bo.
    if (image_type == CL_MEM_OBJECT_IMAGE2D && buffer != NULL && !IS_IMAGE(buffer)) {
      if (aligned_pitch < pitch) {
        aligned_pitch = pitch;
      }
      aligned_h = h;
    } else
      aligned_h = ALIGN(h, cl_buffer_get_tiling_align(CL_NO_TILE, 1));
  } else if (tiling == CL_TILE_X) {
    aligned_pitch = ALIGN(w * bpp, cl_buffer_get_tiling_align(CL_TILE_X, 0));
    aligned_h = ALIGN(h, cl_buffer_get_tiling_align(CL_TILE_X, 1));
  } else if (tiling == CL_TILE_Y) {
    aligned_pitch = ALIGN(w * bpp, cl_buffer_get_tiling_align(CL_TILE_Y, 0));
    aligned_h = ALIGN(h, cl_buffer_get_tiling_align(CL_TILE_Y, 1));
  }

  sz = aligned_pitch * aligned_h * depth;
  if (image_type == CL_MEM_OBJECT_IMAGE2D && buffer != NULL && !IS_IMAGE(buffer)) {
    //image 2d created from buffer: per spec, the buffer sz maybe larger than the image 2d.
    if (buffer->size >= sz)
      sz = buffer->size;
    else {
      err = CL_INVALID_IMAGE_SIZE;
      goto error;
    }
  }

  /* If sz is large than 128MB, map gtt may fail in some system.
     Because there is no obviours performance drop, disable tiling. */
  if (tiling != CL_NO_TILE && sz > MAX_TILING_SIZE) {
    if ((image_type == CL_MEM_OBJECT_IMAGE2D || image_type == CL_MEM_OBJECT_IMAGE3D) && buffer == NULL) {
      if (flags & (CL_MEM_USE_HOST_PTR | CL_MEM_COPY_HOST_PTR)) {
        mem = _cl_new_image_copy_from_host_ptr(ctx, flags, fmt, image_type, w, h, depth, pitch, slice_pitch, sz,
                                               aligned_pitch, intel_fmt, bpp, tiling, data, &err);
        if (mem != NULL) {
          cl_mem_image(mem)->is_ker_copy = 1;
          goto exit;
        } else
          goto error;
      } else
        is_ker_copy = 1;
    } else {
      tiling = CL_NO_TILE;
      aligned_pitch = w * bpp;
      aligned_h = ALIGN(h, cl_buffer_get_tiling_align(CL_NO_TILE, 1));
      sz = aligned_pitch * aligned_h * depth;
    }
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

  if (!(image_type == CL_MEM_OBJECT_IMAGE2D && buffer != NULL)) {
    //no need set tiling if image 2d created from buffer since share same bo.
    cl_buffer_set_tiling(mem->bo, tiling, aligned_pitch);
  }

  if (image_type == CL_MEM_OBJECT_IMAGE1D || image_type == CL_MEM_OBJECT_IMAGE2D ||
      image_type == CL_MEM_OBJECT_IMAGE1D_BUFFER)
    aligned_slice_pitch = 0;
  else
    aligned_slice_pitch = aligned_pitch * ALIGN(h, cl_buffer_get_tiling_align(tiling, 2));

  cl_mem_image_init(cl_mem_image(mem), w, h, image_type, depth, *fmt, intel_fmt, bpp, aligned_pitch,
                    aligned_slice_pitch, tiling, 0);

  /* Copy the data if required */
  if (flags & CL_MEM_COPY_HOST_PTR && data) cl_mem_copy_image(cl_mem_image(mem), pitch, slice_pitch, data);

  if (flags & CL_MEM_USE_HOST_PTR && data) {
    mem->host_ptr = data;
    cl_mem_image(mem)->host_row_pitch = pitch;
    cl_mem_image(mem)->host_slice_pitch = slice_pitch;
    cl_mem_copy_image(cl_mem_image(mem), pitch, slice_pitch, data);
  }

  /* copy yuv data if required */
  if (fmt->image_channel_order == CL_NV12_INTEL && data) {
    cl_mem_copy_image(cl_mem_image(mem), pitch, slice_pitch, data);
  }

  cl_mem_image(mem)->is_ker_copy = is_ker_copy;

exit:
  if (errcode_ret) *errcode_ret = err;
  return mem;
error:
  cl_mem_delete(mem);
  mem = NULL;
  goto exit;
}

static cl_mem _cl_mem_new_image_from_nv12_image(cl_context ctx, cl_mem_flags flags, const cl_image_format *image_format,
                                                const cl_image_desc *image_desc, cl_int *errcode_ret) {
  cl_mem image = NULL;
  cl_mem imageIn = image_desc->mem_object;
  cl_int err = CL_SUCCESS;
  *errcode_ret = err;
  uint32_t bpp;
  uint32_t intel_fmt = INTEL_UNSUPPORTED_FORMAT;
  size_t width = 0;
  size_t height = 0;
  size_t depth = 0;

  /* Get the size of each pixel */
  if (UNLIKELY((err = cl_image_byte_per_pixel(image_format, &bpp)) != CL_SUCCESS)) goto error;

  /* Only a sub-set of the formats are supported */
  intel_fmt = cl_image_get_intel_format(image_format);
  if (UNLIKELY(intel_fmt == INTEL_UNSUPPORTED_FORMAT)) {
    err = CL_INVALID_IMAGE_FORMAT_DESCRIPTOR;
    goto error;
  }

  if (imageIn == NULL) {
    err = CL_INVALID_IMAGE_DESCRIPTOR;
    goto error;
  }

  if (cl_mem_image(imageIn)->fmt.image_channel_order != CL_NV12_INTEL ||
      (image_format->image_channel_order != CL_R && image_format->image_channel_order != CL_RG) ||
      image_format->image_channel_data_type != CL_UNORM_INT8) {
    err = CL_INVALID_IMAGE_DESCRIPTOR;
    goto error;
  }

  width = cl_mem_image(imageIn)->w;
  if (image_desc->image_depth == 0) {
    height = cl_mem_image(imageIn)->h * 2 / 3;
  } else if (image_desc->image_depth == 1) {
    width = cl_mem_image(imageIn)->w / 2;
    height = cl_mem_image(imageIn)->h / 3;
  } else {
    err = CL_INVALID_IMAGE_DESCRIPTOR;
    goto error;
  }

  //flags check here.
  if ((flags & CL_MEM_USE_HOST_PTR) || (flags & CL_MEM_ALLOC_HOST_PTR) || (flags & CL_MEM_COPY_HOST_PTR)) {
    err = CL_INVALID_VALUE;
    goto error;
  }

  if (!(imageIn->flags & CL_MEM_ACCESS_FLAGS_UNRESTRICTED_INTEL)) {
    if (((flags & CL_MEM_READ_WRITE) || (flags & CL_MEM_READ_ONLY)) && (imageIn->flags & CL_MEM_WRITE_ONLY)) {
      err = CL_INVALID_VALUE;
      goto error;
    }
    if (((flags & CL_MEM_READ_WRITE) || (flags & CL_MEM_WRITE_ONLY)) && (imageIn->flags | CL_MEM_READ_ONLY)) {
      err = CL_INVALID_VALUE;
      goto error;
    }
    if (((flags & CL_MEM_READ_WRITE) || (flags & CL_MEM_WRITE_ONLY) || (flags & CL_MEM_READ_ONLY)) &&
        (imageIn->flags & CL_MEM_NO_ACCESS_INTEL)) {
      err = CL_INVALID_VALUE;
      goto error;
    }
    if ((flags & CL_MEM_HOST_READ_ONLY) && (imageIn->flags & CL_MEM_HOST_WRITE_ONLY)) {
      err = CL_INVALID_VALUE;
      goto error;
    }
    if ((flags & CL_MEM_HOST_WRITE_ONLY) && (imageIn->flags & CL_MEM_HOST_READ_ONLY)) {
      err = CL_INVALID_VALUE;
      goto error;
    }
    if (((flags & CL_MEM_HOST_READ_ONLY) || (flags & CL_MEM_HOST_WRITE_ONLY)) &&
        (imageIn->flags & CL_MEM_HOST_NO_ACCESS)) {
      err = CL_INVALID_VALUE;
      goto error;
    }
  }

  image = _cl_mem_new_image(ctx, flags, image_format, image_desc->image_type, width, height, depth,
                            cl_mem_image(imageIn)->row_pitch, 0, NULL, imageIn, errcode_ret);
  if (image == NULL) return NULL;

  if (image_desc->image_depth == 1) {
    cl_mem_image(image)->offset = cl_mem_image(imageIn)->row_pitch * height * 2;
  }
  cl_mem_image(image)->nv12_image = imageIn;
  cl_mem_add_ref(imageIn);
  return image;

error:
  if (image) cl_mem_delete(image);
  image = NULL;
  *errcode_ret = err;
  return image;
}

static cl_mem _cl_mem_new_image_from_buffer(cl_context ctx, cl_mem_flags flags, const cl_image_format *image_format,
                                            const cl_image_desc *image_desc, cl_int *errcode_ret) {
  cl_mem image = NULL;
  cl_mem buffer = image_desc->buffer;
  cl_int err = CL_SUCCESS;
  *errcode_ret = err;
  uint32_t bpp;
  uint32_t intel_fmt = INTEL_UNSUPPORTED_FORMAT;
  size_t offset = 0;

  /* Get the size of each pixel */
  if (UNLIKELY((err = cl_image_byte_per_pixel(image_format, &bpp)) != CL_SUCCESS)) goto error;

  /* Only a sub-set of the formats are supported */
  intel_fmt = cl_image_get_intel_format(image_format);
  if (UNLIKELY(intel_fmt == INTEL_UNSUPPORTED_FORMAT)) {
    err = CL_INVALID_IMAGE_FORMAT_DESCRIPTOR;
    goto error;
  }

  if (!buffer) {
    err = CL_INVALID_IMAGE_DESCRIPTOR;
    goto error;
  }

  if (flags & (CL_MEM_USE_HOST_PTR | CL_MEM_ALLOC_HOST_PTR | CL_MEM_COPY_HOST_PTR)) {
    err = CL_INVALID_IMAGE_DESCRIPTOR;
    goto error;
  }

  /* access check. */
  if ((buffer->flags & CL_MEM_WRITE_ONLY) && (flags & (CL_MEM_READ_WRITE | CL_MEM_READ_ONLY))) {
    err = CL_INVALID_VALUE;
    goto error;
  }
  if ((buffer->flags & CL_MEM_READ_ONLY) && (flags & (CL_MEM_READ_WRITE | CL_MEM_WRITE_ONLY))) {
    err = CL_INVALID_VALUE;
    goto error;
  }
  if ((buffer->flags & CL_MEM_HOST_WRITE_ONLY) && (flags & CL_MEM_HOST_READ_ONLY)) {
    err = CL_INVALID_VALUE;
    goto error;
  }
  if ((buffer->flags & CL_MEM_HOST_READ_ONLY) && (flags & CL_MEM_HOST_WRITE_ONLY)) {
    err = CL_INVALID_VALUE;
    goto error;
  }
  if ((buffer->flags & CL_MEM_HOST_NO_ACCESS) && (flags & (CL_MEM_HOST_READ_ONLY | CL_MEM_HOST_WRITE_ONLY))) {
    err = CL_INVALID_VALUE;
    goto error;
  }

  if (image_desc->image_width > IMAGE_MAX_BUFFER_SIZE) {
    err = CL_INVALID_IMAGE_DESCRIPTOR;
    goto error;
  }

  if (image_desc->image_width * bpp > buffer->size) {
    err = CL_INVALID_IMAGE_DESCRIPTOR;
    goto error;
  }

  /* Without own access flags the image has those of the buffer */
  const cl_mem_flags access = CL_MEM_READ_WRITE | CL_MEM_READ_ONLY | CL_MEM_WRITE_ONLY;
  const cl_mem_flags host_access = CL_MEM_HOST_WRITE_ONLY | CL_MEM_HOST_READ_ONLY | CL_MEM_HOST_NO_ACCESS;
  if (!(flags & access)) flags |= buffer->flags & access;
  if (!(flags & host_access)) flags |= buffer->flags & host_access;

  struct _cl_mem_buffer *mem_buffer = (struct _cl_mem_buffer *)buffer;
  if (buffer->type == CL_MEM_SUBBUFFER_TYPE) {
    offset = ((struct _cl_mem_buffer *)buffer)->sub_offset;
    mem_buffer = mem_buffer->parent;
  }

  if (image_desc->image_type == CL_MEM_OBJECT_IMAGE2D) {
    image = _cl_mem_new_image(ctx, flags, image_format, image_desc->image_type, image_desc->image_width,
                              image_desc->image_height, image_desc->image_depth, image_desc->image_row_pitch,
                              image_desc->image_slice_pitch, NULL, image_desc->buffer, errcode_ret);
  } else if (image_desc->image_type == CL_MEM_OBJECT_IMAGE1D_BUFFER) {
    // Per bspec, a image should has a at least 2 line vertical alignment,
    // thus we can't simply attach a buffer to a 1d image surface which has the same size.
    // We have to create a new image, and copy the buffer data to this new image.
    // And replace all the buffer object's reference to this image.
    image = _cl_mem_new_image(ctx, flags, image_format, image_desc->image_type, mem_buffer->base.size / bpp, 0, 0, 0, 0,
                              NULL, NULL, errcode_ret);
  } else
    assert(0);

  if (image == NULL) return NULL;

  if (image_desc->image_type == CL_MEM_OBJECT_IMAGE1D_BUFFER) {
    // FIXME, we could use copy buffer to image to do this on GPU latter.
    // currently the copy buffer to image function doesn't support 1D image.
    //
    // There is a potential risk that this buffer was mapped and the caller
    // still hold the pointer and want to access it again. This scenario is
    // not explicitly forbidden in the spec, although it should not be permitted.
    const char *src = (const char *)cl_mem_map(buffer, 0) + mem_buffer->base.offset;
    void *dst = cl_mem_map(image, 1);
    memcpy(dst, src, mem_buffer->base.size);
    cl_mem_unmap(image);
    cl_mem_unmap(buffer);
    struct _cl_mem_buffer1d_image *image_buffer = (struct _cl_mem_buffer1d_image *)image;
    image_buffer->descbuffer = buffer;
    /* The image can be smaller than the buffer. */
    image_buffer->size = image_desc->image_width;
    if (cl_mem_image(image)->h == 1) cl_mem_image(image)->w = image_desc->image_width;
  }

  // Now replace buffer's bo to this new bo, need to take care of sub buffer
  // case.
  if (image_desc->image_type == CL_MEM_OBJECT_IMAGE1D_BUFFER) replace_memory(mem_buffer, image->bo);
  /* Now point to the right offset if buffer is a SUB_BUFFER. */
  if (buffer->flags & CL_MEM_USE_HOST_PTR) image->host_ptr = buffer->host_ptr + offset;
  cl_mem_image(image)->offset = offset;
  cl_mem_add_ref(buffer);
  cl_mem_image(image)->buffer_1d = buffer;
  return image;

error:
  if (image) cl_mem_delete(image);
  image = NULL;
  *errcode_ret = err;
  return image;
}

cl_mem cl_mem_new_image(cl_context context, cl_mem_flags flags, const cl_image_format *image_format,
                        const cl_image_desc *image_desc, void *host_ptr, cl_int *errcode_ret) {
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
  if (__atomic_exchange_n(&mem->dstr_cb_done, true, __ATOMIC_SEQ_CST)) return;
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
  cl_int i;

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
    cl_mem_delete(cl_mem_image(mem)->tmp_ker_buf);
  }

  /* Someone still mapped, unmap */
  if (mem->map_ref > 0) {
    assert(mem->mapped_ptr);
    for (i = 0; i < mem->mapped_ptr_sz; i++) {
      if (mem->mapped_ptr[i].ptr != NULL) {
        mem->map_ref--;
        cl_mem_unmap_auto(mem);
      }
    }
    assert(mem->map_ref == 0);
  }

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

/* Run a kernel for all points of the region. The kernels ignore the work items behind it */
static cl_int run_kernel(cl_command_queue queue, cl_event event, cl_kernel ker, size_t w, size_t h, size_t d) {
  cl_ndrange range = {.work_dim = 3, .local_sz = {16, h == 1 ? 1 : 4, d == 1 ? 1 : 4}, .global_sz = {w, h, d}};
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
    cb /= by_16 ? 16 : 4;
    cl_kernel_set_arg(ker, 0, sizeof(cl_mem), &src_buf);
    cl_kernel_set_arg(ker, 2, sizeof(cl_mem), &dst_buf);
    set_int_args(ker, 1, src_offset / 4);
    set_int_args(ker, 3, dst_offset / 4, cb);
    return run_kernel(queue, event, ker, cb, 1, 1);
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
  case CL_MEM_OBJECT_IMAGE2D: index = CL_INTERNAL_FILL_IMAGE_2D; break;
  case CL_MEM_OBJECT_IMAGE2D_ARRAY: index = CL_INTERNAL_FILL_IMAGE_2D_ARRAY; break;
  case CL_MEM_OBJECT_IMAGE3D: index = CL_INTERNAL_FILL_IMAGE_3D; break;
  default: return CL_IMAGE_FORMAT_NOT_SUPPORTED;
  }
  ker = cl_context_get_internal_kernel(queue->ctx, index, NULL);
  if (ker == NULL) return CL_OUT_OF_RESOURCES;

  cl_kernel_set_arg(ker, 0, sizeof(cl_mem), &image);
  cl_kernel_set_arg(ker, 1, sizeof(cl_float4), pattern);
  if (image->fmt.image_channel_order >= CL_sRGBA) {
    /* The GPU cannot write sRGB */
    static const cl_image_format rgba = {CL_RGBA, CL_UNORM_INT8};
    const float *color = pattern;
    float srgb[4] = {linear_to_srgb(color[0]), linear_to_srgb(color[1]), linear_to_srgb(color[2]), color[3]};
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
  char repeated[4];
  cl_kernel ker;

  assert(offset % pattern_size == 0 && size % pattern_size == 0);
  if (size == 0) return CL_SUCCESS;

  if (pattern_size < 4 && size % 4 == 0 && offset % 4 == 0) {
    for (size_t i = 0; i < 4; i++) repeated[i] = ((const char *)pattern)[i % pattern_size];
    pattern = repeated;
    pattern_size = 4;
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
  case CL_MEM_OBJECT_IMAGE1D:
  case CL_MEM_OBJECT_IMAGE1D_BUFFER: return CL_MEM_OBJECT_IMAGE2D;
  case CL_MEM_OBJECT_IMAGE1D_ARRAY:
  case CL_MEM_OBJECT_IMAGE2D_ARRAY: return CL_MEM_OBJECT_IMAGE3D;
  default: return image->image_type;
  }
}

cl_int cl_mem_kernel_copy_image(cl_command_queue queue, cl_event event, struct _cl_mem_image *src_image,
                                struct _cl_mem_image *dst_image, const size_t *src_origin, const size_t *dst_origin,
                                const size_t *region) {
  static const enum cl_internal_kernel kernels[2][2] = {
      {CL_INTERNAL_COPY_IMAGE_2D_TO_2D, CL_INTERNAL_COPY_IMAGE_2D_TO_3D},
      {CL_INTERNAL_COPY_IMAGE_3D_TO_2D, CL_INTERNAL_COPY_IMAGE_3D_TO_3D}};
  const cl_mem_object_type src_type = src_image->image_type, dst_type = dst_image->image_type;
  const uint32_t src_format = src_image->intel_fmt, dst_format = dst_image->intel_fmt;
  cl_image_format fmt = src_image->fmt;
  cl_kernel ker;
  cl_int err = CL_OUT_OF_RESOURCES;

  /* Copy numbers of the same size, a conversion could change them */
  switch (fmt.image_channel_data_type) {
  case CL_SNORM_INT8:
  case CL_UNORM_INT8: fmt.image_channel_data_type = CL_UNSIGNED_INT8; break;
  case CL_HALF_FLOAT:
  case CL_SNORM_INT16:
  case CL_UNORM_INT16: fmt.image_channel_data_type = CL_UNSIGNED_INT16; break;
  case CL_FLOAT: fmt.image_channel_data_type = CL_UNSIGNED_INT32; break;
  }
  if (fmt.image_channel_data_type != src_image->fmt.image_channel_data_type) {
    if (fmt.image_channel_order == CL_BGRA || fmt.image_channel_order == CL_sBGRA ||
        fmt.image_channel_order == CL_sRGBA)
      fmt.image_channel_order = CL_RGBA;
    src_image->intel_fmt = dst_image->intel_fmt = cl_image_get_intel_format(&fmt);
  }

  src_image->image_type = get_image_type_for_copy_kernel(src_image);
  dst_image->image_type = get_image_type_for_copy_kernel(dst_image);
  ker = cl_context_get_internal_kernel(
      queue->ctx,
      kernels[src_image->image_type == CL_MEM_OBJECT_IMAGE3D][dst_image->image_type == CL_MEM_OBJECT_IMAGE3D], NULL);
  if (ker) {
    cl_kernel_set_arg(ker, 0, sizeof(cl_mem), &src_image);
    cl_kernel_set_arg(ker, 1, sizeof(cl_mem), &dst_image);
    set_int_args(ker, 2, region[0], region[1], region[2], src_origin[0], src_origin[1], src_origin[2], dst_origin[0],
                 dst_origin[1], dst_origin[2]);
    err = run_kernel(queue, event, ker, region[0], region[1], region[2]);
  }

  src_image->image_type = src_type;
  dst_image->image_type = dst_type;
  src_image->intel_fmt = src_format;
  dst_image->intel_fmt = dst_format;
  return err;
}

/* Copy between an image and a buffer: "kernels" for 1, 4 and 16 bytes at once.
 * The image looks like one with 1, 4 or 16 bytes per pixel meanwhile. Gen7 takes
 * surfaces up to 16384 pixels wide, this only counts for a very wide image and
 * an offset in the buffer that is no multiple of the pixel size */
#define MAX_SURFACE_WIDTH 16384
static cl_int copy_image_and_buffer(cl_command_queue queue, cl_event event, struct _cl_mem_image *image, cl_mem buffer,
                                    const size_t *origin, size_t offset, const size_t *region,
                                    const enum cl_internal_kernel kernels[2][3]) {
  static const cl_image_format formats[3] = {
      {CL_R, CL_UNSIGNED_INT8}, {CL_R, CL_UNSIGNED_INT32}, {CL_RGBA, CL_UNSIGNED_INT32}};
  static const size_t sizes[3] = {1, 4, 16};
  const cl_mem_object_type image_type = image->image_type;
  const uint32_t intel_fmt = image->intel_fmt;
  const size_t bpp = image->bpp, w = image->w;
  const size_t all = w * bpp | origin[0] * bpp | region[0] * bpp | offset;
  const int i = all % 16 == 0 ? 2 : all % 4 == 0 ? 1 : 0;
  const size_t size = sizes[i];
  cl_kernel ker;
  cl_int err = CL_OUT_OF_RESOURCES;

  if (w * bpp / size > MAX_SURFACE_WIDTH) return CL_OUT_OF_RESOURCES;
  image->image_type = get_image_type_for_copy_kernel(image);
  image->intel_fmt = cl_image_get_intel_format(&formats[i]);
  image->w = w * bpp / size;
  image->bpp = size;
  ker = cl_context_get_internal_kernel(queue->ctx, kernels[image->image_type == CL_MEM_OBJECT_IMAGE3D][i], NULL);
  if (ker) {
    cl_kernel_set_arg(ker, 0, sizeof(cl_mem), &image);
    cl_kernel_set_arg(ker, 1, sizeof(cl_mem), &buffer);
    set_int_args(ker, 2, region[0] * bpp / size, region[1], region[2], origin[0] * bpp / size, origin[1], origin[2],
                 offset / size);
    err = run_kernel(queue, event, ker, region[0] * bpp / size, region[1], region[2]);
  }
  image->image_type = image_type;
  image->intel_fmt = intel_fmt;
  image->bpp = bpp;
  image->w = w;
  return err;
}

cl_int cl_mem_copy_image_to_buffer(cl_command_queue queue, cl_event event, struct _cl_mem_image *image, cl_mem buffer,
                                   const size_t *src_origin, const size_t dst_offset, const size_t *region) {
  static const enum cl_internal_kernel kernels[2][3] = {
      {CL_INTERNAL_COPY_IMAGE_2D_TO_BUFFER, CL_INTERNAL_COPY_IMAGE_2D_TO_BUFFER_ALIGN4,
       CL_INTERNAL_COPY_IMAGE_2D_TO_BUFFER_ALIGN16},
      {CL_INTERNAL_COPY_IMAGE_3D_TO_BUFFER, CL_INTERNAL_COPY_IMAGE_3D_TO_BUFFER_ALIGN4,
       CL_INTERNAL_COPY_IMAGE_3D_TO_BUFFER_ALIGN16}};
  return copy_image_and_buffer(queue, event, image, buffer, src_origin, dst_offset, region, kernels);
}

cl_int cl_mem_copy_buffer_to_image(cl_command_queue queue, cl_event event, cl_mem buffer, struct _cl_mem_image *image,
                                   const size_t src_offset, const size_t *dst_origin, const size_t *region) {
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

void *cl_mem_map_gtt_unsync(cl_mem mem) {
  drm_intel_gem_bo_map_unsynchronized(mem->bo);
  assert(mem->bo->virtual);
  return mem->bo->virtual;
}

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

static cl_int get_mapped_address(cl_mem mem) {
  cl_int slot = -1;
  if (!mem->mapped_ptr_sz) {
    mem->mapped_ptr_sz = 16;
    mem->mapped_ptr = (cl_mapped_ptr *)malloc(sizeof(cl_mapped_ptr) * mem->mapped_ptr_sz);
    if (!mem->mapped_ptr) {
      cl_mem_unmap_auto(mem);
      return slot;
    }
    memset(mem->mapped_ptr, 0, mem->mapped_ptr_sz * sizeof(cl_mapped_ptr));
    slot = 0;
  } else {
    int i = 0;
    for (; i < mem->mapped_ptr_sz; i++) {
      if (mem->mapped_ptr[i].ptr == NULL) {
        slot = i;
        break;
      }
    }
    if (i == mem->mapped_ptr_sz) {
      cl_mapped_ptr *new_ptr = (cl_mapped_ptr *)malloc(sizeof(cl_mapped_ptr) * mem->mapped_ptr_sz * 2);
      if (!new_ptr) {
        cl_mem_unmap_auto(mem);
        return slot;
      }
      memset(new_ptr, 0, 2 * mem->mapped_ptr_sz * sizeof(cl_mapped_ptr));
      memcpy(new_ptr, mem->mapped_ptr, mem->mapped_ptr_sz * sizeof(cl_mapped_ptr));
      slot = mem->mapped_ptr_sz;
      mem->mapped_ptr_sz *= 2;
      free(mem->mapped_ptr);
      mem->mapped_ptr = new_ptr;
    }
  }

  assert(slot != -1);
  return slot;
}

cl_int cl_mem_record_map_mem_for_kernel(cl_mem mem, void *ptr, void **mem_ptr, size_t offset, size_t size,
                                        const size_t *origin, const size_t *region, cl_mem tmp_ker_buf,
                                        uint8_t write_map) {
  // TODO: Need to add MT safe logic.

  cl_int slot = -1;
  int err = CL_SUCCESS;
  size_t sub_offset = 0;

  //ptr = (char*)ptr + offset + sub_offset;
  if (mem->flags & CL_MEM_USE_HOST_PTR) {
    assert(mem->host_ptr);
    //only calc ptr here, will do memcpy in enqueue
    *mem_ptr = (char *)ptr + offset + sub_offset;
  } else {
    *mem_ptr = ptr;
  }
  /* Record the mapped address. */
  slot = get_mapped_address(mem);
  if (slot == -1) {
    err = CL_OUT_OF_HOST_MEMORY;
    goto error;
  }
  mem->mapped_ptr[slot].ptr = *mem_ptr;
  mem->mapped_ptr[slot].v_ptr = ptr;
  mem->mapped_ptr[slot].size = size;
  mem->mapped_ptr[slot].ker_write_map = write_map;
  mem->mapped_ptr[slot].tmp_ker_buf = tmp_ker_buf;
  if (origin) {
    assert(region);
    mem->mapped_ptr[slot].origin[0] = origin[0];
    mem->mapped_ptr[slot].origin[1] = origin[1];
    mem->mapped_ptr[slot].origin[2] = origin[2];
    mem->mapped_ptr[slot].region[0] = region[0];
    mem->mapped_ptr[slot].region[1] = region[1];
    mem->mapped_ptr[slot].region[2] = region[2];
  }
  mem->map_ref++;
error:
  if (err != CL_SUCCESS) *mem_ptr = NULL;
  return err;
}

cl_int cl_mem_record_map_mem(cl_mem mem, void *ptr, void **mem_ptr, size_t offset, size_t size, const size_t *origin,
                             const size_t *region) {
  // TODO: Need to add MT safe logic.

  cl_int slot = -1;
  int err = CL_SUCCESS;
  size_t sub_offset = 0;

  if (mem->type == CL_MEM_SUBBUFFER_TYPE) {
    struct _cl_mem_buffer *buffer = (struct _cl_mem_buffer *)mem;
    sub_offset = buffer->sub_offset;
  }

  /* The rows of an image are at other distances in the memory of the host, its offset is not for "ptr" */
  if (!(origin && mem->flags & CL_MEM_USE_HOST_PTR)) ptr = (char *)ptr + offset + sub_offset;
  if (mem->flags & CL_MEM_USE_HOST_PTR) {
    assert(mem->host_ptr);
    //only calc ptr here, will do memcpy in enqueue
    *mem_ptr = (char *)mem->host_ptr + offset + sub_offset;
  } else {
    *mem_ptr = ptr;
  }
  /* Record the mapped address. */
  slot = get_mapped_address(mem);
  if (slot == -1) {
    err = CL_OUT_OF_HOST_MEMORY;
    goto error;
  }
  mem->mapped_ptr[slot].ptr = *mem_ptr;
  mem->mapped_ptr[slot].v_ptr = ptr;
  mem->mapped_ptr[slot].size = size;
  if (origin) {
    assert(region);
    mem->mapped_ptr[slot].origin[0] = origin[0];
    mem->mapped_ptr[slot].origin[1] = origin[1];
    mem->mapped_ptr[slot].origin[2] = origin[2];
    mem->mapped_ptr[slot].region[0] = region[0];
    mem->mapped_ptr[slot].region[1] = region[1];
    mem->mapped_ptr[slot].region[2] = region[2];
  }
  mem->map_ref++;
error:
  if (err != CL_SUCCESS) *mem_ptr = NULL;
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
