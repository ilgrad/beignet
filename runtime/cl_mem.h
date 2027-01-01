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

#ifndef __CL_MEM_H__
#define __CL_MEM_H__

#include "cl_driver.h"
#include "CL/cl.h"
#include "cl_base_object.h"
#include <assert.h>
#include <pthread.h>
#if defined(HAS_GL_EGL)
#include "EGL/egl.h"
#endif

typedef struct _cl_mapped_ptr {
  void *ptr;
  void *v_ptr;
  size_t size;
  /* Only for images */
  size_t origin[3], region[3];
  size_t row_pitch, slice_pitch; /* of the memory at ptr */
  void *copy;                    /* memory of the driver that has to be released, or NULL */
  cl_bool transfer, write;       /* ptr is a copy of the pixels; the program may change it */
} cl_mapped_ptr;

typedef struct _cl_mem_dstr_cb {
  list_node node; /* Mem callback list node */
  void(CL_CALLBACK *pfn_notify)(cl_mem memobj, void *user_data);
  void *user_data;
} _cl_mem_dstr_cb;
typedef _cl_mem_dstr_cb *cl_mem_dstr_cb;

/* Used for buffers and images */
enum cl_mem_type {
  CL_MEM_BUFFER_TYPE,
  CL_MEM_SUBBUFFER_TYPE,
  CL_MEM_PIPE_TYPE,
  CL_MEM_IMAGE_TYPE,
  CL_MEM_GL_IMAGE_TYPE,
  CL_MEM_BUFFER1D_IMAGE_TYPE
};
#define IS_IMAGE(mem) (mem->type >= CL_MEM_IMAGE_TYPE)
#define IS_GL_IMAGE(mem) (mem->type == CL_MEM_GL_IMAGE_TYPE)

typedef struct _cl_mem {
  _cl_base_object base;
  enum cl_mem_type type;
  cl_buffer bo;                /* Data in GPU memory */
  size_t size;                 /* original request size, not alignment size, used in constant buffer */
  cl_context ctx;              /* Context it belongs to */
  cl_mem_flags flags;          /* Flags specified at the creation time */
  void *host_ptr;              /* Pointer of the host mem specified by CL_MEM_ALLOC_HOST_PTR, CL_MEM_USE_HOST_PTR */
  cl_mapped_ptr *mapped_ptr;   /* Store the mapped addresses and size by caller. */
  int mapped_ptr_sz;           /* The array size of mapped_ptr. */
  int map_ref;                 /* The mapped count, so many entries of mapped_ptr are used. */
  uint8_t mapped_gtt;          /* This object has mapped gtt, for unmap. */
  list_head dstr_cb_head;      /* All destroy callbacks. */
  cl_int weak_refs;            /* From the arguments of kernels, and one from all normal references together */
  uint8_t is_userptr;          /* CL_MEM_USE_HOST_PTR is enabled */
  cl_property_list properties; /* of clCreateBufferWithProperties() */
  size_t offset;               /* offset of host_ptr to the page beginning, only for CL_MEM_USE_HOST_PTR*/
} _cl_mem;

#define CL_OBJECT_MEM_MAGIC 0x381a27b9ee6504dfLL
#define CL_OBJECT_IS_MEM(obj) \
  ((obj && ((cl_base_object)obj)->magic == CL_OBJECT_MEM_MAGIC && CL_OBJECT_GET_REF(obj) >= 1))
#define CL_OBJECT_IS_IMAGE(mem)                                                                  \
  ((mem && ((cl_base_object)mem)->magic == CL_OBJECT_MEM_MAGIC && CL_OBJECT_GET_REF(mem) >= 1 && \
    mem->type >= CL_MEM_IMAGE_TYPE))
#define CL_OBJECT_IS_BUFFER(mem)                                                                 \
  ((mem && ((cl_base_object)mem)->magic == CL_OBJECT_MEM_MAGIC && CL_OBJECT_GET_REF(mem) >= 1 && \
    mem->type < CL_MEM_PIPE_TYPE))

struct _cl_mem_image {
  _cl_mem base;
  cl_image_format fmt;           /* only for images */
  uint32_t intel_fmt;            /* format to provide in the surface state */
  size_t bpp;                    /* number of bytes per pixel */
  cl_mem_object_type image_type; /* only for images 1D/2D...*/
  size_t w, h, depth;            /* only for images (depth is only for 3D images) */
  size_t row_pitch, slice_pitch;
  size_t host_row_pitch, host_slice_pitch; /* as the program sees them, without the padding for the hardware */
  cl_image_tiling_t tiling;                /* only IVB+ supports TILE_[X,Y] (image only) */
  size_t offset;                           /* offset for dri_bo, used when it's reloc. */
  cl_mem buffer_1d;                        /* if the image is created from buffer, it point to the buffer.*/
  cl_mem nv12_image;                       /* if the image is created from nv12 Image, it point to the image.*/
};

struct _cl_mem_gl_image {
  struct _cl_mem_image base;
  int fd;
#if defined(HAS_GL_EGL)
  EGLImage egl_image;
#endif
};

struct _cl_mem_buffer1d_image {
  struct _cl_mem_image base;
  size_t size; /* width in pixels, base.w is the width of a row */
  _cl_mem *descbuffer;
};

#define IS_1D_IMAGE(image)                                                                           \
  (image->image_type == CL_MEM_OBJECT_IMAGE1D || image->image_type == CL_MEM_OBJECT_IMAGE1D_ARRAY || \
   image->image_type == CL_MEM_OBJECT_IMAGE1D_BUFFER)

#define IS_3D_IMAGE(image) (image->image_type == CL_MEM_OBJECT_IMAGE3D)

#define IS_IMAGE_ARRAY(image) \
  (image->image_type == CL_MEM_OBJECT_IMAGE1D_ARRAY || image->image_type == CL_MEM_OBJECT_IMAGE2D_ARRAY)

inline static void cl_mem_image_init(struct _cl_mem_image *image, size_t w, size_t h, cl_mem_object_type image_type,
                                     size_t depth, cl_image_format fmt, uint32_t intel_fmt, uint32_t bpp,
                                     size_t row_pitch, size_t slice_pitch, cl_image_tiling_t tiling, size_t offset) {
  image->w = w;
  image->h = h;
  image->image_type = image_type;
  image->depth = depth;
  image->fmt = fmt;
  image->intel_fmt = intel_fmt;
  image->bpp = bpp;
  image->row_pitch = row_pitch;
  image->slice_pitch = slice_pitch;
  image->host_row_pitch = w * bpp;
  image->host_slice_pitch = slice_pitch ? w * bpp * h : 0;
  image->tiling = tiling;
  image->offset = offset;
}

struct _cl_mem_buffer {
  _cl_mem base;
  struct _cl_mem_buffer *subs;                /* Sub buf objects. */
  size_t sub_offset;                          /* The sub start offset. */
  struct _cl_mem_buffer *sub_prev, *sub_next; /* We chain the sub memory buffers together */
  pthread_mutex_t sub_lock;                   /* Sub buffers list lock*/
  struct _cl_mem_buffer *parent;              /* Point to the parent buffer if is sub-buffer */
};

#define PIPE_MAX_PACKET_SIZE 1024

struct _cl_mem_pipe {
  _cl_mem base;
  cl_uint packet_size, max_packets;
};

inline static struct _cl_mem_image *cl_mem_image(cl_mem mem) {
  assert(IS_IMAGE(mem));
  return (struct _cl_mem_image *)mem;
}

inline static struct _cl_mem_gl_image *cl_mem_gl_image(cl_mem mem) {
  assert(IS_GL_IMAGE(mem));
  return (struct _cl_mem_gl_image *)mem;
}

/* Query information about a memory object */
extern cl_mem_object_type cl_get_mem_object_type(cl_mem mem);

/* Query whether mem is in buffers */
extern cl_int cl_mem_is_valid(cl_mem mem, cl_context ctx);

/* Create a new memory object and initialize it with possible user data */
extern cl_mem cl_mem_new_buffer(cl_context, cl_mem_flags, size_t, void *, cl_int *);

extern cl_mem cl_mem_new_pipe(cl_context, cl_mem_flags, cl_uint packet_size, cl_uint max_packets, cl_int *);

/* Create a new sub memory object */
extern cl_mem cl_mem_new_sub_buffer(cl_mem, cl_mem_flags, cl_buffer_create_type, const void *, cl_int *);

/* Idem but this is an image */
extern cl_mem cl_mem_new_image(cl_context context, cl_mem_flags flags, const cl_image_format *image_format,
                               const cl_image_desc *image_desc, void *host_ptr, cl_int *errcode_ret);

/* Unref the object and delete it if no more reference */
extern void cl_mem_delete(cl_mem);

/* Destroy egl image. */
extern void cl_mem_gl_delete(struct _cl_mem_gl_image *);

/* Add one more reference to this object */
extern void cl_mem_add_ref(cl_mem);

/* api clEnqueueCopyBuffer help function */
extern cl_int cl_mem_copy(cl_command_queue queue, cl_event event, cl_mem src_buf, cl_mem dst_buf, size_t src_offset,
                          size_t dst_offset, size_t cb);

extern cl_int cl_mem_fill(cl_command_queue queue, cl_event e, const void *pattern, size_t pattern_size, cl_mem buffer,
                          size_t offset, size_t size);

extern cl_int cl_image_fill(cl_command_queue queue, cl_event e, const void *pattern, struct _cl_mem_image *,
                            const size_t *, const size_t *);

/* api clEnqueueCopyBufferRect help function */
extern cl_int cl_mem_copy_buffer_rect(cl_command_queue, cl_event event, cl_mem, cl_mem, const size_t *, const size_t *,
                                      const size_t *, size_t, size_t, size_t, size_t);

/* api clEnqueueCopyImage help function */
extern cl_int cl_mem_kernel_copy_image(cl_command_queue, cl_event event, struct _cl_mem_image *, struct _cl_mem_image *,
                                       const size_t *, const size_t *, const size_t *);

/* api clEnqueueCopyImageToBuffer help function */
extern cl_int cl_mem_copy_image_to_buffer(cl_command_queue, cl_event, struct _cl_mem_image *, cl_mem, const size_t *,
                                          const size_t, const size_t *);

/* api clEnqueueCopyBufferToImage help function */
extern cl_int cl_mem_copy_buffer_to_image(cl_command_queue, cl_event, cl_mem, struct _cl_mem_image *, const size_t,
                                          const size_t *, const size_t *);

/* Directly map a memory object */
extern void *cl_mem_map(cl_mem, int);

/* Unmap a memory object */
extern cl_int cl_mem_unmap(cl_mem);

/* Directly map a memory object in GTT mode */
extern void *cl_mem_map_gtt(cl_mem);

/* The address at which cl_mem_map will find the memory. Does not wait for the GPU */
extern void *cl_mem_get_address(cl_mem);

/* Unmap a memory object in GTT mode */
extern cl_int cl_mem_unmap_gtt(cl_mem);

/* Directly map a memory object - tiled images are mapped in GTT mode */
extern void *cl_mem_map_auto(cl_mem, int);

/* Unmap a memory object - tiled images are unmapped in GTT mode */
extern cl_int cl_mem_unmap_auto(cl_mem);

/* A new object without memory */
extern cl_mem cl_mem_allocate(enum cl_mem_type type, cl_context ctx, cl_mem_flags flags);

/* Copy a region of an image from memory of the program or to it (write). ptr is the place of the first pixel of the region */
extern cl_int cl_mem_transfer_image(struct _cl_mem_image *, const size_t *origin, const size_t *region, void *ptr,
                                    size_t row_pitch, size_t slice_pitch, cl_bool write);

/* Memory of another library. bo (may be NULL: an error) belongs to the object. Size 0 is all of it */
extern cl_mem cl_mem_new_shared_buffer(cl_context, cl_buffer bo, size_t size, cl_int *err);
extern cl_mem cl_mem_new_shared_image(cl_context, cl_buffer bo, const cl_image_format *, size_t width, size_t height,
                                      size_t row_pitch, size_t offset, cl_int *err);

extern cl_int cl_mem_record_map_mem(cl_mem mem, void *ptr, void **mem_ptr, size_t offset, size_t size);
extern cl_int cl_mem_record_map(cl_mem mem, const cl_mapped_ptr *map);
/* Find a mapping by the address that the program has and remove it from the list. False if there is none */
extern bool cl_mem_take_map(cl_mem mem, const void *ptr, cl_mapped_ptr *map);
/* Release a mapping, write the pixels back if there is a copy of them */
extern cl_int cl_mem_end_map(cl_mem mem, const cl_mapped_ptr *map);

/* For the arguments of kernels */
/* A kernel must not keep the memory of its arguments, the program has no way to take them back. So the object without
 * normal references loses its contents, and only the structure stays until the last weak one is gone */
extern void cl_mem_add_weak_ref(cl_mem);
extern void cl_mem_delete_weak_ref(cl_mem);
extern cl_int cl_mem_set_destructor_callback(cl_mem memobj, void(CL_CALLBACK *pfn_notify)(cl_mem, void *),
                                             void *user_data);
#endif /* __CL_MEM_H__ */
