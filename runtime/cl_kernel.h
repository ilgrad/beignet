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

#ifndef __CL_KERNEL_H__
#define __CL_KERNEL_H__

#include "cl_base_object.h"
#include "cl_driver.h"
#include "cl_image.h"
#include "gbe.h"
#include "CL/cl.h"
#include "CL/cl_ext.h"
#include <stdatomic.h>

/* What clSetKernelArg() got. Values are in the curbe already */
typedef struct cl_argument {
  cl_mem mem;         /* buffers and images, may be NULL */
  cl_image_view view; /* only for images */
  uint32_t local_sz;  /* size of a __local buffer */
  bool is_set;        /* the kernel cannot run before */
} cl_argument;

/* What the finished launches of a kernel have shown. It belongs to certain values of the arguments, a new value gets a
 * new one: it may be the number of loops. The running launches hold it too. */
typedef struct cl_speed {
  atomic_int ref_n;
  _Atomic float thread_ns; /* nanoseconds per thread, 0 if nobody knows */
} cl_speed;

struct _cl_kernel {
  _cl_base_object base;
  cl_program program;
  gbe_kernel opaque;  /* the compiled kernel, it belongs to the program */
  cl_buffer bo;       /* its machine code in GPU memory */
  cl_buffer large_bo; /* the code for large buffers, see cl_kernel_get_large_bo() */
  char *curbe;        /* constants that are the same for all threads */
  size_t curbe_sz;
  uint32_t samplers[GEN_MAX_SAMPLERS];
  size_t sampler_sz;
  struct ImageInfo *images; /* the images among the arguments */
  size_t image_sz;
  size_t compile_wg_sz[3]; /* __attribute__((reqd_work_group_size)), 0 without */
  cl_argument *args;
  cl_uint arg_n;
  bool ref_its_program;       /* a kernel of the user, it holds a reference */
  bool vme;                   /* the built-in kernel for motion estimation */
  cl_accelerator_intel accel; /* its first argument */
  cl_speed *speed;
  cl_speed *usual; /* the same of the last finished kernel with this code, whatever its arguments were */
};

#define CL_OBJECT_KERNEL_MAGIC 0x1234567890abedefLL
#define CL_OBJECT_IS_KERNEL(obj) \
  ((obj && ((cl_base_object)obj)->magic == CL_OBJECT_KERNEL_MAGIC && CL_OBJECT_GET_REF(obj) >= 1))

/* A kernel of a program, NULL without memory */
extern cl_kernel cl_kernel_new(cl_program, gbe_kernel);
/* The machine code for buffers that the sampler cannot read, see gbe_kernel_get_code_for_large_buffers() */
extern cl_buffer cl_kernel_get_large_bo(cl_kernel);
/* A copy for the user, it has its own arguments */
extern cl_kernel cl_kernel_dup(cl_kernel);
/* The same with a copy of the arguments */
extern cl_kernel cl_kernel_clone(cl_kernel);
extern void cl_kernel_delete(cl_kernel);
extern void cl_kernel_add_ref(cl_kernel);

extern const char *cl_kernel_get_name(cl_kernel);

extern cl_int cl_kernel_set_arg(cl_kernel, cl_uint index, size_t size, const void *value);
extern cl_int cl_get_kernel_arg_info(cl_kernel, cl_uint index, cl_kernel_arg_info param_name, size_t param_value_size,
                                     void *param_value, size_t *param_value_size_ret);
/* May the last work group be smaller than the others? */
extern bool cl_kernel_allows_rest(cl_kernel);
extern cl_speed *cl_speed_add_ref(cl_speed *);
extern void cl_speed_delete(cl_speed *);
/* Memory for the __local buffers among the arguments */
extern size_t cl_kernel_get_local_arg_size(cl_kernel);

#endif /* __CL_KERNEL_H__ */
