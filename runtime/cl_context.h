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

#ifndef __CL_CONTEXT_H__
#define __CL_CONTEXT_H__

#include "CL/cl.h"
#include "CL/cl_ext.h"
#include "cl_driver.h"
#include "cl_base_object.h"
#include "internal_kernels.h" /* made by CMake from the files in kernels/ */

struct _cl_context {
  _cl_base_object base;
  cl_driver drv; /* the open GPU */
  cl_device_id device;
  list_head queues;                                     /* the end of an event wakes them up */
  cl_uint queue_modify_disable;                         /* somebody is reading this list */
  list_head mem_objects;                                /* to find out whether a pointer is a cl_mem */
  cl_program internal_programs[CL_INTERNAL_KERNEL_NUM]; /* they copy and fill buffers and images */
  cl_command_queue image_queue;                         /* copies the data of new images */
  void *egl_display, *egl_context;                      /* for the textures of OpenGL */
  cl_context_properties *properties;                    /* as given by the user */
  cl_uint properties_num;
  struct cl_context_callback { /* of clSetContextDestructorCallback(), the last one first */
    struct cl_context_callback *next;
    void(CL_CALLBACK *notify)(cl_context, void *user_data);
    void *user_data;
  } *callbacks;
};

#define CL_OBJECT_CONTEXT_MAGIC 0x20BBCADE993134AALL
#define CL_OBJECT_IS_CONTEXT(obj) \
  ((obj && ((cl_base_object)obj)->magic == CL_OBJECT_CONTEXT_MAGIC && CL_OBJECT_GET_REF(obj) >= 1))

extern cl_context cl_context_new(const cl_context_properties *, cl_device_id, cl_int *err);
extern void cl_context_delete(cl_context);
extern void cl_context_add_ref(cl_context);

/* These also hold a reference to the context */
extern void cl_context_add_queue(cl_context ctx, cl_command_queue queue);
extern void cl_context_remove_queue(cl_context ctx, cl_command_queue queue);
extern void cl_context_add_mem(cl_context ctx, cl_mem mem);
extern void cl_context_remove_mem(cl_context ctx, cl_mem mem);

/* A new kernel from kernels/, name NULL is the first one of the file. NULL without memory */
extern cl_kernel cl_context_get_internal_kernel(cl_context, enum cl_internal_kernel, const char *name);

#endif /* __CL_CONTEXT_H__ */
