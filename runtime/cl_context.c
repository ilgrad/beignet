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

#include "cl_context.h"
#include "cl_command_queue.h"
#include "cl_device_id.h"
#include "cl_kernel.h"
#include "cl_mem.h"
#include "cl_platform_id.h"
#include "cl_program.h"
#include "cl_utils.h"

#include "CL/cl_gl.h"

#include <stdlib.h>
#include <assert.h>
#include <string.h>

void cl_context_add_queue(cl_context ctx, cl_command_queue queue) {
  cl_context_add_ref(ctx);
  CL_OBJECT_LOCK(ctx);
  while (ctx->queue_modify_disable) CL_OBJECT_WAIT_ON_COND(ctx);
  list_add_tail(&ctx->queues, &queue->base.node);
  CL_OBJECT_UNLOCK(ctx);
  queue->ctx = ctx;
}

void cl_context_remove_queue(cl_context ctx, cl_command_queue queue) {
  CL_OBJECT_LOCK(ctx);
  while (ctx->queue_modify_disable) CL_OBJECT_WAIT_ON_COND(ctx);
  list_node_del(&queue->base.node);
  CL_OBJECT_UNLOCK(ctx);
  queue->ctx = NULL;
  cl_context_delete(ctx);
}

void cl_context_add_mem(cl_context ctx, cl_mem mem) {
  cl_context_add_ref(ctx);
  CL_OBJECT_LOCK(ctx);
  list_add_tail(&ctx->mem_objects, &mem->base.node);
  CL_OBJECT_UNLOCK(ctx);
  mem->ctx = ctx;
}

void cl_context_remove_mem(cl_context ctx, cl_mem mem) {
  CL_OBJECT_LOCK(ctx);
  list_node_del(&mem->base.node);
  CL_OBJECT_UNLOCK(ctx);
  mem->ctx = NULL;
  cl_context_delete(ctx);
}

/* Check the properties and copy them, every name may appear once */
static cl_int read_properties(cl_context ctx, const cl_context_properties *prop) {
  cl_uint n = 0;

  if (prop == NULL) return CL_SUCCESS;
  for (; prop[n]; n += 2) {
    const cl_context_properties value = prop[n + 1];
    for (cl_uint i = 0; i < n; i += 2)
      if (prop[i] == prop[n]) return CL_INVALID_PROPERTY;
    switch (prop[n]) {
    case CL_CONTEXT_PLATFORM:
      if ((cl_platform_id)value != cl_get_platform_default()) return CL_INVALID_PLATFORM;
      break;
    case CL_GL_CONTEXT_KHR: ctx->egl_context = (void *)value; break;
    case CL_EGL_DISPLAY_KHR: ctx->egl_display = (void *)value; break;
    case CL_GLX_DISPLAY_KHR:
    case CL_WGL_HDC_KHR:
    case CL_CGL_SHAREGROUP_KHR: return CL_INVALID_GL_SHAREGROUP_REFERENCE_KHR; /* EGL only */
    default: return CL_INVALID_PROPERTY;
    }
  }
  n++;
  ctx->properties = CALLOC_ARRAY(cl_context_properties, n);
  if (ctx->properties == NULL) return CL_OUT_OF_HOST_MEMORY;
  memcpy(ctx->properties, prop, n * sizeof(*prop));
  ctx->properties_num = n;
  return CL_SUCCESS;
}

cl_context cl_context_new(const cl_context_properties *properties, cl_device_id device, cl_int *err) {
  cl_context ctx = CALLOC(struct _cl_context);
  if (ctx == NULL) {
    *err = CL_OUT_OF_HOST_MEMORY;
    return NULL;
  }
  CL_OBJECT_INIT_BASE(ctx, CL_OBJECT_CONTEXT_MAGIC);
  ctx->device = device;
  list_init(&ctx->queues);
  list_init(&ctx->mem_objects);
  *err = read_properties(ctx, properties);
  if (*err == CL_SUCCESS) {
    ctx->drv = cl_driver_new();
    if (ctx->drv == NULL)
      *err = CL_DEVICE_NOT_AVAILABLE;
    else
      ctx->drv->atomics_in_l3 = device->atomics_in_l3;
  }
  if (*err != CL_SUCCESS) {
    cl_context_delete(ctx);
    return NULL;
  }
  return ctx;
}

void cl_context_delete(cl_context ctx) {
  /* The internal objects hold references as well */
  int internal_refs = 1;

  if (UNLIKELY(ctx == NULL)) return;
  for (int i = 0; i < CL_INTERNAL_KERNEL_NUM; i++) internal_refs += ctx->internal_programs[i] != NULL;
  internal_refs += ctx->image_queue != NULL;
  if (CL_OBJECT_DEC_REF(ctx) > internal_refs) return;

  /* One more reference, so that deleting them does not come back here */
  CL_OBJECT_INC_REF(ctx);
  if (ctx->image_queue) {
    cl_command_queue queue = ctx->image_queue;
    ctx->image_queue = NULL;
    cl_command_queue_delete(queue);
  }
  for (int i = 0; i < CL_INTERNAL_KERNEL_NUM; i++) {
    cl_program program = ctx->internal_programs[i];
    ctx->internal_programs[i] = NULL;
    cl_program_delete(program);
  }
  CL_OBJECT_DEC_REF(ctx);

  while (ctx->callbacks) {
    struct cl_context_callback *callback = ctx->callbacks;
    ctx->callbacks = callback->next;
    callback->notify(ctx, callback->user_data);
    free(callback);
  }
  free(ctx->properties);
  cl_driver_delete(ctx->drv);
  CL_OBJECT_DESTROY_BASE(ctx);
  free(ctx);
}

void cl_context_add_ref(cl_context ctx) { CL_OBJECT_INC_REF(ctx); }

cl_kernel cl_context_get_internal_kernel(cl_context ctx, enum cl_internal_kernel index, const char *name) {
  cl_kernel kernel = NULL;

  CL_OBJECT_TAKE_OWNERSHIP(ctx, 1);
  if (ctx->internal_programs[index] == NULL)
    ctx->internal_programs[index] = cl_program_create_internal(ctx, index, NULL);
  if (ctx->internal_programs[index]) kernel = cl_program_create_kernel(ctx->internal_programs[index], name, NULL);
  CL_OBJECT_RELEASE_OWNERSHIP(ctx);
  return kernel;
}
