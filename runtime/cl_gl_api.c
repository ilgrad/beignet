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
 * Author: Zhigang Gong <zhigang.gong@intel.com>
 */

#include <stdio.h>
#include <string.h>
#include <assert.h>
#include <GL/gl.h>

#include "cl_platform_id.h"
#include "cl_device_id.h"
#include "cl_context.h"
#include "cl_command_queue.h"
#include "cl_program.h"
#include "cl_kernel.h"
#include "cl_mem.h"
#include "cl_image.h"
#include "cl_sampler.h"
#include "cl_utils.h"
#include "cl_enqueue.h"
#include "cl_event.h"

#include "CL/cl.h"
#include "CL/cl_gl.h"
#include "CL/cl_intel.h"
#include "cl_mem_gl.h"

#define CHECK_GL_CONTEXT(CTX)                 \
  do {                                        \
    if (UNLIKELY(CTX->egl_display == NULL)) { \
      err = CL_INVALID_CONTEXT;               \
      goto error;                             \
    }                                         \
  } while (0)

cl_mem clCreateFromGLBuffer(cl_context context, cl_mem_flags flags, GLuint bufobj, cl_int *errcode_ret) {
  /* There is no way to get the memory of an OpenGL buffer from EGL */
  if (errcode_ret) *errcode_ret = CL_OBJECT_IS_CONTEXT(context) ? CL_INVALID_GL_OBJECT : CL_INVALID_CONTEXT;
  return NULL;
}

cl_mem clCreateFromGLTexture2D(cl_context context, cl_mem_flags flags, GLenum texture_target, GLint miplevel,
                               GLuint texture, cl_int *errcode_ret) {
  return clCreateFromGLTexture(context, flags, texture_target, miplevel, texture, errcode_ret);
}

cl_mem clCreateFromGLTexture3D(cl_context context, cl_mem_flags flags, GLenum texture_target, GLint miplevel,
                               GLuint texture, cl_int *errcode_ret) {
  return clCreateFromGLTexture(context, flags, texture_target, miplevel, texture, errcode_ret);
}

cl_mem clCreateFromGLTexture(cl_context context, cl_mem_flags flags, cl_GLenum target, cl_GLint miplevel,
                             cl_GLuint texture, cl_int *errcode_ret) {
  cl_mem mem = NULL;
  cl_int err = CL_SUCCESS;
  CHECK_CONTEXT(context);
  CHECK_GL_CONTEXT(context);

  //We just support GL_TEXTURE_2D now.
  if (target != GL_TEXTURE_2D) {
    err = CL_INVALID_VALUE;
    goto error;
  }

  mem = cl_mem_new_gl_texture(context, flags, target, miplevel, texture, &err);
error:
  if (errcode_ret) *errcode_ret = err;
  return mem;
}

/* The textures always are in memory that both sides see, only the order counts */
static cl_int enqueue_gl_objects(cl_command_queue queue, cl_uint num_objects, const cl_mem *objects, cl_uint num_events,
                                 const cl_event *wait_list, cl_event *event, cl_command_type type) {
  cl_int err, status;
  cl_event e;

  if (!CL_OBJECT_IS_COMMAND_QUEUE(queue)) return CL_INVALID_COMMAND_QUEUE;
  if (queue->ctx->egl_display == NULL) return CL_INVALID_CONTEXT;
  if ((num_objects == 0) != (objects == NULL)) return CL_INVALID_VALUE;
  for (cl_uint i = 0; i < num_objects; i++) {
    if (!CL_OBJECT_IS_MEM(objects[i])) return CL_INVALID_MEM_OBJECT;
    if (!IS_GL_IMAGE(objects[i])) return CL_INVALID_GL_OBJECT;
  }
  err = cl_event_check_waitlist(num_events, wait_list, event, queue->ctx);
  if (err != CL_SUCCESS) return err;

  e = cl_event_create(queue->ctx, queue, num_events, wait_list, type, &err);
  if (err != CL_SUCCESS) return err;
  e->exec_data.type = EnqueueReturnSuccesss;
  status = cl_event_is_ready(e);
  if (cl_command_queue_allow_bypass_submit(queue) && status == CL_COMPLETE)
    err = cl_event_exec(e, CL_COMPLETE, CL_FALSE);
  else {
    err = cl_event_exec(e, CL_SUBMITTED, CL_TRUE);
    if (err == CL_SUCCESS) cl_command_queue_enqueue_event(queue, e);
  }
  if (err == CL_SUCCESS && event)
    *event = e;
  else
    cl_event_delete(e);
  return err;
}

cl_int clEnqueueAcquireGLObjects(cl_command_queue command_queue, cl_uint num_objects, const cl_mem *mem_objects,
                                 cl_uint num_events_in_wait_list, const cl_event *event_wait_list, cl_event *event) {
  return enqueue_gl_objects(command_queue, num_objects, mem_objects, num_events_in_wait_list, event_wait_list, event,
                            CL_COMMAND_ACQUIRE_GL_OBJECTS);
}

cl_int clEnqueueReleaseGLObjects(cl_command_queue command_queue, cl_uint num_objects, const cl_mem *mem_objects,
                                 cl_uint num_events_in_wait_list, const cl_event *event_wait_list, cl_event *event) {
  return enqueue_gl_objects(command_queue, num_objects, mem_objects, num_events_in_wait_list, event_wait_list, event,
                            CL_COMMAND_RELEASE_GL_OBJECTS);
}
