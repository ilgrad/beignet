/*
 * Copyright Â© 2012 Intel Corporation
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
 */
#include "cl_context.h"
#include "cl_command_queue.h"
#include "cl_device_id.h"
#include "CL/cl.h"
#include <stdlib.h>

/* Depreciated in 2.0 later */
cl_command_queue clCreateCommandQueue(cl_context context, cl_device_id device, cl_command_queue_properties properties,
                                      cl_int *errcode_ret) {
  const cl_queue_properties props[] = {CL_QUEUE_PROPERTIES, properties, 0};
  cl_command_queue queue = clCreateCommandQueueWithProperties(context, device, props, errcode_ret);
  if (queue) {
    free(queue->properties.list);
    queue->properties = (cl_property_list){NULL, 0};
  }
  return queue;
}

/* Only for devices of OpenCL 1.0 */
cl_int clSetCommandQueueProperty(cl_command_queue queue, cl_command_queue_properties properties, cl_bool enable,
                                 cl_command_queue_properties *old_properties) {
  return CL_OBJECT_IS_COMMAND_QUEUE(queue) ? CL_INVALID_OPERATION : CL_INVALID_COMMAND_QUEUE;
}

/* 2.0 new API for create command queue. */
cl_command_queue clCreateCommandQueueWithProperties(cl_context context, cl_device_id device,
                                                    const cl_queue_properties *properties, cl_int *errcode_ret) {
  cl_command_queue_properties value = 0;
  cl_command_queue queue = NULL;
  cl_int err = CL_SUCCESS;

  if (!CL_OBJECT_IS_CONTEXT(context))
    err = CL_INVALID_CONTEXT;
  else if (device != context->device)
    err = CL_INVALID_DEVICE;
  else if (properties && properties[0]) {
    /* The other properties are for queues on the device */
    if (properties[0] != CL_QUEUE_PROPERTIES || properties[2] != 0)
      err = CL_INVALID_VALUE;
    else {
      value = properties[1];
      if (value & ~(cl_command_queue_properties)(CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE | CL_QUEUE_PROFILING_ENABLE |
                                                 CL_QUEUE_ON_DEVICE | CL_QUEUE_ON_DEVICE_DEFAULT))
        err = CL_INVALID_VALUE;
      else if (value & (CL_QUEUE_ON_DEVICE | CL_QUEUE_ON_DEVICE_DEFAULT))
        err = CL_INVALID_QUEUE_PROPERTIES;
    }
  }
  if (err == CL_SUCCESS) queue = cl_create_command_queue(context, value, &err);
  if (queue && (err = cl_copy_properties(&queue->properties, properties)) != CL_SUCCESS) {
    cl_command_queue_delete(queue);
    queue = NULL;
  }

  if (errcode_ret) *errcode_ret = err;
  return queue;
}

cl_int clGetCommandQueueInfo(cl_command_queue command_queue, cl_command_queue_info param_name, size_t param_value_size,
                             void *param_value, size_t *param_value_size_ret) {
  const cl_command_queue no_queue = NULL;
  const void *src_ptr = NULL;
  size_t src_size = 0;
  cl_int ref;

  if (!CL_OBJECT_IS_COMMAND_QUEUE(command_queue)) {
    return CL_INVALID_COMMAND_QUEUE;
  }

  if (param_name == CL_QUEUE_CONTEXT) {
    src_ptr = &command_queue->ctx;
    src_size = sizeof(cl_context);
  } else if (param_name == CL_QUEUE_DEVICE) {
    src_ptr = &command_queue->ctx->device;
    src_size = sizeof(cl_device_id);
  } else if (param_name == CL_QUEUE_REFERENCE_COUNT) {
    ref = CL_OBJECT_GET_REF(command_queue);
    src_ptr = &ref;
    src_size = sizeof(cl_int);
  } else if (param_name == CL_QUEUE_PROPERTIES) {
    src_ptr = &command_queue->props;
    src_size = sizeof(cl_command_queue_properties);
  } else if (param_name == CL_QUEUE_PROPERTIES_ARRAY) {
    src_ptr = command_queue->properties.list;
    src_size = command_queue->properties.size;
  } else if (param_name == CL_QUEUE_DEVICE_DEFAULT) {
    src_ptr = &no_queue;
    src_size = sizeof(no_queue);
  } else if (param_name == CL_QUEUE_SIZE) {
    return CL_INVALID_COMMAND_QUEUE; /* only for queues on the device */
  } else {
    return CL_INVALID_VALUE;
  }

  return cl_get_info_helper(src_ptr, src_size, param_value, param_value_size, param_value_size_ret);
}

cl_int clFlush(cl_command_queue command_queue) {
  if (!CL_OBJECT_IS_COMMAND_QUEUE(command_queue)) {
    return CL_INVALID_COMMAND_QUEUE;
  }

  return cl_command_queue_wait_flush(command_queue);
}

cl_int clFinish(cl_command_queue command_queue) {
  if (!CL_OBJECT_IS_COMMAND_QUEUE(command_queue)) {
    return CL_INVALID_COMMAND_QUEUE;
  }

  return cl_command_queue_wait_finish(command_queue);
}

cl_int clRetainCommandQueue(cl_command_queue command_queue) {
  if (!CL_OBJECT_IS_COMMAND_QUEUE(command_queue)) {
    return CL_INVALID_COMMAND_QUEUE;
  }
  cl_command_queue_add_ref(command_queue);
  return CL_SUCCESS;
}

cl_int clReleaseCommandQueue(cl_command_queue command_queue) {
  if (!CL_OBJECT_IS_COMMAND_QUEUE(command_queue)) {
    return CL_INVALID_COMMAND_QUEUE;
  }

  cl_command_queue_wait_flush(command_queue);

  cl_command_queue_delete(command_queue);
  return CL_SUCCESS;
}
