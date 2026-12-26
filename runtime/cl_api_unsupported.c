/* 
 * Copyright © 2026 ilgrad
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
 */

/* Optional parts of OpenCL that need more than this hardware: pointers that are
 * the same on the processor and the GPU, queues inside of kernels. */

#include "cl_context.h"
#include "cl_command_queue.h"
#include "cl_device_id.h"
#include "cl_kernel.h"
#include "cl_mem.h"
#include "cl_program.h"

/* Shared virtual memory */

void *clSVMAlloc(cl_context context, cl_svm_mem_flags flags, size_t size, cl_uint alignment) { return NULL; }

void clSVMFree(cl_context context, void *svm_pointer) {}

static cl_int no_svm(cl_command_queue queue) {
  return CL_OBJECT_IS_COMMAND_QUEUE(queue) ? CL_INVALID_OPERATION : CL_INVALID_COMMAND_QUEUE;
}

cl_int clEnqueueSVMFree(cl_command_queue queue, cl_uint num, void *pointers[],
                        void(CL_CALLBACK *free_func)(cl_command_queue, cl_uint, void *[], void *), void *user_data,
                        cl_uint num_events, const cl_event *wait_list, cl_event *event) {
  return no_svm(queue);
}

cl_int clEnqueueSVMMemcpy(cl_command_queue queue, cl_bool blocking, void *dst, const void *src, size_t size,
                          cl_uint num_events, const cl_event *wait_list, cl_event *event) {
  return no_svm(queue);
}

cl_int clEnqueueSVMMemFill(cl_command_queue queue, void *dst, const void *pattern, size_t pattern_size, size_t size,
                           cl_uint num_events, const cl_event *wait_list, cl_event *event) {
  return no_svm(queue);
}

cl_int clEnqueueSVMMap(cl_command_queue queue, cl_bool blocking, cl_map_flags flags, void *ptr, size_t size,
                       cl_uint num_events, const cl_event *wait_list, cl_event *event) {
  return no_svm(queue);
}

cl_int clEnqueueSVMUnmap(cl_command_queue queue, void *ptr, cl_uint num_events, const cl_event *wait_list,
                         cl_event *event) {
  return no_svm(queue);
}

cl_int clEnqueueSVMMigrateMem(cl_command_queue queue, cl_uint num, const void **pointers, const size_t *sizes,
                              cl_mem_migration_flags flags, cl_uint num_events, const cl_event *wait_list,
                              cl_event *event) {
  return no_svm(queue);
}

cl_int clSetKernelArgSVMPointer(cl_kernel kernel, cl_uint index, const void *value) {
  return CL_OBJECT_IS_KERNEL(kernel) ? CL_INVALID_OPERATION : CL_INVALID_KERNEL;
}

cl_int clSetKernelExecInfo(cl_kernel kernel, cl_kernel_exec_info param_name, size_t size, const void *value) {
  return CL_OBJECT_IS_KERNEL(kernel) ? CL_INVALID_OPERATION : CL_INVALID_KERNEL;
}

/* Pipes */

cl_mem clCreatePipe(cl_context context, cl_mem_flags flags, cl_uint packet_size, cl_uint max_packets,
                    const cl_pipe_properties *properties, cl_int *errcode_ret) {
  if (errcode_ret) *errcode_ret = CL_OBJECT_IS_CONTEXT(context) ? CL_INVALID_OPERATION : CL_INVALID_CONTEXT;
  return NULL;
}

cl_int clGetPipeInfo(cl_mem pipe, cl_pipe_info param_name, size_t size, void *value, size_t *size_ret) {
  return CL_INVALID_MEM_OBJECT;
}

/* Queues inside of kernels */

cl_int clSetDefaultDeviceCommandQueue(cl_context context, cl_device_id device, cl_command_queue queue) {
  if (!CL_OBJECT_IS_CONTEXT(context)) return CL_INVALID_CONTEXT;
  return device == context->device ? CL_INVALID_OPERATION : CL_INVALID_DEVICE;
}

/* Destructors of variables */

cl_int clSetProgramReleaseCallback(cl_program program, void(CL_CALLBACK *pfn_notify)(cl_program, void *),
                                   void *user_data) {
  return CL_OBJECT_IS_PROGRAM(program) ? CL_INVALID_OPERATION : CL_INVALID_PROGRAM;
}
