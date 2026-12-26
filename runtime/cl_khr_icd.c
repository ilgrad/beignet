/* 
 * Copyright © 2013 Simon Richter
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

#include "cl_khr_icd.h"
#include "cl_platform_id.h"

#include <CL/cl_ext.h>
#include <CL/cl_gl.h>
#include <CL/cl_icd.h>

cl_int clIcdGetPlatformIDsKHR(cl_uint num_entries, cl_platform_id *platforms, cl_uint *num_platforms) {
  return clGetPlatformIDs(num_entries, platforms, num_platforms);
}

/* The loader calls through this table without looking at the version of the
 * device, so the functions of OpenCL 2.0 that we do not have must report an
 * error instead of being NULL. */
static cl_mem CL_API_CALL no_pipe(cl_context context, cl_mem_flags flags, cl_uint packet_size, cl_uint max_packets,
                                  const cl_pipe_properties *properties, cl_int *errcode_ret) {
  if (errcode_ret) *errcode_ret = CL_INVALID_OPERATION;
  return NULL;
}

static cl_int CL_API_CALL no_pipe_info(cl_mem pipe, cl_pipe_info param_name, size_t size, void *value,
                                       size_t *size_ret) {
  return CL_INVALID_MEM_OBJECT;
}

static void *CL_API_CALL no_svm_alloc(cl_context context, cl_svm_mem_flags flags, size_t size, cl_uint alignment) {
  return NULL;
}

static void CL_API_CALL no_svm_free(cl_context context, void *svm_pointer) {}

static cl_int CL_API_CALL no_enqueue_svm_free(cl_command_queue queue, cl_uint num, void *pointers[],
                                              void(CL_CALLBACK *free_func)(cl_command_queue, cl_uint, void *[], void *),
                                              void *user_data, cl_uint num_events, const cl_event *wait_list,
                                              cl_event *event) {
  return CL_INVALID_OPERATION;
}

static cl_int CL_API_CALL no_enqueue_svm_memcpy(cl_command_queue queue, cl_bool blocking, void *dst, const void *src,
                                                size_t size, cl_uint num_events, const cl_event *wait_list,
                                                cl_event *event) {
  return CL_INVALID_OPERATION;
}

static cl_int CL_API_CALL no_enqueue_svm_fill(cl_command_queue queue, void *dst, const void *pattern,
                                              size_t pattern_size, size_t size, cl_uint num_events,
                                              const cl_event *wait_list, cl_event *event) {
  return CL_INVALID_OPERATION;
}

static cl_int CL_API_CALL no_enqueue_svm_map(cl_command_queue queue, cl_bool blocking, cl_map_flags flags, void *ptr,
                                             size_t size, cl_uint num_events, const cl_event *wait_list,
                                             cl_event *event) {
  return CL_INVALID_OPERATION;
}

static cl_int CL_API_CALL no_enqueue_svm_unmap(cl_command_queue queue, void *ptr, cl_uint num_events,
                                               const cl_event *wait_list, cl_event *event) {
  return CL_INVALID_OPERATION;
}

static cl_int CL_API_CALL no_kernel_arg_svm(cl_kernel kernel, cl_uint index, const void *value) {
  return CL_INVALID_OPERATION;
}

static cl_int CL_API_CALL no_kernel_exec_info(cl_kernel kernel, cl_kernel_exec_info param_name, size_t size,
                                              const void *value) {
  return CL_INVALID_OPERATION;
}

#define ENTRY(function) .function = function
struct _cl_icd_dispatch const cl_khr_icd_dispatch = {
    ENTRY(clGetPlatformIDs),
    ENTRY(clGetPlatformInfo),
    ENTRY(clGetDeviceIDs),
    ENTRY(clGetDeviceInfo),
    ENTRY(clCreateContext),
    ENTRY(clCreateContextFromType),
    ENTRY(clRetainContext),
    ENTRY(clReleaseContext),
    ENTRY(clGetContextInfo),
    ENTRY(clCreateCommandQueue),
    ENTRY(clRetainCommandQueue),
    ENTRY(clReleaseCommandQueue),
    ENTRY(clGetCommandQueueInfo),
    ENTRY(clCreateBuffer),
    ENTRY(clCreateImage2D),
    ENTRY(clCreateImage3D),
    ENTRY(clRetainMemObject),
    ENTRY(clReleaseMemObject),
    ENTRY(clGetSupportedImageFormats),
    ENTRY(clGetMemObjectInfo),
    ENTRY(clGetImageInfo),
    ENTRY(clCreateSampler),
    ENTRY(clRetainSampler),
    ENTRY(clReleaseSampler),
    ENTRY(clGetSamplerInfo),
    ENTRY(clCreateProgramWithSource),
    ENTRY(clCreateProgramWithBinary),
    ENTRY(clRetainProgram),
    ENTRY(clReleaseProgram),
    ENTRY(clBuildProgram),
    ENTRY(clUnloadCompiler),
    ENTRY(clGetProgramInfo),
    ENTRY(clGetProgramBuildInfo),
    ENTRY(clCreateKernel),
    ENTRY(clCreateKernelsInProgram),
    ENTRY(clRetainKernel),
    ENTRY(clReleaseKernel),
    ENTRY(clSetKernelArg),
    ENTRY(clGetKernelInfo),
    ENTRY(clGetKernelWorkGroupInfo),
    ENTRY(clWaitForEvents),
    ENTRY(clGetEventInfo),
    ENTRY(clRetainEvent),
    ENTRY(clReleaseEvent),
    ENTRY(clGetEventProfilingInfo),
    ENTRY(clFlush),
    ENTRY(clFinish),
    ENTRY(clEnqueueReadBuffer),
    ENTRY(clEnqueueWriteBuffer),
    ENTRY(clEnqueueCopyBuffer),
    ENTRY(clEnqueueReadImage),
    ENTRY(clEnqueueWriteImage),
    ENTRY(clEnqueueCopyImage),
    ENTRY(clEnqueueCopyImageToBuffer),
    ENTRY(clEnqueueCopyBufferToImage),
    ENTRY(clEnqueueMapBuffer),
    ENTRY(clEnqueueMapImage),
    ENTRY(clEnqueueUnmapMemObject),
    ENTRY(clEnqueueNDRangeKernel),
    ENTRY(clEnqueueTask),
    ENTRY(clEnqueueNativeKernel),
    ENTRY(clEnqueueMarker),
    ENTRY(clEnqueueWaitForEvents),
    ENTRY(clEnqueueBarrier),
    ENTRY(clGetExtensionFunctionAddress),
    ENTRY(clSetEventCallback),
    ENTRY(clCreateSubBuffer),
    ENTRY(clSetMemObjectDestructorCallback),
    ENTRY(clCreateUserEvent),
    ENTRY(clSetUserEventStatus),
    ENTRY(clEnqueueReadBufferRect),
    ENTRY(clEnqueueWriteBufferRect),
    ENTRY(clEnqueueCopyBufferRect),
    ENTRY(clCreateSubDevices),
    ENTRY(clRetainDevice),
    ENTRY(clReleaseDevice),
    ENTRY(clCreateImage),
    ENTRY(clCreateProgramWithBuiltInKernels),
    ENTRY(clCompileProgram),
    ENTRY(clLinkProgram),
    ENTRY(clUnloadPlatformCompiler),
    ENTRY(clGetKernelArgInfo),
    ENTRY(clEnqueueFillBuffer),
    ENTRY(clEnqueueFillImage),
    ENTRY(clEnqueueMigrateMemObjects),
    ENTRY(clEnqueueMarkerWithWaitList),
    ENTRY(clEnqueueBarrierWithWaitList),
    ENTRY(clGetExtensionFunctionAddressForPlatform),
    ENTRY(clCreateCommandQueueWithProperties),
    ENTRY(clCreateSamplerWithProperties),
    ENTRY(clGetKernelSubGroupInfoKHR),
#ifdef HAS_GL_EGL
    ENTRY(clCreateFromGLBuffer),
    ENTRY(clCreateFromGLTexture2D),
    ENTRY(clEnqueueAcquireGLObjects),
    ENTRY(clEnqueueReleaseGLObjects),
    ENTRY(clCreateFromGLTexture),
#endif
    .clCreatePipe = no_pipe,
    .clGetPipeInfo = no_pipe_info,
    .clSVMAlloc = no_svm_alloc,
    .clSVMFree = no_svm_free,
    .clEnqueueSVMFree = no_enqueue_svm_free,
    .clEnqueueSVMMemcpy = no_enqueue_svm_memcpy,
    .clEnqueueSVMMemFill = no_enqueue_svm_fill,
    .clEnqueueSVMMap = no_enqueue_svm_map,
    .clEnqueueSVMUnmap = no_enqueue_svm_unmap,
    .clSetKernelArgSVMPointer = no_kernel_arg_svm,
    .clSetKernelExecInfo = no_kernel_exec_info,
};
