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

/* The functions of the extensions, clGetExtensionFunctionAddress() finds them */

#include "cl_accelerator_intel.h"
#include "cl_context.h"
#include "cl_device_id.h"
#include "cl_khr_icd.h"
#include "cl_mem.h"
#include "cl_platform_id.h"
#include "cl_program.h"
#include "cl_utils.h"

#include "CL/cl_intel.h"

#include <string.h>

/* The names from the time before OpenCL 2.0, 2.1 and 3.1 */
cl_command_queue clCreateCommandQueueWithPropertiesKHR(cl_context context, cl_device_id device,
                                                       const cl_queue_properties_khr *properties, cl_int *errcode_ret) {
  return clCreateCommandQueueWithProperties(context, device, properties, errcode_ret);
}

cl_program clCreateProgramWithILKHR(cl_context context, const void *il, size_t length, cl_int *errcode_ret) {
  return clCreateProgramWithIL(context, il, length, errcode_ret);
}

cl_int clGetKernelSuggestedLocalWorkSizeKHR(cl_command_queue queue, cl_kernel kernel, cl_uint work_dim,
                                            const size_t *global_offset, const size_t *global_size,
                                            size_t *suggested_local_size) {
  return clGetKernelSuggestedLocalWorkSize(queue, kernel, work_dim, global_offset, global_size, suggested_local_size);
}

void *clGetExtensionFunctionAddress(const char *func_name) {
#define FUNCTION(x) \
  {                 \
    #x, (void *)x   \
  }
  static const struct {
    const char *name;
    void *address;
  } functions[] = {
      FUNCTION(clIcdGetPlatformIDsKHR),      FUNCTION(clCreateProgramWithLLVMIntel),
      FUNCTION(clGetGenVersionIntel),        FUNCTION(clMapBufferIntel),
      FUNCTION(clUnmapBufferIntel),          FUNCTION(clMapBufferGTTIntel),
      FUNCTION(clUnmapBufferGTTIntel),       FUNCTION(clCreateBufferFromLibvaIntel),
      FUNCTION(clCreateImageFromLibvaIntel), FUNCTION(clGetMemObjectFdIntel),
      FUNCTION(clCreateBufferFromFdINTEL),   FUNCTION(clCreateImageFromFdINTEL),
      FUNCTION(clCreateAcceleratorINTEL),    FUNCTION(clRetainAcceleratorINTEL),
      FUNCTION(clReleaseAcceleratorINTEL),   FUNCTION(clGetAcceleratorInfoINTEL),
      FUNCTION(clGetKernelSubGroupInfoKHR),  FUNCTION(clCreateCommandQueueWithPropertiesKHR),
      FUNCTION(clCreateProgramWithILKHR),    FUNCTION(clGetKernelSuggestedLocalWorkSizeKHR),
  };
#undef FUNCTION
  for (size_t i = 0; func_name && i < ELEMENTS(functions); i++)
    if (strcmp(functions[i].name, func_name) == 0) return functions[i].address;
  return NULL;
}

void *clGetExtensionFunctionAddressForPlatform(cl_platform_id platform, const char *func_name) {
  return platform && platform != cl_get_platform_default() ? NULL : clGetExtensionFunctionAddress(func_name);
}

/**************************************************************************
 * Memory
 **************************************************************************/
void *clMapBufferIntel(cl_mem mem, cl_int *errcode_ret) {
  const bool valid = CL_OBJECT_IS_MEM(mem);
  if (errcode_ret) *errcode_ret = valid ? CL_SUCCESS : CL_INVALID_MEM_OBJECT;
  return valid ? cl_mem_map(mem, 1) : NULL;
}

cl_int clUnmapBufferIntel(cl_mem mem) { return CL_OBJECT_IS_MEM(mem) ? cl_mem_unmap(mem) : CL_INVALID_MEM_OBJECT; }

void *clMapBufferGTTIntel(cl_mem mem, cl_int *errcode_ret) {
  const bool valid = CL_OBJECT_IS_MEM(mem);
  if (errcode_ret) *errcode_ret = valid ? CL_SUCCESS : CL_INVALID_MEM_OBJECT;
  return valid ? cl_mem_map_gtt(mem) : NULL;
}

cl_int clUnmapBufferGTTIntel(cl_mem mem) {
  return CL_OBJECT_IS_MEM(mem) ? cl_mem_unmap_gtt(mem) : CL_INVALID_MEM_OBJECT;
}

cl_mem clCreateBufferFromLibvaIntel(cl_context context, unsigned int bo_name, cl_int *errcode_ret) {
  cl_mem mem = NULL;
  cl_int err = CL_SUCCESS;

  CHECK_CONTEXT(context);
  mem = cl_mem_new_shared_buffer(context, cl_buffer_from_name(context->drv, bo_name), 0, &err);
error:
  if (errcode_ret) *errcode_ret = err;
  return mem;
}

cl_mem clCreateImageFromLibvaIntel(cl_context context, const cl_libva_image *info, cl_int *errcode_ret) {
  cl_mem mem = NULL;
  cl_int err = CL_SUCCESS;

  CHECK_CONTEXT(context);
  INVALID_VALUE_IF(info == NULL);
  mem = cl_mem_new_shared_image(context, cl_buffer_from_name(context->drv, info->bo_name), &info->fmt, info->width,
                                info->height, info->row_pitch, info->offset, &err);
error:
  if (errcode_ret) *errcode_ret = err;
  return mem;
}

cl_int clGetMemObjectFdIntel(cl_context context, cl_mem mem, int *fd) {
  cl_int err = CL_SUCCESS;

  CHECK_CONTEXT(context);
  CHECK_MEM(mem);
  if (drm_intel_bo_gem_export_to_prime(mem->bo, fd) != 0) err = CL_INVALID_OPERATION;
error:
  return err;
}

cl_mem clCreateBufferFromFdINTEL(cl_context context, const cl_import_buffer_info_intel *info, cl_int *errcode_ret) {
  cl_mem mem = NULL;
  cl_int err = CL_SUCCESS;

  CHECK_CONTEXT(context);
  INVALID_VALUE_IF(info == NULL);
  mem = cl_mem_new_shared_buffer(context, cl_buffer_from_fd(context->drv, info->fd, info->size), info->size, &err);
error:
  if (errcode_ret) *errcode_ret = err;
  return mem;
}

cl_mem clCreateImageFromFdINTEL(cl_context context, const cl_import_image_info_intel *info, cl_int *errcode_ret) {
  cl_mem mem = NULL;
  cl_int err = CL_SUCCESS;

  CHECK_CONTEXT(context);
  INVALID_VALUE_IF(info == NULL);
  if (info->type == CL_MEM_OBJECT_IMAGE2D)
    mem = cl_mem_new_shared_image(context, cl_buffer_from_fd(context->drv, info->fd, info->size), &info->fmt,
                                  info->width, info->height, info->row_pitch, info->offset, &err);
  else
    err = CL_INVALID_ARG_VALUE;
error:
  if (errcode_ret) *errcode_ret = err;
  return mem;
}

/**************************************************************************
 * Programs and devices
 **************************************************************************/
cl_int clGetGenVersionIntel(cl_device_id device, cl_int *ver) {
  if (!CL_OBJECT_IS_DEVICE(device)) return CL_INVALID_DEVICE;
  if (ver == NULL) return CL_INVALID_VALUE;
  *ver = device->gen75 ? 75 : 7;
  return CL_SUCCESS;
}

cl_program clCreateProgramWithLLVMIntel(cl_context context, cl_uint num_devices, const cl_device_id *devices,
                                        const char *filename, cl_int *errcode_ret) {
  cl_program program = NULL;
  cl_int err = CL_SUCCESS;

  CHECK_CONTEXT(context);
  err = cl_devices_list_check(num_devices, devices);
  if (err != CL_SUCCESS) goto error;
  INVALID_VALUE_IF(filename == NULL);
  program = cl_program_create_from_llvm(context, filename, &err);
error:
  if (errcode_ret) *errcode_ret = err;
  return program;
}

/**************************************************************************
 * Motion estimation
 **************************************************************************/
cl_accelerator_intel clCreateAcceleratorINTEL(cl_context context, cl_accelerator_type_intel type, size_t desc_size,
                                              const void *desc, cl_int *errcode_ret) {
  cl_accelerator_intel accel = NULL;
  cl_int err = CL_SUCCESS;

  CHECK_CONTEXT(context);
  accel = cl_accelerator_intel_new(context, type, desc_size, desc, &err);
error:
  if (errcode_ret) *errcode_ret = err;
  return accel;
}

cl_int clRetainAcceleratorINTEL(cl_accelerator_intel accel) {
  if (!CL_OBJECT_IS_ACCELERATOR_INTEL(accel)) return CL_INVALID_ACCELERATOR_INTEL;
  CL_OBJECT_INC_REF(accel);
  return CL_SUCCESS;
}

cl_int clReleaseAcceleratorINTEL(cl_accelerator_intel accel) {
  if (!CL_OBJECT_IS_ACCELERATOR_INTEL(accel)) return CL_INVALID_ACCELERATOR_INTEL;
  cl_accelerator_intel_delete(accel);
  return CL_SUCCESS;
}

cl_int clGetAcceleratorInfoINTEL(cl_accelerator_intel accel, cl_accelerator_info_intel param_name,
                                 size_t param_value_size, void *param_value, size_t *param_value_size_ret) {
  const void *src;
  size_t size;
  cl_uint ref;

  if (!CL_OBJECT_IS_ACCELERATOR_INTEL(accel)) return CL_INVALID_ACCELERATOR_INTEL;
  switch (param_name) {
  case CL_ACCELERATOR_REFERENCE_COUNT_INTEL:
    ref = CL_OBJECT_GET_REF(accel);
    src = &ref;
    size = sizeof(ref);
    break;
  case CL_ACCELERATOR_CONTEXT_INTEL:
    src = &accel->ctx;
    size = sizeof(accel->ctx);
    break;
  case CL_ACCELERATOR_TYPE_INTEL:
    src = &accel->type;
    size = sizeof(accel->type);
    break;
  case CL_ACCELERATOR_DESCRIPTOR_INTEL:
    src = &accel->desc.me;
    size = sizeof(accel->desc.me);
    break;
  default: return CL_INVALID_VALUE;
  }
  return cl_get_info_helper(src, size, param_value, param_value_size, param_value_size_ret);
}
