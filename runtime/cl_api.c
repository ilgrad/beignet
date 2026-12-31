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

#include "cl_platform_id.h"
#include "cl_device_id.h"
#include "cl_context.h"
#include "cl_command_queue.h"
#include "cl_enqueue.h"
#include "cl_event.h"
#include "cl_program.h"
#include "cl_kernel.h"
#include "cl_mem.h"
#include "cl_image.h"
#include "cl_sampler.h"
#include "cl_accelerator_intel.h"
#include "cl_utils.h"

#include "CL/cl.h"
#include "CL/cl_ext.h"
#include "CL/cl_intel.h"

#include <stdio.h>
#include <string.h>
#include <assert.h>
#include <unistd.h>

cl_int clGetPlatformIDs(cl_uint num_entries, cl_platform_id *platforms, cl_uint *num_platforms) {
  if (UNLIKELY(platforms == NULL && num_platforms == NULL)) return CL_INVALID_VALUE;
  if (UNLIKELY(num_entries == 0 && platforms != NULL)) return CL_INVALID_VALUE;

  /* There is only one platform */
  if (num_platforms) *num_platforms = 1;
  if (platforms) *platforms = cl_get_platform_default();
  return CL_SUCCESS;
}

cl_mem clCreateBuffer(cl_context context, cl_mem_flags flags, size_t size, void *host_ptr, cl_int *errcode_ret) {
  cl_mem mem = NULL;
  cl_int err = CL_SUCCESS;
  CHECK_CONTEXT(context);

  mem = cl_mem_new_buffer(context, flags, size, host_ptr, &err);
error:
  if (errcode_ret) *errcode_ret = err;
  return mem;
}

/* There are no properties yet: extensions define them */
static cl_mem with_properties(cl_mem mem, const cl_mem_properties *properties, cl_int *err) {
  if (mem && (*err = cl_copy_properties(&mem->properties, properties)) != CL_SUCCESS) {
    cl_mem_delete(mem);
    mem = NULL;
  }
  return mem;
}

cl_mem clCreateBufferWithProperties(cl_context context, const cl_mem_properties *properties, cl_mem_flags flags,
                                    size_t size, void *host_ptr, cl_int *errcode_ret) {
  cl_int err = CL_INVALID_CONTEXT;
  cl_mem mem = NULL;
  if (CL_OBJECT_IS_CONTEXT(context) && properties && properties[0])
    err = CL_INVALID_PROPERTY;
  else
    mem = with_properties(clCreateBuffer(context, flags, size, host_ptr, &err), properties, &err);
  if (errcode_ret) *errcode_ret = err;
  return mem;
}

cl_mem clCreateImageWithProperties(cl_context context, const cl_mem_properties *properties, cl_mem_flags flags,
                                   const cl_image_format *format, const cl_image_desc *desc, void *host_ptr,
                                   cl_int *errcode_ret) {
  cl_int err = CL_INVALID_CONTEXT;
  cl_mem mem = NULL;
  if (CL_OBJECT_IS_CONTEXT(context) && properties && properties[0])
    err = CL_INVALID_PROPERTY;
  else
    mem = with_properties(clCreateImage(context, flags, format, desc, host_ptr, &err), properties, &err);
  if (errcode_ret) *errcode_ret = err;
  return mem;
}

cl_mem clCreatePipe(cl_context context, cl_mem_flags flags, cl_uint packet_size, cl_uint max_packets,
                    const cl_pipe_properties *properties, cl_int *errcode_ret) {
  cl_mem mem = NULL;
  cl_int err = CL_SUCCESS;
  CHECK_CONTEXT(context);
  INVALID_VALUE_IF(properties != NULL);

  mem = cl_mem_new_pipe(context, flags, packet_size, max_packets, &err);
error:
  if (errcode_ret) *errcode_ret = err;
  return mem;
}

cl_mem clCreateSubBuffer(cl_mem buffer, cl_mem_flags flags, cl_buffer_create_type buffer_create_type,
                         const void *buffer_create_info, cl_int *errcode_ret) {
  cl_mem mem = NULL;
  cl_int err = CL_SUCCESS;

  CHECK_MEM(buffer);

  mem = cl_mem_new_sub_buffer(buffer, flags, buffer_create_type, buffer_create_info, &err);
error:
  if (errcode_ret) *errcode_ret = err;
  return mem;
}

cl_mem clCreateImage(cl_context context, cl_mem_flags flags, const cl_image_format *image_format,
                     const cl_image_desc *image_desc, void *host_ptr, cl_int *errcode_ret) {
  cl_mem mem = NULL;
  cl_int err = CL_SUCCESS;
  CHECK_CONTEXT(context);
  /* This flag is only a question to clGetSupportedImageFormats() */
  INVALID_VALUE_IF(flags & CL_MEM_KERNEL_READ_AND_WRITE);
  if (image_format == NULL || image_format->image_channel_order < CL_R ||
      (image_format->image_channel_order > CL_sBGRA && image_format->image_channel_order != CL_NV12_INTEL) ||
      image_format->image_channel_data_type < CL_SNORM_INT8 || image_format->image_channel_data_type > CL_FLOAT) {
    err = CL_INVALID_IMAGE_FORMAT_DESCRIPTOR;
    goto error;
  }
  if (image_desc == NULL || image_desc->image_type <= CL_MEM_OBJECT_BUFFER ||
      image_desc->image_type > CL_MEM_OBJECT_IMAGE1D_BUFFER || image_desc->num_mip_levels || image_desc->num_samples ||
      /* Only these two can use the memory of another object */
      (image_desc->mem_object &&
       (!CL_OBJECT_IS_MEM(image_desc->mem_object) ||
        (image_desc->image_type != CL_MEM_OBJECT_IMAGE1D_BUFFER && image_desc->image_type != CL_MEM_OBJECT_IMAGE2D))) ||
      (image_format->image_channel_order == CL_NV12_INTEL &&
       (image_format->image_channel_data_type != CL_UNORM_INT8 || image_desc->image_width % 4 ||
        image_desc->image_height % 4))) {
    err = CL_INVALID_IMAGE_DESCRIPTOR;
    goto error;
  }

  /* Other details check for image_desc will leave to image create. */
  mem = cl_mem_new_image(context, flags, image_format, image_desc, host_ptr, &err);
error:
  if (errcode_ret) *errcode_ret = err;
  return mem;
}

cl_mem clCreateImage2D(cl_context context, cl_mem_flags flags, const cl_image_format *image_format, size_t image_width,
                       size_t image_height, size_t image_row_pitch, void *host_ptr, cl_int *errcode_ret) {
  const cl_image_desc desc = {.image_type = CL_MEM_OBJECT_IMAGE2D,
                              .image_width = image_width,
                              .image_height = image_height,
                              .image_row_pitch = image_row_pitch};
  return clCreateImage(context, flags, image_format, &desc, host_ptr, errcode_ret);
}

cl_mem clCreateImage3D(cl_context context, cl_mem_flags flags, const cl_image_format *image_format, size_t image_width,
                       size_t image_height, size_t image_depth, size_t image_row_pitch, size_t image_slice_pitch,
                       void *host_ptr, cl_int *errcode_ret) {
  const cl_image_desc desc = {.image_type = CL_MEM_OBJECT_IMAGE3D,
                              .image_width = image_width,
                              .image_height = image_height,
                              .image_depth = image_depth,
                              .image_row_pitch = image_row_pitch,
                              .image_slice_pitch = image_slice_pitch};
  return clCreateImage(context, flags, image_format, &desc, host_ptr, errcode_ret);
}

cl_int clGetSupportedImageFormats(cl_context ctx, cl_mem_flags flags, cl_mem_object_type image_type,
                                  cl_uint num_entries, cl_image_format *image_formats, cl_uint *num_image_formats) {
  cl_int err = CL_SUCCESS;
  CHECK_CONTEXT(ctx);
  if (UNLIKELY(num_entries == 0 && image_formats != NULL)) {
    err = CL_INVALID_VALUE;
    goto error;
  }
  if (UNLIKELY(image_type != CL_MEM_OBJECT_IMAGE1D && image_type != CL_MEM_OBJECT_IMAGE1D_ARRAY &&
               image_type != CL_MEM_OBJECT_IMAGE1D_BUFFER && image_type != CL_MEM_OBJECT_IMAGE2D_ARRAY &&
               image_type != CL_MEM_OBJECT_IMAGE2D && image_type != CL_MEM_OBJECT_IMAGE3D)) {
    err = CL_INVALID_VALUE;
    goto error;
  }
  err = cl_image_get_supported_fmt(ctx, flags, image_type, num_entries, image_formats, num_image_formats);

error:
  return err;
}

cl_sampler clCreateSamplerWithProperties(cl_context context, const cl_sampler_properties *sampler_properties,
                                         cl_int *errcode_ret) {
  cl_sampler sampler = NULL;
  cl_int err = CL_SUCCESS;
  CHECK_CONTEXT(context);
  cl_bool normalized = 0xFFFFFFFF;
  cl_addressing_mode addressing = 0xFFFFFFFF;
  cl_filter_mode filter = 0xFFFFFFFF;
  if (sampler_properties) {
    cl_ulong sam_type;
    cl_ulong sam_val;
    cl_uint i;
    for (i = 0; (sam_type = sampler_properties[i++]) != 0; i++) {
      sam_val = sampler_properties[i];
      switch (sam_type) {
      case CL_SAMPLER_NORMALIZED_COORDS:
        if (normalized != 0xFFFFFFFF)
          err = CL_INVALID_VALUE;
        else if (sam_val == CL_TRUE || sam_val == CL_FALSE)
          normalized = sam_val;
        else
          err = CL_INVALID_VALUE;
        break;
      case CL_SAMPLER_ADDRESSING_MODE:
        if (addressing != 0xFFFFFFFF)
          err = CL_INVALID_VALUE;
        else if (sam_val == CL_ADDRESS_MIRRORED_REPEAT || sam_val == CL_ADDRESS_REPEAT ||
                 sam_val == CL_ADDRESS_CLAMP_TO_EDGE || sam_val == CL_ADDRESS_CLAMP || sam_val == CL_ADDRESS_NONE)
          addressing = sam_val;
        else
          err = CL_INVALID_VALUE;
        break;
      case CL_SAMPLER_FILTER_MODE:
        if (filter != 0xFFFFFFFF)
          err = CL_INVALID_VALUE;
        else if (sam_val == CL_FILTER_LINEAR || sam_val == CL_FILTER_NEAREST)
          filter = sam_val;
        else
          err = CL_INVALID_VALUE;
        break;
      default: err = CL_INVALID_VALUE; break;
      }
    }
  }
  if (err) goto error;
  if (normalized == 0xFFFFFFFF) normalized = CL_TRUE;
  if (addressing == 0xFFFFFFFF) addressing = CL_ADDRESS_CLAMP;
  if (filter == 0xFFFFFFFF) filter = CL_FILTER_NEAREST;
  sampler = cl_create_sampler(context, normalized, addressing, filter, &err);
  if (sampler && (err = cl_copy_properties(&sampler->properties, sampler_properties)) != CL_SUCCESS) {
    cl_sampler_delete(sampler);
    sampler = NULL;
  }
error:
  if (errcode_ret) *errcode_ret = err;
  return sampler;
}

cl_program clCreateProgramWithSource(cl_context context, cl_uint count, const char **strings, const size_t *lengths,
                                     cl_int *errcode_ret) {
  cl_program program = NULL;
  cl_int err = CL_SUCCESS;
  cl_uint i;

  CHECK_CONTEXT(context);
  INVALID_VALUE_IF(count == 0);
  INVALID_VALUE_IF(strings == NULL);
  for (i = 0; i < count; i++) {
    if (UNLIKELY(strings[i] == NULL)) {
      err = CL_INVALID_VALUE;
      goto error;
    }
  }
  program = cl_program_create_from_source(context, count, strings, lengths, &err);
error:
  if (errcode_ret) *errcode_ret = err;
  return program;
}

cl_program clCreateProgramWithBinary(cl_context context, cl_uint num_devices, const cl_device_id *devices,
                                     const size_t *lengths, const unsigned char **binaries, cl_int *binary_status,
                                     cl_int *errcode_ret) {
  cl_program program = NULL;
  cl_int err = CL_SUCCESS;

  CHECK_CONTEXT(context);
  INVALID_VALUE_IF(num_devices == 0 || devices == NULL || lengths == NULL || binaries == NULL);
  err = cl_devices_list_check(num_devices, devices);
  if (err != CL_SUCCESS) goto error;
  if (lengths[0] == 0 || binaries[0] == NULL)
    err = CL_INVALID_VALUE;
  else
    program = cl_program_create_from_binary(context, binaries[0], lengths[0], &err);
  if (binary_status) binary_status[0] = err;
error:
  if (errcode_ret) *errcode_ret = err;
  return program;
}

cl_program clCreateProgramWithIL(cl_context context, const void *il, size_t length, cl_int *errcode_ret) {
  cl_program program = NULL;
  cl_int err = CL_SUCCESS;

  CHECK_CONTEXT(context);
  INVALID_VALUE_IF(il == NULL || length == 0);
  program = cl_program_create_from_il(context, il, length, &err);
error:
  if (errcode_ret) *errcode_ret = err;
  return program;
}

cl_int clSetProgramSpecializationConstant(cl_program program, cl_uint id, size_t size, const void *value) {
  if (!CL_OBJECT_IS_PROGRAM(program) || program->il == NULL) return CL_INVALID_PROGRAM;
  if (value == NULL) return CL_INVALID_VALUE;
  /* Several constants may have the same id */
  cl_int err = CL_INVALID_SPEC_ID;
  for (uint32_t i = 0; i < program->spec_constant_n; ++i) {
    gbe_spec_constant *constant = &program->spec_constants[i];
    if (constant->id != id) continue;
    if (constant->size != size) return CL_INVALID_VALUE;
    constant->value = 0;
    memcpy(&constant->value, value, size);
    constant->is_set = true;
    err = CL_SUCCESS;
  }
  return err;
}

cl_program clCreateProgramWithBuiltInKernels(cl_context context, cl_uint num_devices, const cl_device_id *device_list,
                                             const char *kernel_names, cl_int *errcode_ret) {
  cl_program program = NULL;
  cl_int err = CL_SUCCESS;

  CHECK_CONTEXT(context);
  INVALID_VALUE_IF(num_devices == 0 || device_list == NULL || kernel_names == NULL);
  err = cl_devices_list_check(num_devices, device_list);
  if (err != CL_SUCCESS) goto error;
  /* There is one, and only on Gen7 */
  INVALID_VALUE_IF(context->device->gen75 || strcmp(kernel_names, "block_motion_estimate_intel") != 0);
  program = cl_program_create_internal(context, CL_INTERNAL_BLOCK_MOTION_ESTIMATE_INTEL, &err);
error:
  if (errcode_ret) *errcode_ret = err;
  return program;
}

cl_int clRetainProgram(cl_program program) {
  cl_int err = CL_SUCCESS;
  CHECK_PROGRAM(program);
  cl_program_add_ref(program);
error:
  return err;
}

cl_int clReleaseProgram(cl_program program) {
  cl_int err = CL_SUCCESS;
  CHECK_PROGRAM(program);
  cl_program_delete(program);
error:
  return err;
}

/* The arguments that clBuildProgram(), clCompileProgram() and clLinkProgram() have in common */
static cl_int check_build_target(cl_uint num_devices, const cl_device_id *device_list, bool has_notify,
                                 const void *user_data) {
  if (num_devices > 1 || (num_devices == 0) != (device_list == NULL) || (!has_notify && user_data != NULL))
    return CL_INVALID_VALUE;
  return num_devices ? cl_devices_list_check(num_devices, device_list) : CL_SUCCESS;
}

cl_int clBuildProgram(cl_program program, cl_uint num_devices, const cl_device_id *device_list, const char *options,
                      void(CL_CALLBACK *pfn_notify)(cl_program, void *), void *user_data) {
  cl_int err = CL_SUCCESS;
  CHECK_PROGRAM(program);
  err = check_build_target(num_devices, device_list, pfn_notify != NULL, user_data);
  if (err != CL_SUCCESS) goto error;

  err = cl_program_build(program, options);
  if (pfn_notify) pfn_notify(program, user_data);

error:
  return err;
}

cl_int clCompileProgram(cl_program program, cl_uint num_devices, const cl_device_id *device_list, const char *options,
                        cl_uint num_input_headers, const cl_program *input_headers, const char **header_include_names,
                        void(CL_CALLBACK *pfn_notify)(cl_program, void *), void *user_data) {
  cl_int err = CL_SUCCESS;
  CHECK_PROGRAM(program);
  err = check_build_target(num_devices, device_list, pfn_notify != NULL, user_data);
  if (err != CL_SUCCESS) goto error;
  INVALID_VALUE_IF((num_input_headers == 0) != (input_headers == NULL));
  INVALID_VALUE_IF((num_input_headers == 0) != (header_include_names == NULL));
  for (cl_uint i = 0; i < num_input_headers; i++) CHECK_PROGRAM(input_headers[i]);

  err = cl_program_compile(program, num_input_headers, input_headers, header_include_names, options);
  if (pfn_notify) pfn_notify(program, user_data);

error:
  return err;
}

cl_program clLinkProgram(cl_context context, cl_uint num_devices, const cl_device_id *device_list, const char *options,
                         cl_uint num_input_programs, const cl_program *input_programs,
                         void(CL_CALLBACK *pfn_notify)(cl_program program, void *user_data), void *user_data,
                         cl_int *errcode_ret) {
  cl_int err = CL_SUCCESS;
  cl_program program = NULL;
  CHECK_CONTEXT(context);
  err = check_build_target(num_devices, device_list, pfn_notify != NULL, user_data);
  if (err != CL_SUCCESS) goto error;
  INVALID_VALUE_IF(num_input_programs == 0 || input_programs == NULL);
  for (cl_uint i = 0; i < num_input_programs; i++) CHECK_PROGRAM(input_programs[i]);

  program = cl_program_link(context, num_input_programs, input_programs, options, &err);

  if (pfn_notify) pfn_notify(program, user_data);

error:
  if (errcode_ret) *errcode_ret = err;
  return program;
}

cl_int clUnloadCompiler(void) { return CL_SUCCESS; }

cl_int clUnloadPlatformCompiler(cl_platform_id platform) { return CL_SUCCESS; }

cl_kernel clCreateKernel(cl_program program, const char *kernel_name, cl_int *errcode_ret) {
  cl_kernel kernel = NULL;
  cl_int err = CL_SUCCESS;

  CHECK_PROGRAM(program);
  if (program->ker_n <= 0) {
    err = CL_INVALID_PROGRAM_EXECUTABLE;
    goto error;
  }
  INVALID_VALUE_IF(kernel_name == NULL);
  kernel = cl_program_create_kernel(program, kernel_name, &err);

error:
  if (errcode_ret) *errcode_ret = err;
  return kernel;
}

cl_int clCreateKernelsInProgram(cl_program program, cl_uint num_kernels, cl_kernel *kernels, cl_uint *num_kernels_ret) {
  cl_int err = CL_SUCCESS;

  CHECK_PROGRAM(program);
  if (program->ker_n <= 0) {
    err = CL_INVALID_PROGRAM_EXECUTABLE;
    goto error;
  }
  if (kernels && num_kernels < program->ker_n) {
    err = CL_INVALID_VALUE;
    goto error;
  }

  if (num_kernels_ret) *num_kernels_ret = program->ker_n;
  for (cl_uint i = 0; kernels && i < program->ker_n; ++i) {
    kernels[i] = cl_kernel_dup(program->ker[i]);
    if (kernels[i] == NULL) {
      while (i-- > 0) cl_kernel_delete(kernels[i]);
      err = CL_OUT_OF_HOST_MEMORY;
      break;
    }
  }

error:
  return err;
}

cl_int clRetainKernel(cl_kernel kernel) {
  cl_int err = CL_SUCCESS;
  CHECK_KERNEL(kernel);
  cl_kernel_add_ref(kernel);
error:
  return err;
}

cl_int clReleaseKernel(cl_kernel kernel) {
  cl_int err = CL_SUCCESS;
  CHECK_KERNEL(kernel);
  cl_kernel_delete(kernel);
error:
  return err;
}

cl_kernel clCloneKernel(cl_kernel source_kernel, cl_int *errcode_ret) {
  cl_kernel kernel = NULL;
  cl_int err = CL_SUCCESS;
  CHECK_KERNEL(source_kernel);
  TRY_ALLOC(kernel, cl_kernel_clone(source_kernel));
error:
  if (errcode_ret) *errcode_ret = err;
  return kernel;
}

cl_int clSetKernelArg(cl_kernel kernel, cl_uint arg_index, size_t arg_size, const void *arg_value) {
  cl_int err = CL_SUCCESS;
  CHECK_KERNEL(kernel);

  /* The driver itself may write to a read-only image, so the check is only here */
  if (arg_index < kernel->arg_n && gbe_kernel_get_arg_type(kernel->opaque, arg_index) == GBE_ARG_IMAGE &&
      arg_size == sizeof(cl_mem) && arg_value && CL_OBJECT_IS_MEM(*(const cl_mem *)arg_value)) {
    const cl_mem_flags flags = (*(const cl_mem *)arg_value)->flags;
    const char *access = gbe_kernel_get_arg_info(kernel->opaque, arg_index, GBE_GET_ARG_INFO_ACCESS);
    if (!(flags & CL_MEM_ACCESS_FLAGS_UNRESTRICTED_INTEL) &&
        ((flags & CL_MEM_READ_ONLY && strcmp(access, "write_only") == 0) ||
         (flags & CL_MEM_WRITE_ONLY && strcmp(access, "read_only") == 0)))
      return CL_INVALID_ARG_VALUE;
  }
  err = cl_kernel_set_arg(kernel, arg_index, arg_size, arg_value);
error:
  return err;
}

cl_int clGetKernelArgInfo(cl_kernel kernel, cl_uint arg_index, cl_kernel_arg_info param_name, size_t param_value_size,
                          void *param_value, size_t *param_value_size_ret) {
  cl_int err = CL_SUCCESS;
  CHECK_KERNEL(kernel);

  if (!kernel->program->has_arg_info) {
    err = CL_KERNEL_ARG_INFO_NOT_AVAILABLE;
    goto error;
  }
  if (param_name != CL_KERNEL_ARG_ADDRESS_QUALIFIER && param_name != CL_KERNEL_ARG_ACCESS_QUALIFIER &&
      param_name != CL_KERNEL_ARG_TYPE_NAME && param_name != CL_KERNEL_ARG_TYPE_QUALIFIER &&
      param_name != CL_KERNEL_ARG_NAME) {
    err = CL_INVALID_VALUE;
    goto error;
  }

  if (arg_index >= kernel->arg_n) {
    err = CL_INVALID_ARG_INDEX;
    goto error;
  }

  err = cl_get_kernel_arg_info(kernel, arg_index, param_name, param_value_size, param_value, param_value_size_ret);

error:
  return err;
}

cl_int clGetKernelWorkGroupInfo(cl_kernel kernel, cl_device_id device, cl_kernel_work_group_info param_name,
                                size_t param_value_size, void *param_value, size_t *param_value_size_ret) {
  return cl_get_kernel_workgroup_info(kernel, device, param_name, param_value_size, param_value, param_value_size_ret);
}

cl_int clGetKernelSubGroupInfoKHR(cl_kernel kernel, cl_device_id device, cl_kernel_sub_group_info param_name,
                                  size_t input_value_size, const void *input_value, size_t param_value_size,
                                  void *param_value, size_t *param_value_size_ret) {
  return clGetKernelSubGroupInfo(kernel, device, param_name, input_value_size, input_value, param_value_size,
                                 param_value, param_value_size_ret);
}

cl_int clGetKernelSubGroupInfo(cl_kernel kernel, cl_device_id device, cl_kernel_sub_group_info param_name,
                               size_t input_value_size, const void *input_value, size_t param_value_size,
                               void *param_value, size_t *param_value_size_ret) {
  return cl_get_kernel_subgroup_info(kernel, device, param_name, input_value_size, input_value, param_value_size,
                                     param_value, param_value_size_ret);
}

cl_int clRetainEvent(cl_event event) {
  cl_int err = CL_SUCCESS;

  CHECK_EVENT(event);
  cl_event_add_ref(event);

error:
  return err;
}

cl_int clReleaseEvent(cl_event event) {
  cl_int err = CL_SUCCESS;

  CHECK_EVENT(event);
  cl_event_delete(event);

error:
  return err;
}
