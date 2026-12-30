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
 */
#include "cl_context.h"
#include "cl_program.h"
#include "cl_device_id.h"
#include <stdlib.h>
#include <string.h>

cl_int clGetProgramInfo(cl_program program, cl_program_info param_name, size_t param_value_size, void *param_value,
                        size_t *param_value_size_ret) {
  const void *src_ptr = NULL;
  size_t src_size = 0;
  const char *ret_str = "";
  cl_int ref;
  cl_uint num_dev;
  size_t kernels_num;

  if (!CL_OBJECT_IS_PROGRAM(program)) {
    return CL_INVALID_PROGRAM;
  }

  if (param_name == CL_PROGRAM_REFERENCE_COUNT) {
    ref = CL_OBJECT_GET_REF(program);
    src_ptr = &ref;
    src_size = sizeof(cl_int);
  } else if (param_name == CL_PROGRAM_CONTEXT) {
    src_ptr = &program->ctx;
    src_size = sizeof(cl_context);
  } else if (param_name == CL_PROGRAM_NUM_DEVICES) {
    num_dev = 1;
    src_ptr = &num_dev;
    src_size = sizeof(cl_uint);
  } else if (param_name == CL_PROGRAM_DEVICES) {
    src_ptr = &program->ctx->device;
    src_size = sizeof(cl_device_id);
  } else if (param_name == CL_PROGRAM_NUM_KERNELS) {
    if (program->ker == NULL) return CL_INVALID_PROGRAM_EXECUTABLE;
    kernels_num = program->ker_n;
    src_ptr = &kernels_num;
    src_size = sizeof(size_t);
  } else if (param_name == CL_PROGRAM_SOURCE) {
    if (!program->source) {
      src_ptr = ret_str;
      src_size = 1;
    } else {
      src_ptr = program->source;
      src_size = strlen(program->source) + 1;
    }
  } else if (param_name == CL_PROGRAM_IL) {
    src_ptr = program->il;
    src_size = program->il_sz;
  } else if (param_name == CL_PROGRAM_SCOPE_GLOBAL_CTORS_PRESENT ||
             param_name == CL_PROGRAM_SCOPE_GLOBAL_DTORS_PRESENT) {
    static const cl_bool no = CL_FALSE;
    src_ptr = &no;
    src_size = sizeof(no);
  } else if (param_name == CL_PROGRAM_KERNEL_NAMES) {
    if (program->ker == NULL) return CL_INVALID_PROGRAM_EXECUTABLE;
    char *names = cl_program_get_kernel_names(program);
    if (names == NULL) return CL_OUT_OF_HOST_MEMORY;
    const cl_int err =
        cl_get_info_helper(names, strlen(names) + 1, param_value, param_value_size, param_value_size_ret);
    free(names);
    return err;
  } else if (param_name == CL_PROGRAM_BINARY_SIZES) {
    const cl_int err = cl_program_get_binary(program);
    if (err != CL_SUCCESS) return err;
    src_ptr = &program->binary_sz;
    src_size = sizeof(size_t);
  } else if (param_name == CL_PROGRAM_BINARIES) {
    /* param_value is an array with one pointer for each device */
    const cl_int err = cl_program_get_binary(program);
    if (err != CL_SUCCESS) return err;
    if (param_value_size_ret) *param_value_size_ret = sizeof(void *);
    if (param_value && param_value_size < sizeof(void *)) return CL_INVALID_VALUE;
    if (param_value && *(void **)param_value) memcpy(*(void **)param_value, program->binary, program->binary_sz);
    return CL_SUCCESS;
  } else {
    return CL_INVALID_VALUE;
  }

  return cl_get_info_helper(src_ptr, src_size, param_value, param_value_size, param_value_size_ret);
}

cl_int clGetProgramBuildInfo(cl_program program, cl_device_id device, cl_program_build_info param_name,
                             size_t param_value_size, void *param_value, size_t *param_value_size_ret) {
  const void *src_ptr = NULL;
  size_t src_size = 0;
  const char *ret_str = "";
  size_t variables_size;

  if (!CL_OBJECT_IS_PROGRAM(program)) {
    return CL_INVALID_PROGRAM;
  }

  cl_int err = cl_devices_list_check(1, &device);
  if (err != CL_SUCCESS) return err;

  if (param_name == CL_PROGRAM_BUILD_STATUS) {
    src_ptr = &program->build_status;
    src_size = sizeof(cl_build_status);
  } else if (param_name == CL_PROGRAM_BUILD_OPTIONS) {
    if (program->build_opts) {
      ret_str = program->build_opts;
    }
    src_ptr = ret_str;
    src_size = strlen(ret_str) + 1;
  } else if (param_name == CL_PROGRAM_BUILD_LOG) {
    if (program->build_log) ret_str = program->build_log;
    src_ptr = ret_str;
    src_size = strlen(ret_str) + 1;
  } else if (param_name == CL_PROGRAM_BUILD_GLOBAL_VARIABLE_TOTAL_SIZE) {
    variables_size = gbe_program_get_variables_size(program->opaque);
    src_ptr = &variables_size;
    src_size = sizeof(variables_size);
  } else if (param_name == CL_PROGRAM_BINARY_TYPE) {
    src_ptr = &program->binary_type;
    src_size = sizeof(cl_uint);
  } else {
    return CL_INVALID_VALUE;
  }

  return cl_get_info_helper(src_ptr, src_size, param_value, param_value_size, param_value_size_ret);
}
