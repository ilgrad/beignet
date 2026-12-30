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

#ifndef __CL_DEVICE_ID_H__
#define __CL_DEVICE_ID_H__

#include "CL/cl_ext.h"
#include "cl_base_object.h"
#include "CL/cl.h"

/* Limits that are the same on all GPUs */
#define CACHELINE_SIZE 64
#define LOCAL_MEM_SIZE (64 << 10)
#define MEM_BASE_ADDR_ALIGN (sizeof(cl_long16) * 8) /* bits */
#define IMAGE_MAX_SIZE 8192                         /* width, height */
#define IMAGE_MAX_LAYERS 2048                       /* depth, array size */
#define IMAGE_MAX_BUFFER_SIZE 65536                 /* pixels of an image1d_buffer_t */
#define IMAGE_BASE_ADDRESS_ALIGNMENT 4096

struct _cl_device_id {
  _cl_base_object base;
  int device_id;      /* PCI id */
  bool gen75;         /* Haswell */
  bool atomics_in_l3; /* Haswell: does the Linux kernel allow it? */
  char name[96];
  cl_uint max_compute_unit; /* execution units */
  cl_uint max_thread_per_unit;
  cl_uint max_clock;       /* MHz */
  cl_uint sub_slice_count; /* parts of the GPU with a local memory each */
  size_t max_work_group_size;
  uint64_t scratch_mem_size; /* bytes for spilled registers per thread */
  uint64_t global_mem_size;
  uint64_t max_mem_alloc_size;
  cl_bool host_unified_memory; /* the GPU can use memory of the application */
};

#define CL_OBJECT_DEVICE_MAGIC 0x2acaddcca8853c52LL
#define CL_OBJECT_IS_DEVICE(obj) \
  ((obj && ((cl_base_object)obj)->magic == CL_OBJECT_DEVICE_MAGIC && CL_OBJECT_GET_REF(obj) >= 1))

/* Implement clGetDeviceIDs() and the functions with similar names */
extern cl_int cl_get_device_ids(cl_device_type device_type, cl_device_id *devices, cl_uint *num_devices);
extern cl_int cl_get_device_info(cl_device_id device, cl_device_info param_name, size_t param_value_size,
                                 void *param_value, size_t *param_value_size_ret);
extern cl_int cl_get_kernel_workgroup_info(cl_kernel kernel, cl_device_id device, cl_kernel_work_group_info param_name,
                                           size_t param_value_size, void *param_value, size_t *param_value_size_ret);
extern cl_int cl_get_kernel_subgroup_info(cl_kernel kernel, cl_device_id device, cl_kernel_sub_group_info param_name,
                                          size_t input_value_size, const void *input_value, size_t param_value_size,
                                          void *param_value, size_t *param_value_size_ret);
/* Nanoseconds in the time of the events, 0 is an error */
extern cl_ulong cl_device_get_timestamp(void);
extern size_t cl_get_kernel_max_wg_sz(cl_kernel);

/* CL_SUCCESS or CL_INVALID_DEVICE */
extern cl_int cl_devices_list_check(cl_uint num_devices, const cl_device_id *devices);

#endif /* __CL_DEVICE_ID_H__ */
