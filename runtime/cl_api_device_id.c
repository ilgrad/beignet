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
#include "cl_device_id.h"
#include "cl_platform_id.h"

#include <time.h>

cl_int clGetDeviceIDs(cl_platform_id platform, cl_device_type device_type, cl_uint num_entries, cl_device_id *devices,
                      cl_uint *num_devices) {
  const cl_device_type valid_type = CL_DEVICE_TYPE_GPU | CL_DEVICE_TYPE_CPU | CL_DEVICE_TYPE_ACCELERATOR |
                                    CL_DEVICE_TYPE_DEFAULT | CL_DEVICE_TYPE_CUSTOM;

  /* Check parameter consistency */
  if (UNLIKELY(devices == NULL && num_devices == NULL)) return CL_INVALID_VALUE;
  if (UNLIKELY(platform && platform != cl_get_platform_default())) return CL_INVALID_PLATFORM;
  if (UNLIKELY(devices && num_entries == 0)) return CL_INVALID_VALUE;
  if ((device_type & valid_type) == 0) return CL_INVALID_DEVICE_TYPE;

  return cl_get_device_ids(device_type, devices, num_devices);
}

cl_int clGetDeviceInfo(cl_device_id device, cl_device_info param_name, size_t param_value_size, void *param_value,
                       size_t *param_value_size_ret) {
  if (!CL_OBJECT_IS_DEVICE(device)) {
    return CL_INVALID_DEVICE;
  }

  return cl_get_device_info(device, param_name, param_value_size, param_value, param_value_size_ret);
}

cl_int clRetainDevice(cl_device_id device) {
  // XXX stub for C++ Bindings
  return CL_SUCCESS;
}

cl_int clReleaseDevice(cl_device_id device) {
  // XXX stub for C++ Bindings
  return CL_SUCCESS;
}

cl_int clCreateSubDevices(cl_device_id in_device, const cl_device_partition_property *properties, cl_uint num_devices,
                          cl_device_id *out_devices, cl_uint *num_devices_ret) {
  /* Check parameter consistency */
  if (UNLIKELY(out_devices == NULL && num_devices_ret == NULL)) return CL_INVALID_VALUE;
  if (UNLIKELY(in_device == NULL && properties == NULL)) return CL_INVALID_VALUE;

  *num_devices_ret = 0;
  return CL_INVALID_DEVICE_PARTITION_COUNT;
}

static cl_ulong host_time(void) {
  struct timespec now;
  clock_gettime(CLOCK_MONOTONIC, &now);
  return now.tv_sec * 1000000000ull + now.tv_nsec;
}

cl_int clGetHostTimer(cl_device_id device, cl_ulong *host_timestamp) {
  if (!CL_OBJECT_IS_DEVICE(device)) return CL_INVALID_DEVICE;
  if (host_timestamp == NULL) return CL_INVALID_VALUE;
  *host_timestamp = host_time();
  return CL_SUCCESS;
}

cl_int clGetDeviceAndHostTimer(cl_device_id device, cl_ulong *device_timestamp, cl_ulong *host_timestamp) {
  if (!CL_OBJECT_IS_DEVICE(device)) return CL_INVALID_DEVICE;
  if (device_timestamp == NULL || host_timestamp == NULL) return CL_INVALID_VALUE;
  if (cl_device_get_timestamp() == 0) return CL_OUT_OF_RESOURCES; /* the first call opens the GPU, that is slow */

  /* Reading takes some microseconds: take the middle */
  const cl_ulong before = host_time();
  *device_timestamp = cl_device_get_timestamp();
  *host_timestamp = before + (host_time() - before) / 2;
  return CL_SUCCESS;
}
