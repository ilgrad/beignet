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

#include "cl_device_id.h"
#include "cl_driver.h"
#include "cl_kernel.h"
#include "cl_platform_id.h"
#include "cl_program.h"
#include "cl_utils.h"
#include "gen_devices.h"
#include "CL/cl_ext.h"
#include "CL/cl_intel.h"

#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <sys/sysinfo.h>

/* The only device: the GPU inside the processor */
static struct _cl_device_id gpu;
static bool gpu_found;

/* Numbers of the hardware. The kernel driver may know better ones. */
static bool describe_gpu(int id) {
  static const struct {
    cl_uint units, threads, sub_slices;
    size_t max_work_group_size;
  } ivb_gt1 = {6, 6, 1, 256}, ivb_gt2 = {16, 8, 2, 512}, baytrail = {4, 8, 1, 256},
    hsw[] = {{10, 7, 1, 512}, {20, 7, 2, 512}, {40, 7, 4, 512}}, *info;

  if (IS_GEN75(id)) {
    const int family = HSW_FAMILY(id), kind = HSW_KIND(id);
    snprintf(gpu.name, sizeof(gpu.name), "Intel(R) HD Graphics Haswell%s GT%d %s",
             family == 0x0A   ? " Ultrabook"
             : family == 0x0C ? " Software Development Vehicle device"
             : family == 0x0D ? " CRW"
                              : "",
             HSW_GT(id),
             kind == 0x2   ? "Desktop"
             : kind == 0x6 ? "Mobile"
             : kind == 0xA ? "Server"
                           : "reserved");
    info = &hsw[HSW_GT(id) - 1];
  } else if (IS_BAYTRAIL_T(id)) {
    snprintf(gpu.name, sizeof(gpu.name), "Intel(R) HD Graphics Bay Trail-T");
    info = &baytrail;
  } else if (IS_GEN7(id)) {
    snprintf(gpu.name, sizeof(gpu.name), "Intel(R) HD Graphics IvyBridge%s GT%d",
             (id & 0xf) == 0x6   ? " M"
             : (id & 0xf) == 0xa ? " S"
                                 : "",
             IS_IVB_GT1(id) ? 1 : 2);
    info = IS_IVB_GT1(id) ? &ivb_gt1 : &ivb_gt2;
  } else
    return false;

  gpu.device_id = id;
  gpu.gen75 = IS_GEN75(id);
  gpu.max_compute_unit = info->units;
  gpu.max_thread_per_unit = info->threads;
  gpu.sub_slice_count = info->sub_slices;
  gpu.max_work_group_size = info->max_work_group_size;
  gpu.scratch_mem_size = gpu.gen75 ? 2 << 20 : 12 << 10;
  gpu.global_mem_size = 2ul << 30;
  gpu.host_unified_memory = CL_TRUE;
  gpu.atomics_in_l3 = true;
  return true;
}

/* Runs a small kernel with local memory and a barrier. Haswell needs a Linux
 * kernel that allows us to configure the cache for them. */
static cl_int run_self_test(cl_int result[3]) {
  static const char *source = "kernel void self_test(global int *buf) {"
                              "  local int tmp[3];"
                              "  tmp[get_local_id(0)] = buf[get_local_id(0)];"
                              "  barrier(CLK_LOCAL_MEM_FENCE);"
                              "  buf[get_global_id(0)] += tmp[2 - get_local_id(0)];"
                              "}";
  const cl_int data[3] = {3, 7, 5};
  const size_t n = 3;
  cl_device_id device = &gpu;
  cl_program program = NULL;
  cl_command_queue queue = NULL;
  cl_kernel kernel = NULL;
  cl_mem buffer = NULL;
  cl_int err;

  cl_context context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
  if (err == CL_SUCCESS) queue = clCreateCommandQueueWithProperties(context, device, NULL, &err);
  if (err == CL_SUCCESS) program = clCreateProgramWithSource(context, 1, &source, NULL, &err);
  if (err == CL_SUCCESS) err = clBuildProgram(program, 1, &device, "", NULL, NULL);
  if (err == CL_SUCCESS) kernel = clCreateKernel(program, "self_test", &err);
  if (err == CL_SUCCESS) buffer = clCreateBuffer(context, CL_MEM_COPY_HOST_PTR, sizeof(data), (void *)data, &err);
  if (err == CL_SUCCESS) err = clSetKernelArg(kernel, 0, sizeof(cl_mem), &buffer);
  if (err == CL_SUCCESS) err = clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &n, &n, 0, NULL, NULL);
  if (err == CL_SUCCESS) err = clEnqueueReadBuffer(queue, buffer, CL_TRUE, 0, sizeof(data), result, 0, NULL, NULL);
  if (buffer) clReleaseMemObject(buffer);
  if (kernel) clReleaseKernel(kernel);
  if (program) clReleaseProgram(program);
  if (queue) clReleaseCommandQueue(queue);
  if (context) clReleaseContext(context);
  return err;
}

static bool haswell_works(void) {
  cl_int result[3] = {0, 0, 0};
  if (run_self_test(result) != CL_SUCCESS) {
    gpu.atomics_in_l3 = false; /* not allowed by old kernels */
    if (run_self_test(result) != CL_SUCCESS) {
      fprintf(stderr, "beignet: the self test did not run, the GPU is not used\n");
      return false;
    }
  }
  if (result[0] == 8 && result[1] == 14 && result[2] == 8) return true;
  fprintf(stderr, "beignet: local memory does not work with this Linux kernel, the GPU is not used\n");
  return false;
}

static void find_gpu(void) {
  if (!describe_gpu(cl_driver_get_device_id())) {
    fprintf(stderr, "beignet: no supported GPU found (Ivy Bridge, Bay Trail or Haswell). "
                    "If OpenCL works with another driver, ignore this message.\n");
    return;
  }
  CL_OBJECT_INIT_BASE(&gpu, CL_OBJECT_DEVICE_MAGIC);
  cl_driver_update_device_info(&gpu);

  /* The global memory is at most half of the RAM, so that the system stays
   * usable. One buffer takes at most 3/4 of it: the kernels need some too. */
  const uint64_t megabytes = UINT64_MAX << 20;
  struct sysinfo info;
  if (sysinfo(&info) == 0)
    gpu.global_mem_size = MIN((uint64_t)info.totalram * info.mem_unit / 2, gpu.global_mem_size) & megabytes;
  gpu.max_mem_alloc_size = MIN(gpu.global_mem_size * 3 / 4, 2ul << 30) & megabytes;

  gpu_found = !gpu.gen75 || haswell_works();
}

cl_int cl_get_device_ids(cl_device_type device_type, cl_device_id *devices, cl_uint *num_devices) {
  static pthread_once_t once = PTHREAD_ONCE_INIT;
  pthread_once(&once, find_gpu);

  const bool match = gpu_found && (device_type & (CL_DEVICE_TYPE_GPU | CL_DEVICE_TYPE_DEFAULT));
  if (num_devices) *num_devices = match;
  if (devices) *devices = match ? &gpu : NULL;
  return match ? CL_SUCCESS : CL_DEVICE_NOT_FOUND;
}

/* Kernels for clCreateProgramWithBuiltInKernels() by the number of dimensions */

cl_int cl_get_device_info(cl_device_id device, cl_device_info param_name, size_t param_value_size, void *param_value,
                          size_t *param_value_size_ret) {
#define RETURN(POINTER, SIZE) \
  return cl_get_info_helper(POINTER, SIZE, param_value, param_value_size, param_value_size_ret)
#define VALUE(PARAM, TYPE, ...)     \
  case PARAM: {                     \
    const TYPE value = __VA_ARGS__; \
    RETURN(&value, sizeof(value));  \
  }
#define LIST(PARAM, TYPE, ...)          \
  case PARAM: {                         \
    const TYPE value[] = {__VA_ARGS__}; \
    RETURN(value, sizeof(value));       \
  }
#define STRING(PARAM, TEXT)           \
  case PARAM: {                       \
    const char *value = TEXT;         \
    RETURN(value, strlen(value) + 1); \
  }

  if (device != &gpu) return CL_INVALID_DEVICE;

  switch (param_name) {
    STRING(CL_DEVICE_NAME, gpu.name)
    STRING(CL_DEVICE_VENDOR, "Intel")
    STRING(CL_DEVICE_VERSION, LIBCL_VERSION_STRING)
    STRING(CL_DEVICE_OPENCL_C_VERSION, LIBCL_C_VERSION_STRING)
    STRING(CL_DRIVER_VERSION, BEIGNET_VERSION)
    STRING(CL_DEVICE_PROFILE, "FULL_PROFILE")
    STRING(CL_DEVICE_SPIR_VERSIONS, "1.2")
    STRING(CL_DEVICE_EXTENSIONS, gpu.gen75 ? CL_EXTENSIONS : CL_EXTENSIONS " cl_intel_motion_estimation")
    STRING(CL_DEVICE_BUILT_IN_KERNELS, gpu.gen75 ? "" : "block_motion_estimate_intel")
    VALUE(CL_DEVICE_TYPE, cl_device_type, CL_DEVICE_TYPE_GPU)
    VALUE(CL_DEVICE_VENDOR_ID, cl_uint, INTEL_VENDOR_ID)
    VALUE(CL_DEVICE_PLATFORM, cl_platform_id, cl_get_platform_default())
    VALUE(CL_DEVICE_AVAILABLE, cl_bool, CL_TRUE)
    VALUE(CL_DEVICE_COMPILER_AVAILABLE, cl_bool, CL_TRUE)
    VALUE(CL_DEVICE_LINKER_AVAILABLE, cl_bool, CL_TRUE)
    VALUE(CL_DEVICE_EXECUTION_CAPABILITIES, cl_device_exec_capabilities, CL_EXEC_KERNEL | CL_EXEC_NATIVE_KERNEL)
    VALUE(CL_DEVICE_QUEUE_PROPERTIES, cl_command_queue_properties, CL_QUEUE_PROFILING_ENABLE)
    VALUE(CL_DEVICE_PROFILING_TIMER_RESOLUTION, size_t, 80)
    VALUE(CL_DEVICE_REFERENCE_COUNT, cl_uint, 1)

    /* Execution */
    VALUE(CL_DEVICE_MAX_COMPUTE_UNITS, cl_uint, gpu.max_compute_unit)
    VALUE(CL_DEVICE_MAX_CLOCK_FREQUENCY, cl_uint, 1000)
    VALUE(CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS, cl_uint, 3)
    VALUE(CL_DEVICE_MAX_WORK_GROUP_SIZE, size_t, gpu.max_work_group_size)
    LIST(CL_DEVICE_MAX_WORK_ITEM_SIZES, size_t, gpu.max_work_group_size, gpu.max_work_group_size,
         gpu.max_work_group_size)
    LIST(CL_DEVICE_SUB_GROUP_SIZES_INTEL, size_t, 8, 16)

    /* Types */
    VALUE(CL_DEVICE_PREFERRED_VECTOR_WIDTH_CHAR, cl_uint, 16)
    VALUE(CL_DEVICE_PREFERRED_VECTOR_WIDTH_SHORT, cl_uint, 8)
    VALUE(CL_DEVICE_PREFERRED_VECTOR_WIDTH_INT, cl_uint, 4)
    VALUE(CL_DEVICE_PREFERRED_VECTOR_WIDTH_LONG, cl_uint, 2)
    VALUE(CL_DEVICE_PREFERRED_VECTOR_WIDTH_FLOAT, cl_uint, 4)
    VALUE(CL_DEVICE_PREFERRED_VECTOR_WIDTH_DOUBLE, cl_uint, 2)
    VALUE(CL_DEVICE_PREFERRED_VECTOR_WIDTH_HALF, cl_uint, 0)
    VALUE(CL_DEVICE_NATIVE_VECTOR_WIDTH_CHAR, cl_uint, 8)
    VALUE(CL_DEVICE_NATIVE_VECTOR_WIDTH_SHORT, cl_uint, 8)
    VALUE(CL_DEVICE_NATIVE_VECTOR_WIDTH_INT, cl_uint, 4)
    VALUE(CL_DEVICE_NATIVE_VECTOR_WIDTH_LONG, cl_uint, 2)
    VALUE(CL_DEVICE_NATIVE_VECTOR_WIDTH_FLOAT, cl_uint, 4)
    VALUE(CL_DEVICE_NATIVE_VECTOR_WIDTH_DOUBLE, cl_uint, 2)
    VALUE(CL_DEVICE_NATIVE_VECTOR_WIDTH_HALF, cl_uint, 0)
    VALUE(CL_DEVICE_SINGLE_FP_CONFIG, cl_device_fp_config, CL_FP_INF_NAN | CL_FP_ROUND_TO_NEAREST)
    VALUE(CL_DEVICE_DOUBLE_FP_CONFIG, cl_device_fp_config,
          CL_FP_DENORM | CL_FP_INF_NAN | CL_FP_ROUND_TO_NEAREST | CL_FP_ROUND_TO_ZERO | CL_FP_ROUND_TO_INF | CL_FP_FMA)
    VALUE(CL_DEVICE_HALF_FP_CONFIG, cl_device_fp_config, 0)
    VALUE(CL_DEVICE_ENDIAN_LITTLE, cl_bool, CL_TRUE)

    /* Memory */
    VALUE(CL_DEVICE_ADDRESS_BITS, cl_uint, 32)
    VALUE(CL_DEVICE_GLOBAL_MEM_SIZE, cl_ulong, gpu.global_mem_size)
    VALUE(CL_DEVICE_MAX_MEM_ALLOC_SIZE, cl_ulong, gpu.max_mem_alloc_size)
    VALUE(CL_DEVICE_GLOBAL_MEM_CACHE_TYPE, cl_device_mem_cache_type, CL_READ_WRITE_CACHE)
    VALUE(CL_DEVICE_GLOBAL_MEM_CACHELINE_SIZE, cl_uint, CACHELINE_SIZE)
    VALUE(CL_DEVICE_GLOBAL_MEM_CACHE_SIZE, cl_ulong, 8 << 10)
    VALUE(CL_DEVICE_HOST_UNIFIED_MEMORY, cl_bool, gpu.host_unified_memory)
    VALUE(CL_DEVICE_ERROR_CORRECTION_SUPPORT, cl_bool, CL_FALSE)
    VALUE(CL_DEVICE_LOCAL_MEM_TYPE, cl_device_local_mem_type, CL_LOCAL)
    VALUE(CL_DEVICE_LOCAL_MEM_SIZE, cl_ulong, LOCAL_MEM_SIZE)
    VALUE(CL_DEVICE_MAX_CONSTANT_BUFFER_SIZE, cl_ulong, 128 << 20)
    VALUE(CL_DEVICE_MAX_CONSTANT_ARGS, cl_uint, 8)
    VALUE(CL_DEVICE_MAX_PARAMETER_SIZE, size_t, 1024)
    VALUE(CL_DEVICE_MEM_BASE_ADDR_ALIGN, cl_uint, MEM_BASE_ADDR_ALIGN)
    VALUE(CL_DEVICE_MIN_DATA_TYPE_ALIGN_SIZE, cl_uint, sizeof(cl_long16))
    VALUE(CL_DEVICE_PRINTF_BUFFER_SIZE, size_t, 1 << 20)
    VALUE(CL_DEVICE_PREFERRED_INTEROP_USER_SYNC, cl_bool, CL_TRUE)

    /* Images */
    VALUE(CL_DEVICE_IMAGE_SUPPORT, cl_bool, CL_TRUE)
    VALUE(CL_DEVICE_IMAGE2D_MAX_WIDTH, size_t, IMAGE_MAX_SIZE)
    VALUE(CL_DEVICE_IMAGE2D_MAX_HEIGHT, size_t, IMAGE_MAX_SIZE)
    VALUE(CL_DEVICE_IMAGE3D_MAX_WIDTH, size_t, IMAGE_MAX_SIZE)
    VALUE(CL_DEVICE_IMAGE3D_MAX_HEIGHT, size_t, IMAGE_MAX_SIZE)
    VALUE(CL_DEVICE_IMAGE3D_MAX_DEPTH, size_t, IMAGE_MAX_LAYERS)
    VALUE(CL_DEVICE_IMAGE_MAX_ARRAY_SIZE, size_t, IMAGE_MAX_LAYERS)
    VALUE(CL_DEVICE_IMAGE_MAX_BUFFER_SIZE, size_t, IMAGE_MAX_BUFFER_SIZE)
    VALUE(CL_DEVICE_IMAGE_PITCH_ALIGNMENT, cl_uint, 1)
    VALUE(CL_DEVICE_IMAGE_BASE_ADDRESS_ALIGNMENT, cl_uint, IMAGE_BASE_ADDRESS_ALIGNMENT)
    VALUE(CL_DEVICE_PLANAR_YUV_MAX_WIDTH_INTEL, size_t, IMAGE_MAX_SIZE)
    VALUE(CL_DEVICE_PLANAR_YUV_MAX_HEIGHT_INTEL, size_t, IMAGE_MAX_SIZE)
    VALUE(CL_DEVICE_MAX_READ_IMAGE_ARGS, cl_uint, BTI_MAX_READ_IMAGE_ARGS)
    VALUE(CL_DEVICE_MAX_WRITE_IMAGE_ARGS, cl_uint, BTI_MAX_WRITE_IMAGE_ARGS)
    VALUE(CL_DEVICE_MAX_SAMPLERS, cl_uint, GEN_MAX_SAMPLERS)

    /* The device cannot be divided */
    VALUE(CL_DEVICE_PARENT_DEVICE, cl_device_id, NULL)
    VALUE(CL_DEVICE_PARTITION_MAX_SUB_DEVICES, cl_uint, 1)
    LIST(CL_DEVICE_PARTITION_PROPERTIES, cl_device_partition_property, 0)
    VALUE(CL_DEVICE_PARTITION_AFFINITY_DOMAIN, cl_device_affinity_domain, 0)
    LIST(CL_DEVICE_PARTITION_TYPE, cl_device_partition_property, 0)
  }
  return CL_INVALID_VALUE;
#undef STRING
#undef LIST
#undef VALUE
#undef RETURN
}

size_t cl_get_kernel_max_wg_sz(cl_kernel kernel) {
  const uint32_t simd_width = gbe_kernel_get_simd_width(kernel->opaque);
  const uint32_t curbe_size = gbe_kernel_get_curbe_size(kernel->opaque);
  const uint32_t all_threads = gpu.max_compute_unit * gpu.max_thread_per_unit;
  uint32_t threads = 64;
  if (gbe_kernel_use_slm(kernel->opaque)) /* the whole group runs in one part of the GPU */
    threads = MIN(threads, all_threads / gpu.sub_slice_count);
  else if (IS_BAYTRAIL_T(gpu.device_id) && simd_width == 8)
    threads = MIN(threads, all_threads);
  if (curbe_size) /* the constants of all threads are loaded at once */
    threads = MIN(threads, cl_gpgpu_max_curbe_size(gpu.device_id) / curbe_size);
  return MIN(threads * simd_width, gpu.max_work_group_size);
}

cl_int cl_get_kernel_workgroup_info(cl_kernel kernel, cl_device_id device, cl_kernel_work_group_info param_name,
                                    size_t param_value_size, void *param_value, size_t *param_value_size_ret) {
  static const size_t max_global_size[3] = {IMAGE_MAX_SIZE, IMAGE_MAX_SIZE, 1};
  size_t size;
  cl_ulong memory;

  if (!CL_OBJECT_IS_KERNEL(kernel)) return CL_INVALID_KERNEL;
  if (device && device != &gpu) return CL_INVALID_DEVICE;

  const void *src = &size;
  size_t src_size = sizeof(size);
  switch (param_name) {
  case CL_KERNEL_WORK_GROUP_SIZE: size = cl_get_kernel_max_wg_sz(kernel); break;
  case CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE: size = gbe_kernel_get_simd_width(kernel->opaque); break;
  case CL_KERNEL_COMPILE_WORK_GROUP_SIZE:
    src = kernel->compile_wg_sz;
    src_size = sizeof(kernel->compile_wg_sz);
    break;
  case CL_KERNEL_GLOBAL_WORK_SIZE: /* only for built-in kernels */
    if (!kernel->vme) return CL_INVALID_VALUE;
    src = max_global_size;
    src_size = sizeof(max_global_size);
    break;
  case CL_KERNEL_LOCAL_MEM_SIZE:
    memory = gbe_kernel_get_slm_size(kernel->opaque) + cl_kernel_get_local_arg_size(kernel);
    src = &memory;
    src_size = sizeof(memory);
    break;
  case CL_KERNEL_PRIVATE_MEM_SIZE:
    memory = gbe_kernel_get_stack_size(kernel->opaque);
    src = &memory;
    src_size = sizeof(memory);
    break;
  case CL_KERNEL_SPILL_MEM_SIZE_INTEL:
    memory = gbe_kernel_get_scratch_size(kernel->opaque);
    src = &memory;
    src_size = sizeof(memory);
    break;
  default: return CL_INVALID_VALUE;
  }
  return cl_get_info_helper(src, src_size, param_value, param_value_size, param_value_size_ret);
}

cl_int cl_get_kernel_subgroup_info(cl_kernel kernel, cl_device_id device, cl_kernel_sub_group_info param_name,
                                   size_t input_value_size, const void *input_value, size_t param_value_size,
                                   void *param_value, size_t *param_value_size_ret) {
  if (!CL_OBJECT_IS_KERNEL(kernel)) return CL_INVALID_KERNEL;
  if (device && device != &gpu) return CL_INVALID_DEVICE;

  size_t size = gbe_kernel_get_simd_width(kernel->opaque);
  if (param_name != CL_KERNEL_COMPILE_SUB_GROUP_SIZE_INTEL) {
    /* The input is a work group size with 1 to 3 dimensions */
    const size_t *local_size = input_value;
    const size_t dim = input_value_size / sizeof(size_t);
    size_t items = 1;
    if (input_value == NULL || dim < 1 || dim > 3 || input_value_size % sizeof(size_t)) return CL_INVALID_VALUE;
    for (size_t i = 0; i < dim; i++) items *= local_size[i];
    if (param_name == CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE_KHR)
      size = MIN(size, items);
    else if (param_name == CL_KERNEL_SUB_GROUP_COUNT_FOR_NDRANGE_KHR)
      size = (items + size - 1) / size;
    else
      return CL_INVALID_VALUE;
  }
  return cl_get_info_helper(&size, sizeof(size), param_value, param_value_size, param_value_size_ret);
}

cl_int cl_devices_list_check(cl_uint num_devices, const cl_device_id *devices) {
  if (devices == NULL || num_devices == 0) return CL_INVALID_DEVICE;
  for (cl_uint i = 0; i < num_devices; i++)
    if (devices[i] != &gpu || !CL_OBJECT_IS_DEVICE(devices[i])) return CL_INVALID_DEVICE;
  return CL_SUCCESS;
}
