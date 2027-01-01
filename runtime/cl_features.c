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

#include "cl_features.h"
#include "cl_device_id.h"
#include "cl_utils.h"

#include <pthread.h>
#include <string.h>

#define V(MAJOR, MINOR, PATCH) CL_MAKE_VERSION(MAJOR, MINOR, PATCH)

static const cl_name_version extensions[] = {
    {V(1, 0, 0), "cl_khr_3d_image_writes"},
    {V(1, 0, 0), "cl_khr_byte_addressable_store"},
    {V(1, 0, 0), "cl_khr_create_command_queue"},
    {V(1, 0, 0), "cl_khr_depth_images"},
    {V(1, 0, 0), "cl_khr_device_uuid"},
    {V(1, 0, 0), "cl_khr_expect_assume"},
    {V(1, 0, 0), "cl_khr_extended_bit_ops"},
    {V(1, 0, 0), "cl_khr_extended_versioning"},
    {V(1, 0, 0), "cl_khr_fp16"},
    {V(1, 0, 0), "cl_khr_fp64"},
    {V(1, 0, 0), "cl_khr_global_int32_base_atomics"},
    {V(1, 0, 0), "cl_khr_global_int32_extended_atomics"},
    {V(1, 0, 0), "cl_khr_icd"},
    {V(1, 0, 0), "cl_khr_il_program"},
    {V(1, 0, 0), "cl_khr_image2d_from_buffer"},
    {V(2, 0, 0), "cl_khr_integer_dot_product"},
    {V(1, 0, 0), "cl_khr_local_int32_base_atomics"},
    {V(1, 0, 0), "cl_khr_local_int32_extended_atomics"},
    {V(1, 0, 0), "cl_khr_pci_bus_info"},
    {V(1, 0, 0), "cl_khr_spirv_no_integer_wrap_decoration"},
    {V(1, 0, 0), "cl_khr_spirv_queries"},
    {V(1, 0, 0), "cl_khr_subgroup_extended_types"},
    {V(1, 0, 0), "cl_khr_subgroup_rotate"},
    {V(1, 0, 0), "cl_khr_subgroup_shuffle"},
    {V(1, 0, 0), "cl_khr_subgroup_shuffle_relative"},
    {V(1, 0, 0), "cl_khr_subgroups"},
    {V(1, 0, 0), "cl_khr_suggested_local_work_size"},
#ifdef HAS_GL_EGL
    {V(1, 0, 0), "cl_khr_gl_sharing"},
#endif
    {V(1, 0, 0), "cl_intel_accelerator"},
    {V(1, 0, 0), "cl_intel_media_block_io"},
    {V(1, 0, 0), "cl_intel_planar_yuv"},
    {V(1, 0, 0), "cl_intel_required_subgroup_size"},
    {V(1, 0, 0), "cl_intel_subgroups"},
    {V(1, 0, 0), "cl_intel_subgroups_short"},
    {V(1, 0, 0), "cl_intel_motion_estimation"}, /* the last one: only on Gen7 */
};

static const cl_name_version features[] = {
    {V(3, 0, 0), "__opencl_c_3d_image_writes"},
    {V(3, 0, 0), "__opencl_c_atomic_order_acq_rel"},
    {V(3, 0, 0), "__opencl_c_atomic_order_seq_cst"},
    {V(3, 0, 0), "__opencl_c_atomic_scope_all_devices"},
    {V(3, 0, 0), "__opencl_c_atomic_scope_device"},
    {V(3, 0, 0), "__opencl_c_fp64"},
    {V(3, 0, 0), "__opencl_c_generic_address_space"},
    {V(3, 0, 0), "__opencl_c_images"},
    {V(3, 0, 0), "__opencl_c_int64"},
    {V(3, 0, 0), "__opencl_c_integer_dot_product_input_4x8bit"},
    {V(3, 0, 0), "__opencl_c_integer_dot_product_input_4x8bit_packed"},
    {V(3, 0, 0), "__opencl_c_pipes"},
    {V(3, 0, 0), "__opencl_c_program_scope_global_variables"},
    {V(3, 0, 0), "__opencl_c_read_write_images"},
    {V(3, 0, 0), "__opencl_c_subgroups"},
    {V(3, 0, 0), "__opencl_c_work_group_collective_functions"},
};

static char names[ELEMENTS(extensions) * (CL_NAME_VERSION_MAX_NAME_SIZE + 1)];
static size_t without_last; /* where the last name begins */

static void join_names(void) {
  char *end = names;
  for (size_t i = 0; i < ELEMENTS(extensions); i++) {
    without_last = end - names;
    if (i) *end++ = ' ';
    end = stpcpy(end, extensions[i].name);
  }
}

static bool has_all(cl_device_id device) { return device && !device->gen75; }

const char *cl_get_extensions(cl_device_id device) {
  static pthread_once_t once = PTHREAD_ONCE_INIT;
  static char fewer_names[sizeof(names)];

  pthread_once(&once, join_names);
  if (has_all(device)) return names;
  memcpy(fewer_names, names, without_last); /* always the same bytes, so threads do not matter */
  return fewer_names;
}

struct cl_name_versions cl_get_extensions_with_version(cl_device_id device) {
  return (struct cl_name_versions){extensions, sizeof(extensions) - (has_all(device) ? 0 : sizeof(extensions[0]))};
}

struct cl_name_versions cl_get_opencl_c_features(void) { return (struct cl_name_versions){features, sizeof(features)}; }
