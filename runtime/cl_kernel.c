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

#include "cl_kernel.h"
#include "cl_accelerator_intel.h"
#include "cl_context.h"
#include "cl_mem.h"
#include "cl_program.h"
#include "cl_sampler.h"
#include "cl_utils.h"

#include <assert.h>
#include <stdlib.h>
#include <string.h>

static cl_speed *new_speed(void) {
  cl_speed *speed = CALLOC(cl_speed);
  if (speed) speed->ref_n = 1;
  return speed;
}

cl_speed *cl_speed_add_ref(cl_speed *speed) {
  speed->ref_n++;
  return speed;
}

void cl_speed_delete(cl_speed *speed) {
  if (speed && --speed->ref_n == 0) free(speed);
}

void cl_kernel_delete(cl_kernel k) {
  if (k == NULL || CL_OBJECT_DEC_REF(k) > 1) return;
  drm_intel_bo_unreference(k->bo);
  drm_intel_bo_unreference(k->large_bo);
  for (cl_uint i = 0; k->args && i < k->arg_n; ++i) cl_mem_delete_weak_ref(k->args[i].mem);
  free(k->args);
  free(k->curbe);
  free(k->images);
  cl_accelerator_intel_delete(k->accel);
  cl_speed_delete(k->speed);
  cl_speed_delete(k->usual);
  if (k->ref_its_program) {
    __atomic_fetch_sub(&k->program->user_kernel_n, 1, __ATOMIC_SEQ_CST);
    cl_program_delete(k->program);
  }
  CL_OBJECT_DESTROY_BASE(k);
  free(k);
}

/* Everything except the machine code */
static cl_kernel new_kernel(cl_program p, gbe_kernel opaque) {
  cl_kernel k = CALLOC(struct _cl_kernel);
  if (k == NULL) return NULL;
  CL_OBJECT_INIT_BASE(k, CL_OBJECT_KERNEL_MAGIC);
  k->program = p;
  k->opaque = opaque;
  k->vme = strcmp(gbe_kernel_get_name(opaque), "block_motion_estimate_intel") == 0;
  k->arg_n = gbe_kernel_get_arg_num(opaque);
  k->curbe_sz = gbe_kernel_get_curbe_size(opaque);
  k->sampler_sz = gbe_kernel_get_sampler_size(opaque);
  k->image_sz = gbe_kernel_get_image_size(opaque);
  assert(k->sampler_sz <= GEN_MAX_SAMPLERS);
  gbe_kernel_get_compile_wg_size(opaque, k->compile_wg_sz);
  gbe_kernel_get_sampler_data(opaque, k->samplers);

  k->args = calloc(k->arg_n + 1, sizeof(k->args[0]));
  k->curbe = calloc(1, k->curbe_sz + 1);
  k->images = calloc(k->image_sz + 1, sizeof(k->images[0]));
  k->speed = new_speed();
  k->usual = new_speed();
  if (k->args == NULL || k->curbe == NULL || k->images == NULL || k->speed == NULL || k->usual == NULL) {
    cl_kernel_delete(k);
    return NULL;
  }
  gbe_kernel_get_image_data(opaque, k->images);
  return k;
}

cl_kernel cl_kernel_new(cl_program p, gbe_kernel opaque) {
  const size_t code_size = gbe_kernel_get_code_size(opaque);
  cl_kernel k = new_kernel(p, opaque);

  if (k == NULL) return NULL;
  k->bo = drm_intel_bo_alloc(p->ctx->drv->bufmgr, "kernel", code_size, 64);
  if (k->bo == NULL || drm_intel_bo_subdata(k->bo, 0, code_size, gbe_kernel_get_code(opaque)) != 0) {
    cl_kernel_delete(k);
    return NULL;
  }
  return k;
}

cl_buffer cl_kernel_get_large_bo(cl_kernel k) {
  const size_t size = gbe_kernel_get_code_size(k->opaque);
  cl_buffer other = __atomic_load_n(&k->large_bo, __ATOMIC_SEQ_CST);
  if (other) return other;
  char *code = malloc(size);
  cl_buffer bo = drm_intel_bo_alloc(k->program->ctx->drv->bufmgr, "kernel", size, 64);
  if (code) gbe_kernel_get_code_for_large_buffers(k->opaque, code);
  if (code == NULL || bo == NULL || drm_intel_bo_subdata(bo, 0, size, code) != 0) {
    drm_intel_bo_unreference(bo);
    bo = NULL;
  }
  free(code);
  /* Two threads may launch the same kernel */
  if (bo && !__atomic_compare_exchange_n(&k->large_bo, &other, bo, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
    drm_intel_bo_unreference(bo);
    return other;
  }
  return bo;
}

cl_kernel cl_kernel_dup(cl_kernel from) {
  cl_kernel k = new_kernel(from->program, from->opaque);

  if (k == NULL) return NULL;
  k->bo = from->bo;
  drm_intel_bo_reference(k->bo);
  cl_speed_delete(k->usual);
  k->usual = cl_speed_add_ref(from->usual);
  k->ref_its_program = true;
  cl_program_add_ref(k->program);
  __atomic_fetch_add(&k->program->user_kernel_n, 1, __ATOMIC_SEQ_CST);
  return k;
}

cl_kernel cl_kernel_clone(cl_kernel from) {
  cl_kernel k = cl_kernel_dup(from);

  if (k == NULL) return NULL;
  memcpy(k->args, from->args, k->arg_n * sizeof(k->args[0]));
  for (cl_uint i = 0; i < k->arg_n; ++i)
    if (k->args[i].mem) cl_mem_add_weak_ref(k->args[i].mem);
  memcpy(k->curbe, from->curbe, k->curbe_sz);
  memcpy(k->samplers, from->samplers, sizeof(k->samplers));
  k->accel = from->accel;
  if (k->accel) CL_OBJECT_INC_REF(k->accel);
  return k;
}

void cl_kernel_add_ref(cl_kernel k) { CL_OBJECT_INC_REF(k); }

const char *cl_kernel_get_name(cl_kernel k) { return gbe_kernel_get_name(k->opaque); }

/* Put a value into the curbe if the kernel uses it */
static void set_value(cl_kernel k, cl_uint index, const void *value, size_t size) {
  const int32_t offset = gbe_kernel_get_curbe_offset(k->opaque, GBE_CURBE_KERNEL_ARGUMENT, index);
  if (offset >= 0) {
    assert(offset + size <= k->curbe_sz);
    memcpy(k->curbe + offset, value, size);
  }
}

/* A number: the kernel may take much longer with a new one */
static cl_int set_number(cl_kernel k, cl_uint index, const void *value, size_t size) {
  const int32_t offset = gbe_kernel_get_curbe_offset(k->opaque, GBE_CURBE_KERNEL_ARGUMENT, index);
  if (offset < 0 || memcmp(k->curbe + offset, value, size) == 0) return CL_SUCCESS;
  if (k->speed->ref_n > 1 || k->speed->thread_ns > 0) {
    cl_speed *speed = new_speed();
    if (speed == NULL) return CL_OUT_OF_HOST_MEMORY;
    cl_speed_delete(k->speed);
    k->speed = speed;
  }
  set_value(k, index, value, size);
  return CL_SUCCESS;
}

cl_int cl_kernel_set_arg(cl_kernel k, cl_uint index, size_t size, const void *value) {
  if (index >= k->arg_n) return CL_INVALID_ARG_INDEX;
  cl_argument *arg = &k->args[index];
  const size_t arg_size = gbe_kernel_get_arg_size(k->opaque, index);
  const enum gbe_arg_type type = gbe_kernel_get_arg_type(k->opaque, index);

  if (k->vme && index == 0) {
    /* For the compiler this argument is a structure, the user gives the accelerator */
    if (size != sizeof(cl_accelerator_intel) || arg_size != sizeof(cl_motion_estimation_desc_intel))
      return CL_INVALID_ARG_SIZE;
    if (value == NULL) return CL_INVALID_ARG_VALUE;
    const cl_accelerator_intel accel = *(const cl_accelerator_intel *)value;
    if (!CL_OBJECT_IS_ACCELERATOR_INTEL(accel)) return CL_INVALID_ACCELERATOR_INTEL;
    CL_OBJECT_INC_REF(accel);
    cl_accelerator_intel_delete(k->accel);
    k->accel = accel;
    set_value(k, index, &accel->desc.me, arg_size);
    arg->is_set = true;
    return CL_SUCCESS;
  }

  switch (type) {
  case GBE_ARG_VALUE:
    if (size != arg_size) return CL_INVALID_ARG_SIZE;
    if (value == NULL) return CL_INVALID_ARG_VALUE;
    if (set_number(k, index, value, size) != CL_SUCCESS) return CL_OUT_OF_HOST_MEMORY;
    break;

  case GBE_ARG_LOCAL_PTR:
    if (value != NULL) return CL_INVALID_ARG_VALUE;
    arg->local_sz = size; /* 0 is valid since OpenCL 3.1 */
    break;

  case GBE_ARG_SAMPLER: {
    if (size != sizeof(cl_sampler)) return CL_INVALID_ARG_SIZE;
    if (value == NULL) return CL_INVALID_SAMPLER;
    const cl_sampler sampler = *(const cl_sampler *)value;
    if (!CL_OBJECT_IS_SAMPLER(sampler)) return CL_INVALID_SAMPLER;
    cl_set_sampler_arg_slot(k, index, sampler);
    set_value(k, index, &sampler->clkSamplerValue, sizeof(sampler->clkSamplerValue));
    break;
  }

  default: { /* buffers and images */
    static const uint32_t null = 0;
    if (size != sizeof(cl_mem)) return CL_INVALID_ARG_SIZE;
    const cl_mem mem = value ? *(const cl_mem *)value : NULL;
    const char *qualifiers =
        gbe_kernel_get_arg_info(k->opaque, index, CL_KERNEL_ARG_TYPE_QUALIFIER - CL_KERNEL_ARG_ADDRESS_QUALIFIER);
    const bool is_pipe = strcmp(qualifiers, "pipe") == 0;
    if (mem == NULL) {
      if (type == GBE_ARG_IMAGE || is_pipe) return CL_INVALID_MEM_OBJECT;
      set_value(k, index, &null, sizeof(null));
    } else {
      if (cl_mem_is_valid(mem, k->program->ctx) != CL_SUCCESS) return CL_INVALID_MEM_OBJECT;
      if ((type == GBE_ARG_IMAGE) != IS_IMAGE(mem) || is_pipe != (mem->type == CL_MEM_PIPE_TYPE))
        return CL_INVALID_MEM_OBJECT;
      cl_mem_add_weak_ref(mem);
      if (type == GBE_ARG_IMAGE) {
        const struct _cl_mem_image *image = cl_mem_image(mem);
        arg->view = (cl_image_view){image->image_type, image->intel_fmt, image->bpp, image->w};
      }
    }
    cl_mem_delete_weak_ref(arg->mem);
    arg->mem = mem;
  }
  }
  arg->is_set = true;
  return CL_SUCCESS;
}

cl_int cl_get_kernel_arg_info(cl_kernel k, cl_uint index, cl_kernel_arg_info param_name, size_t param_value_size,
                              void *param_value, size_t *param_value_size_ret) {
  static const cl_kernel_arg_address_qualifier address_spaces[] = {
      CL_KERNEL_ARG_ADDRESS_PRIVATE, CL_KERNEL_ARG_ADDRESS_GLOBAL, CL_KERNEL_ARG_ADDRESS_CONSTANT,
      CL_KERNEL_ARG_ADDRESS_LOCAL, CL_KERNEL_ARG_ADDRESS_GLOBAL};
  const void *info = gbe_kernel_get_arg_info(k->opaque, index, param_name - CL_KERNEL_ARG_ADDRESS_QUALIFIER);
  cl_kernel_arg_type_qualifier type = CL_KERNEL_ARG_TYPE_NONE;
  cl_uint value;

  switch (param_name) {
  case CL_KERNEL_ARG_ADDRESS_QUALIFIER:
    value =
        (uintptr_t)info < ELEMENTS(address_spaces) ? address_spaces[(uintptr_t)info] : CL_KERNEL_ARG_ADDRESS_PRIVATE;
    return cl_get_info_helper(&value, sizeof(value), param_value, param_value_size, param_value_size_ret);

  case CL_KERNEL_ARG_ACCESS_QUALIFIER:
    value = strcmp(info, "write_only") == 0   ? CL_KERNEL_ARG_ACCESS_WRITE_ONLY
            : strcmp(info, "read_only") == 0  ? CL_KERNEL_ARG_ACCESS_READ_ONLY
            : strcmp(info, "read_write") == 0 ? CL_KERNEL_ARG_ACCESS_READ_WRITE
                                              : CL_KERNEL_ARG_ACCESS_NONE;
    return cl_get_info_helper(&value, sizeof(value), param_value, param_value_size, param_value_size_ret);

  case CL_KERNEL_ARG_TYPE_QUALIFIER: {
    const enum gbe_arg_type arg_type = gbe_kernel_get_arg_type(k->opaque, index);
    if (strstr(info, "const") &&
        (arg_type == GBE_ARG_GLOBAL_PTR || arg_type == GBE_ARG_CONSTANT_PTR || arg_type == GBE_ARG_LOCAL_PTR))
      type |= CL_KERNEL_ARG_TYPE_CONST;
    if (strstr(info, "volatile")) type |= CL_KERNEL_ARG_TYPE_VOLATILE;
    if (strstr(info, "restrict")) type |= CL_KERNEL_ARG_TYPE_RESTRICT;
    if (strstr(info, "pipe")) type |= CL_KERNEL_ARG_TYPE_PIPE;
    return cl_get_info_helper(&type, sizeof(type), param_value, param_value_size, param_value_size_ret);
  }

  case CL_KERNEL_ARG_TYPE_NAME:
  case CL_KERNEL_ARG_NAME:
    return cl_get_info_helper(info, strlen(info) + 1, param_value, param_value_size, param_value_size_ret);

  default: return CL_INVALID_VALUE;
  }
}

size_t cl_kernel_get_local_arg_size(cl_kernel k) {
  size_t size = 0;
  for (cl_uint i = 0; i < k->arg_n; ++i) size += k->args[i].local_sz;
  return size;
}

bool cl_kernel_allows_rest(cl_kernel k) {
  static const enum gbe_curbe_type sizes[] = {GBE_CURBE_LOCAL_SIZE_X, GBE_CURBE_LOCAL_SIZE_Y, GBE_CURBE_LOCAL_SIZE_Z,
                                              GBE_CURBE_GROUP_NUM_X,  GBE_CURBE_GROUP_NUM_Y,  GBE_CURBE_GROUP_NUM_Z};
  if (!gbe_kernel_wants_uniform_groups(k->opaque)) return true;
  /* The language promises groups of the same size, allow it for kernels that cannot see the difference */
  for (size_t i = 0; i < ELEMENTS(sizes); i++)
    if (gbe_kernel_get_curbe_offset(k->opaque, sizes[i], 0) >= 0) return false;
  return !gbe_kernel_use_slm(k->opaque);
}
