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

#include "cl_context.h"
#include "cl_sampler.h"
#include "cl_utils.h"
#include "cl_khr_icd.h"
#include "cl_kernel.h"

#include <stdlib.h>
#include <assert.h>

/* The value of a sampler_t in a kernel */
static uint32_t cl_to_clk(cl_bool normalized_coords, cl_addressing_mode address, cl_filter_mode filter) {
  uint32_t value = normalized_coords ? CLK_NORMALIZED_COORDS_TRUE : CLK_NORMALIZED_COORDS_FALSE;
  switch (address) {
  case CL_ADDRESS_CLAMP: value |= CLK_ADDRESS_CLAMP; break;
  case CL_ADDRESS_CLAMP_TO_EDGE: value |= CLK_ADDRESS_CLAMP_TO_EDGE; break;
  case CL_ADDRESS_REPEAT: value |= CLK_ADDRESS_REPEAT; break;
  case CL_ADDRESS_MIRRORED_REPEAT: value |= CLK_ADDRESS_MIRRORED_REPEAT; break;
  default: value |= CLK_ADDRESS_NONE;
  }
  return value | (filter == CL_FILTER_LINEAR ? CLK_FILTER_LINEAR : CLK_FILTER_NEAREST);
}

#define IS_SAMPLER_ARG(v) (v & __CLK_SAMPLER_ARG_KEY_BIT)
#define SAMPLER_ARG_ID(v) ((v & __CLK_SAMPLER_ARG_MASK) >> __CLK_SAMPLER_ARG_BASE)
void cl_set_sampler_arg_slot(cl_kernel k, cl_uint index, cl_sampler sampler) {
  for (size_t slot = 0; slot < k->sampler_sz; slot++)
    if (IS_SAMPLER_ARG(k->samplers[slot]) && SAMPLER_ARG_ID(k->samplers[slot]) == index)
      k->samplers[slot] = (k->samplers[slot] & ~__CLK_SAMPLER_MASK) | sampler->clkSamplerValue;
}

cl_sampler cl_create_sampler(cl_context ctx, cl_bool normalized_coords, cl_addressing_mode address,
                             cl_filter_mode filter, cl_int *errcode_ret) {
  cl_sampler sampler = NULL;

  /* Allocate and inialize the structure itself */
  sampler = calloc(1, sizeof(_cl_sampler));
  if (sampler == NULL) {
    *errcode_ret = CL_OUT_OF_HOST_MEMORY;
    return NULL;
  }

  CL_OBJECT_INIT_BASE(sampler, CL_OBJECT_SAMPLER_MAGIC);
  sampler->normalized_coords = normalized_coords;
  sampler->address = address;
  sampler->filter = filter;

  sampler->ctx = ctx;
  cl_context_add_ref(ctx);

  sampler->clkSamplerValue = cl_to_clk(normalized_coords, address, filter);

  *errcode_ret = CL_SUCCESS;
  return sampler;
}

void cl_sampler_delete(cl_sampler sampler) {
  if (UNLIKELY(sampler == NULL)) return;
  if (CL_OBJECT_DEC_REF(sampler) > 1) return;

  cl_context_delete(sampler->ctx);
  free(sampler->properties.list);
  CL_OBJECT_DESTROY_BASE(sampler);
  free(sampler);
}

void cl_sampler_add_ref(cl_sampler sampler) {
  assert(sampler);
  CL_OBJECT_INC_REF(sampler);
}
