/*
 * Copyright Â© 2012 Intel Corporation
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
#include "cl_mem.h"
#include "cl_kernel.h"
#include "cl_enqueue.h"
#include "cl_command_queue.h"
#include "cl_event.h"
#include "cl_kernel.h"
#include "cl_ndrange.h"
#include "cl_context.h"
#include "cl_device_id.h"
#include "cl_utils.h"
#include "cl_program.h"
#include "CL/cl.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

cl_int clGetKernelInfo(cl_kernel kernel, cl_kernel_info param_name, size_t param_value_size, void *param_value,
                       size_t *param_value_size_ret) {
  const void *src_ptr = NULL;
  size_t src_size = 0;
  const char *str = NULL;
  cl_int ref;
  cl_uint n;

  if (!CL_OBJECT_IS_KERNEL(kernel)) {
    return CL_INVALID_KERNEL;
  }

  if (param_name == CL_KERNEL_CONTEXT) {
    src_ptr = &kernel->program->ctx;
    src_size = sizeof(cl_context);
  } else if (param_name == CL_KERNEL_PROGRAM) {
    src_ptr = &kernel->program;
    src_size = sizeof(cl_program);
  } else if (param_name == CL_KERNEL_NUM_ARGS) {
    n = kernel->arg_n;
    src_ptr = &n;
    src_size = sizeof(cl_uint);
  } else if (param_name == CL_KERNEL_REFERENCE_COUNT) {
    ref = CL_OBJECT_GET_REF(kernel);
    src_ptr = &ref;
    src_size = sizeof(cl_int);
  } else if (param_name == CL_KERNEL_FUNCTION_NAME) {
    str = cl_kernel_get_name(kernel);
    src_ptr = str;
    src_size = strlen(str) + 1;
  } else if (param_name == CL_KERNEL_ATTRIBUTES) {
    str = gbe_kernel_get_attributes(kernel->opaque);
    src_ptr = str;
    src_size = strlen(str) + 1;
  } else {
    return CL_INVALID_VALUE;
  }

  return cl_get_info_helper(src_ptr, src_size, param_value, param_value_size, param_value_size_ret);
}

/* Speed of a work-group size in percent of the best one: the share of SIMD lanes
   it keeps busy, and less for groups of only a few threads (measured on HD 4000) */
static size_t cl_group_size_score(size_t group_size, size_t simd) {
  static const size_t thread_score[] = {0, 45, 75, 90, 100};
  const size_t threads = (group_size + simd - 1) / simd;
  return thread_score[threads < 4 ? threads : 4] * group_size / (threads * simd);
}

/* Small groups are slow, in the worst case (a prime global size) they have one
   item. Look for a better divisor of the largest dimension. If there is none,
   use groups of 64 and one smaller group at the end if the kernel allows that.
   The second batch costs about 40 us. */
static void cl_improve_local_size(cl_uint work_dim, const size_t *global, size_t *local, size_t group_size, size_t simd,
                                  size_t max_size, bool allows_rest) {
  size_t j, rest, best, best_score, items = 1;
  cl_uint i, d = 0;

  max_size = MIN(max_size, 256);
  for (i = 0; i < work_dim; i++) {
    items *= global[i];
    if (global[i] > global[d]) d = i;
  }
  rest = group_size / local[d];
  best = local[d];
  best_score = cl_group_size_score(group_size, simd);
  if (best_score >= 90) return;

  for (j = 64; j > 0; j--) {
    if (global[d] % j == 0 && j * rest <= max_size && cl_group_size_score(j * rest, simd) > best_score) {
      best = j;
      best_score = cl_group_size_score(j * rest, simd);
    }
  }
  if (allows_rest && ((best_score < 90 && items >= 16384) || (best_score < 45 && items >= 256))) {
    best = 64;
    while (best > 1 && (best > global[d] || best * rest > max_size)) best /= 2;
  }
  local[d] = best;
}

/* The work group for a user who does not want to choose */
static void choose_local_size(cl_kernel kernel, cl_uint work_dim, const size_t *global_sz, size_t *local_sz) {
  size_t max_dim = 64, max_group = 256, group = 1;

  if (kernel->compile_wg_sz[0]) {
    memcpy(local_sz, kernel->compile_wg_sz, sizeof(kernel->compile_wg_sz));
    return;
  }
  local_sz[0] = local_sz[1] = local_sz[2] = 1;
  if (kernel->vme) {
    local_sz[0] = 16;
    return;
  }
  max_group = MIN(max_group, cl_get_kernel_max_wg_sz(kernel));
  max_dim = MIN(max_dim, max_group);
  for (cl_uint i = 0; i < work_dim; i++) {
    for (size_t j = max_dim; j > 1; j--) {
      if (global_sz[i] % j == 0) {
        local_sz[i] = j;
        max_group /= j;
        max_dim = MIN(max_dim, max_group);
        break;
      }
    }
    group *= local_sz[i];
  }
  cl_improve_local_size(work_dim, global_sz, local_sz, group, gbe_kernel_get_simd_width(kernel->opaque),
                        cl_get_kernel_max_wg_sz(kernel), cl_kernel_allows_rest(kernel));
}

/* The checks of clEnqueueNDRangeKernel() and clGetKernelSuggestedLocalWorkSize() */
static cl_int check_range(cl_command_queue queue, cl_kernel kernel, cl_uint work_dim, const size_t *offset,
                          const size_t *global_sz) {
  const size_t device_max = UINT32_MAX;

  if (!CL_OBJECT_IS_COMMAND_QUEUE(queue)) return CL_INVALID_COMMAND_QUEUE;
  if (!CL_OBJECT_IS_KERNEL(kernel)) return CL_INVALID_KERNEL;
  if (queue->ctx != kernel->program->ctx) return CL_INVALID_CONTEXT;
  if (work_dim == 0 || work_dim > 3) return CL_INVALID_WORK_DIMENSION;
  if (kernel->vme && work_dim != 2) return CL_INVALID_WORK_DIMENSION;
  for (cl_uint i = 0; global_sz && i < work_dim; ++i) {
    if (global_sz[i] > device_max) return CL_INVALID_GLOBAL_WORK_SIZE;
    if (offset && offset[i] > device_max - global_sz[i]) return CL_INVALID_GLOBAL_OFFSET;
  }
  for (cl_uint i = 0; i < kernel->arg_n; ++i)
    if (!kernel->args[i].is_set) return CL_INVALID_KERNEL_ARGS;
  return CL_SUCCESS;
}

static bool is_empty_range(cl_uint work_dim, const size_t *global_sz) {
  for (cl_uint i = 0; global_sz && i < work_dim; ++i)
    if (global_sz[i] == 0) return true;
  return global_sz == NULL;
}

cl_int clGetKernelSuggestedLocalWorkSize(cl_command_queue command_queue, cl_kernel kernel, cl_uint work_dim,
                                         const size_t *global_work_offset, const size_t *global_work_size,
                                         size_t *suggested_local_work_size) {
  size_t local_sz[3];
  const cl_int err = check_range(command_queue, kernel, work_dim, global_work_offset, global_work_size);

  if (err != CL_SUCCESS) return err;
  if (is_empty_range(work_dim, global_work_size)) return CL_INVALID_GLOBAL_WORK_SIZE;
  if (suggested_local_work_size == NULL) return CL_INVALID_VALUE;
  choose_local_size(kernel, work_dim, global_work_size, local_sz);
  memcpy(suggested_local_work_size, local_sz, work_dim * sizeof(size_t));
  return CL_SUCCESS;
}

/* A command without work items */
static cl_int enqueue_nothing(cl_command_queue queue, cl_uint num_events, const cl_event *wait_list, cl_event *event) {
  cl_event marker = NULL;
  const cl_int err = clEnqueueMarkerWithWaitList(queue, num_events, wait_list, &marker);
  if (err != CL_SUCCESS) return err;
  marker->event_type = CL_COMMAND_NDRANGE_KERNEL;
  if (event)
    *event = marker;
  else
    cl_event_delete(marker);
  return CL_SUCCESS;
}

cl_int clEnqueueNDRangeKernel(cl_command_queue command_queue, cl_kernel kernel, cl_uint work_dim,
                              const size_t *global_work_offset, const size_t *global_work_size,
                              const size_t *local_work_size, cl_uint num_events_in_wait_list,
                              const cl_event *event_wait_list, cl_event *event) {
  size_t fixed_global_off[] = {0, 0, 0};
  size_t fixed_global_sz[] = {1, 1, 1};
  size_t fixed_local_sz[] = {1, 1, 1};
  cl_int err = CL_SUCCESS;
  cl_uint i;
  cl_event e = NULL;
  cl_event *wait_list = NULL;
  cl_int event_status;

  do {
    err = check_range(command_queue, kernel, work_dim, global_work_offset, global_work_size);
    if (err != CL_SUCCESS) break;
    if (is_empty_range(work_dim, global_work_size))
      return enqueue_nothing(command_queue, num_events_in_wait_list, event_wait_list, event);

    if (kernel->vme) {
      if (local_work_size != NULL) {
        err = CL_INVALID_WORK_GROUP_SIZE;
        break;
      }
      fixed_global_sz[0] = (global_work_size[0] + 15) / 16 * 16;
      fixed_global_sz[1] = (global_work_size[1] + 15) / 16;
    } else {
      for (i = 0; i < work_dim; ++i) fixed_global_sz[i] = global_work_size[i];
    }
    for (i = 0; global_work_offset != NULL && i < work_dim; ++i) fixed_global_off[i] = global_work_offset[i];

    if (local_work_size != NULL) {
      for (i = 0; i < work_dim; ++i) {
        fixed_local_sz[i] = local_work_size[i];
        if (local_work_size[i] == 0)
          err = CL_INVALID_WORK_GROUP_SIZE;
        else if (local_work_size[i] > command_queue->ctx->device->max_work_group_size)
          err = CL_INVALID_WORK_ITEM_SIZE;
        else if (kernel->program->uniform_groups && fixed_global_sz[i] % local_work_size[i])
          err = CL_INVALID_WORK_GROUP_SIZE;
        if (err != CL_SUCCESS) break;
      }
      if (err != CL_SUCCESS) break;
      if (kernel->compile_wg_sz[0] && memcmp(fixed_local_sz, kernel->compile_wg_sz, sizeof(fixed_local_sz)) != 0) {
        err = CL_INVALID_WORK_GROUP_SIZE;
        break;
      }
    } else {
      choose_local_size(kernel, work_dim, global_work_size, fixed_local_sz);
      for (i = 0; i < 3; ++i)
        if (kernel->program->uniform_groups && kernel->compile_wg_sz[0] && fixed_global_sz[i] % fixed_local_sz[i])
          err = CL_INVALID_WORK_GROUP_SIZE;
      if (err != CL_SUCCESS) break;
    }

    err = cl_event_check_waitlist(num_events_in_wait_list, event_wait_list, event, command_queue->ctx);
    if (err != CL_SUCCESS) {
      break;
    }

    int i, j, k;
    const size_t global_wk_sz_div[3] = {fixed_global_sz[0] / fixed_local_sz[0] * fixed_local_sz[0],
                                        fixed_global_sz[1] / fixed_local_sz[1] * fixed_local_sz[1],
                                        fixed_global_sz[2] / fixed_local_sz[2] * fixed_local_sz[2]};

    const size_t global_wk_sz_rem[3] = {fixed_global_sz[0] % fixed_local_sz[0], fixed_global_sz[1] % fixed_local_sz[1],
                                        fixed_global_sz[2] % fixed_local_sz[2]};
    cl_uint count;
    count = global_wk_sz_rem[0] ? 2 : 1;
    count *= global_wk_sz_rem[1] ? 2 : 1;
    count *= global_wk_sz_rem[2] ? 2 : 1;

    const size_t *global_wk_all[2] = {global_wk_sz_div, global_wk_sz_rem};
    cl_bool allow_immediate_submit = cl_command_queue_allow_bypass_submit(command_queue);
    /* The event for the user belongs to the last part. Without an order in the queue
       it has to wait for the other parts itself. */
    const cl_bool chain = count > 1 && (command_queue->props & CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE);
    cl_uint wait_num = num_events_in_wait_list;
    if (chain) {
      wait_list = calloc(num_events_in_wait_list + 8, sizeof(cl_event));
      if (wait_list == NULL) {
        err = CL_OUT_OF_HOST_MEMORY;
        break;
      }
      if (num_events_in_wait_list) memcpy(wait_list, event_wait_list, num_events_in_wait_list * sizeof(cl_event));
    }
    /* Go through the at most 8 cases and euque if there is work items left */
    for (i = 0; i < 2; i++) {
      for (j = 0; j < 2; j++) {
        for (k = 0; k < 2; k++) {
          size_t global_wk_sz_use[3] = {global_wk_all[k][0], global_wk_all[j][1], global_wk_all[i][2]};
          size_t global_dim_off[3] = {k * global_wk_sz_div[0] / fixed_local_sz[0],
                                      j * global_wk_sz_div[1] / fixed_local_sz[1],
                                      i * global_wk_sz_div[2] / fixed_local_sz[2]};
          size_t local_wk_sz_use[3] = {k ? global_wk_sz_rem[0] : fixed_local_sz[0],
                                       j ? global_wk_sz_rem[1] : fixed_local_sz[1],
                                       i ? global_wk_sz_rem[2] : fixed_local_sz[2]};
          if (local_wk_sz_use[0] == 0 || local_wk_sz_use[1] == 0 || local_wk_sz_use[2] == 0) continue;

          e = cl_event_create(command_queue->ctx, command_queue, wait_num,
                              chain && wait_num ? wait_list : event_wait_list, CL_COMMAND_NDRANGE_KERNEL, &err);
          if (err != CL_SUCCESS) {
            break;
          }

          const cl_ndrange range = {.work_dim = work_dim,
                                    .global_off = {fixed_global_off[0], fixed_global_off[1], fixed_global_off[2]},
                                    .global_sz = {fixed_global_sz[0], fixed_global_sz[1], fixed_global_sz[2]},
                                    .local_sz = {fixed_local_sz[0], fixed_local_sz[1], fixed_local_sz[2]},
                                    .part_group_off = {global_dim_off[0], global_dim_off[1], global_dim_off[2]},
                                    .part_global_sz = {global_wk_sz_use[0], global_wk_sz_use[1], global_wk_sz_use[2]},
                                    .part_local_sz = {local_wk_sz_use[0], local_wk_sz_use[1], local_wk_sz_use[2]}};
          e->exec_data.type = EnqueueNDRangeKernel;
          e->exec_data.queue = command_queue;
          e->exec_data.gpgpu = cl_ndrange_new(command_queue, kernel, &range, &err);
          if (err != CL_SUCCESS) {
            break;
          }
          count--;

          /* We will flush the ndrange if no event depend. Else we will add it to queue list.
             The finish or Complete status will always be done in queue list. */
          event_status = cl_event_is_ready(e);
          if (event_status < CL_COMPLETE) { // Error happend, cancel.
            err = CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST;
            break;
          }

          err = cl_event_exec(e, ((allow_immediate_submit && event_status == CL_COMPLETE) ? CL_SUBMITTED : CL_QUEUED),
                              CL_FALSE);
          if (err != CL_SUCCESS) {
            break;
          }

          cl_command_queue_enqueue_event(command_queue, e);

          if (count > 0) { /* not the last part */
            if (chain)
              wait_list[wait_num++] = e; /* released below */
            else
              cl_event_delete(e);
            e = NULL;
          }
        }
        if (err != CL_SUCCESS) {
          break;
        }
      }
      if (err != CL_SUCCESS) {
        break;
      }
    }
    for (i = num_events_in_wait_list; chain && i < wait_num; i++) cl_event_delete(wait_list[i]);
  } while (0);

  free(wait_list);

  if (err == CL_SUCCESS && event) {
    *event = e;
  } else {
    cl_event_delete(e);
  }

  return err;
}

cl_int clEnqueueTask(cl_command_queue command_queue, cl_kernel kernel, cl_uint num_events_in_wait_list,
                     const cl_event *event_wait_list, cl_event *event) {
  const size_t global_size[3] = {1, 0, 0};
  const size_t local_size[3] = {1, 0, 0};

  return clEnqueueNDRangeKernel(command_queue, kernel, 1, NULL, global_size, local_size, num_events_in_wait_list,
                                event_wait_list, event);
}

cl_int clEnqueueNativeKernel(cl_command_queue command_queue, void (*user_func)(void *), void *args, size_t cb_args,
                             cl_uint num_mem_objects, const cl_mem *mem_list, const void **args_mem_loc,
                             cl_uint num_events_in_wait_list, const cl_event *event_wait_list, cl_event *event) {
  cl_int err = CL_SUCCESS;
  void *new_args = NULL;
  void **new_args_mem_loc = NULL;
  cl_mem *new_mem_list = NULL;
  cl_int i;
  cl_int e_status;
  cl_event e = NULL;
  enqueue_data *data = NULL;

  do {
    if (user_func == NULL || (args == NULL && cb_args > 0) || (args == NULL && num_mem_objects > 0) ||
        (args != NULL && cb_args == 0) || (num_mem_objects > 0 && (mem_list == NULL || args_mem_loc == NULL)) ||
        (num_mem_objects == 0 && (mem_list != NULL || args_mem_loc != NULL))) {
      err = CL_INVALID_VALUE;
      break;
    }

    //Per spec, need copy args
    if (cb_args) {
      new_args = malloc(cb_args);
      if (num_mem_objects) {
        new_args_mem_loc = malloc(sizeof(void *) * num_mem_objects);
        new_mem_list = malloc(sizeof(cl_mem) * num_mem_objects);
        memcpy(new_mem_list, mem_list, sizeof(cl_mem) * num_mem_objects);
      }

      if (new_args == NULL || new_args_mem_loc == NULL) {
        err = CL_OUT_OF_HOST_MEMORY;
        break;
      }
      memcpy(new_args, args, cb_args);

      for (i = 0; i < num_mem_objects; ++i) {
        if (!CL_OBJECT_IS_MEM(mem_list[i])) {
          err = CL_INVALID_MEM_OBJECT;
          break;
        }

        new_args_mem_loc[i] = new_args + (args_mem_loc[i] - args); //change to new args
      }
    }

    err = cl_event_check_waitlist(num_events_in_wait_list, event_wait_list, event, command_queue->ctx);
    if (err != CL_SUCCESS) {
      break;
    }

    e = cl_event_create(command_queue->ctx, command_queue, num_events_in_wait_list, event_wait_list,
                        CL_COMMAND_NATIVE_KERNEL, &err);
    if (err != CL_SUCCESS) {
      break;
    }

    e_status = cl_event_is_ready(e);
    if (e_status < CL_COMPLETE) {
      err = CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST;
      break;
    }

    data = &e->exec_data;
    data->type = EnqueueNativeKernel;
    data->mem_list = new_mem_list;
    data->ptr = new_args;
    data->size = cb_args;
    data->offset = (size_t)num_mem_objects;
    data->const_ptr = new_args_mem_loc;
    data->user_func = user_func;
    new_args = NULL;
    new_mem_list = NULL;
    new_args_mem_loc = NULL; // Event delete will free them.

    err = cl_event_exec(e, (e_status == CL_COMPLETE ? CL_COMPLETE : CL_QUEUED), CL_FALSE);
    if (err != CL_SUCCESS) {
      break;
    }

    if (e_status != CL_COMPLETE) cl_command_queue_enqueue_event(command_queue, e);
  } while (0);

  if (err != CL_SUCCESS) {
    free(new_args);
    free(new_mem_list);
    free(new_args_mem_loc);
  }

  if (err == CL_SUCCESS && event) {
    *event = e;
  } else {
    cl_event_delete(e);
  }

  return err;
}
