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
 * Author: Rong Yang <rong.r.yang@intel.com>
 */

#include "cl_kernel.h"
#include "cl_mem.h"
#include "cl_image.h"
#include "cl_enqueue.h"
#include "cl_driver.h"
#include "cl_event.h"
#include "cl_command_queue.h"
#include "cl_utils.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <assert.h>
#include <pthread.h>

/* The address of the data of a buffer, also of a part of another one */
static char *map_buffer(cl_mem mem, bool write) {
  assert(!IS_IMAGE(mem));
  char *ptr = cl_mem_map_auto(mem, write);
  return ptr ? ptr + ((struct _cl_mem_buffer *)mem)->sub_offset : NULL;
}

static cl_int cl_enqueue_transfer_buffer(enqueue_data *data, cl_int status) {
  const bool write = data->type == EnqueueWriteBuffer;

  if (status != CL_COMPLETE) return CL_SUCCESS;
  char *buffer = map_buffer(data->mem_obj, write);
  if (buffer == NULL) return CL_MAP_FAILURE;
  buffer += data->offset;
  /* With CL_MEM_USE_HOST_PTR both can be the same memory */
  if (buffer != data->ptr) memcpy(write ? buffer : data->ptr, write ? data->ptr : buffer, data->size);
  return cl_mem_unmap_auto(data->mem_obj);
}

static cl_int cl_enqueue_transfer_rect(enqueue_data *data, cl_int status) {
  const bool write = data->type == EnqueueWriteBufferRect;
  const size_t *origin = data->origin, *host_origin = data->host_origin, *region = data->region;
  size_t size = region[0], rows = region[1], slices = region[2];

  if (status != CL_COMPLETE) return CL_SUCCESS;
  char *buffer = map_buffer(data->mem_obj, write);
  if (buffer == NULL) return CL_MAP_FAILURE;
  buffer += origin[0] + data->row_pitch * origin[1] + data->slice_pitch * origin[2];
  char *host = (char *)data->ptr + host_origin[0] + data->host_row_pitch * host_origin[1] +
               data->host_slice_pitch * host_origin[2];

  if (size == data->row_pitch && size == data->host_row_pitch) { /* no gaps */
    size *= rows;
    rows = 1;
    if (size == data->slice_pitch && size == data->host_slice_pitch) {
      size *= slices;
      slices = 1;
    }
  }
  for (size_t z = 0; z < slices; z++)
    for (size_t y = 0; y < rows; y++) {
      char *in_buffer = buffer + z * data->slice_pitch + y * data->row_pitch;
      char *in_host = host + z * data->host_slice_pitch + y * data->host_row_pitch;
      memcpy(write ? in_buffer : in_host, write ? in_host : in_buffer, size);
    }
  return cl_mem_unmap_auto(data->mem_obj);
}

static cl_int cl_enqueue_transfer_image(enqueue_data *data, cl_int status) {
  cl_int err = CL_SUCCESS;
  CHECK_IMAGE(data->mem_obj, image);

  if (status == CL_COMPLETE)
    err = cl_mem_transfer_image(image, data->origin, data->region, data->ptr, data->row_pitch, data->slice_pitch,
                                data->type == EnqueueWriteImage);
error:
  return err;
}

static cl_int cl_enqueue_map_buffer(enqueue_data *data, cl_int status) {
  cl_mem mem = data->mem_obj;

  if (status != CL_COMPLETE) return CL_SUCCESS;
  const char *ptr = map_buffer(mem, data->write_map);
  if (ptr == NULL) return CL_MAP_FAILURE;
  if (mem->flags & CL_MEM_USE_HOST_PTR && !mem->is_userptr) {
    const size_t offset = data->offset + ((struct _cl_mem_buffer *)mem)->sub_offset;
    char *host = (char *)mem->host_ptr + offset;
    /* The memory of the application may be read-only, and then it has the same content */
    if (memcmp(host, ptr + data->offset, data->size) != 0) memcpy(host, ptr + data->offset, data->size);
  }
  return CL_SUCCESS;
}

static cl_int cl_enqueue_map_image(enqueue_data *data, cl_int status) {
  cl_int err = CL_SUCCESS;
  CHECK_IMAGE(data->mem_obj, image);

  if (status != CL_COMPLETE) return err;
  if (data->direct_map) {
    if (!cl_mem_map_auto(data->mem_obj, data->write_map)) err = CL_MAP_FAILURE;
  } else if (!data->discard)
    err = cl_mem_transfer_image(image, data->origin, data->region, data->ptr, data->row_pitch, data->slice_pitch,
                                CL_FALSE);
error:
  return err;
}

static cl_int cl_enqueue_unmap_mem_object(enqueue_data *data, cl_int status) {
  cl_mem mem = data->mem_obj;
  cl_mapped_ptr map;

  if (status != CL_COMPLETE) return CL_SUCCESS;
  if (!cl_mem_take_map(mem, data->ptr, &map)) return CL_INVALID_VALUE;
  if (!IS_IMAGE(mem) && mem->flags & CL_MEM_USE_HOST_PTR && !mem->is_userptr) memcpy(map.v_ptr, map.ptr, map.size);
  return cl_mem_end_map(mem, &map);
}

static cl_int cl_enqueue_native_kernel(enqueue_data *data, cl_int status) {
  cl_int err = CL_SUCCESS;
  size_t mapped = 0;

  if (status != CL_COMPLETE) return CL_SUCCESS;
  for (; mapped < data->size; mapped++) {
    void *ptr = map_buffer(data->mem_list[mapped], true);
    if (ptr == NULL) {
      err = CL_MAP_FAILURE;
      break;
    }
    *data->mem_loc[mapped] = ptr;
  }
  if (err == CL_SUCCESS) data->user_func(data->ptr);
  for (size_t i = 0; i < mapped; i++) cl_mem_unmap_auto(data->mem_list[i]);
  return err;
}

/* Nothing else can use the GPU until a launch ends, not even the desktop, and Linux resets the GPU if it lasts for
 * seconds. So a large range of an unknown kernel starts with a small launch, and then each one shows how many threads the
 * next one may have. */
#define LARGE_THREADS (1 << 15)
#define FIRST_THREADS (1 << 12)
#define PARALLEL_THREADS 128 /* about as many as the GPU runs at the same time, fewer do not end sooner */
#define SMALL_THREADS 256    /* below this a range is one launch */
#define MAX_GROWTH 32
#define LAUNCH_NS 50e6
#define SLOW_LAUNCH_NS 400e6 /* with few threads the GPU is half idle at the end of each launch */
#define KNOWN_PART 0.4       /* other data may make a known kernel slower */
#define MEASURABLE_NS 1e6    /* much more than what a launch needs without any threads */

static double launch_time(cl_gpgpu gpgpu) {
  return MAX((double)cl_gpgpu_get_timestamp(gpgpu, 1) - cl_gpgpu_get_timestamp(gpgpu, 0), 1);
}

static cl_int finish_launch(enqueue_data *data, cl_gpgpu gpgpu) {
  if (cl_gpgpu_finish(gpgpu) != 0) return CL_OUT_OF_RESOURCES;
  cl_gpgpu_print(gpgpu);
  if (data->start == 0) data->start = cl_gpgpu_get_timestamp(gpgpu, 0);
  return CL_SUCCESS;
}

static cl_int finish_previous(enqueue_data *data) {
  if (data->previous == NULL) return CL_SUCCESS;
  const cl_int err = finish_launch(data, data->previous);
  if (err != CL_SUCCESS) return err;
  if (data->is_large) {
    const double time = launch_time(data->previous);
    const double fits = data->previous_threads * data->launch_ns / time;
    /* A launch with only a few threads, such as the end of a row, tells little about a larger one */
    if (fits < data->max_threads ? time > MEASURABLE_NS : data->previous_threads >= data->max_threads / 4)
      data->max_threads = MIN(fits, data->max_threads * (double)MAX_GROWTH);
  }
  cl_gpgpu_delete(data->previous);
  data->previous = NULL;
  return CL_SUCCESS;
}

static cl_int prepare_launch(enqueue_data *data, cl_kernel kernel) {
  const cl_command_queue queue = data->queue;
  const bool with_time = data->is_measured || (queue->props & CL_QUEUE_PROFILING_ENABLE);
  cl_int err;
  data->threads = cl_ndrange_next(&data->range, kernel, data->max_threads);
  data->gpgpu = cl_ndrange_new(queue, kernel, &data->range, with_time, &err);
  return err;
}

/* Returns when the last launch is in the queue of the GPU */
static cl_int launch_all(enqueue_data *data) {
  while (1) {
    if (cl_gpgpu_flush(data->gpgpu) != 0) return CL_OUT_OF_RESOURCES;
    if (cl_ndrange_at_end(&data->range)) return CL_SUCCESS;
    cl_int err = finish_previous(data);
    if (err != CL_SUCCESS) return err;
    data->previous = data->gpgpu;
    data->previous_threads = data->threads;
    err = prepare_launch(data, data->kernel);
    if (err != CL_SUCCESS) return err;
  }
}

static cl_int cl_enqueue_ndrange(enqueue_data *data, cl_int status) {
  if (data->gpgpu == NULL) /* a copy of nothing */
    return CL_SUCCESS;
  if (status == CL_SUBMITTED) return launch_all(data);
  if (status != CL_COMPLETE) return CL_SUCCESS;
  cl_int err = finish_previous(data);
  if (err == CL_SUCCESS) err = finish_launch(data, data->gpgpu);
  if (err == CL_SUCCESS && data->is_measured)
    data->speed->thread_ns = data->usual->thread_ns =
        (cl_gpgpu_get_timestamp(data->gpgpu, 1) - data->start) / data->all_threads;
  return err;
}

void cl_enqueue_set_mem(enqueue_data *data, enqueue_type type, cl_mem mem) {
  cl_mem_add_ref(mem);
  data->type = type;
  data->mem_obj = mem;
}

cl_int cl_enqueue_set_kernel(enqueue_data *data, cl_command_queue queue, cl_kernel kernel, const cl_ndrange *range) {
  data->type = EnqueueNDRangeKernel;
  data->queue = queue;
  data->mem_list = calloc(kernel->arg_n + 1, sizeof(cl_mem));
  if (data->mem_list == NULL) return CL_OUT_OF_HOST_MEMORY;
  for (cl_uint i = 0; i < kernel->arg_n; i++) {
    const cl_mem mem = kernel->args[i].mem;
    if (mem == NULL) continue;
    if (!CL_OBJECT_IS_MEM(mem)) return CL_INVALID_KERNEL_ARGS; /* the program has released it */
    cl_mem_add_ref(mem);
    data->mem_list[data->size++] = mem;
  }
  data->range = *range;
  data->all_threads = cl_ndrange_threads(range, kernel);
  data->speed = cl_speed_add_ref(kernel->speed);
  data->usual = cl_speed_add_ref(kernel->usual);
  double known_ns = data->speed->thread_ns, first;
  if (data->all_threads > LARGE_THREADS) {
    data->is_measured = true;
    data->launch_ns = LAUNCH_NS;
    first = known_ns > 0 ? MAX(KNOWN_PART * LAUNCH_NS / known_ns, 1) : FIRST_THREADS;
    data->is_large = data->all_threads > MAX(first, LARGE_THREADS);
  } else {
    /* A few threads with long loops: each may calculate a whole column of an image */
    data->launch_ns = SLOW_LAUNCH_NS;
    if (known_ns == 0) known_ns = data->usual->thread_ns;
    first = known_ns > 0 ? MAX(KNOWN_PART * SLOW_LAUNCH_NS / known_ns, PARALLEL_THREADS) : PARALLEL_THREADS;
    data->is_large =
        data->all_threads > SMALL_THREADS && (known_ns == 0 || data->all_threads * known_ns > 2 * SLOW_LAUNCH_NS);
    data->is_measured = data->is_large || (data->all_threads > SMALL_THREADS && data->speed->thread_ns == 0);
  }
  data->max_threads = data->is_large ? (size_t)first : SIZE_MAX;
  const cl_int err = prepare_launch(data, kernel);
  if (err != CL_SUCCESS || cl_ndrange_at_end(&data->range)) return err;
  data->kernel = cl_kernel_clone(kernel); /* the program may give new arguments to its own one */
  return data->kernel ? CL_SUCCESS : CL_OUT_OF_HOST_MEMORY;
}

void cl_enqueue_release_mem(enqueue_data *data) {
  cl_gpgpu_delete(data->gpgpu);
  data->gpgpu = NULL;
  cl_gpgpu_delete(data->previous);
  data->previous = NULL;
  cl_kernel_delete(data->kernel);
  data->kernel = NULL;
  cl_speed_delete(data->speed);
  cl_speed_delete(data->usual);
  data->speed = data->usual = NULL;
  cl_mem_delete(data->mem_obj);
  data->mem_obj = NULL;
  for (size_t i = 0; data->mem_list && i < data->size; i++) cl_mem_delete(data->mem_list[i]);
  free(data->mem_list);
  data->mem_list = NULL;
}

void cl_enqueue_delete(enqueue_data *data) {
  cl_enqueue_release_mem(data);
  if (data->type == EnqueueNativeKernel) {
    free(data->ptr);
    free(data->mem_loc);
  }
}

cl_int cl_enqueue_handle(enqueue_data *data, cl_int status) {
  switch (data->type) {
  case EnqueueReturnSuccesss: return CL_SUCCESS;
  case EnqueueReadBuffer:
  case EnqueueWriteBuffer: return cl_enqueue_transfer_buffer(data, status);
  case EnqueueReadBufferRect:
  case EnqueueWriteBufferRect: return cl_enqueue_transfer_rect(data, status);
  case EnqueueReadImage:
  case EnqueueWriteImage: return cl_enqueue_transfer_image(data, status);
  case EnqueueMapBuffer: return cl_enqueue_map_buffer(data, status);
  case EnqueueMapImage: return cl_enqueue_map_image(data, status);
  case EnqueueUnmapMemObject: return cl_enqueue_unmap_mem_object(data, status);
  case EnqueueCopyBufferRect:
  case EnqueueCopyBuffer:
  case EnqueueCopyImage:
  case EnqueueCopyBufferToImage:
  case EnqueueCopyImageToBuffer:
  case EnqueueNDRangeKernel:
  case EnqueueFillBuffer:
  case EnqueueFillImage: return cl_enqueue_ndrange(data, status);
  case EnqueueNativeKernel: return cl_enqueue_native_kernel(data, status);
  default: return CL_SUCCESS;
  }
}

/* The end of every enqueue function: the program gets the event if it wants it and nothing went wrong */
static cl_int finish_enqueue(cl_event e, cl_int err, cl_event *event) {
  if (err == CL_SUCCESS && event)
    *event = e;
  else
    cl_event_delete(e);
  return err;
}

cl_int cl_enqueue_new_event(cl_command_queue queue, cl_command_type type, bool blocking, cl_uint num_events,
                            const cl_event *wait_list, cl_event *event, cl_event *e) {
  cl_int err = cl_event_check_waitlist(num_events, wait_list, event, queue->ctx);

  if (err != CL_SUCCESS) return err;
  *e = cl_event_create(queue->ctx, queue, num_events, wait_list, type, &err);
  if (err != CL_SUCCESS) return err;
  if (blocking) {
    err = cl_event_wait_for_event_ready(*e);
    if (err == CL_SUCCESS) err = cl_command_queue_wait_flush(queue);
  }
  if (err == CL_SUCCESS && cl_event_is_ready(*e) < CL_COMPLETE) err = CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST;
  if (err != CL_SUCCESS) {
    cl_event_delete(*e);
    *e = NULL;
  }
  return err;
}

static bool can_run_now(cl_event e) {
  return cl_command_queue_allow_bypass_submit(e->queue) && cl_event_is_ready(e) == CL_COMPLETE;
}

cl_int cl_enqueue_later(cl_event e, bool blocking, cl_event *event) {
  cl_int err = cl_event_exec(e, CL_QUEUED, CL_FALSE);
  if (err == CL_SUCCESS) {
    cl_command_queue_enqueue_event(e->queue, e);
    if (blocking) err = cl_event_wait_for_events_list(1, &e);
  }
  return finish_enqueue(e, err, event);
}

cl_int cl_enqueue_on_host(cl_event e, bool blocking, cl_event *event) {
  if (can_run_now(e)) return finish_enqueue(e, cl_event_exec(e, CL_COMPLETE, CL_FALSE), event);
  return cl_enqueue_later(e, blocking, event);
}

cl_int cl_enqueue_on_gpu(cl_event e, cl_int err, cl_event *event) {
  /* The program does not wait for the launches of a large range, the thread of the queue does */
  const bool now = err == CL_SUCCESS && !e->exec_data.is_large && can_run_now(e);
  if (err == CL_SUCCESS) err = cl_event_exec(e, now ? CL_SUBMITTED : CL_QUEUED, CL_FALSE);
  /* The thread of the queue waits for the end */
  if (err == CL_SUCCESS) cl_command_queue_enqueue_event(e->queue, e);
  return finish_enqueue(e, err, event);
}
