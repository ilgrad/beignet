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

#include "gbe.h"
#include "cl_command_queue.h"
#include "cl_context.h"
#include "cl_program.h"
#include "cl_kernel.h"
#include "cl_device_id.h"
#include "cl_mem.h"
#include "cl_utils.h"
#include "cl_driver.h"
#include "cl_khr_icd.h"
#include "cl_event.h"

#include <stdlib.h>
#include <assert.h>
#include <stdio.h>
#include <string.h>

static cl_command_queue cl_command_queue_new(cl_context ctx) {
  cl_command_queue queue = NULL;

  assert(ctx);
  queue = calloc(1, sizeof(_cl_command_queue));
  if (queue == NULL) return NULL;

  CL_OBJECT_INIT_BASE(queue, CL_OBJECT_COMMAND_QUEUE_MAGIC);
  if (cl_command_queue_init_enqueue(queue) != CL_SUCCESS) {
    free(queue);
    return NULL;
  }

  cl_context_add_queue(ctx, queue);
  return queue;
}

cl_command_queue cl_create_command_queue(cl_context ctx, cl_command_queue_properties properties, cl_int *errcode_ret) {
  cl_command_queue queue = cl_command_queue_new(ctx);
  *errcode_ret = queue ? CL_SUCCESS : CL_OUT_OF_HOST_MEMORY;
  if (queue) queue->props = properties;
  return queue;
}

void cl_command_queue_delete(cl_command_queue queue) {
  assert(queue);
  if (CL_OBJECT_DEC_REF(queue) > 1) return;

  /* Before we destroy the queue, we should make sure all
     the commands in the queue are finished. */
  cl_command_queue_wait_finish(queue);
  cl_context_remove_queue(queue->ctx, queue);

  cl_command_queue_destroy_enqueue(queue);

  free(queue->barrier_events);
  free(queue->properties.list);
  CL_OBJECT_DESTROY_BASE(queue);
  free(queue);
}

void cl_command_queue_add_ref(cl_command_queue queue) { CL_OBJECT_INC_REF(queue); }

void cl_command_queue_insert_barrier_event(cl_command_queue queue, cl_event event) {
  cl_int i = 0;

  cl_event_add_ref(event);

  assert(queue != NULL);
  CL_OBJECT_LOCK(queue);

  if (queue->barrier_events == NULL) {
    queue->barrier_events_size = 4;
    queue->barrier_events = calloc(queue->barrier_events_size, sizeof(cl_event));
    assert(queue->barrier_events);
  }

  for (i = 0; i < queue->barrier_events_num; i++) {
    assert(queue->barrier_events[i] != event);
  }

  if (queue->barrier_events_num < queue->barrier_events_size) {
    queue->barrier_events[queue->barrier_events_num++] = event;
    CL_OBJECT_UNLOCK(queue);
    return;
  }

  /* Array is full, double expand. */
  queue->barrier_events_size *= 2;
  queue->barrier_events = realloc(queue->barrier_events, queue->barrier_events_size * sizeof(cl_event));
  assert(queue->barrier_events);

  queue->barrier_events[queue->barrier_events_num++] = event;
  CL_OBJECT_UNLOCK(queue);
  return;
}

void cl_command_queue_remove_barrier_event(cl_command_queue queue, cl_event event) {
  cl_int i = 0;
  assert(queue != NULL);

  CL_OBJECT_LOCK(queue);

  assert(queue->barrier_events_num > 0);
  assert(queue->barrier_events);

  for (i = 0; i < queue->barrier_events_num; i++) {
    if (queue->barrier_events[i] == event) break;
  }
  assert(i < queue->barrier_events_num); // Must find it.

  if (i == queue->barrier_events_num - 1) { // The last one.
    queue->barrier_events[i] = NULL;
  } else {
    for (; i < queue->barrier_events_num - 1; i++) { // Move forward.
      queue->barrier_events[i] = queue->barrier_events[i + 1];
    }
  }
  queue->barrier_events_num -= 1;
  CL_OBJECT_UNLOCK(queue);

  cl_event_delete(event);
}
