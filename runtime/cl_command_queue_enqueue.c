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
 * Author: He Junyan <junyan.he@intel.com>
 */

#include "cl_context.h"
#include "cl_command_queue.h"
#include "cl_event.h"
#include <stdlib.h>
#include <stdio.h>
#include <assert.h>

/* From this status on a later command of an ordered queue may go to the GPU. The GPU keeps the order, but what the
 * processor does, such as writing a buffer, has to be done */
static cl_int get_submitted_status(cl_event e) {
  const bool is_on_gpu = e->exec_data.queue != NULL;
  return is_on_gpu || (e->queue->props & CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE) ? CL_SUBMITTED : CL_COMPLETE;
}

static bool is_submitted(cl_event e) { return cl_event_get_status(e) <= get_submitted_status(e); }

/* In order: submit, and only then let later commands bypass the worker */
static void submit_in_order(cl_command_queue queue, cl_event e) {
  if (is_submitted(e)) return;
  cl_event_exec(e, get_submitted_status(e), CL_FALSE);
  CL_OBJECT_LOCK(queue);
  assert(queue->worker.unsubmitted > 0);
  queue->worker.unsubmitted--;
  CL_OBJECT_UNLOCK(queue);
}

static void *worker_thread_function(void *Arg) {
  cl_command_queue_enqueue_worker worker = (cl_command_queue_enqueue_worker)Arg;
  cl_command_queue queue = worker->queue;
  cl_event e;
  cl_uint cookie = -1;
  list_node *pos;
  list_node *n;
  list_head ready_list;
  cl_int exec_status;

  CL_OBJECT_LOCK(queue);

  while (1) {
    /* Must have locked here. */

    if (worker->quit == CL_TRUE) {
      CL_OBJECT_UNLOCK(queue);
      return NULL;
    }

    if (list_empty(&worker->enqueued_events)) {
      CL_OBJECT_WAIT_ON_COND(queue);
      continue;
    }

    /* The cookie will change when event status change or something happend to
       this command queue. If we already checked the event list and do not find
       anything to exec, we need to wait the cookie update, to avoid loop for ever. */
    if (cookie == worker->cookie) {
      CL_OBJECT_WAIT_ON_COND(queue);
      continue;
    }

    /* Here we hold lock to check event status, to avoid missing the status notify*/
    list_init(&ready_list);
    list_for_each_safe (pos, n, &worker->enqueued_events) {
      e = list_entry(pos, _cl_event, enqueue_node);
      if (cl_event_is_ready(e) <= CL_COMPLETE) {
        list_node_del(&e->enqueue_node);
        list_add_tail(&ready_list, &e->enqueue_node);
        if (!is_submitted(e)) worker->unsubmitted++;
      } else if (!(queue->props & CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE)) {
        break; /* in in-order mode, can't skip over non-ready events */
      }
    }

    if (list_empty(&ready_list)) { /* Nothing to do, just wait. */
      cookie = worker->cookie;
      continue;
    }

    /* Notify waiters, we change the event list. */
    CL_OBJECT_NOTIFY_COND(queue);

    worker->in_exec_status = CL_QUEUED;
    CL_OBJECT_UNLOCK(queue);

    /* Do the really job without lock.*/
    if (queue->props &
        CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE) { /* in in-order mode, need to get each all the way to CL_COMPLETE before starting the next one */
      exec_status = CL_SUBMITTED;
      list_for_each_safe (pos, n, &ready_list) {
        e = list_entry(pos, _cl_event, enqueue_node);
        /* This would wait for most of its launches, and the events before it could not become complete */
        if (!e->exec_data.is_large) cl_event_exec(e, exec_status, CL_FALSE);
      }

      /* Notify all waiting for flush. */
      CL_OBJECT_LOCK(queue);
      worker->in_exec_status = CL_SUBMITTED;
      CL_OBJECT_NOTIFY_COND(queue);
      CL_OBJECT_UNLOCK(queue);
    }

    list_for_each_safe (pos, n, &ready_list) {
      e = list_entry(pos, _cl_event, enqueue_node);
      if (!(queue->props & CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE)) {
        submit_in_order(queue, e);
        /* The GPU keeps the order of launches, so give it the next one before this one ends: no pause between them */
        if (n != &ready_list.head_node) {
          cl_event next = list_entry(n, _cl_event, enqueue_node);
          if (e->exec_data.gpgpu && next->exec_data.gpgpu && !next->exec_data.is_large) submit_in_order(queue, next);
        }
      }
      cl_event_exec(e, CL_COMPLETE, CL_FALSE);
    }

    /* Clear and delete all the events. */
    list_for_each_safe (pos, n, &ready_list) {
      e = list_entry(pos, _cl_event, enqueue_node);
      list_node_del(&e->enqueue_node);
      cl_event_delete(e);
    }

    CL_OBJECT_LOCK(queue);
    worker->in_exec_status = CL_COMPLETE;

    /* Notify finish waiters, we have done all the ready event. */
    CL_OBJECT_NOTIFY_COND(queue);
  }
}

void cl_command_queue_notify(cl_command_queue queue) {
  /* The program may have released the queue already, but its thread still waits for the last commands */
  assert(queue && (((cl_base_object)queue)->magic == CL_OBJECT_COMMAND_QUEUE_MAGIC));
  CL_OBJECT_LOCK(queue);
  queue->worker.cookie++;
  CL_OBJECT_NOTIFY_COND(queue);
  CL_OBJECT_UNLOCK(queue);
}

void cl_command_queue_enqueue_event(cl_command_queue queue, cl_event event) {
  CL_OBJECT_INC_REF(event);
  assert(CL_OBJECT_IS_COMMAND_QUEUE(queue));
  CL_OBJECT_LOCK(queue);
  assert(queue->worker.quit == CL_FALSE);
  assert(list_node_out_of_list(&event->enqueue_node));
  list_add_tail(&queue->worker.enqueued_events, &event->enqueue_node);
  queue->worker.cookie++;
  CL_OBJECT_NOTIFY_COND(queue);
  CL_OBJECT_UNLOCK(queue);
}

cl_int cl_command_queue_init_enqueue(cl_command_queue queue) {
  cl_command_queue_enqueue_worker worker = &queue->worker;
  worker->queue = queue;
  worker->quit = CL_FALSE;
  worker->in_exec_status = CL_COMPLETE;
  worker->unsubmitted = 0;
  worker->cookie = 8;
  list_init(&worker->enqueued_events);

  if (pthread_create(&worker->tid, NULL, worker_thread_function, worker)) {
    DEBUGP("Can not create worker thread for queue %p...\n", queue);
    return CL_OUT_OF_RESOURCES;
  }

  return CL_SUCCESS;
}

void cl_command_queue_destroy_enqueue(cl_command_queue queue) {
  cl_command_queue_enqueue_worker worker = &queue->worker;
  list_node *pos;
  list_node *n;
  cl_event e;

  assert(worker->queue == queue);
  assert(worker->quit == CL_FALSE);

  CL_OBJECT_LOCK(queue);
  worker->quit = 1;
  CL_OBJECT_NOTIFY_COND(queue);
  CL_OBJECT_UNLOCK(queue);

  pthread_join(worker->tid, NULL);

  /* We will wait for finish before destroy the command queue. */
  if (!list_empty(&worker->enqueued_events)) {
    DEBUGP("There are still some enqueued works in the queue %p when this"
           " queue is destroyed, this may cause very serious problems.\n",
           queue);

    list_for_each_safe (pos, n, &worker->enqueued_events) {
      e = list_entry(pos, _cl_event, enqueue_node);
      list_node_del(&e->enqueue_node);
      cl_event_set_status(e, -1); // Give waiters a chance to wakeup.
      cl_event_delete(e);
    }
  }
}

/* Note: Must call this function with queue's lock. */
cl_event *cl_command_queue_record_in_queue_events(cl_command_queue queue, cl_uint *list_num) {
  int event_num = 0;
  list_node *pos;
  cl_command_queue_enqueue_worker worker = &queue->worker;
  cl_event *enqueued_list = NULL;
  cl_uint i;
  cl_event tmp_e = NULL;

  list_for_each (pos, &worker->enqueued_events) {
    event_num++;
  }
  assert(event_num > 0);

  enqueued_list = calloc(event_num, sizeof(cl_event));
  assert(enqueued_list);

  i = 0;
  list_for_each (pos, &worker->enqueued_events) {
    tmp_e = list_entry(pos, _cl_event, enqueue_node);
    cl_event_add_ref(tmp_e); // Add ref temp avoid delete.
    enqueued_list[i] = tmp_e;
    i++;
  }
  assert(i == event_num);

  *list_num = event_num;
  return enqueued_list;
}

/* Does this event of the queue wait for something that may never happen without the
   caller, such as a user event? stuck: the earlier events of the queue that do. */
static cl_bool event_is_stuck(cl_event event, const cl_event *stuck, cl_uint stuck_num) {
  cl_bool ret = CL_FALSE;
  cl_uint i, j;

  CL_OBJECT_LOCK(event);
  for (i = 0; i < event->depend_event_num && !ret; i++) {
    cl_event d = event->depend_events[i];
    if (cl_event_get_status(d) <= CL_COMPLETE) continue;
    if (d->queue != event->queue) /* user events have no queue */
      ret = CL_TRUE;
    for (j = 0; j < stuck_num && !ret; j++) ret = stuck[j] == d;
  }
  CL_OBJECT_UNLOCK(event);
  return ret;
}

/* Wait until all commands are submitted, except those that wait for a user event or
   for another queue. The worker thread submits them later, clFlush must not block. */
cl_int cl_command_queue_wait_flush(cl_command_queue queue) {
  cl_command_queue_enqueue_worker worker = &queue->worker;
  cl_event *enqueued_list = NULL;
  cl_event *stuck = NULL;
  cl_uint enqueued_num = 0, stuck_num = 0;
  cl_uint i;

  CL_OBJECT_LOCK(queue);

  if (worker->quit) { // already destroy the queue?
    CL_OBJECT_UNLOCK(queue);
    return CL_INVALID_COMMAND_QUEUE;
  }

  if (!list_empty(&worker->enqueued_events)) {
    enqueued_list = cl_command_queue_record_in_queue_events(queue, &enqueued_num);
    assert(enqueued_num > 0);
    assert(enqueued_list);
  }

  while (worker->in_exec_status == CL_QUEUED) {
    CL_OBJECT_WAIT_ON_COND(queue);

    if (worker->quit) { // already destroy the queue?
      CL_OBJECT_UNLOCK(queue);
      return CL_INVALID_COMMAND_QUEUE;
    }
  }

  CL_OBJECT_UNLOCK(queue);

  /* Wait all event enter submitted status. */
  for (i = 0; i < enqueued_num; i++) {
    if (event_is_stuck(enqueued_list[i], stuck, stuck_num)) {
      if (!(queue->props & CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE)) break; /* all later commands wait for this one */
      if (stuck == NULL) stuck = calloc(enqueued_num, sizeof(cl_event));
      if (stuck == NULL) break;
      stuck[stuck_num++] = enqueued_list[i];
      continue;
    }
    CL_OBJECT_LOCK(enqueued_list[i]);
    while (enqueued_list[i]->status > get_submitted_status(enqueued_list[i])) {
      CL_OBJECT_WAIT_ON_COND(enqueued_list[i]);
    }
    CL_OBJECT_UNLOCK(enqueued_list[i]);
  }
  free(stuck);

  for (i = 0; i < enqueued_num; i++) {
    cl_event_delete(enqueued_list[i]);
  }
  free(enqueued_list);

  return CL_SUCCESS;
}

cl_int cl_command_queue_wait_finish(cl_command_queue queue) {
  cl_command_queue_enqueue_worker worker = &queue->worker;
  cl_event *enqueued_list = NULL;
  cl_uint enqueued_num = 0;
  cl_uint i;

  CL_OBJECT_LOCK(queue);

  if (worker->quit) { // already destroy the queue?
    CL_OBJECT_UNLOCK(queue);
    return CL_INVALID_COMMAND_QUEUE;
  }

  if (!list_empty(&worker->enqueued_events)) {
    enqueued_list = cl_command_queue_record_in_queue_events(queue, &enqueued_num);
    assert(enqueued_num > 0);
    assert(enqueued_list);
  }

  while (worker->in_exec_status > CL_COMPLETE) {
    CL_OBJECT_WAIT_ON_COND(queue);

    if (worker->quit) { // already destroy the queue?
      CL_OBJECT_UNLOCK(queue);
      return CL_INVALID_COMMAND_QUEUE;
    }
  }

  CL_OBJECT_UNLOCK(queue);

  /* Wait all event enter submitted status. */
  for (i = 0; i < enqueued_num; i++) {
    CL_OBJECT_LOCK(enqueued_list[i]);
    while (enqueued_list[i]->status > CL_COMPLETE) {
      CL_OBJECT_WAIT_ON_COND(enqueued_list[i]);
    }
    CL_OBJECT_UNLOCK(enqueued_list[i]);
  }

  for (i = 0; i < enqueued_num; i++) {
    cl_event_delete(enqueued_list[i]);
  }
  free(enqueued_list);

  return CL_SUCCESS;
}
