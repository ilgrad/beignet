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
#ifndef __CL_ENQUEUE_H__
#define __CL_ENQUEUE_H__

#include "cl_driver.h"
#include "cl_kernel.h"
#include "cl_ndrange.h"
#include "CL/cl.h"

typedef enum {
  EnqueueReturnSuccesss = 0, /* For some case, we have nothing to do, just return SUCCESS. */
  EnqueueReadBuffer,
  EnqueueReadBufferRect,
  EnqueueWriteBuffer,
  EnqueueWriteBufferRect,
  EnqueueCopyBuffer,
  EnqueueCopyBufferRect,
  EnqueueReadImage,
  EnqueueWriteImage,
  EnqueueCopyImage,
  EnqueueCopyImageToBuffer,
  EnqueueCopyBufferToImage,
  EnqueueMapBuffer,
  EnqueueMapImage,
  EnqueueUnmapMemObject,
  EnqueueNDRangeKernel,
  EnqueueNativeKernel,
  EnqueueMarker,
  EnqueueBarrier,
  EnqueueFillBuffer,
  EnqueueFillImage,
  EnqueueMigrateMemObj
} enqueue_type;

typedef struct _enqueue_data {
  enqueue_type type;         /* Command type */
  cl_mem mem_obj;            /* Enqueue's cl_mem */
  cl_command_queue queue;    /* Command queue */
  size_t offset;             /* Mem object's offset */
  size_t size;               /* Size */
  size_t origin[3];          /* Origin */
  size_t host_origin[3];     /* Origin */
  size_t region[3];          /* Region */
  size_t row_pitch;          /* Row pitch */
  size_t slice_pitch;        /* Slice pitch */
  size_t host_row_pitch;     /* Host row pitch, used in read/write buffer rect */
  size_t host_slice_pitch;   /* Host slice pitch, used in read/write buffer rect */
  void *ptr;                 /* Memory of the program */
  cl_mem *mem_list;          /* More objects that the command uses, size of them */
  void ***mem_loc;           /* Where their addresses belong in the arguments at ptr */
  cl_bool direct_map;        /* The program gets the address of the image itself */
  cl_bool discard;           /* The program does not need the old pixels */
  cl_bool write_map;         /* The program may change the mapped memory */
  void (*user_func)(void *); /* pointer to a host-callable user function */
  /* A kernel, in one or several launches */
  cl_gpgpu gpgpu;    /* the last launch that is prepared */
  size_t threads;    /* of it */
  cl_gpgpu previous; /* the launch before it */
  size_t previous_threads;
  cl_kernel kernel;   /* a copy for the launches that are not prepared yet */
  cl_ndrange range;   /* what the last launch runs and where the next one begins */
  double all_threads; /* of all launches */
  cl_speed *speed;    /* of this kernel, learned from its earlier launches */
  cl_speed *usual;    /* of all kernels with its code */
  bool is_large;      /* the time of the finished launches decides about the size of the next one */
  size_t max_threads; /* this size */
  double launch_ns;   /* how long a launch may take */
  bool is_measured;   /* the last launch tells the time */
  uint64_t start;     /* of the first launch that has finished, in nanoseconds */
} enqueue_data;

/* Do real enqueue commands */
extern cl_int cl_enqueue_handle(enqueue_data *data, cl_int status);
/* The command does not need its memory objects and its GPU commands any more */
extern void cl_enqueue_release_mem(enqueue_data *data);
extern void cl_enqueue_delete(enqueue_data *data);
/* Keep the object until the command is done, the program may release it before */
extern void cl_enqueue_set_mem(enqueue_data *data, enqueue_type type, cl_mem mem);
/* Prepare the launch of a kernel. It keeps the arguments as well. "range" only needs its first members */
extern cl_int cl_enqueue_set_kernel(enqueue_data *data, cl_command_queue queue, cl_kernel kernel,
                                    const cl_ndrange *range);

/* Check the wait list and make the event of a command. A blocking one also waits here for the commands before it */
extern cl_int cl_enqueue_new_event(cl_command_queue queue, cl_command_type type, bool blocking, cl_uint num_events,
                                   const cl_event *wait_list, cl_event *event, cl_event *e);
/* Leave the command to the thread of the queue. This and the next two give the event to the program or delete it */
extern cl_int cl_enqueue_later(cl_event e, bool blocking, cl_event *event);
/* The processor does the work, here and now if nothing is before it */
extern cl_int cl_enqueue_on_host(cl_event e, bool blocking, cl_event *event);
/* The GPU does the work. "err" is the result of its preparation */
extern cl_int cl_enqueue_on_gpu(cl_event e, cl_int err, cl_event *event);

#endif /* __CL_ENQUEUE_H__ */
