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
#include "cl_mem.h"
#include "cl_enqueue.h"
#include "cl_command_queue.h"
#include "cl_event.h"
#include "CL/cl.h"
#include <stdckdint.h>
#include <string.h>

cl_int clSetMemObjectDestructorCallback(cl_mem memobj, void(CL_CALLBACK *pfn_notify)(cl_mem, void *), void *user_data) {
  if (!CL_OBJECT_IS_MEM(memobj)) return CL_INVALID_MEM_OBJECT;

  if (pfn_notify == NULL) return CL_INVALID_VALUE;

  return cl_mem_set_destructor_callback(memobj, pfn_notify, user_data);
}

cl_int clGetMemObjectInfo(cl_mem memobj, cl_mem_info param_name, size_t param_value_size, void *param_value,
                          size_t *param_value_size_ret) {
  const cl_bool no_svm = CL_FALSE;
  const void *src_ptr = NULL;
  size_t src_size = 0;
  cl_mem_object_type type;
  size_t ptr, offset;
  cl_int ref;
  cl_mem parent;

  if (!CL_OBJECT_IS_MEM(memobj)) {
    return CL_INVALID_MEM_OBJECT;
  }

  switch (param_name) {
  case CL_MEM_TYPE: {
    type = cl_get_mem_object_type(memobj);
    src_ptr = &type;
    src_size = sizeof(cl_mem_object_type);
    break;
  }
  case CL_MEM_FLAGS:
    src_ptr = &memobj->flags;
    src_size = sizeof(cl_mem_flags);
    break;
  case CL_MEM_SIZE:
    src_ptr = &memobj->size;
    src_size = sizeof(size_t);
    break;
  case CL_MEM_HOST_PTR: {
    /* Without the flag host_ptr is memory of the driver, not of the user */
    ptr = 0;
    if (memobj->flags & CL_MEM_USE_HOST_PTR) {
      ptr = (size_t)memobj->host_ptr;
      if (memobj->type != CL_MEM_IMAGE_TYPE) ptr += ((struct _cl_mem_buffer *)memobj)->sub_offset;
    }
    src_ptr = &ptr;
    src_size = sizeof(size_t);
    break;
  }
  case CL_MEM_MAP_COUNT:
    src_ptr = &memobj->map_ref;
    src_size = sizeof(cl_uint);
    break;
  case CL_MEM_REFERENCE_COUNT: {
    ref = CL_OBJECT_GET_REF(memobj) - __atomic_load_n(&memobj->kernel_refs, __ATOMIC_SEQ_CST);
    src_ptr = &ref;
    src_size = sizeof(cl_int);
    break;
  }
  case CL_MEM_CONTEXT:
    src_ptr = &memobj->ctx;
    src_size = sizeof(cl_context);
    break;
  case CL_MEM_ASSOCIATED_MEMOBJECT: {
    parent = NULL;
    if (memobj->type == CL_MEM_SUBBUFFER_TYPE) {
      struct _cl_mem_buffer *buf = (struct _cl_mem_buffer *)memobj;
      parent = (cl_mem)(buf->parent);
    } else if (memobj->type == CL_MEM_IMAGE_TYPE) {
      parent = memobj;
    } else if (memobj->type == CL_MEM_BUFFER1D_IMAGE_TYPE) {
      struct _cl_mem_buffer1d_image *image_buffer = (struct _cl_mem_buffer1d_image *)memobj;
      parent = image_buffer->descbuffer;
    } else
      parent = NULL;
    src_ptr = &parent;
    src_size = sizeof(cl_mem);
    break;
  }
  case CL_MEM_OFFSET: {
    offset = 0;
    if (memobj->type == CL_MEM_SUBBUFFER_TYPE) {
      struct _cl_mem_buffer *buf = (struct _cl_mem_buffer *)memobj;
      offset = buf->sub_offset;
    }
    src_ptr = &offset;
    src_size = sizeof(size_t);
    break;
  }
  case CL_MEM_USES_SVM_POINTER:
    src_ptr = &no_svm;
    src_size = sizeof(no_svm);
    break;
  case CL_MEM_PROPERTIES:
    src_ptr = memobj->properties.list;
    src_size = memobj->properties.size;
    break;
  default: return CL_INVALID_VALUE;
  }

  return cl_get_info_helper(src_ptr, src_size, param_value, param_value_size, param_value_size_ret);
}

cl_int clGetImageInfo(cl_mem memobj, cl_image_info param_name, size_t param_value_size, void *param_value,
                      size_t *param_value_size_ret) {
  const void *src_ptr = NULL;
  size_t src_size = 0;
  struct _cl_mem_image *image;
  size_t height, depth, array_sz;
  cl_uint value;

  if (!CL_OBJECT_IS_MEM(memobj)) {
    return CL_INVALID_MEM_OBJECT;
  }
  image = cl_mem_image(memobj);

  switch (param_name) {
  case CL_IMAGE_FORMAT:
    src_ptr = &image->fmt;
    src_size = sizeof(cl_image_format);
    break;
  case CL_IMAGE_ELEMENT_SIZE:
    src_ptr = &image->bpp;
    src_size = sizeof(size_t);
    break;
  case CL_IMAGE_ROW_PITCH:
    src_ptr = &image->host_row_pitch;
    src_size = sizeof(size_t);
    break;
  case CL_IMAGE_SLICE_PITCH:
    src_ptr = &image->host_slice_pitch;
    src_size = sizeof(size_t);
    break;
  case CL_IMAGE_WIDTH:
    if (memobj->type == CL_MEM_BUFFER1D_IMAGE_TYPE) {
      struct _cl_mem_buffer1d_image *buffer1d_image = (struct _cl_mem_buffer1d_image *)image;
      src_ptr = &buffer1d_image->size;
    } else {
      src_ptr = &image->w;
    }
    src_size = sizeof(size_t);
    break;
  case CL_IMAGE_HEIGHT: {
    height = 0;
    if (memobj->type != CL_MEM_BUFFER1D_IMAGE_TYPE) {
      height = IS_1D_IMAGE(image) ? 0 : image->h;
    }
    src_ptr = &height;
    src_size = sizeof(size_t);
    break;
  }
  case CL_IMAGE_DEPTH: {
    depth = 0;
    depth = IS_3D_IMAGE(image) ? image->depth : 0;
    src_ptr = &depth;
    src_size = sizeof(size_t);
    break;
  }
  case CL_IMAGE_ARRAY_SIZE: {
    array_sz = 0;
    array_sz = IS_IMAGE_ARRAY(image) ? image->depth : 0;
    src_ptr = &array_sz;
    src_size = sizeof(size_t);
    break;
  }
  case CL_IMAGE_BUFFER:
    src_ptr = &image->buffer_1d;
    src_size = sizeof(cl_mem);
    break;
  case CL_IMAGE_NUM_MIP_LEVELS:
  case CL_IMAGE_NUM_SAMPLES: {
    value = 0;
    src_ptr = &value;
    src_size = sizeof(cl_uint);
    break;
  }
  default: return CL_INVALID_VALUE;
  }

  return cl_get_info_helper(src_ptr, src_size, param_value, param_value_size, param_value_size_ret);
}

cl_int clGetPipeInfo(cl_mem pipe, cl_pipe_info param_name, size_t param_value_size, void *param_value,
                     size_t *param_value_size_ret) {
  if (!CL_OBJECT_IS_MEM(pipe) || pipe->type != CL_MEM_PIPE_TYPE) return CL_INVALID_MEM_OBJECT;
  const struct _cl_mem_pipe *info = (const struct _cl_mem_pipe *)pipe;
  const void *value = info;
  size_t size = sizeof(cl_uint);

  switch (param_name) {
  case CL_PIPE_PACKET_SIZE: value = &info->packet_size; break;
  case CL_PIPE_MAX_PACKETS: value = &info->max_packets; break;
  case CL_PIPE_PROPERTIES: size = 0; break; /* there are none */
  default: return CL_INVALID_VALUE;
  }
  return cl_get_info_helper(value, size, param_value, param_value_size, param_value_size_ret);
}

/************************************ Checks *********************************************/
static cl_int check_mem(cl_command_queue queue, cl_mem mem, bool is_image) {
  if (!CL_OBJECT_IS_COMMAND_QUEUE(queue)) return CL_INVALID_COMMAND_QUEUE;
  if (is_image ? !CL_OBJECT_IS_IMAGE(mem) : !CL_OBJECT_IS_BUFFER(mem)) return CL_INVALID_MEM_OBJECT;
  return queue->ctx == mem->ctx ? CL_SUCCESS : CL_INVALID_CONTEXT;
}

static cl_int check_host_access(cl_mem mem, bool read, bool write) {
  if ((read && mem->flags & (CL_MEM_HOST_WRITE_ONLY | CL_MEM_HOST_NO_ACCESS)) ||
      (write && mem->flags & (CL_MEM_HOST_READ_ONLY | CL_MEM_HOST_NO_ACCESS)))
    return CL_INVALID_OPERATION;
  return CL_SUCCESS;
}

static cl_int check_map(cl_mem mem, cl_map_flags flags) {
  if (flags & ~(cl_map_flags)(CL_MAP_READ | CL_MAP_WRITE | CL_MAP_WRITE_INVALIDATE_REGION) ||
      (flags & CL_MAP_WRITE_INVALIDATE_REGION && flags & (CL_MAP_READ | CL_MAP_WRITE)))
    return CL_INVALID_VALUE;
  return check_host_access(mem, flags & CL_MAP_READ, flags & (CL_MAP_WRITE | CL_MAP_WRITE_INVALIDATE_REGION));
}

static bool is_inside(size_t offset, size_t size, size_t limit) { return offset <= limit && size <= limit - offset; }

/* Set the pitches that are not given and look if the region ends before the limit */
static cl_int check_rect(const size_t *origin, const size_t *region, size_t *row_pitch, size_t *slice_pitch,
                         size_t limit) {
  size_t rows, slices, end;

  if (!origin || !region || region[0] == 0 || region[1] == 0 || region[2] == 0) return CL_INVALID_VALUE;
  if (*row_pitch == 0) *row_pitch = region[0];
  if (*row_pitch < region[0] || ckd_mul(&rows, region[1], *row_pitch)) return CL_INVALID_VALUE;
  if (*slice_pitch == 0) *slice_pitch = rows;
  if (*slice_pitch < rows || *slice_pitch % *row_pitch != 0) return CL_INVALID_VALUE;
  if (ckd_add(&slices, origin[2], region[2] - 1) || ckd_mul(&slices, slices, *slice_pitch) ||
      ckd_add(&rows, origin[1], region[1] - 1) || ckd_mul(&rows, rows, *row_pitch) || ckd_add(&end, slices, rows) ||
      ckd_add(&end, end, origin[0]) || ckd_add(&end, end, region[0]) || end > limit)
    return CL_INVALID_VALUE;
  return CL_SUCCESS;
}

/* The slices of an 1D array are its second coordinate for the user and the third one for the driver */
static void get_image_coord(const struct _cl_mem_image *image, const size_t *from, size_t second, size_t *to) {
  const bool is_1d_array = image->image_type == CL_MEM_OBJECT_IMAGE1D_ARRAY;
  to[0] = from[0];
  to[1] = is_1d_array ? second : from[1];
  to[2] = is_1d_array ? from[1] : from[2];
}

static cl_int check_image_part(cl_mem mem, const size_t *user_origin, const size_t *user_region, size_t *origin,
                               size_t *region) {
  const struct _cl_mem_image *image = cl_mem_image(mem);
  const bool from_buffer = image->image_type == CL_MEM_OBJECT_IMAGE1D_BUFFER; /* h is the number of its parts */
  const size_t w = from_buffer ? ((const struct _cl_mem_buffer1d_image *)image)->size : image->w;

  if (user_origin == NULL || user_region == NULL) return CL_INVALID_VALUE;
  get_image_coord(image, user_origin, 0, origin);
  get_image_coord(image, user_region, 1, region);
  if (region[0] == 0 || region[1] == 0 || region[2] == 0 || !is_inside(origin[0], region[0], w) ||
      !is_inside(origin[1], region[1], from_buffer ? 1 : image->h) || !is_inside(origin[2], region[2], image->depth))
    return CL_INVALID_VALUE;
  return CL_SUCCESS;
}

/************************************ Buffers *********************************************/
/* The program did not get the address of a mapping that failed */
static void forget_map(cl_mem mem, const void *ptr) {
  cl_mapped_ptr map;
  if (cl_mem_take_map(mem, ptr, &map)) free(map.copy);
}

void *clEnqueueMapBuffer(cl_command_queue command_queue, cl_mem buffer, cl_bool blocking_map, cl_map_flags map_flags,
                         size_t offset, size_t size, cl_uint num_events_in_wait_list, const cl_event *event_wait_list,
                         cl_event *event, cl_int *errcode_ret) {
  void *mem_ptr = NULL;
  cl_event e = NULL;
  cl_int err = check_mem(command_queue, buffer, false);

  if (err == CL_SUCCESS && (!size || !is_inside(offset, size, buffer->size))) err = CL_INVALID_VALUE;
  if (err == CL_SUCCESS) err = check_map(buffer, map_flags);
  if (err == CL_SUCCESS)
    err = cl_enqueue_new_event(command_queue, CL_COMMAND_MAP_BUFFER, blocking_map, num_events_in_wait_list,
                               event_wait_list, event, &e);
  if (err == CL_SUCCESS) {
    enqueue_data *data = &e->exec_data;
    cl_enqueue_set_mem(data, EnqueueMapBuffer, buffer);
    data->offset = offset;
    data->size = size;
    data->write_map = (map_flags & (CL_MAP_WRITE | CL_MAP_WRITE_INVALIDATE_REGION)) != 0;

    /* The program gets the address now, also if the command has to wait */
    void *ptr = cl_mem_get_address(buffer);
    err = ptr ? cl_mem_record_map_mem(buffer, ptr, &mem_ptr, offset, size) : CL_MAP_FAILURE;
    if (err != CL_SUCCESS)
      cl_event_delete(e);
    else if ((err = cl_enqueue_on_host(e, blocking_map, event)) != CL_SUCCESS)
      forget_map(buffer, mem_ptr);
  }

  if (errcode_ret) *errcode_ret = err;
  return err == CL_SUCCESS ? mem_ptr : NULL;
}

cl_int clEnqueueUnmapMemObject(cl_command_queue command_queue, cl_mem memobj, void *mapped_ptr,
                               cl_uint num_events_in_wait_list, const cl_event *event_wait_list, cl_event *event) {
  cl_event e;
  cl_int err = check_mem(command_queue, memobj, CL_OBJECT_IS_IMAGE(memobj));

  if (err == CL_SUCCESS)
    err = cl_enqueue_new_event(command_queue, CL_COMMAND_UNMAP_MEM_OBJECT, CL_FALSE, num_events_in_wait_list,
                               event_wait_list, event, &e);
  if (err != CL_SUCCESS) return err;

  cl_enqueue_set_mem(&e->exec_data, EnqueueUnmapMemObject, memobj);
  e->exec_data.ptr = mapped_ptr;
  return cl_enqueue_on_host(e, CL_FALSE, event);
}

static cl_int enqueue_transfer_buffer(cl_command_queue queue, cl_mem buffer, bool write, cl_bool blocking,
                                      size_t offset, size_t size, void *ptr, cl_uint num_events,
                                      const cl_event *wait_list, cl_event *event) {
  cl_event e;
  cl_int err = check_mem(queue, buffer, false);

  if (err == CL_SUCCESS && (!ptr || !size || !is_inside(offset, size, buffer->size))) err = CL_INVALID_VALUE;
  if (err == CL_SUCCESS) err = check_host_access(buffer, !write, write);
  if (err == CL_SUCCESS)
    err = cl_enqueue_new_event(queue, write ? CL_COMMAND_WRITE_BUFFER : CL_COMMAND_READ_BUFFER, blocking, num_events,
                               wait_list, event, &e);
  if (err != CL_SUCCESS) return err;

  enqueue_data *data = &e->exec_data;
  cl_enqueue_set_mem(data, write ? EnqueueWriteBuffer : EnqueueReadBuffer, buffer);
  data->ptr = ptr;
  data->offset = offset;
  data->size = size;
  return cl_enqueue_on_host(e, blocking, event);
}

cl_int clEnqueueReadBuffer(cl_command_queue command_queue, cl_mem buffer, cl_bool blocking_read, size_t offset,
                           size_t size, void *ptr, cl_uint num_events_in_wait_list, const cl_event *event_wait_list,
                           cl_event *event) {
  return enqueue_transfer_buffer(command_queue, buffer, false, blocking_read, offset, size, ptr,
                                 num_events_in_wait_list, event_wait_list, event);
}

cl_int clEnqueueWriteBuffer(cl_command_queue command_queue, cl_mem buffer, cl_bool blocking_write, size_t offset,
                            size_t size, const void *ptr, cl_uint num_events_in_wait_list,
                            const cl_event *event_wait_list, cl_event *event) {
  return enqueue_transfer_buffer(command_queue, buffer, true, blocking_write, offset, size, (void *)ptr,
                                 num_events_in_wait_list, event_wait_list, event);
}

static cl_int enqueue_transfer_rect(cl_command_queue queue, cl_mem buffer, bool write, cl_bool blocking,
                                    const size_t *origin, const size_t *host_origin, const size_t *region,
                                    size_t row_pitch, size_t slice_pitch, size_t host_row_pitch,
                                    size_t host_slice_pitch, void *ptr, cl_uint num_events, const cl_event *wait_list,
                                    cl_event *event) {
  cl_event e;
  cl_int err = check_mem(queue, buffer, false);

  if (err == CL_SUCCESS) err = check_host_access(buffer, !write, write);
  if (err == CL_SUCCESS && !ptr) err = CL_INVALID_VALUE;
  if (err == CL_SUCCESS) err = check_rect(origin, region, &row_pitch, &slice_pitch, buffer->size);
  if (err == CL_SUCCESS) err = check_rect(host_origin, region, &host_row_pitch, &host_slice_pitch, SIZE_MAX);
  if (err == CL_SUCCESS)
    err = cl_enqueue_new_event(queue, write ? CL_COMMAND_WRITE_BUFFER_RECT : CL_COMMAND_READ_BUFFER_RECT, blocking,
                               num_events, wait_list, event, &e);
  if (err != CL_SUCCESS) return err;

  enqueue_data *data = &e->exec_data;
  cl_enqueue_set_mem(data, write ? EnqueueWriteBufferRect : EnqueueReadBufferRect, buffer);
  data->ptr = ptr;
  memcpy(data->origin, origin, sizeof(data->origin));
  memcpy(data->host_origin, host_origin, sizeof(data->host_origin));
  memcpy(data->region, region, sizeof(data->region));
  data->row_pitch = row_pitch;
  data->slice_pitch = slice_pitch;
  data->host_row_pitch = host_row_pitch;
  data->host_slice_pitch = host_slice_pitch;
  return cl_enqueue_on_host(e, blocking, event);
}

cl_int clEnqueueReadBufferRect(cl_command_queue command_queue, cl_mem buffer, cl_bool blocking_read,
                               const size_t *buffer_origin, const size_t *host_origin, const size_t *region,
                               size_t buffer_row_pitch, size_t buffer_slice_pitch, size_t host_row_pitch,
                               size_t host_slice_pitch, void *ptr, cl_uint num_events_in_wait_list,
                               const cl_event *event_wait_list, cl_event *event) {
  return enqueue_transfer_rect(command_queue, buffer, false, blocking_read, buffer_origin, host_origin, region,
                               buffer_row_pitch, buffer_slice_pitch, host_row_pitch, host_slice_pitch, ptr,
                               num_events_in_wait_list, event_wait_list, event);
}

cl_int clEnqueueWriteBufferRect(cl_command_queue command_queue, cl_mem buffer, cl_bool blocking_write,
                                const size_t *buffer_origin, const size_t *host_origin, const size_t *region,
                                size_t buffer_row_pitch, size_t buffer_slice_pitch, size_t host_row_pitch,
                                size_t host_slice_pitch, const void *ptr, cl_uint num_events_in_wait_list,
                                const cl_event *event_wait_list, cl_event *event) {
  return enqueue_transfer_rect(command_queue, buffer, true, blocking_write, buffer_origin, host_origin, region,
                               buffer_row_pitch, buffer_slice_pitch, host_row_pitch, host_slice_pitch, (void *)ptr,
                               num_events_in_wait_list, event_wait_list, event);
}

/* Where the data of a buffer or of a part of a buffer begin in the memory of the GPU */
static size_t get_start(cl_mem buffer) {
  return buffer->offset + (buffer->type == CL_MEM_SUBBUFFER_TYPE ? ((struct _cl_mem_buffer *)buffer)->sub_offset : 0);
}

cl_int clEnqueueCopyBuffer(cl_command_queue command_queue, cl_mem src_buffer, cl_mem dst_buffer, size_t src_offset,
                           size_t dst_offset, size_t cb, cl_uint num_events_in_wait_list,
                           const cl_event *event_wait_list, cl_event *event) {
  cl_event e;
  cl_int err = check_mem(command_queue, src_buffer, false);

  if (err == CL_SUCCESS) err = check_mem(command_queue, dst_buffer, false);
  if (err == CL_SUCCESS &&
      (!is_inside(src_offset, cb, src_buffer->size) || !is_inside(dst_offset, cb, dst_buffer->size)))
    err = CL_INVALID_VALUE;
  /* Also two parts of the same buffer or a part and the whole can overlap */
  if (err == CL_SUCCESS && src_buffer->bo == dst_buffer->bo) {
    const size_t src_start = get_start(src_buffer) + src_offset, dst_start = get_start(dst_buffer) + dst_offset;
    if (src_start < dst_start + cb && dst_start < src_start + cb) err = CL_MEM_COPY_OVERLAP;
  }
  if (err == CL_SUCCESS)
    err = cl_enqueue_new_event(command_queue, CL_COMMAND_COPY_BUFFER, CL_FALSE, num_events_in_wait_list,
                               event_wait_list, event, &e);
  if (err != CL_SUCCESS) return err;

  err = cl_mem_copy(command_queue, e, src_buffer, dst_buffer, src_offset, dst_offset, cb);
  return cl_enqueue_on_gpu(e, err, event);
}

/* The following code checking overlap is from Appendix of openCL spec 1.1 */
static cl_bool check_copy_overlap(const size_t src_offset[3], const size_t dst_offset[3], const size_t region[3],
                                  size_t row_pitch, size_t slice_pitch) {
  const size_t src_min[] = {src_offset[0], src_offset[1], src_offset[2]};
  const size_t src_max[] = {src_offset[0] + region[0], src_offset[1] + region[1], src_offset[2] + region[2]};
  const size_t dst_min[] = {dst_offset[0], dst_offset[1], dst_offset[2]};
  const size_t dst_max[] = {dst_offset[0] + region[0], dst_offset[1] + region[1], dst_offset[2] + region[2]};
  // Check for overlap
  cl_bool overlap = CL_TRUE;
  unsigned i;
  size_t dst_start = dst_offset[2] * slice_pitch + dst_offset[1] * row_pitch + dst_offset[0];
  size_t dst_end = dst_start + (region[2] * slice_pitch + region[1] * row_pitch + region[0]);
  size_t src_start = src_offset[2] * slice_pitch + src_offset[1] * row_pitch + src_offset[0];
  size_t src_end = src_start + (region[2] * slice_pitch + region[1] * row_pitch + region[0]);

  for (i = 0; i != 3; ++i) {
    overlap = overlap && (src_min[i] < dst_max[i]) && (src_max[i] > dst_min[i]);
  }

  if (!overlap) {
    size_t delta_src_x = (src_offset[0] + region[0] > row_pitch) ? src_offset[0] + region[0] - row_pitch : 0;
    size_t delta_dst_x = (dst_offset[0] + region[0] > row_pitch) ? dst_offset[0] + region[0] - row_pitch : 0;
    if ((delta_src_x > 0 && delta_src_x > dst_offset[0]) || (delta_dst_x > 0 && delta_dst_x > src_offset[0])) {
      if ((src_start <= dst_start && dst_start < src_end) || (dst_start <= src_start && src_start < dst_end))
        overlap = CL_TRUE;
    }
    if (region[2] > 1) {
      size_t src_height = slice_pitch / row_pitch;
      size_t dst_height = slice_pitch / row_pitch;
      size_t delta_src_y = (src_offset[1] + region[1] > src_height) ? src_offset[1] + region[1] - src_height : 0;
      size_t delta_dst_y = (dst_offset[1] + region[1] > dst_height) ? dst_offset[1] + region[1] - dst_height : 0;
      if ((delta_src_y > 0 && delta_src_y > dst_offset[1]) || (delta_dst_y > 0 && delta_dst_y > src_offset[1])) {
        if ((src_start <= dst_start && dst_start < src_end) || (dst_start <= src_start && src_start < dst_end))
          overlap = CL_TRUE;
      }
    }
  }
  return overlap;
}

cl_int clEnqueueCopyBufferRect(cl_command_queue command_queue, cl_mem src_buffer, cl_mem dst_buffer,
                               const size_t *src_origin, const size_t *dst_origin, const size_t *region,
                               size_t src_row_pitch, size_t src_slice_pitch, size_t dst_row_pitch,
                               size_t dst_slice_pitch, cl_uint num_events_in_wait_list, const cl_event *event_wait_list,
                               cl_event *event) {
  cl_event e;
  cl_int err = check_mem(command_queue, src_buffer, false);

  if (err == CL_SUCCESS) err = check_mem(command_queue, dst_buffer, false);
  if (err == CL_SUCCESS) err = check_rect(src_origin, region, &src_row_pitch, &src_slice_pitch, src_buffer->size);
  if (err == CL_SUCCESS) err = check_rect(dst_origin, region, &dst_row_pitch, &dst_slice_pitch, dst_buffer->size);
  if (err == CL_SUCCESS && src_buffer == dst_buffer) {
    if (src_row_pitch != dst_row_pitch || src_slice_pitch != dst_slice_pitch)
      err = CL_INVALID_VALUE;
    else if (check_copy_overlap(src_origin, dst_origin, region, src_row_pitch, src_slice_pitch))
      err = CL_MEM_COPY_OVERLAP;
  }
  if (err == CL_SUCCESS)
    err = cl_enqueue_new_event(command_queue, CL_COMMAND_COPY_BUFFER_RECT, CL_FALSE, num_events_in_wait_list,
                               event_wait_list, event, &e);
  if (err != CL_SUCCESS) return err;

  err = cl_mem_copy_buffer_rect(command_queue, e, src_buffer, dst_buffer, src_origin, dst_origin, region, src_row_pitch,
                                src_slice_pitch, dst_row_pitch, dst_slice_pitch);
  return cl_enqueue_on_gpu(e, err, event);
}

cl_int clEnqueueFillBuffer(cl_command_queue command_queue, cl_mem buffer, const void *pattern, size_t pattern_size,
                           size_t offset, size_t size, cl_uint num_events_in_wait_list, const cl_event *event_wait_list,
                           cl_event *event) {
  cl_event e;
  cl_int err = check_mem(command_queue, buffer, false);

  if (err == CL_SUCCESS &&
      (pattern == NULL || !is_inside(offset, size, buffer->size) || pattern_size == 0 ||
       pattern_size & (pattern_size - 1) || pattern_size > 128 || offset % pattern_size || size % pattern_size))
    err = CL_INVALID_VALUE;
  if (err == CL_SUCCESS)
    err = cl_enqueue_new_event(command_queue, CL_COMMAND_FILL_BUFFER, CL_FALSE, num_events_in_wait_list,
                               event_wait_list, event, &e);
  if (err != CL_SUCCESS) return err;

  err = cl_mem_fill(command_queue, e, pattern, pattern_size, buffer, offset, size);
  return cl_enqueue_on_gpu(e, err, event);
}

cl_int clEnqueueMigrateMemObjects(cl_command_queue command_queue, cl_uint num_mem_objects, const cl_mem *mem_objects,
                                  cl_mem_migration_flags flags, cl_uint num_events_in_wait_list,
                                  const cl_event *event_wait_list, cl_event *event) {
  cl_event e;
  cl_int err;

  if (!CL_OBJECT_IS_COMMAND_QUEUE(command_queue)) return CL_INVALID_COMMAND_QUEUE;
  if (num_mem_objects == 0 || mem_objects == NULL ||
      flags & ~(cl_mem_migration_flags)(CL_MIGRATE_MEM_OBJECT_HOST | CL_MIGRATE_MEM_OBJECT_CONTENT_UNDEFINED))
    return CL_INVALID_VALUE;
  for (cl_uint i = 0; i < num_mem_objects; i++) {
    if (!CL_OBJECT_IS_MEM(mem_objects[i])) return CL_INVALID_MEM_OBJECT;
    if (mem_objects[i]->ctx != command_queue->ctx) return CL_INVALID_CONTEXT;
  }

  /* There is only one device, so nothing moves */
  err = cl_enqueue_new_event(command_queue, CL_COMMAND_MIGRATE_MEM_OBJECTS, CL_FALSE, num_events_in_wait_list,
                             event_wait_list, event, &e);
  if (err != CL_SUCCESS) return err;
  e->exec_data.type = EnqueueMigrateMemObj;
  return cl_enqueue_on_gpu(e, CL_SUCCESS, event);
}

/************************************ Images *********************************************/
void *clEnqueueMapImage(cl_command_queue command_queue, cl_mem mem, cl_bool blocking_map, cl_map_flags map_flags,
                        const size_t *porigin, const size_t *pregion, size_t *image_row_pitch,
                        size_t *image_slice_pitch, cl_uint num_events_in_wait_list, const cl_event *event_wait_list,
                        cl_event *event, cl_int *errcode_ret) {
  cl_mapped_ptr map = {};
  cl_event e = NULL;
  cl_int err = check_mem(command_queue, mem, true);

  if (err == CL_SUCCESS) err = check_image_part(mem, porigin, pregion, map.origin, map.region);
  if (err == CL_SUCCESS && (!image_row_pitch || (cl_mem_image(mem)->slice_pitch && !image_slice_pitch)))
    err = CL_INVALID_VALUE;
  if (err == CL_SUCCESS) err = check_map(mem, map_flags);
  if (err == CL_SUCCESS)
    err = cl_enqueue_new_event(command_queue, CL_COMMAND_MAP_IMAGE, blocking_map, num_events_in_wait_list,
                               event_wait_list, event, &e);
  if (err != CL_SUCCESS) goto exit;

  /* The program gets its own memory, the image itself if that has no tiles, or a copy */
  struct _cl_mem_image *image = cl_mem_image(mem);
  map.write = (map_flags & (CL_MAP_WRITE | CL_MAP_WRITE_INVALIDATE_REGION)) != 0;
  map.transfer = mem->flags & CL_MEM_USE_HOST_PTR || image->tiling != CL_NO_TILE;
  if (mem->flags & CL_MEM_USE_HOST_PTR || !map.transfer) {
    const cl_bool host = map.transfer;
    map.ptr = host ? mem->host_ptr : cl_mem_get_address(mem);
    map.row_pitch = host ? image->host_row_pitch : image->row_pitch;
    map.slice_pitch = host ? image->host_slice_pitch : image->slice_pitch;
    if (map.ptr)
      map.ptr = (char *)map.ptr + (host ? 0 : image->offset) + image->bpp * map.origin[0] +
                map.row_pitch * map.origin[1] + map.slice_pitch * map.origin[2];
  } else {
    map.row_pitch = image->bpp * map.region[0];
    map.slice_pitch = image->slice_pitch ? map.row_pitch * map.region[1] : 0;
    map.ptr = map.copy = malloc(map.row_pitch * map.region[1] * map.region[2]);
  }

  enqueue_data *data = &e->exec_data;
  cl_enqueue_set_mem(data, EnqueueMapImage, mem);
  memcpy(data->origin, map.origin, sizeof(data->origin));
  memcpy(data->region, map.region, sizeof(data->region));
  data->ptr = map.ptr;
  data->row_pitch = map.row_pitch;
  data->slice_pitch = map.slice_pitch;
  data->direct_map = !map.transfer;
  data->write_map = map.write;
  data->discard = (map_flags & CL_MAP_WRITE_INVALIDATE_REGION) != 0;

  err = map.ptr ? cl_mem_record_map(mem, &map) : CL_MAP_FAILURE;
  if (err != CL_SUCCESS) {
    free(map.copy);
    cl_event_delete(e);
    goto exit;
  }
  err = cl_enqueue_on_host(e, blocking_map, event);
  if (err != CL_SUCCESS) forget_map(mem, map.ptr);
  *image_row_pitch = map.row_pitch;
  if (image_slice_pitch) *image_slice_pitch = map.slice_pitch;

exit:
  if (errcode_ret) *errcode_ret = err;
  return err == CL_SUCCESS ? map.ptr : NULL;
}

static cl_int enqueue_transfer_image(cl_command_queue queue, cl_mem mem, bool write, cl_bool blocking,
                                     const size_t *user_origin, const size_t *user_region, size_t row_pitch,
                                     size_t slice_pitch, void *ptr, cl_uint num_events, const cl_event *wait_list,
                                     cl_event *event) {
  size_t origin[3], region[3];
  cl_event e;
  cl_int err = check_mem(queue, mem, true);

  if (err == CL_SUCCESS) err = check_image_part(mem, user_origin, user_region, origin, region);
  if (err != CL_SUCCESS) return err;

  const struct _cl_mem_image *image = cl_mem_image(mem);
  if (!row_pitch) row_pitch = image->bpp * region[0];
  if (!slice_pitch && image->slice_pitch) slice_pitch = row_pitch * region[1];
  if (!ptr || row_pitch < image->bpp * region[0] ||
      (image->slice_pitch ? slice_pitch < row_pitch * region[1] : slice_pitch != 0))
    return CL_INVALID_VALUE;

  err = check_host_access(mem, !write, write);
  if (err == CL_SUCCESS)
    err = cl_enqueue_new_event(queue, write ? CL_COMMAND_WRITE_IMAGE : CL_COMMAND_READ_IMAGE, blocking, num_events,
                               wait_list, event, &e);
  if (err != CL_SUCCESS) return err;

  enqueue_data *data = &e->exec_data;
  cl_enqueue_set_mem(data, write ? EnqueueWriteImage : EnqueueReadImage, mem);
  data->ptr = ptr;
  memcpy(data->origin, origin, sizeof(origin));
  memcpy(data->region, region, sizeof(region));
  data->row_pitch = row_pitch;
  data->slice_pitch = slice_pitch;
  return cl_enqueue_on_host(e, blocking, event);
}

cl_int clEnqueueReadImage(cl_command_queue command_queue, cl_mem mem, cl_bool blocking_read, const size_t *porigin,
                          const size_t *pregion, size_t row_pitch, size_t slice_pitch, void *ptr,
                          cl_uint num_events_in_wait_list, const cl_event *event_wait_list, cl_event *event) {
  return enqueue_transfer_image(command_queue, mem, false, blocking_read, porigin, pregion, row_pitch, slice_pitch, ptr,
                                num_events_in_wait_list, event_wait_list, event);
}

cl_int clEnqueueWriteImage(cl_command_queue command_queue, cl_mem mem, cl_bool blocking_write, const size_t *porigin,
                           const size_t *pregion, size_t row_pitch, size_t slice_pitch, const void *ptr,
                           cl_uint num_events_in_wait_list, const cl_event *event_wait_list, cl_event *event) {
  return enqueue_transfer_image(command_queue, mem, true, blocking_write, porigin, pregion, row_pitch, slice_pitch,
                                (void *)ptr, num_events_in_wait_list, event_wait_list, event);
}

cl_int clEnqueueCopyImage(cl_command_queue command_queue, cl_mem src_mem, cl_mem dst_mem, const size_t *psrc_origin,
                          const size_t *pdst_origin, const size_t *pregion, cl_uint num_events_in_wait_list,
                          const cl_event *event_wait_list, cl_event *event) {
  size_t src_origin[3], dst_origin[3], region[3], dst_region[3];
  cl_event e;
  cl_int err = check_mem(command_queue, src_mem, true);

  if (err == CL_SUCCESS) err = check_mem(command_queue, dst_mem, true);
  if (err != CL_SUCCESS) return err;

  struct _cl_mem_image *src_image = cl_mem_image(src_mem), *dst_image = cl_mem_image(dst_mem);
  if (src_image->fmt.image_channel_order != dst_image->fmt.image_channel_order ||
      src_image->fmt.image_channel_data_type != dst_image->fmt.image_channel_data_type)
    return CL_IMAGE_FORMAT_MISMATCH;

  err = check_image_part(src_mem, psrc_origin, pregion, src_origin, region);
  if (err == CL_SUCCESS) err = check_image_part(dst_mem, pdst_origin, pregion, dst_origin, dst_region);
  if (err == CL_SUCCESS && memcmp(region, dst_region, sizeof(region)) != 0) err = CL_INVALID_VALUE;
  if (err == CL_SUCCESS && src_image == dst_image) {
    bool overlap = true;
    for (int i = 0; i < 3; i++)
      overlap = overlap && src_origin[i] < dst_origin[i] + region[i] && dst_origin[i] < src_origin[i] + region[i];
    if (overlap) err = CL_MEM_COPY_OVERLAP;
  }
  if (err == CL_SUCCESS)
    err = cl_enqueue_new_event(command_queue, CL_COMMAND_COPY_IMAGE, CL_FALSE, num_events_in_wait_list, event_wait_list,
                               event, &e);
  if (err != CL_SUCCESS) return err;

  err = cl_mem_kernel_copy_image(command_queue, e, src_image, dst_image, src_origin, dst_origin, region);
  return cl_enqueue_on_gpu(e, err, event);
}

/* Copy between a buffer and an image, whose pixels lie in the buffer without gaps */
static cl_int enqueue_copy_image_and_buffer(cl_command_queue queue, cl_mem mem, cl_mem buffer, bool to_image,
                                            const size_t *user_origin, const size_t *user_region, size_t offset,
                                            cl_uint num_events, const cl_event *wait_list, cl_event *event) {
  size_t origin[3], region[3];
  cl_event e;
  cl_int err = check_mem(queue, mem, true);

  if (err == CL_SUCCESS) err = check_mem(queue, buffer, false);
  if (err == CL_SUCCESS) err = check_image_part(mem, user_origin, user_region, origin, region);
  if (err == CL_SUCCESS && !is_inside(offset, region[0] * region[1] * region[2] * cl_mem_image(mem)->bpp, buffer->size))
    err = CL_INVALID_VALUE;
  if (err == CL_SUCCESS)
    err = cl_enqueue_new_event(queue, to_image ? CL_COMMAND_COPY_BUFFER_TO_IMAGE : CL_COMMAND_COPY_IMAGE_TO_BUFFER,
                               CL_FALSE, num_events, wait_list, event, &e);
  if (err != CL_SUCCESS) return err;

  if (to_image)
    err = cl_mem_copy_buffer_to_image(queue, e, buffer, cl_mem_image(mem), offset, origin, region);
  else
    err = cl_mem_copy_image_to_buffer(queue, e, cl_mem_image(mem), buffer, origin, offset, region);
  return cl_enqueue_on_gpu(e, err, event);
}

cl_int clEnqueueCopyImageToBuffer(cl_command_queue command_queue, cl_mem src_mem, cl_mem dst_buffer,
                                  const size_t *psrc_origin, const size_t *pregion, size_t dst_offset,
                                  cl_uint num_events_in_wait_list, const cl_event *event_wait_list, cl_event *event) {
  return enqueue_copy_image_and_buffer(command_queue, src_mem, dst_buffer, false, psrc_origin, pregion, dst_offset,
                                       num_events_in_wait_list, event_wait_list, event);
}

cl_int clEnqueueCopyBufferToImage(cl_command_queue command_queue, cl_mem src_buffer, cl_mem dst_mem, size_t src_offset,
                                  const size_t *pdst_origin, const size_t *pregion, cl_uint num_events_in_wait_list,
                                  const cl_event *event_wait_list, cl_event *event) {
  return enqueue_copy_image_and_buffer(command_queue, dst_mem, src_buffer, true, pdst_origin, pregion, src_offset,
                                       num_events_in_wait_list, event_wait_list, event);
}

cl_int clEnqueueFillImage(cl_command_queue command_queue, cl_mem mem, const void *fill_color, const size_t *porigin,
                          const size_t *pregion, cl_uint num_events_in_wait_list, const cl_event *event_wait_list,
                          cl_event *event) {
  size_t origin[3], region[3];
  cl_event e;
  cl_int err = check_mem(command_queue, mem, true);

  if (err == CL_SUCCESS && fill_color == NULL) err = CL_INVALID_VALUE;
  if (err == CL_SUCCESS) err = check_image_part(mem, porigin, pregion, origin, region);
  if (err == CL_SUCCESS)
    err = cl_enqueue_new_event(command_queue, CL_COMMAND_FILL_IMAGE, CL_FALSE, num_events_in_wait_list, event_wait_list,
                               event, &e);
  if (err != CL_SUCCESS) return err;

  err = cl_image_fill(command_queue, e, fill_color, cl_mem_image(mem), origin, region);
  return cl_enqueue_on_gpu(e, err, event);
}

cl_int clRetainMemObject(cl_mem memobj) {
  if (!CL_OBJECT_IS_MEM(memobj)) {
    return CL_INVALID_MEM_OBJECT;
  }

  cl_mem_add_ref(memobj);
  return CL_SUCCESS;
}

cl_int clReleaseMemObject(cl_mem memobj) {
  if (!CL_OBJECT_IS_MEM(memobj)) {
    return CL_INVALID_MEM_OBJECT;
  }

  cl_mem_delete(memobj);
  return CL_SUCCESS;
}
