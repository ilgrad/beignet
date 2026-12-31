/*
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 */
/* A kernel either reads a pipe or writes it, and the graphics unit runs one kernel after another. So only one of the two
 * positions moves while a kernel runs, and nobody sees a packet before it is complete: a commit has nothing to do.
 * The identifier of a reservation is the position of its first packet */
#include "ocl_pipe.h"
#include "ocl_atom.h"
#include "ocl_simd.h"
#include "ocl_work_group.h"
#include "ocl_workitem.h"
#include "../../ocl_pipe_layout.h"

#define NOTHING (~0u)

typedef volatile global uint *pipe_memory;
CONST pipe_memory __gen_ocl_read_pipe_memory(read_only pipe int p);
CONST pipe_memory __gen_ocl_write_pipe_memory(write_only pipe int p);
CONST uint __gen_ocl_reserve_id_to_index(reserve_id_t id);

static uint count_packets(pipe_memory p) {
  uint read = p[PIPE_READ_POSITION], write = p[PIPE_WRITE_POSITION];
  return write >= read ? write - read : write + 2 * p[PIPE_MAX_PACKETS] - read;
}

static uint move_on(uint position, uint count, uint end) {
  position += count;
  return position >= end ? position - end : position;
}

/* Take count packets that are free (is_write) or filled. Each lane supposes that the lanes before it are successful, so
 * a whole thread can be served at once */
static uint reserve(pipe_memory p, bool is_write, uint count) {
  uint size = p[PIPE_MAX_PACKETS];
  volatile global uint *position = p + (is_write ? PIPE_WRITE_POSITION : PIPE_READ_POSITION);
  while (true) {
    uint read = p[PIPE_READ_POSITION], write = p[PIPE_WRITE_POSITION];
    uint filled = write >= read ? write - read : write + 2 * size - read;
    uint available = is_write ? size - filled : filled;
    if (count > available) return NOTHING;
    uint before = sub_group_scan_exclusive_add(count);
    if (before > available - count) continue;
    uint first = move_on(is_write ? write : read, before, 2 * size);
    if (atomic_cmpxchg(position, first, move_on(first, count, 2 * size)) == first) return first;
  }
}

static global uchar *packet(pipe_memory p, uint position, uint packet_size) {
  uint size = p[PIPE_MAX_PACKETS];
  return (global uchar *)p + PIPE_PACKETS_OFFSET + move_on(move_on(position, 0, 2 * size), 0, size) * packet_size;
}

/* The compiler knows size and align */
#define COPY(TO, FROM) \
  if (align >= 4) \
    for (uint i = 0; i < size / 4; i++) ((TO uint *)to)[i] = ((const FROM uint *)from)[i]; \
  else if (align == 2) \
    for (uint i = 0; i < size / 2; i++) ((TO ushort *)to)[i] = ((const FROM ushort *)from)[i]; \
  else \
    for (uint i = 0; i < size; i++) ((TO uchar *)to)[i] = ((const FROM uchar *)from)[i];
static void copy_out(generic void *to, const global void *from, uint size, uint align) { COPY(generic, global) }
static void copy_in(global void *to, const generic void *from, uint size, uint align) { COPY(global, generic) }

#define PIPE_FUNCTIONS(ACTION, SUFFIX, IS_WRITE, POINTER, COPY_PACKET) \
  int __##ACTION##_pipe_2(ACTION##_only pipe int p, POINTER value, uint size, uint align) { \
    pipe_memory memory = __gen_ocl_##ACTION##_pipe_memory(p); \
    uint position = reserve(memory, IS_WRITE, 1); \
    if (position == NOTHING) return -1; \
    COPY_PACKET(packet(memory, position, size)); \
    return 0; \
  } \
  int __##ACTION##_pipe_4(ACTION##_only pipe int p, reserve_id_t id, uint index, POINTER value, uint size, uint align) { \
    pipe_memory memory = __gen_ocl_##ACTION##_pipe_memory(p); \
    COPY_PACKET(packet(memory, __gen_ocl_reserve_id_to_index(id) + index, size)); \
    return 0; \
  } \
  reserve_id_t __reserve_##ACTION##_pipe(ACTION##_only pipe int p, uint count, uint size, uint align) { \
    return __gen_ocl_index_to_reserve_id(reserve(__gen_ocl_##ACTION##_pipe_memory(p), IS_WRITE, count)); \
  } \
  reserve_id_t __sub_group_reserve_##ACTION##_pipe(ACTION##_only pipe int p, uint count, uint size, uint align) { \
    uint position = NOTHING; \
    if (get_sub_group_local_id() == 0) position = reserve(__gen_ocl_##ACTION##_pipe_memory(p), IS_WRITE, count); \
    return __gen_ocl_index_to_reserve_id(sub_group_broadcast(position, 0)); \
  } \
  reserve_id_t __work_group_reserve_##ACTION##_pipe(ACTION##_only pipe int p, uint count, uint size, uint align) { \
    uint position = NOTHING; \
    if (get_local_linear_id() == 0) position = reserve(__gen_ocl_##ACTION##_pipe_memory(p), IS_WRITE, count); \
    return __gen_ocl_index_to_reserve_id(work_group_broadcast(position, 0, 0, 0)); \
  } \
  void __commit_##ACTION##_pipe(ACTION##_only pipe int p, reserve_id_t id, uint size, uint align) {} \
  void __sub_group_commit_##ACTION##_pipe(ACTION##_only pipe int p, reserve_id_t id, uint size, uint align) {} \
  void __work_group_commit_##ACTION##_pipe(ACTION##_only pipe int p, reserve_id_t id, uint size, uint align) {} \
  uint __get_pipe_num_packets_##SUFFIX(ACTION##_only pipe int p, uint size, uint align) { \
    return count_packets(__gen_ocl_##ACTION##_pipe_memory(p)); \
  } \
  uint __get_pipe_max_packets_##SUFFIX(ACTION##_only pipe int p, uint size, uint align) { \
    return __gen_ocl_##ACTION##_pipe_memory(p)[PIPE_MAX_PACKETS]; \
  }
#define TO_VALUE(PACKET) copy_out(value, PACKET, size, align)
#define FROM_VALUE(PACKET) copy_in(PACKET, value, size, align)
PIPE_FUNCTIONS(read, ro, false, generic void *, TO_VALUE)
PIPE_FUNCTIONS(write, wo, true, const generic void *, FROM_VALUE)

OVERLOADABLE bool is_valid_reserve_id(reserve_id_t id) { return __gen_ocl_reserve_id_to_index(id) != NOTHING; }
