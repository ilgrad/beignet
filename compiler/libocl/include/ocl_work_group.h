/*
 * Copyright © 2012 - 2014 Intel Corporation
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
#ifndef __OCL_WORK_GROUP_H__
#define __OCL_WORK_GROUP_H__
#include "ocl_types.h"

int work_group_all(int predicate);
int work_group_any(int predicate);

#define DEC_OP(TYPE, NAME)                                    \
  OVERLOADABLE TYPE work_group_reduce_##NAME(TYPE x);         \
  OVERLOADABLE TYPE work_group_scan_inclusive_##NAME(TYPE x); \
  OVERLOADABLE TYPE work_group_scan_exclusive_##NAME(TYPE x);
#define DEC(TYPE)                                                                                          \
  OVERLOADABLE TYPE work_group_broadcast(TYPE x, size_t local_id);                                         \
  OVERLOADABLE TYPE work_group_broadcast(TYPE x, size_t local_id_x, size_t local_id_y);                    \
  OVERLOADABLE TYPE work_group_broadcast(TYPE x, size_t local_id_x, size_t local_id_y, size_t local_id_z); \
  DEC_OP(TYPE, add)                                                                                        \
  DEC_OP(TYPE, min)                                                                                        \
  DEC_OP(TYPE, max)
DEC(int)
DEC(uint)
DEC(long)
DEC(ulong)
DEC(float)
DEC(double)
DEC(half)
#undef DEC
#undef DEC_OP

#endif /* __OCL_WORK_GROUP_H__ */
