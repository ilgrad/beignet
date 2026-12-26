/*
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 */
/* Bit fields and dot products of OpenCL C 3.1 */
#ifndef __OCL_BITS_H__
#define __OCL_BITS_H__

#include "ocl_types.h"

#define DEC(TYPE, SIGNED, UNSIGNED) \
  OVERLOADABLE CONST TYPE bitfield_insert(TYPE base, TYPE insert, uint offset, uint count); \
  OVERLOADABLE CONST SIGNED bitfield_extract_signed(TYPE base, uint offset, uint count); \
  OVERLOADABLE CONST UNSIGNED bitfield_extract_unsigned(TYPE base, uint offset, uint count); \
  OVERLOADABLE CONST TYPE bit_reverse(TYPE base);
#define DEC_BOTH(SIGNED, UNSIGNED) \
  DEC(SIGNED, SIGNED, UNSIGNED) \
  DEC(UNSIGNED, SIGNED, UNSIGNED)
#define DEC_VECTORS(SIGNED, UNSIGNED) \
  DEC_BOTH(SIGNED, UNSIGNED) \
  DEC_BOTH(SIGNED##2, UNSIGNED##2) \
  DEC_BOTH(SIGNED##3, UNSIGNED##3) \
  DEC_BOTH(SIGNED##4, UNSIGNED##4) \
  DEC_BOTH(SIGNED##8, UNSIGNED##8) \
  DEC_BOTH(SIGNED##16, UNSIGNED##16)
DEC_VECTORS(char, uchar)
DEC_VECTORS(short, ushort)
DEC_VECTORS(int, uint)
DEC_VECTORS(long, ulong)
#undef DEC_VECTORS
#undef DEC_BOTH
#undef DEC

#define DEC(RESULT, A, B, NAME) \
  OVERLOADABLE CONST RESULT dot(A##4 a, B##4 b); \
  OVERLOADABLE CONST RESULT dot_acc_sat(A##4 a, B##4 b, RESULT acc); \
  OVERLOADABLE CONST RESULT dot_4x8packed_##NAME##_##RESULT(uint a, uint b); \
  OVERLOADABLE CONST RESULT dot_acc_sat_4x8packed_##NAME##_##RESULT(uint a, uint b, RESULT acc);
DEC(uint, uchar, uchar, uu)
DEC(int, char, char, ss)
DEC(int, uchar, char, us)
DEC(int, char, uchar, su)
#undef DEC

#endif /* __OCL_BITS_H__ */
