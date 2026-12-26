/*
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 */
#include "ocl_bits.h"
#include "ocl_as.h"
#include "ocl_convert.h"
#include "ocl_integer.h"

/* COUNT low bits. A shift by the whole width would be no shift */
#define LOW_BITS(WORD, COUNT) ((WORD)((COUNT) ? (WORD)~(WORD)0 >> (sizeof(WORD) * 8 - (COUNT)) : (WORD)0))

/* WORD is one element, as an unsigned number */
#define DEF(TYPE, SIGNED, UNSIGNED, WORD) \
  OVERLOADABLE TYPE bitfield_insert(TYPE base, TYPE insert, uint offset, uint count) { \
    WORD mask = (WORD)(LOW_BITS(WORD, count) << offset); \
    return as_##TYPE((UNSIGNED)((as_##UNSIGNED(base) & (WORD)~mask) | \
                                ((UNSIGNED)(as_##UNSIGNED(insert) << (WORD)offset) & mask))); \
  } \
  OVERLOADABLE UNSIGNED bitfield_extract_unsigned(TYPE base, uint offset, uint count) { \
    return (UNSIGNED)((UNSIGNED)(as_##UNSIGNED(base) >> (WORD)offset) & LOW_BITS(WORD, count)); \
  } \
  OVERLOADABLE SIGNED bitfield_extract_signed(TYPE base, uint offset, uint count) { \
    uint left = sizeof(WORD) * 8 - offset - count, right = sizeof(WORD) * 8 - count; \
    if (count == 0) return (SIGNED)0; \
    return (SIGNED)(as_##SIGNED((UNSIGNED)(as_##UNSIGNED(base) << (WORD)left)) >> (WORD)right); \
  }
#define DEF_BOTH(SIGNED, UNSIGNED, WORD) \
  DEF(SIGNED, SIGNED, UNSIGNED, WORD) \
  DEF(UNSIGNED, SIGNED, UNSIGNED, WORD)
#define DEF_VECTORS(SIGNED, UNSIGNED) \
  DEF_BOTH(SIGNED, UNSIGNED, UNSIGNED) \
  DEF_BOTH(SIGNED##2, UNSIGNED##2, UNSIGNED) \
  DEF_BOTH(SIGNED##3, UNSIGNED##3, UNSIGNED) \
  DEF_BOTH(SIGNED##4, UNSIGNED##4, UNSIGNED) \
  DEF_BOTH(SIGNED##8, UNSIGNED##8, UNSIGNED) \
  DEF_BOTH(SIGNED##16, UNSIGNED##16, UNSIGNED)
DEF_VECTORS(char, uchar)
DEF_VECTORS(short, ushort)
DEF_VECTORS(int, uint)
DEF_VECTORS(long, ulong)
#undef DEF_VECTORS
#undef DEF_BOTH
#undef DEF

/* The hardware reverses 32 bits */
CONST uint __gen_ocl_bfrev(uint x);
OVERLOADABLE uint bit_reverse(uint x) { return __gen_ocl_bfrev(x); }
OVERLOADABLE uchar bit_reverse(uchar x) { return (uchar)(__gen_ocl_bfrev(x) >> 24); }
OVERLOADABLE ushort bit_reverse(ushort x) { return (ushort)(__gen_ocl_bfrev(x) >> 16); }
OVERLOADABLE ulong bit_reverse(ulong x) {
  uint2 halves = as_uint2(x);
  return as_ulong((uint2)(__gen_ocl_bfrev(halves.y), __gen_ocl_bfrev(halves.x)));
}
#define DEF(TYPE) \
  OVERLOADABLE TYPE bit_reverse(TYPE x) { return as_##TYPE(bit_reverse(as_u##TYPE(x))); }
#define DEF_VECTORS(TYPE) \
  OVERLOADABLE TYPE##2 bit_reverse(TYPE##2 x) { return (TYPE##2)(bit_reverse(x.x), bit_reverse(x.y)); } \
  OVERLOADABLE TYPE##3 bit_reverse(TYPE##3 x) { return (TYPE##3)(bit_reverse(x.xy), bit_reverse(x.z)); } \
  OVERLOADABLE TYPE##4 bit_reverse(TYPE##4 x) { return (TYPE##4)(bit_reverse(x.lo), bit_reverse(x.hi)); } \
  OVERLOADABLE TYPE##8 bit_reverse(TYPE##8 x) { return (TYPE##8)(bit_reverse(x.lo), bit_reverse(x.hi)); } \
  OVERLOADABLE TYPE##16 bit_reverse(TYPE##16 x) { return (TYPE##16)(bit_reverse(x.lo), bit_reverse(x.hi)); }
#define DEF_BOTH(TYPE) \
  DEF(TYPE) \
  DEF_VECTORS(TYPE) \
  DEF_VECTORS(u##TYPE)
DEF_BOTH(char)
DEF_BOTH(short)
DEF_BOTH(int)
DEF_BOTH(long)
#undef DEF_BOTH
#undef DEF_VECTORS
#undef DEF

#define DEF(RESULT, A, B, NAME) \
  OVERLOADABLE RESULT dot(A##4 a, B##4 b) { \
    RESULT##4 product = convert_##RESULT##4(a) * convert_##RESULT##4(b); \
    return product.x + product.y + product.z + product.w; \
  } \
  OVERLOADABLE RESULT dot_acc_sat(A##4 a, B##4 b, RESULT acc) { return add_sat(dot(a, b), acc); } \
  OVERLOADABLE RESULT dot_4x8packed_##NAME##_##RESULT(uint a, uint b) { return dot(as_##A##4(a), as_##B##4(b)); } \
  OVERLOADABLE RESULT dot_acc_sat_4x8packed_##NAME##_##RESULT(uint a, uint b, RESULT acc) { \
    return dot_acc_sat(as_##A##4(a), as_##B##4(b), acc); \
  }
DEF(uint, uchar, uchar, uu)
DEF(int, char, char, ss)
DEF(int, uchar, char, us)
DEF(int, char, uchar, su)
#undef DEF
