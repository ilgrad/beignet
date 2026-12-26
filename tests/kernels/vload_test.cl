#define VLOAD(T, N) \
kernel void vload_##T##N(global const T *src, global uint *dst, uint offset) \
{ \
  size_t id = get_global_id(0); \
  vstore##N(convert_uint##N(vload##N(id, src + offset)), id, dst); \
}
#define VLOAD_ALL(T) VLOAD(T, 2) VLOAD(T, 3) VLOAD(T, 4) VLOAD(T, 8) VLOAD(T, 16)

VLOAD_ALL(uchar)
VLOAD_ALL(char)
VLOAD_ALL(ushort)
VLOAD_ALL(short)
VLOAD_ALL(uint)
VLOAD_ALL(int)
VLOAD_ALL(float)
