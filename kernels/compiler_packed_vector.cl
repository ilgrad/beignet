#define COPY(T)                                                              \
struct __attribute__((packed)) s_##T { T v; };                               \
kernel void copy_##T(global const uchar *x, global uchar *y, uint offset)    \
{                                                                            \
  size_t i = get_global_id(0) * sizeof(T) + offset;                          \
  ((global struct s_##T *)(y + i))->v = ((global const struct s_##T *)(x + i))->v; \
}
COPY(uchar16)
COPY(ushort8)
COPY(int8)
COPY(int16)
COPY(long16)

/* only a part of the vector gets a value */
kernel void upper_half(global const int4 *x, global int8 *y)
{
  int8 v;
  v.hi = x[get_global_id(0)];
  y[get_global_id(0)] = v;
}
