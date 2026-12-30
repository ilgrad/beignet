/* The numbers of an item are 1 if the functions agree with a loop */
#define TEST(T, n) { \
    const T##n x = vload##n(i, in); \
    T part[n]; \
    int or = 0, and = 1; \
    vstore##n(x, 0, part); \
    for (int k = 0; k < n; k++) { or |= part[k] < 0; and &= part[k] < 0; } \
    out[i * 6 + at++] = any(x) == or && all(x) == and; \
  }
#define KERNEL(T) \
  kernel void any_all_##T(global const T *in, global int *out) { \
    const uint i = get_global_id(0); \
    int at = 0; \
    TEST(T, 2) TEST(T, 3) TEST(T, 4) TEST(T, 8) TEST(T, 16) \
    out[i * 6 + 5] = any(in[i]) == (in[i] < 0) && all(in[i]) == (in[i] < 0); \
  }
KERNEL(char)
KERNEL(short)
KERNEL(int)
KERNEL(long)
