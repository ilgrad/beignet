kernel void compiler_rotate(global int *src, global int *dst, global int *y) {
  int i = get_global_id(0);
  dst[i] = rotate(src[i], y[i]);
}


#define R1(r) dst[i * 32 + r] = rotate(i & 1, r##u);
#define R4(a, b, c, d) R1(a) R1(b) R1(c) R1(d)
kernel void compiler_rotate_bit(global uint *dst) {
  uint i = get_global_id(0);
  R4(0, 1, 2, 3) R4(4, 5, 6, 7) R4(8, 9, 10, 11) R4(12, 13, 14, 15)
  R4(16, 17, 18, 19) R4(20, 21, 22, 23) R4(24, 25, 26, 27) R4(28, 29, 30, 31)
}
