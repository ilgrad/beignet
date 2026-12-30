/* The offsets are constants with many different values, and every read has parts that nobody needs */
#define ROW(i, part) out[i] = in[i].part;
#define ROWS(i) ROW(i, z) ROW(i + 1, y) ROW(i + 2, w) ROW(i + 3, x) ROW(i + 4, y) ROW(i + 5, y) ROW(i + 6, x) ROW(i + 7, z)

kernel void compiler_constant_offsets(global const int4 *in, global int *out) {
  ROWS(0) ROWS(8) ROWS(16) ROWS(24) ROWS(32) ROWS(40)
}
