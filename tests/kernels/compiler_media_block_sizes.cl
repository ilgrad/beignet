// TYPE, NUM, ACCESS (intel_sub_group_media_block_*_NAME), WIDTH in elements, HEIGHT and LANES come from the build options of the test
#ifndef TYPE
#define TYPE ushort
#define NUM 8
#define ACCESS us8
#define WIDTH 10
#define HEIGHT 8
#define LANES 8
#endif
#define JOIN_(a, b) a##b
#define JOIN(a, b) JOIN_(a, b)
#if NUM == 1
#define VEC TYPE
#define LOAD(P) (P)[get_sub_group_local_id()]
#define STORE(V, P) (P)[get_sub_group_local_id()] = V
#else
#define VEC JOIN(TYPE, NUM)
#define LOAD(P) load(P)
#define STORE(V, P) store(V, P)
VEC load(global const TYPE *p) {
  TYPE v[NUM];
  for (int i = 0; i < NUM; i++) v[i] = p[i * LANES + get_sub_group_local_id()];
  return JOIN(vload, NUM)(0, v);
}
void store(VEC value, global TYPE *p) {
  TYPE v[NUM];
  JOIN(vstore, NUM)(value, 0, v);
  for (int i = 0; i < NUM; i++) p[i * LANES + get_sub_group_local_id()] = v[i];
}
#endif

__attribute__((intel_reqd_sub_group_size(LANES))) kernel void block_read(read_only image2d_t image, int2 offset,
                                                                         global TYPE *data) {
  STORE(JOIN(intel_sub_group_media_block_read_, ACCESS)(offset, WIDTH, HEIGHT, image), data);
}

__attribute__((intel_reqd_sub_group_size(LANES))) kernel void block_write(write_only image2d_t image, int2 offset,
                                                                          global const TYPE *data) {
  JOIN(intel_sub_group_media_block_write_, ACCESS)(offset, WIDTH, HEIGHT, LOAD(data), image);
}

// The same number for all lanes
__attribute__((intel_reqd_sub_group_size(LANES))) kernel void block_write_same(write_only image2d_t image, int2 offset,
                                                                               global const TYPE *data) {
  JOIN(intel_sub_group_media_block_write_, ACCESS)(offset, WIDTH, HEIGHT, (VEC)data[0], image);
}
