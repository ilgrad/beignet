#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION __opencl_c_work_group_collective_functions : enable
#pragma OPENCL FP_CONTRACT OFF

constant half table[4] = {0.1h, 5.0h, -0.2h, 40.0h};
typedef struct {
  char number;
  half value;
} pair;

kernel void compiler_half(global const half *a, global const half *b, global half *out) {
  const size_t i = get_global_id(0);
  const half x = a[i], y = b[i];
  out += 16 * i;
  out[0] = x + y;
  out[1] = x - y;
  out[2] = x * y;
  out[3] = x / y;
  out[4] = x * y + x;
  out[5] = fma(x, y, 0.1h);
  out[6] = -x;
  out[7] = fabs(y);
  out[8] = sqrt(fabs(x));
  out[9] = x < y ? x : y;
  out[10] = (x == y) + 2 * (x != y) + 4 * (x > y) + 8 * (x >= y) + 16 * (x <= y);
  out[11] = (half)(int)(x * 100.0h);
  out[12] = (half)((float)x * 0.3f);
  out[13] = fmod(x, y);
  out[14] = x == 0.0h ? 1.0h : copysign(x, y);
  out[15] = as_half((ushort)(i + 1)); // denormals
}

kernel void compiler_half_memory(half factor, half2 shift, pair p, local half *shared, global const half *in,
                                 global half *out) {
  const size_t i = get_global_id(0), l = get_local_id(0), n = get_local_size(0);
  half array[16];
  shared[l] = in[i] * factor;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int j = 0; j < 16; ++j) array[j] = shared[(l + j) % n] + table[j & 3];
  half x = 0;
  for (int j = 0; j < 16; ++j) {
    x += array[(j * 5 + i) & 15];
    if (x > p.value) x = x * 0.5h + shift.x;
  }
  const half8 v = vload8(l / 8, shared);
  barrier(CLK_LOCAL_MEM_FENCE); // the others still read it
  event_t e = async_work_group_copy(shared, in + i - l, n, 0);
  wait_group_events(1, &e);
  out[4 * i] = x;
  out[4 * i + 1] = v.s7 + v.s1 * p.number;
  out[4 * i + 2] = shared[n - 1 - l] + shift.y;
  out[4 * i + 3] = shuffle(v, (ushort4)(3, 2, 1, 0)).x;
}

kernel void compiler_half_group(global const half *in, global half *out) {
  const size_t i = get_global_id(0), n = get_global_size(0);
  const half x = in[i];
  out[i] = work_group_reduce_add(x);
  out[n + i] = work_group_scan_inclusive_max(x);
  out[2 * n + i] = work_group_scan_exclusive_min(x);
  out[3 * n + i] = work_group_broadcast(x, 3);
}

kernel void compiler_half_image(read_only image2d_t in, write_only image2d_t out) {
  const sampler_t nearest = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;
  const int2 at = (int2)(get_global_id(0), get_global_id(1));
  write_imageh(out, at, read_imageh(in, at) + read_imageh(in, nearest, convert_float2(at) + 0.5f).wzyx * 0.5h);
}
