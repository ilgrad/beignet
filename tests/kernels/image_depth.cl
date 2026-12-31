constant sampler_t linear_sampler = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP | CLK_FILTER_LINEAR;

kernel void write_depth(write_only image2d_depth_t image, write_only image2d_array_depth_t layers) {
  int2 at = (int2)(get_global_id(0), get_global_id(1));
  int layer = get_global_id(2);
  if (layer == 0) write_imagef(image, at, (at.x + 16 * at.y) / 256.f);
  write_imagef(layers, (int4)(at, layer, 0), (at.x + 16 * at.y + layer) / 256.f);
}

kernel void read_depth(read_only image2d_depth_t image, read_only image2d_array_depth_t layers, global float *out,
                       sampler_t sampler, global int *info) {
  int2 at = (int2)(get_global_id(0), get_global_id(1));
  int layer = get_global_id(2), n = 4 * (at.x + 16 * (at.y + 16 * layer));
  out[n] = read_imagef(image, at);
  out[n + 1] = read_imagef(layers, sampler, (int4)(at, layer, 0));
  out[n + 2] = read_imagef(layers, (int4)(at, layer, 0));
  /* half of the weight is outside at x = 0 */
  out[n + 3] = read_imagef(image, linear_sampler, (float2)(at.x, at.y + 0.5f));
  if (n == 0) {
    info[0] = get_image_channel_order(image) == CLK_DEPTH;
    info[1] = get_image_channel_data_type(layers) == CLK_FLOAT;
    info[2] = get_image_width(layers) + get_image_height(image) + get_image_dim(layers).y;
    info[3] = get_image_array_size(layers);
  }
}
