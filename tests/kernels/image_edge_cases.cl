constant sampler_t border = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP | CLK_FILTER_NEAREST;
constant sampler_t border_normalized = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP | CLK_FILTER_NEAREST;

/* Every pixel, and the border around the image */
kernel void image_const_sampler(read_only image2d_t im, global int *dst)
{
  int x = get_global_id(0), y = get_global_id(1), w = get_global_size(0);
  float2 c = (float2)(x - 0.5f, y - 0.5f);
  dst[2 * (y * w + x)] = read_imagei(im, border, c).x;
  dst[2 * (y * w + x) + 1] = read_imagei(im, border_normalized, c / convert_float2(get_image_dim(im))).x;
}

/* just outside the image */
kernel void image_below_zero(read_only image2d_t im, sampler_t s, global float *dst)
{
  size_t i = get_global_id(0);
  dst[i] = read_imagef(im, s, (float2)(-ldexp(1.0f, -(int)i), 0.5f)).x;
}

kernel void image_buffer_width(read_only image1d_buffer_t im, global int *dst)
{
  dst[0] = get_image_width(im);
  dst[1] = read_imagei(im, get_image_width(im) - 1).x;
}

kernel void image_gray(read_only image2d_t image, sampler_t sampler, global float4 *out) {
  const int i = get_global_id(0);
  out[i] = read_imagef(image, sampler, (float2)(i * 0.5f - 1, 0.5f));
}

/* Another format of the surface is enough here */
kernel void image_gray_first(read_only image2d_t image, sampler_t sampler, global float4 *out) {
  const int i = get_global_id(0);
  out[i] = read_imagef(image, sampler, (float2)(i * 0.5f - 1, 0.5f)).x;
}
