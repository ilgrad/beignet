/* Any offset in the buffer: a pixel has "channels" parts of "size" bytes */
kernel void __cl_copy_image_3d_to_buffer(__read_only image3d_t image, global uchar* buffer,
                                        unsigned int region0, unsigned int region1, unsigned int region2,
                                        unsigned int src_origin0, unsigned int src_origin1, unsigned int src_origin2,
                                        unsigned int dst_offset, unsigned int channels, unsigned int size)
{
  int i = get_global_id(0);
  int j = get_global_id(1);
  int k = get_global_id(2);
  if((i >= region0) || (j>= region1) || (k>=region2))
    return;
  const int4 coord = (int4)(src_origin0 + i, src_origin1 + j, src_origin2 + k, 0);
  buffer += dst_offset + ((k * region1 + j) * region0 + i) * channels * size;
  const sampler_t sampler = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_NONE | CLK_FILTER_NEAREST;
  uint4 color = read_imageui(image, sampler, coord);
  for (uint c = 0; c < channels; c++, color = color.yzwx)
    for (uint b = 0; b < size; b++) *buffer++ = color.x >> 8 * b;
}
