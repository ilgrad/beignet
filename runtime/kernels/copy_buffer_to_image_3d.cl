/* Any offset in the buffer: a pixel has "channels" parts of "size" bytes */
kernel void __cl_copy_buffer_to_image_3d(__write_only image3d_t image, global uchar* buffer,
                                        unsigned int region0, unsigned int region1, unsigned int region2,
                                        unsigned int dst_origin0, unsigned int dst_origin1, unsigned int dst_origin2,
                                        unsigned int src_offset, unsigned int channels, unsigned int size)
{
  int i = get_global_id(0);
  int j = get_global_id(1);
  int k = get_global_id(2);
  if((i >= region0) || (j>= region1) || (k>=region2))
    return;
  const int4 coord = (int4)(dst_origin0 + i, dst_origin1 + j, dst_origin2 + k, 0);
  buffer += src_offset + ((k * region1 + j) * region0 + i) * channels * size;
  uint4 color = 0;
  for (uint c = 0; c < channels; c++) {
    uint value = 0;
    for (uint b = 0; b < size; b++) value |= (uint)*buffer++ << 8 * b;
    color = (uint4)(color.yzw, value);
  }
  write_imageui(image, coord, channels == 1 ? color.wxyz : color);
}
