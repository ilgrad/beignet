kernel void __cl_copy_region_align16 ( global uint4* src, unsigned int src_offset,
                                      global uint4* dst, unsigned int dst_offset,
				      unsigned int size)
{
    int i = get_global_id(0);
    if (i < size)
        dst[i+dst_offset] = src[i+src_offset];
}
