/*
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 */
/* The memory of a pipe, for the driver and the functions of kernels: some numbers, then the packets */
#ifndef __OCL_PIPE_LAYOUT_H__
#define __OCL_PIPE_LAYOUT_H__

/* Places in the array of numbers. The positions go up to twice the number of packets, so that a full pipe differs from
 * an empty one */
#define PIPE_READ_POSITION 0
#define PIPE_WRITE_POSITION 1
#define PIPE_MAX_PACKETS 2

/* Of the first packet, enough for all types */
#define PIPE_PACKETS_OFFSET 128

#endif /* __OCL_PIPE_LAYOUT_H__ */
