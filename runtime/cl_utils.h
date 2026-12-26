/*
 * Copyright © 2012 Intel Corporation
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with this library. If not, see <http://www.gnu.org/licenses/>.
 *
 * Author: Benjamin Segovia <benjamin.segovia@intel.com>
 */

#ifndef __CL_UTILS_H__
#define __CL_UTILS_H__

#include "CL/cl.h"

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

#define LIKELY(x) __builtin_expect((x), 1)
#define UNLIKELY(x) __builtin_expect((x), 0)

#define MAX(x0, x1) ((x0) > (x1) ? (x0) : (x1))
#define MIN(x0, x1) ((x0) < (x1) ? (x0) : (x1))
#define ALIGN(A, B) (((A) + (B) - 1) / (B) * (B))
#define ELEMENTS(x) (sizeof(x) / sizeof(*(x)))
#define KB 1024
#define MB (KB * KB)

#define CALLOC(T) (T *)calloc(1, sizeof(T))
#define CALLOC_ARRAY(T, N) (T *)calloc(N, sizeof(T))

/* Messages for the developers of programs, only in debug builds */
#ifdef NDEBUG
#define DEBUGP(...)
#else
#define DEBUGP(fmt, ...) fprintf(stderr, "beignet: " fmt "\n", ##__VA_ARGS__)
#endif

/* These macros need a variable `err` and a label `error` */
#define ERR_IF(COND, ERROR) \
  do {                      \
    if (UNLIKELY(COND)) {   \
      err = ERROR;          \
      goto error;           \
    }                       \
  } while (0)

#define INVALID_VALUE_IF(COND) ERR_IF(COND, CL_INVALID_VALUE)
#define TRY_ALLOC(DST, EXPR) ERR_IF((DST = EXPR) == NULL, CL_OUT_OF_HOST_MEMORY)
#define CHECK_CONTEXT(X) ERR_IF(!CL_OBJECT_IS_CONTEXT(X), CL_INVALID_CONTEXT)
#define CHECK_MEM(X) ERR_IF(!CL_OBJECT_IS_MEM(X), CL_INVALID_MEM_OBJECT)
#define CHECK_EVENT(X) ERR_IF(!CL_OBJECT_IS_EVENT(X), CL_INVALID_EVENT)
#define CHECK_KERNEL(X) ERR_IF(!CL_OBJECT_IS_KERNEL(X), CL_INVALID_KERNEL)
#define CHECK_PROGRAM(X) ERR_IF(!CL_OBJECT_IS_PROGRAM(X), CL_INVALID_PROGRAM)

#define CHECK_IMAGE(MEM, IMAGE)                  \
  CHECK_MEM(MEM);                                \
  ERR_IF(!IS_IMAGE(MEM), CL_INVALID_MEM_OBJECT); \
  struct _cl_mem_image *IMAGE = cl_mem_image(MEM)

/* Define one list node. */
typedef struct list_node {
  struct list_node *n;
  struct list_node *p;
} list_node;
typedef struct list_head {
  list_node head_node;
} list_head;

static inline void list_node_init(list_node *node) {
  node->n = node;
  node->p = node;
}
static inline int list_node_out_of_list(const struct list_node *node) { return node->n == node; }
static inline void list_init(list_head *head) {
  head->head_node.n = &head->head_node;
  head->head_node.p = &head->head_node;
}
void list_node_insert_before(list_node *node, list_node *the_new);
void list_node_insert_after(list_node *node, list_node *the_new);
static inline void list_node_del(struct list_node *node) {
  node->n->p = node->p;
  node->p->n = node->n;
  /* And all point to self for safe. */
  node->p = node;
  node->n = node;
}
static inline void list_add(list_head *head, list_node *the_new) { list_node_insert_after(&head->head_node, the_new); }
static inline void list_add_tail(list_head *head, list_node *the_new) {
  list_node_insert_before(&head->head_node, the_new);
}
static inline int list_empty(const struct list_head *head) { return head->head_node.n == &head->head_node; }
/* Move the content from one head to another. */
void list_move(struct list_head *the_old, struct list_head *the_new);
/* Merge the content of the two lists to one head. */
void list_merge(struct list_head *head, struct list_head *to_merge);

#define list_entry(ptr, type, member)                  \
  ({                                                   \
    const typeof(((type *)0)->member) *__mptr = (ptr); \
    (type *)((char *)__mptr - offsetof(type, member)); \
  })

#define list_for_each(pos, head) for (pos = (head)->head_node.n; pos != &((head)->head_node); pos = pos->n)

#define list_for_each_safe(pos, ne, head) \
  for (pos = (head)->head_node.n, ne = pos->n; pos != &((head)->head_node); pos = ne, ne = pos->n)

/* The properties of an object as the user gave them, a list that ends with 0 */
typedef struct cl_property_list {
  cl_ulong *list; /* NULL: created without */
  size_t size;    /* bytes, with the 0 */
} cl_property_list;
cl_int cl_copy_properties(cl_property_list *to, const cl_ulong *from);

cl_int cl_get_info_helper(const void *src, size_t src_size, void *dst, size_t dst_size, size_t *ret_size);
#endif /* __CL_UTILS_H__ */
