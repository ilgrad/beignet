typedef struct { int number; short small; char letter; } Item;

/* The items of a thread share the memory of these arrays. Every item uses other indices */
#define BODY                                                                                                           \
  {                                                                                                                    \
    const int id = get_global_id(0);                                                                                   \
    int numbers[32]; uint sum = 0;                                                                                         \
    float3 points[7];                                                                                                  \
    long longs[9];                                                                                                     \
    uchar bytes[24];                                                                                                   \
    Item items[5];                                                                                                     \
    int plain[16]; /* its address goes into a number, so it stays in the memory of the item */                         \
    for (int i = 0; i < 32; i++) numbers[i] = in[i] + id;                                                              \
    for (int i = 0; i < 7; i++) points[i] = (float3)(i, id, i * id);                                                   \
    for (int i = 0; i < 9; i++) longs[i] = ((long)id << 32) + i;                                                       \
    for (int i = 0; i < 24; i++) bytes[i] = id + i;                                                                    \
    for (int i = 0; i < 5; i++) items[i].number = i * id, items[i].small = i - id, items[i].letter = i;                \
    for (int i = 0; i < 16; i++) plain[i] = i + id;                                                                    \
    for (int i = 0; i < 20; i++) {                                                                                     \
      const int at = in[(i + id) & 31];                                                                                \
      vstore4(vload4(at & 7, numbers) + 1, (at + i) & 7, numbers);                                                     \
      numbers[(at + id) & 31] += i;                                                                                    \
      points[(uint)(at + id) % 7].y += numbers[at & 31];                                                               \
      longs[(uint)(i + id) % 9] += ((long)at << 30) + bytes[(at + id) % 24];                                           \
      bytes[at % 24] ^= i;                                                                                             \
      items[at % 5].small += numbers[i];                                                                               \
      if ((at ^ id) & 1) items[(at + id) % 5].number -= i;                                                             \
      plain[at & 15] += *(int *)((ulong)plain + 4 * ((at + id) & 15));                                                 \
    }                                                                                                                  \
    for (int i = 0; i < 32; i++) sum = sum * 31 + numbers[i];                                                          \
    for (int i = 0; i < 7; i++) sum = sum * 31 + (int)points[i].x + 3 * (int)points[i].y + 5 * (int)points[i].z;       \
    for (int i = 0; i < 9; i++) sum = sum * 31 + (int)longs[i] + 7 * (int)(longs[i] >> 32);                            \
    for (int i = 0; i < 24; i++) sum = sum * 31 + bytes[i];                                                            \
    for (int i = 0; i < 5; i++) sum = sum * 31 + items[i].number + 3 * items[i].small + 5 * items[i].letter;           \
    for (int i = 0; i < 16; i++) sum = sum * 31 + plain[i];                                                            \
    out[id] = sum;                                                                                                     \
  }

kernel void compiler_private_arrays(global const int *in, global int *out) BODY

__attribute__((intel_reqd_sub_group_size(8))) kernel void private_arrays_8(global const int *in, global int *out) BODY
