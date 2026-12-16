#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor/gguf.h>
#include "tensor_private.h"
#include "kernel/cpu/kernels.h"

// GGUF numbers are little-endian, as are nearly all computers now. That lets
// this code copy values between memory and the file as they are.
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "gguf.c needs a little-endian computer"
#endif

///////////////////////////////////////////////////////////////////////////////
// THE FORMAT
//
//   "GGUF"             4 bytes
//   version            uint32, 3
//   number of tensors  uint64
//   number of metadata uint64
//   each metadata:     key (string), type (uint32), value
//   each tensor:       name (string), number of dimensions (uint32),
//                      dimensions (uint64 each), type (uint32),
//                      offset of its values (uint64)
//   padding            zeros, up to a multiple of the alignment
//   values             each tensor's, also padded to the alignment. Offsets
//                      count from the start of this part.
//
// A string is its length (uint64), then that many bytes with no zero at the
// end. Dimensions are listed fastest-changing first, the reverse of ours: a
// matrix of 2 rows and 3 columns is written as 3, 2. The values are in the same
// order either way.

#define GGUF_MAGIC "GGUF"
#define GGUF_VERSION 3
#define GGUF_ALIGNMENT 32

// Limits, to reject damaged files early
#define GGUF_MAX_ENTRIES 65536
#define GGUF_MAX_KEY 65535
#define GGUF_MAX_NAME 63
#define GGUF_MAX_NESTING 4

// How many names to try for a temporary file
#define GGUF_MAX_TEMPORARY 100

typedef enum
{
    GGUF_UINT8 = 0,
    GGUF_INT8,
    GGUF_UINT16,
    GGUF_INT16,
    GGUF_UINT32,
    GGUF_INT32,
    GGUF_FLOAT32,
    GGUF_BOOL,
    GGUF_STRING,
    GGUF_ARRAY,
    GGUF_UINT64,
    GGUF_INT64,
    GGUF_FLOAT64,
    GGUF_TYPES,
} gguf_type_t;

// The size of each type of value in the file, or zero if it varies
static const uint8_t gguf_type_size[GGUF_TYPES] = {
    [GGUF_UINT8] = 1,
    [GGUF_INT8] = 1,
    [GGUF_UINT16] = 2,
    [GGUF_INT16] = 2,
    [GGUF_UINT32] = 4,
    [GGUF_INT32] = 4,
    [GGUF_FLOAT32] = 4,
    [GGUF_BOOL] = 1,
    [GGUF_UINT64] = 8,
    [GGUF_INT64] = 8,
    [GGUF_FLOAT64] = 8,
};

// The types of tensor we can read, with GGUF's numbers for them
static const struct
{
    uint32_t type;
    const char *name;
} gguf_tensor_types[] = {
    [TENSOR_FLOAT32] = {0, "float32"},
    [TENSOR_INT32] = {26, "int32"},
    [TENSOR_FLOAT16] = {1, "float16"},
    [TENSOR_Q8] = {8, "Q8_0"},
    [TENSOR_Q4] = {2, "Q4_0"},
};
#define GGUF_TENSOR_TYPES (sizeof(gguf_tensor_types) / sizeof(gguf_tensor_types[0]))

typedef struct gguf_meta
{
    const char *key;
    gguf_type_t type;
    union
    {
        uint64_t u; // Unsigned integers, bool, and the length of an array
        int64_t i;  // Signed integers
        double f;   // Floats
        const char *s;
    };
    const char **strings; // [u] for an array of strings. NULL for others, which are skipped.
    struct gguf_meta *next;
} gguf_meta_t;

typedef struct gguf_tensor
{
    const char *name;
    tensor_t *t;
    uint64_t offset;
    struct gguf_tensor *next;
} gguf_tensor_t;

struct tensor_gguf_instance
{
    tensor_pool_t *pool;

    // Linked lists, in file order. last points to where the next one goes.
    gguf_meta_t *meta, **last_meta;
    gguf_tensor_t *tensors, **last_tensor;
    uint32_t nmeta, ntensors;
};

///////////////////////////////////////////////////////////////////////////////
// CONTENTS

tensor_gguf_t *tensor_gguf_create(tensor_pool_t *pool)
{
    tensor_gguf_t *gguf = tensor_pool_alloc(pool, sizeof(tensor_gguf_t), NULL);
    if (gguf != NULL)
    {
        gguf->pool = pool;
        gguf->last_meta = &gguf->meta;
        gguf->last_tensor = &gguf->tensors;
    }
    return gguf;
}

static char *gguf_strdup(tensor_pool_t *pool, const char *s)
{
    char *copy = tensor_pool_alloc(pool, strlen(s) + 1, NULL);
    return copy ? strcpy(copy, s) : NULL;
}

static gguf_meta_t *gguf_find_meta(tensor_gguf_t *gguf, const char *key)
{
    for (gguf_meta_t *m = gguf->meta; m != NULL; m = m->next)
    {
        if (strcmp(m->key, key) == 0)
        {
            return m;
        }
    }
    return NULL;
}

static gguf_tensor_t *gguf_find_tensor(tensor_gguf_t *gguf, const char *name)
{
    for (gguf_tensor_t *e = gguf->tensors; e != NULL; e = e->next)
    {
        if (strcmp(e->name, name) == 0)
        {
            return e;
        }
    }
    return NULL;
}

// Add an entry for a key, which must last as long as the pool
static gguf_meta_t *gguf_add_meta(tensor_gguf_t *gguf, const char *key, gguf_type_t type)
{
    if (key == NULL || gguf->nmeta == GGUF_MAX_ENTRIES || gguf_find_meta(gguf, key) != NULL)
    {
        return NULL;
    }
    gguf_meta_t *m = tensor_pool_alloc(gguf->pool, sizeof(gguf_meta_t), NULL);
    if (m != NULL)
    {
        m->key = key;
        m->type = type;
        *gguf->last_meta = m;
        gguf->last_meta = &m->next;
        gguf->nmeta++;
    }
    return m;
}

static gguf_tensor_t *gguf_add_tensor(tensor_gguf_t *gguf, const char *name, tensor_t *t)
{
    if (name == NULL || gguf->ntensors == GGUF_MAX_ENTRIES || gguf_find_tensor(gguf, name) != NULL)
    {
        return NULL;
    }
    gguf_tensor_t *e = tensor_pool_alloc(gguf->pool, sizeof(gguf_tensor_t), NULL);
    if (e != NULL)
    {
        e->name = name;
        e->t = t;
        *gguf->last_tensor = e;
        gguf->last_tensor = &e->next;
        gguf->ntensors++;
    }
    return e;
}

// Copy the key and add an entry for it
static gguf_meta_t *gguf_set(tensor_gguf_t *gguf, const char *key, gguf_type_t type)
{
    if (gguf == NULL || key == NULL || key[0] == 0 || strlen(key) > GGUF_MAX_KEY || gguf_find_meta(gguf, key) != NULL)
    {
        return NULL;
    }
    return gguf_add_meta(gguf, gguf_strdup(gguf->pool, key), type);
}

bool tensor_gguf_set_string(tensor_gguf_t *gguf, const char *key, const char *value)
{
    const char *copy = gguf && value ? gguf_strdup(gguf->pool, value) : NULL;
    gguf_meta_t *m = copy ? gguf_set(gguf, key, GGUF_STRING) : NULL;
    if (m != NULL)
    {
        m->s = copy;
    }
    return m != NULL;
}

bool tensor_gguf_set_strings(tensor_gguf_t *gguf, const char *key, const char *const *values, uint32_t count)
{
    if (gguf == NULL || (values == NULL && count > 0))
    {
        return false;
    }
    // One more than needed, so that an empty list isn't NULL
    const char **copy = tensor_pool_alloc(gguf->pool, ((size_t)count + 1) * sizeof(char *), NULL);
    for (uint32_t i = 0; copy != NULL && i < count; i++)
    {
        copy[i] = values[i] ? gguf_strdup(gguf->pool, values[i]) : NULL;
        if (copy[i] == NULL)
        {
            return false;
        }
    }
    gguf_meta_t *m = copy ? gguf_set(gguf, key, GGUF_ARRAY) : NULL;
    if (m != NULL)
    {
        m->u = count;
        m->strings = copy;
    }
    return m != NULL;
}

bool tensor_gguf_set_uint32(tensor_gguf_t *gguf, const char *key, uint32_t value)
{
    gguf_meta_t *m = gguf_set(gguf, key, GGUF_UINT32);
    if (m != NULL)
    {
        m->u = value;
    }
    return m != NULL;
}

bool tensor_gguf_set_float32(tensor_gguf_t *gguf, const char *key, float value)
{
    gguf_meta_t *m = gguf_set(gguf, key, GGUF_FLOAT32);
    if (m != NULL)
    {
        m->f = value;
    }
    return m != NULL;
}

bool tensor_gguf_add(tensor_gguf_t *gguf, const char *name, tensor_t *t)
{
    if (gguf == NULL || name == NULL || t == NULL || name[0] == 0 || strlen(name) > GGUF_MAX_NAME || gguf_find_tensor(gguf, name) != NULL)
    {
        return false;
    }
    return gguf_add_tensor(gguf, gguf_strdup(gguf->pool, name), t) != NULL;
}

const char *tensor_gguf_get_string(tensor_gguf_t *gguf, const char *key)
{
    gguf_meta_t *m = gguf ? gguf_find_meta(gguf, key) : NULL;
    return m != NULL && m->type == GGUF_STRING ? m->s : NULL;
}

const char *const *tensor_gguf_get_strings(tensor_gguf_t *gguf, const char *key, uint32_t *count)
{
    gguf_meta_t *m = gguf ? gguf_find_meta(gguf, key) : NULL;
    if (m == NULL || m->type != GGUF_ARRAY || m->strings == NULL)
    {
        return NULL;
    }
    *count = (uint32_t)m->u;
    return m->strings;
}

bool tensor_gguf_get_uint32(tensor_gguf_t *gguf, const char *key, uint32_t *value)
{
    gguf_meta_t *m = gguf ? gguf_find_meta(gguf, key) : NULL;
    if (m == NULL)
    {
        return false;
    }
    switch (m->type)
    {
    case GGUF_INT8:
    case GGUF_INT16:
    case GGUF_INT32:
    case GGUF_INT64:
        if (m->i < 0 || m->i > UINT32_MAX)
        {
            return false;
        }
        *value = (uint32_t)m->i;
        return true;
    case GGUF_UINT8:
    case GGUF_UINT16:
    case GGUF_UINT32:
    case GGUF_UINT64:
        if (m->u > UINT32_MAX)
        {
            return false;
        }
        *value = (uint32_t)m->u;
        return true;
    default:
        return false;
    }
}

bool tensor_gguf_get_float32(tensor_gguf_t *gguf, const char *key, float *value)
{
    gguf_meta_t *m = gguf ? gguf_find_meta(gguf, key) : NULL;
    if (m == NULL || (m->type != GGUF_FLOAT32 && m->type != GGUF_FLOAT64))
    {
        return false;
    }
    *value = (float)m->f;
    return true;
}

tensor_t *tensor_gguf_get(tensor_gguf_t *gguf, const char *name)
{
    gguf_tensor_t *e = gguf ? gguf_find_tensor(gguf, name) : NULL;
    return e ? e->t : NULL;
}

// The alignment of the values: general.alignment, or 32 if it isn't set.
// Returns zero if it's not allowed.
static uint32_t gguf_alignment(tensor_gguf_t *gguf)
{
    uint32_t alignment = GGUF_ALIGNMENT;
    if (gguf_find_meta(gguf, "general.alignment") != NULL &&
        (!tensor_gguf_get_uint32(gguf, "general.alignment", &alignment) || alignment % 8 != 0))
    {
        return 0;
    }
    return alignment;
}

void tensor_gguf_print(tensor_gguf_t *gguf)
{
    if (gguf == NULL)
    {
        printf("gguf: NULL\n");
        return;
    }
    for (gguf_meta_t *m = gguf->meta; m != NULL; m = m->next)
    {
        printf("  %-28s ", m->key);
        switch (m->type)
        {
        case GGUF_STRING:
            printf("\"%s\"\n", m->s);
            break;
        case GGUF_ARRAY:
            printf("(array of %" PRIu64 "%s)\n", m->u, m->strings ? " strings" : ", not loaded");
            break;
        case GGUF_BOOL:
            printf("%s\n", m->u ? "true" : "false");
            break;
        case GGUF_FLOAT32:
        case GGUF_FLOAT64:
            printf("%g\n", m->f);
            break;
        case GGUF_INT8:
        case GGUF_INT16:
        case GGUF_INT32:
        case GGUF_INT64:
            printf("%" PRId64 "\n", m->i);
            break;
        default:
            printf("%" PRIu64 "\n", m->u);
            break;
        }
    }
    for (gguf_tensor_t *e = gguf->tensors; e != NULL; e = e->next)
    {
        printf("  %-28s %s [", e->name, gguf_tensor_types[e->t->dtype].name);
        for (uint8_t i = 0; i < e->t->ndims; i++)
        {
            printf(i ? ",%u" : "%u", e->t->dims[i]);
        }
        printf("]\n");
    }
}

///////////////////////////////////////////////////////////////////////////////
// WRITE

// A file being written. After an error, every later write does nothing, so it
// only needs checking once at the end.
typedef struct
{
    FILE *f;
    uint64_t pos;
    uint32_t alignment;
    bool failed;
} gguf_writer_t;

static void put(gguf_writer_t *w, const void *data, size_t size)
{
    if (!w->failed && size > 0 && fwrite(data, 1, size, w->f) != size)
    {
        w->failed = true;
    }
    w->pos += size;
}

static void put_uint32(gguf_writer_t *w, uint32_t value)
{
    put(w, &value, sizeof(value));
}

static void put_uint64(gguf_writer_t *w, uint64_t value)
{
    put(w, &value, sizeof(value));
}

static void put_string(gguf_writer_t *w, const char *s)
{
    put_uint64(w, strlen(s));
    put(w, s, strlen(s));
}

static uint64_t align(uint64_t pos, uint64_t alignment)
{
    return (pos + alignment - 1) / alignment * alignment;
}

static void put_padding(gguf_writer_t *w)
{
    static const uint8_t zeros[GGUF_ALIGNMENT];
    uint64_t left = align(w->pos, w->alignment) - w->pos;
    while (left > 0)
    {
        size_t size = left < sizeof(zeros) ? left : sizeof(zeros);
        put(w, zeros, size);
        left -= size;
    }
}

static void put_contents(gguf_writer_t *w, tensor_gguf_t *gguf)
{
    put(w, GGUF_MAGIC, 4);
    put_uint32(w, GGUF_VERSION);
    put_uint64(w, gguf->ntensors);
    put_uint64(w, gguf->nmeta);

    for (gguf_meta_t *m = gguf->meta; m != NULL; m = m->next)
    {
        put_string(w, m->key);
        put_uint32(w, m->type);
        if (m->type == GGUF_STRING)
        {
            put_string(w, m->s);
        }
        else if (m->type == GGUF_ARRAY)
        {
            put_uint32(w, GGUF_STRING);
            put_uint64(w, m->u);
            for (uint64_t i = 0; i < m->u; i++)
            {
                put_string(w, m->strings[i]);
            }
        }
        else if (m->type == GGUF_FLOAT32)
        {
            float value = (float)m->f;
            put(w, &value, sizeof(value));
        }
        else if (m->type == GGUF_FLOAT64)
        {
            put(w, &m->f, sizeof(m->f));
        }
        else
        {
            // The low bytes come first, so this works for every integer size
            put(w, &m->u, gguf_type_size[m->type]);
        }
    }

    uint64_t offset = 0;
    for (gguf_tensor_t *e = gguf->tensors; e != NULL; e = e->next)
    {
        tensor_t *t = e->t;
        put_string(w, e->name);
        put_uint32(w, t->ndims);
        for (uint8_t i = t->ndims; i > 0; i--)
        {
            put_uint64(w, t->dims[i - 1]);
        }
        put_uint32(w, gguf_tensor_types[t->dtype].type);
        put_uint64(w, offset);
        offset = align(offset + tensor_bytes(t), w->alignment);
    }

    put_padding(w);
    for (gguf_tensor_t *e = gguf->tensors; e != NULL; e = e->next)
    {
        put(w, e->t->packed, tensor_bytes(e->t));
        put_padding(w);
    }
}

// Create a file next to path, to write to before swapping it in. Sets tmp to
// its name. "x" only creates new files, so this can't write over another file,
// follow a link, or share one with another program saving to the same path.
static FILE *open_temporary(const char *path, char *tmp, size_t size)
{
    FILE *f = NULL;
    errno = EEXIST;
    for (int i = 0; f == NULL && errno == EEXIST && i < GGUF_MAX_TEMPORARY; i++)
    {
        snprintf(tmp, size, "%s.%d.tmp", path, i);
        f = fopen(tmp, "wbx");
    }
    return f;
}

bool tensor_gguf_write(tensor_gguf_t *gguf, const char *path)
{
    if (gguf == NULL || path == NULL)
    {
        return false;
    }
    for (gguf_meta_t *m = gguf->meta; m != NULL; m = m->next)
    {
        if (m->type == GGUF_ARRAY && m->strings == NULL)
        {
            fprintf(stderr, "gguf: %s: can't write %s, as only arrays of strings are loaded\n", path, m->key);
            return false;
        }
    }

    uint32_t alignment = gguf_alignment(gguf);
    if (alignment == 0)
    {
        fprintf(stderr, "gguf: %s: can't write: general.alignment must be a multiple of 8\n", path);
        return false;
    }

    // Write to another name first, then swap it in once it's complete
    size_t size = strlen(path) + 16;
    char *tmp = malloc(size);
    if (tmp == NULL)
    {
        return false;
    }
    gguf_writer_t w = {.f = open_temporary(path, tmp, size), .alignment = alignment};
    bool ok = w.f != NULL;
    if (ok)
    {
        put_contents(&w, gguf);
        ok = fclose(w.f) == 0 && !w.failed && rename(tmp, path) == 0;
    }
    if (!ok)
    {
        fprintf(stderr, "gguf: %s: can't write: %s\n", path, strerror(errno));
        if (w.f != NULL)
        {
            remove(tmp);
        }
    }
    free(tmp);
    return ok;
}

///////////////////////////////////////////////////////////////////////////////
// READ
//
// Nothing in the file is trusted. Every length is compared with what's left of
// the file before it's used.

typedef struct
{
    FILE *f;
    const char *path;
    uint64_t pos;
    uint64_t size;
} gguf_reader_t;

static bool bad(gguf_reader_t *r, const char *message)
{
    fprintf(stderr, "gguf: %s: %s\n", r->path, message);
    return false;
}

static bool get(gguf_reader_t *r, void *data, uint64_t size)
{
    if (size > r->size - r->pos || fread(data, 1, size, r->f) != size)
    {
        return bad(r, "the file is cut short");
    }
    r->pos += size;
    return true;
}

static bool seek(gguf_reader_t *r, uint64_t pos)
{
    if (pos > r->size || fseek(r->f, (long)pos, SEEK_SET) != 0)
    {
        return bad(r, "the file is cut short");
    }
    r->pos = pos;
    return true;
}

// Read a string of up to max bytes, with a zero added at the end. key is set
// for names, which can't be empty or have a zero inside.
static char *get_string(gguf_reader_t *r, tensor_pool_t *pool, uint64_t max, bool key)
{
    uint64_t len;
    if (!get(r, &len, sizeof(len)))
    {
        return NULL;
    }
    if (len > max || len > r->size - r->pos)
    {
        bad(r, "a string is too long");
        return NULL;
    }
    char *s = tensor_pool_alloc(pool, len + 1, NULL);
    if (s == NULL)
    {
        bad(r, "the pool is full");
        return NULL;
    }
    if (!get(r, s, len))
    {
        return NULL;
    }
    if (key && (len == 0 || strlen(s) != len))
    {
        bad(r, "a name is empty, or has a zero in it");
        return NULL;
    }
    return s;
}

// Move past an array, and return its length in count
static bool skip_array(gguf_reader_t *r, uint64_t *count, int depth)
{
    uint32_t type;
    if (!get(r, &type, sizeof(type)) || !get(r, count, sizeof(*count)))
    {
        return false;
    }
    if (type >= GGUF_TYPES || depth == GGUF_MAX_NESTING)
    {
        return bad(r, "an array has an unknown type, or is nested too deeply");
    }
    uint64_t left = r->size - r->pos;
    if (gguf_type_size[type] > 0)
    {
        return *count <= left / gguf_type_size[type] ? seek(r, r->pos + *count * gguf_type_size[type]) : bad(r, "an array is too long");
    }
    // Strings and arrays each take at least 8 bytes
    if (*count > left / 8)
    {
        return bad(r, "an array is too long");
    }
    for (uint64_t i = 0; i < *count; i++)
    {
        uint64_t len;
        if (type == GGUF_ARRAY)
        {
            if (!skip_array(r, &len, depth + 1))
            {
                return false;
            }
        }
        else if (!get(r, &len, sizeof(len)))
        {
            return false;
        }
        else if (len > r->size - r->pos)
        {
            return bad(r, "a string is too long");
        }
        else if (!seek(r, r->pos + len))
        {
            return false;
        }
    }
    return true;
}

// Read an array if it's one of strings, or move past it if it isn't
static bool read_array(gguf_reader_t *r, tensor_pool_t *pool, gguf_meta_t *m)
{
    uint64_t start = r->pos;
    uint32_t type;
    if (!get(r, &type, sizeof(type)))
    {
        return false;
    }
    if (type != GGUF_STRING)
    {
        return seek(r, start) && skip_array(r, &m->u, 0);
    }
    if (!get(r, &m->u, sizeof(m->u)))
    {
        return false;
    }
    // Each takes at least 8 bytes
    if (m->u > (r->size - r->pos) / 8 || m->u >= UINT32_MAX)
    {
        return bad(r, "an array is too long");
    }
    m->strings = tensor_pool_alloc(pool, (m->u + 1) * sizeof(char *), NULL);
    if (m->strings == NULL)
    {
        return bad(r, "the pool is full");
    }
    bool zero = false;
    for (uint64_t i = 0; i < m->u; i++)
    {
        uint64_t before = r->pos + sizeof(uint64_t);
        m->strings[i] = get_string(r, pool, UINT64_MAX, false);
        if (m->strings[i] == NULL)
        {
            return false;
        }
        zero = zero || strlen(m->strings[i]) != r->pos - before;
    }
    if (zero)
    {
        // A string with a zero in it would seem to end there, so skip the list
        m->strings = NULL;
    }
    return true;
}

static bool read_meta(gguf_reader_t *r, tensor_gguf_t *gguf)
{
    uint32_t type;
    const char *key = get_string(r, gguf->pool, GGUF_MAX_KEY, true);
    if (key == NULL || !get(r, &type, sizeof(type)))
    {
        return false;
    }
    if (type >= GGUF_TYPES)
    {
        return bad(r, "metadata has an unknown type");
    }
    gguf_meta_t *m = gguf_add_meta(gguf, key, type);
    if (m == NULL)
    {
        return bad(r, "a metadata key is repeated, or the pool is full");
    }
    switch (m->type)
    {
    case GGUF_STRING:
        m->s = get_string(r, gguf->pool, UINT64_MAX, false);
        return m->s != NULL;
    case GGUF_ARRAY:
        return read_array(r, gguf->pool, m);
    case GGUF_FLOAT32:
    {
        float value;
        if (!get(r, &value, sizeof(value)))
        {
            return false;
        }
        m->f = value;
        return true;
    }
    case GGUF_INT8:
    case GGUF_INT16:
    case GGUF_INT32:
    {
        // Put the value at the top of 64 bits, then shift it down, so the sign
        // is kept
        uint64_t value = 0;
        int bits = 8 * gguf_type_size[type];
        if (!get(r, &value, gguf_type_size[type]))
        {
            return false;
        }
        m->i = (int64_t)(value << (64 - bits)) >> (64 - bits);
        return true;
    }
    default:
        return get(r, &m->u, gguf_type_size[type]);
    }
}

// Read a tensor's name, shape and position. Its values are read later.
static bool read_tensor_info(gguf_reader_t *r, tensor_gguf_t *gguf)
{
    uint32_t ndims, type, dims[TENSOR_MAX_DIMS];
    uint64_t offset, nelems = 1;
    const char *name = get_string(r, gguf->pool, GGUF_MAX_NAME + 1, true);
    if (name == NULL || !get(r, &ndims, sizeof(ndims)))
    {
        return false;
    }
    if (ndims > TENSOR_MAX_DIMS)
    {
        return bad(r, "a tensor has too many dimensions");
    }
    for (uint32_t i = ndims; i > 0; i--)
    {
        uint64_t dim;
        if (!get(r, &dim, sizeof(dim)))
        {
            return false;
        }
        if (dim == 0 || dim > UINT32_MAX || (nelems *= dim) > UINT32_MAX)
        {
            return bad(r, "a tensor is empty or too large");
        }
        dims[i - 1] = (uint32_t)dim;
    }
    if (!get(r, &type, sizeof(type)) || !get(r, &offset, sizeof(offset)))
    {
        return false;
    }
    uint32_t dtype = 0;
    while (dtype < GGUF_TENSOR_TYPES && gguf_tensor_types[dtype].type != type)
    {
        dtype++;
    }
    if (dtype == GGUF_TENSOR_TYPES)
    {
        fprintf(stderr, "gguf: %s: tensor %s has type %u, which isn't supported\n", r->path, name, type);
        return false;
    }
    if (!tensor_fits(dtype, (uint8_t)ndims, dims))
    {
        return bad(r, "a tensor's rows aren't a whole number of blocks");
    }
    // Check before allocating, so a damaged size can't ask for a huge tensor
    if (cpu_packed_size(dtype, nelems) > r->size - r->pos)
    {
        return bad(r, "a tensor is larger than the file");
    }
    tensor_t *t = tensor_alloc(gguf->pool, dtype, (uint8_t)ndims, dims);
    gguf_tensor_t *e = t ? gguf_add_tensor(gguf, name, t) : NULL;
    if (e == NULL)
    {
        return bad(r, "a tensor's name is repeated, or the pool is full");
    }
    e->offset = offset;
    return true;
}

static bool read_contents(gguf_reader_t *r, tensor_gguf_t *gguf)
{
    char magic[4];
    uint32_t version;
    uint64_t ntensors, nmeta;
    if (!get(r, magic, sizeof(magic)))
    {
        return false;
    }
    if (memcmp(magic, GGUF_MAGIC, sizeof(magic)) != 0)
    {
        return bad(r, "not a GGUF file");
    }
    if (!get(r, &version, sizeof(version)))
    {
        return false;
    }
    // Version 2 differs only in not allowing big-endian files
    if (version != 2 && version != GGUF_VERSION)
    {
        return bad(r, "only little-endian GGUF versions 2 and 3 are supported");
    }
    if (!get(r, &ntensors, sizeof(ntensors)) || !get(r, &nmeta, sizeof(nmeta)))
    {
        return false;
    }
    if (ntensors > GGUF_MAX_ENTRIES || nmeta > GGUF_MAX_ENTRIES)
    {
        return bad(r, "too many tensors or metadata");
    }
    for (uint64_t i = 0; i < nmeta; i++)
    {
        if (!read_meta(r, gguf))
        {
            return false;
        }
    }
    for (uint64_t i = 0; i < ntensors; i++)
    {
        if (!read_tensor_info(r, gguf))
        {
            return false;
        }
    }

    uint32_t alignment = gguf_alignment(gguf);
    if (alignment == 0)
    {
        return bad(r, "general.alignment must be a multiple of 8");
    }
    uint64_t start = align(r->pos, alignment);
    for (gguf_tensor_t *e = gguf->tensors; e != NULL; e = e->next)
    {
        if (e->offset % alignment != 0 || start > r->size || e->offset > r->size - start)
        {
            return bad(r, "a tensor's values are in the wrong place");
        }
        if (!seek(r, start + e->offset) || !get(r, e->t->packed, tensor_bytes(e->t)))
        {
            return false;
        }
    }
    return true;
}

tensor_gguf_t *tensor_gguf_read(tensor_pool_t *pool, const char *path)
{
    tensor_gguf_t *gguf = tensor_gguf_create(pool);
    if (gguf == NULL || path == NULL)
    {
        return NULL;
    }
    gguf_reader_t r = {.f = fopen(path, "rb"), .path = path};
    if (r.f == NULL)
    {
        fprintf(stderr, "gguf: %s: can't open: %s\n", path, strerror(errno));
        return NULL;
    }
    long size = fseek(r.f, 0, SEEK_END) == 0 ? ftell(r.f) : -1;
    bool ok = size >= 0 && fseek(r.f, 0, SEEK_SET) == 0;
    if (!ok)
    {
        bad(&r, "can't find the file's size");
    }
    else
    {
        r.size = (uint64_t)size;
        ok = read_contents(&r, gguf);
    }
    fclose(r.f);
    return ok ? gguf : NULL;
}
