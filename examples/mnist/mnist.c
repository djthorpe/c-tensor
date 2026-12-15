// Reads the IDX files which MNIST comes in.
//
// An IDX file is a short header, then the values, one byte each:
//
//   byte  0-1   zero
//   byte  2     type of the values: 8 means unsigned byte
//   byte  3     number of dimensions
//   then        the size of each dimension, as 4 bytes, biggest byte first
//   then        the values, row-major, the same order as a tensor

#include <stdio.h>
#include <stdlib.h>
#include "mnist.h"

// Read a file's values, checking its shape. dims[0] is set from the file; the
// other dimensions must match. Returns a buffer to free, or NULL on error.
static uint8_t *idx_read(const char *dir, const char *file, uint8_t ndims, uint32_t *dims)
{
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s", dir, file);
    FILE *f = fopen(path, "rb");
    if (f == NULL)
    {
        fprintf(stderr, "%s: can't open (run \"make mnist-data\" to download it)\n", path);
        return NULL;
    }

    uint8_t *values = NULL;
    uint8_t header[4], size[4];
    bool ok = fread(header, 1, 4, f) == 4 && header[0] == 0 && header[1] == 0 && header[2] == 8 && header[3] == ndims;
    size_t nelems = 1;
    for (uint8_t i = 0; ok && i < ndims; i++)
    {
        if (fread(size, 1, 4, f) != 4)
        {
            ok = false;
            break;
        }
        uint32_t dim = (uint32_t)size[0] << 24 | (uint32_t)size[1] << 16 | (uint32_t)size[2] << 8 | size[3];
        if (i == 0)
        {
            dims[0] = dim;
            ok = dim > 0 && dim <= 1000000;
        }
        ok = ok && dim == dims[i];
        nelems *= dim;
    }
    if (ok)
    {
        values = malloc(nelems);
        ok = values != NULL && fread(values, 1, nelems, f) == nelems;
    }
    fclose(f);
    if (!ok)
    {
        fprintf(stderr, "%s: not the IDX file expected, or cut short\n", path);
        free(values);
        return NULL;
    }
    return values;
}

bool mnist_load(tensor_pool_t *pool, const char *dir, const char *name, mnist_t *set)
{
    char file[64];
    uint32_t image_dims[] = {0, MNIST_SIZE, MNIST_SIZE, 0};
    uint32_t label_dims[] = {0, 0};

    snprintf(file, sizeof(file), "%s-images-idx3-ubyte", name);
    uint8_t *pixels = idx_read(dir, file, 3, image_dims);
    snprintf(file, sizeof(file), "%s-labels-idx1-ubyte", name);
    uint8_t *digits = idx_read(dir, file, 1, label_dims);

    bool ok = pixels != NULL && digits != NULL;
    if (ok && image_dims[0] != label_dims[0])
    {
        fprintf(stderr, "%s: %u images but %u labels\n", name, image_dims[0], label_dims[0]);
        ok = false;
    }
    if (ok)
    {
        set->count = image_dims[0];
        set->images = tensor_create(pool, image_dims, NULL);
        set->labels = tensor_create_int32(pool, label_dims, NULL);
        ok = set->images != NULL && set->labels != NULL;
        if (!ok)
        {
            fprintf(stderr, "%s: out of memory\n", name);
        }
    }
    if (ok)
    {
        // Bytes 0-255 become floats 0-1
        float *x = tensor_data(set->images);
        for (uint32_t i = 0; i < tensor_nelems(set->images); i++)
        {
            x[i] = pixels[i] / 255.0f;
        }
        int32_t *y = tensor_data_int32(set->labels);
        for (uint32_t i = 0; ok && i < set->count; i++)
        {
            y[i] = digits[i];
            if (digits[i] >= MNIST_DIGITS)
            {
                fprintf(stderr, "%s: label %u is %u, not a digit\n", name, i, digits[i]);
                ok = false;
            }
        }
    }
    free(pixels);
    free(digits);
    return ok;
}
