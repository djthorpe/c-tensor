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
#include <string.h>
#include "mnist.h"

// Images per batch when measuring accuracy
#define TEST_BATCH 500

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

// Swap two blocks of memory of up to one image
static void swap(void *a, void *b, size_t size)
{
    float tmp[MNIST_PIXELS];
    memcpy(tmp, a, size);
    memcpy(a, b, size);
    memcpy(b, tmp, size);
}

// Put the images in a random order, keeping each with its label: swap each
// one with a random one at or before it
void mnist_shuffle(mnist_t *set, tensor_math_rand_generator_t *rng)
{
    float *x = tensor_data(set->images);
    int32_t *y = tensor_data_int32(set->labels);
    for (uint32_t i = set->count - 1; i > 0; i--)
    {
        uint32_t j = (uint32_t)(tensor_math_rand_uint64(rng) % (i + 1));
        if (i != j)
        {
            swap(x + (size_t)i * MNIST_PIXELS, x + (size_t)j * MNIST_PIXELS, MNIST_PIXELS * sizeof(float));
            swap(y + i, y + j, sizeof(int32_t));
        }
    }
}

tensor_t *mnist_batch(tensor_pool_t *pool, mnist_t *set, uint32_t start, uint32_t n)
{
    tensor_t *images = tensor_slice(pool, set->images, start, n);              // [n,28,28]
    return tensor_reshape(pool, images, (uint32_t[]){n, MNIST_PIXELS, 0}); // [n,784]
}

// Fraction of images whose highest logit is the right digit
float mnist_accuracy(tensor_pool_t *pool, nn_t *net, mnist_t *set)
{
    uint32_t right = 0;
    for (uint32_t i = 0; i < set->count; i += TEST_BATCH)
    {
        uint32_t n = set->count - i < TEST_BATCH ? set->count - i : TEST_BATCH;
        tensor_pool_zero(pool);
        tensor_t *predicted = tensor_argmax(pool, nn_forward(pool, net, mnist_batch(pool, set, i, n)));
        if (predicted == NULL)
        {
            return 0;
        }
        for (uint32_t j = 0; j < n; j++)
        {
            right += tensor_data_int32(predicted)[j] == tensor_data_int32(set->labels)[i + j];
        }
    }
    return (float)right / set->count;
}

// Draw an image with characters. They're about twice as tall as they are
// wide, so each stands for two pixels, one above the other.
void mnist_draw(mnist_t *set, uint32_t i)
{
    const float *pixels = tensor_data(set->images) + (size_t)i * MNIST_PIXELS;
    const char shades[] = " .:+#@";
    for (int y = 0; y < MNIST_SIZE; y += 2)
    {
        printf("  ");
        for (int x = 0; x < MNIST_SIZE; x++)
        {
            float ink = (pixels[y * MNIST_SIZE + x] + pixels[(y + 1) * MNIST_SIZE + x]) / 2;
            putchar(shades[(int)(ink * 5 + 0.5f)]);
        }
        printf("\n");
    }
}
