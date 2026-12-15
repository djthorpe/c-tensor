// Checks convolution and max pooling against values worked out by hand, and
// that image layers which don't fit together are rejected.

#include <stdio.h>
#include <tensor/tensor.h>
#include <tensor/nn.h>

static int failures = 0;
static tensor_pool_t *pool;
static tensor_math_rand_generator_t *rng;

static void check(const char *name, bool ok)
{
    printf("%s %s\n", ok ? "ok  " : "FAIL", name);
    failures += !ok;
}

static bool equals(tensor_t *t, uint32_t n, const float *want)
{
    if (t == NULL || tensor_nelems(t) != n)
    {
        return false;
    }
    for (uint32_t i = 0; i < n; i++)
    {
        if (tensor_data(t)[i] != want[i])
        {
            return false;
        }
    }
    return true;
}

// A network fails to build if nn_forward returns NULL
static bool rejected(nn_t *net)
{
    return nn_forward(pool, net, tensor_mat(pool, 1, 16, NULL)) == NULL;
}

int main(void)
{
    pool = tensor_pool_create(1 << 20);
    rng = tensor_math_rand_generator_create(pool, 1);

    // 1 2 3
    // 4 5 6
    // 7 8 9
    tensor_t *x = tensor_create(pool, (uint32_t[]){1, 3, 3, 1, 0}, (float[]){1, 2, 3, 4, 5, 6, 7, 8, 9});

    // Two filters. The first takes the pixel to the left, and the second the
    // pixel above minus the centre. Beyond the edges is zero.
    tensor_t *w = tensor_create(pool, (uint32_t[]){3, 3, 1, 2, 0}, (float[]){
        0, 0,   0, 1,   0, 0,
        1, 0,   0, -1,  0, 0,
        0, 0,   0, 0,   0, 0,
    });
    check("conv2d", equals(tensor_conv2d(pool, x, w), 18, (float[]){
        0, -1,  1, -2,  2, -3,
        0, -3,  4, -3,  5, -3,
        0, -3,  7, -3,  8, -3,
    }));
    check("conv2d: channels must match", tensor_conv2d(pool, x, tensor_create(pool, (uint32_t[]){3, 3, 2, 1, 0}, NULL)) == NULL);

    // 2 rows of 5, with 2 channels. The last column doesn't fill a block.
    tensor_t *y = tensor_create(pool, (uint32_t[]){1, 2, 5, 2, 0}, (float[]){
        1, -1,  2, -2,  5, -5,  0, -9,  99, 99,
        4, -4,  3, -3,  6, -6,  7, -7,  99, 99,
    });
    check("maxpool2d", equals(tensor_maxpool2d(pool, y, 2), 4, (float[]){4, -1, 7, -5}));
    check("maxpool2d: larger than the image", tensor_maxpool2d(pool, y, 3) == NULL);

    // Layers
    nn_t *net = nn_create(pool, rng);
    nn_image(net, 4, 4, 1);
    nn_conv2d(net, 1, 3, 3);
    nn_maxpool2d(net, 2);
    nn_flatten(net);
    nn_linear(net, 12, 5);
    tensor_t *out = nn_forward(pool, net, tensor_mat(pool, 2, 16, NULL));
    check("layers: fit together", out != NULL && tensor_dim(out, 0) == 2 && tensor_dim(out, 1) == 5);

    net = nn_create(pool, rng);
    nn_conv2d(net, 1, 3, 3);
    check("layers: conv2d without an image", rejected(net));

    net = nn_create(pool, rng);
    nn_image(net, 4, 4, 1);
    nn_conv2d(net, 2, 3, 3);
    check("layers: conv2d with the wrong channels", rejected(net));

    net = nn_create(pool, rng);
    nn_image(net, 4, 4, 1);
    nn_linear(net, 16, 2);
    check("layers: linear without flatten", rejected(net));

    net = nn_create(pool, rng);
    nn_image(net, 4, 4, 1);
    nn_flatten(net);
    nn_linear(net, 15, 2);
    check("layers: linear of the wrong size", rejected(net));

    net = nn_create(pool, rng);
    nn_image(net, 4, 4, 1);
    nn_conv2d(net, 1, 0, 3);
    nn_print(net);
    check("layers: conv2d with no filters", rejected(net));

    net = nn_create(pool, rng);
    nn_linear(net, 16, 0);
    nn_print(net);
    check("layers: linear with no outputs", rejected(net));

    net = nn_create(pool, rng);
    nn_image(net, 1, 1, 1);
    check("layers: scalar input to an image", nn_forward(pool, net, tensor_scalar(pool, 1)) == NULL);

    tensor_pool_destroy(pool);
    return failures ? 1 : 0;
}
