// Checks every operation's backward pass against a numerical estimate.
//
// For each parameter value x, nudge it by +eps and -eps and recompute the
// loss. (loss(x+eps) - loss(x-eps)) / 2eps approximates d(loss)/dx, which is
// what backprop should have put in the gradient.

#include <stdio.h>
#include <math.h>
#include <tensor/tensor.h>

#define MAX_TENSORS 4

typedef struct
{
    const char *name;
    tensor_t *p[MAX_TENSORS]; // parameters, checked
    tensor_t *c[MAX_TENSORS]; // constants, not checked
    tensor_t *(*fn)(tensor_pool_t *pool, tensor_t **p, tensor_t **c);
} gradcheck_t;

static tensor_math_rand_generator_t *rng;
static tensor_pool_t *fixed;

static tensor_t *param(uint32_t rows, uint32_t cols)
{
    uint32_t *dims = rows ? (uint32_t[]){rows, cols, 0} : (uint32_t[]){cols, 0};
    return tensor_param(fixed, tensor_randn(fixed, rng, dims, 1.0f));
}

static tensor_t *constant(uint32_t rows, uint32_t cols)
{
    return tensor_randn(fixed, rng, (uint32_t[]){rows, cols, 0}, 1.0f);
}

// Four dimensions: a batch of images, or a set of filters
static tensor_t *image(uint32_t n, uint32_t rows, uint32_t cols, uint32_t channels)
{
    return tensor_randn(fixed, rng, (uint32_t[]){n, rows, cols, channels, 0}, 1.0f);
}

///////////////////////////////////////////////////////////////////////////////
// LOSS FUNCTIONS
//
// Multiplying by a random constant before summing makes every element's
// gradient different, so a mix-up between elements would show.

static tensor_t *fn_add(tensor_pool_t *pool, tensor_t **p, tensor_t **c)
{
    return tensor_sum(pool, tensor_mul(pool, tensor_add(pool, p[0], p[1]), c[0]));
}

static tensor_t *fn_sub(tensor_pool_t *pool, tensor_t **p, tensor_t **c)
{
    return tensor_sum(pool, tensor_mul(pool, tensor_sub(pool, p[0], p[1]), c[0]));
}

static tensor_t *fn_mul(tensor_pool_t *pool, tensor_t **p, tensor_t **c)
{
    return tensor_sum(pool, tensor_mul(pool, tensor_mul(pool, p[0], p[1]), c[0]));
}

static tensor_t *fn_matmul(tensor_pool_t *pool, tensor_t **p, tensor_t **c)
{
    return tensor_sum(pool, tensor_mul(pool, tensor_matmul(pool, p[0], p[1]), c[0]));
}

static tensor_t *fn_tanh(tensor_pool_t *pool, tensor_t **p, tensor_t **c)
{
    return tensor_sum(pool, tensor_mul(pool, tensor_tanh(pool, p[0]), c[0]));
}

static tensor_t *fn_sigmoid(tensor_pool_t *pool, tensor_t **p, tensor_t **c)
{
    return tensor_sum(pool, tensor_mul(pool, tensor_sigmoid(pool, p[0]), c[0]));
}

static tensor_t *fn_relu(tensor_pool_t *pool, tensor_t **p, tensor_t **c)
{
    return tensor_sum(pool, tensor_mul(pool, tensor_relu(pool, p[0]), c[0]));
}

static tensor_t *fn_gelu(tensor_pool_t *pool, tensor_t **p, tensor_t **c)
{
    return tensor_sum(pool, tensor_mul(pool, tensor_gelu(pool, p[0]), c[0]));
}

static tensor_t *fn_matmul_t(tensor_pool_t *pool, tensor_t **p, tensor_t **c)
{
    return tensor_sum(pool, tensor_mul(pool, tensor_matmul_t(pool, p[0], p[1]), c[0]));
}

// The same matrix to look up rows, and to compare the result with: its gradients
// come from both. As in GPT-2.
static tensor_t *fn_shared(tensor_pool_t *pool, tensor_t **p, tensor_t **c)
{
    tensor_t *x = tensor_tanh(pool, tensor_gather(pool, p[0], c[1]));
    return tensor_sum(pool, tensor_mul(pool, tensor_matmul_t(pool, x, p[0]), c[0]));
}

static tensor_t *fn_mean_square(tensor_pool_t *pool, tensor_t **p, tensor_t **c)
{
    (void)c;
    return tensor_mean(pool, tensor_mul(pool, p[0], p[0]));
}

static tensor_t *fn_mse(tensor_pool_t *pool, tensor_t **p, tensor_t **c)
{
    (void)c;
    return tensor_mse(pool, p[0], p[1]);
}

static tensor_t *fn_softmax(tensor_pool_t *pool, tensor_t **p, tensor_t **c)
{
    return tensor_sum(pool, tensor_mul(pool, tensor_softmax(pool, p[0]), c[0]));
}

static tensor_t *fn_cross_entropy(tensor_pool_t *pool, tensor_t **p, tensor_t **c)
{
    return tensor_cross_entropy(pool, p[0], c[0]);
}

static tensor_t *fn_log_chance(tensor_pool_t *pool, tensor_t **p, tensor_t **c)
{
    return tensor_log_chance(pool, p[0], c[0]);
}

// Two answers from one batch, as when training: the first two rows, then the rest
static tensor_t *fn_prefer(tensor_pool_t *pool, tensor_t **p, tensor_t **c)
{
    tensor_t *better = tensor_log_chance(pool, tensor_slice(pool, p[0], 0, 2), tensor_slice(pool, c[0], 0, 2));
    tensor_t *worse = tensor_log_chance(pool, tensor_slice(pool, p[0], 2, 3), tensor_slice(pool, c[0], 2, 3));
    return tensor_prefer(pool, better, worse, 0.3f, 0.5f);
}

// Two overlapping slices of a tensor in the middle of the graph. The shared
// row is used twice, and tanh must wait for both before passing gradients on.
static tensor_t *fn_slice(tensor_pool_t *pool, tensor_t **p, tensor_t **c)
{
    tensor_t *h = tensor_tanh(pool, p[0]);
    tensor_t *top = tensor_slice(pool, h, 0, 2);
    tensor_t *bottom = tensor_slice(pool, h, 1, 2);
    return tensor_sum(pool, tensor_mul(pool, tensor_mul(pool, top, bottom), c[0]));
}

static tensor_t *fn_reshape(tensor_pool_t *pool, tensor_t **p, tensor_t **c)
{
    tensor_t *h = tensor_reshape(pool, tensor_tanh(pool, p[0]), (uint32_t[]){2, 6, 0});
    return tensor_sum(pool, tensor_mul(pool, h, c[0]));
}

// The same seed every time, so each evaluation drops the same elements
static tensor_t *fn_dropout(tensor_pool_t *pool, tensor_t **p, tensor_t **c)
{
    tensor_math_rand_generator_t *seeded = tensor_math_rand_generator_create(pool, 7);
    return tensor_sum(pool, tensor_mul(pool, tensor_dropout(pool, seeded, p[0], 0.4f), c[0]));
}

static tensor_t *fn_unfold(tensor_pool_t *pool, tensor_t **p, tensor_t **c)
{
    return tensor_sum(pool, tensor_mul(pool, tensor_unfold(pool, p[0], 3), c[0]));
}

static tensor_t *fn_conv2d(tensor_pool_t *pool, tensor_t **p, tensor_t **c)
{
    return tensor_sum(pool, tensor_mul(pool, tensor_conv2d(pool, p[0], p[1]), c[0]));
}

static tensor_t *fn_maxpool2d(tensor_pool_t *pool, tensor_t **p, tensor_t **c)
{
    return tensor_sum(pool, tensor_mul(pool, tensor_maxpool2d(pool, p[0], 2), c[0]));
}

// Row 1 is looked up twice, and row 3 never
static tensor_t *fn_gather(tensor_pool_t *pool, tensor_t **p, tensor_t **c)
{
    return tensor_sum(pool, tensor_mul(pool, tensor_gather(pool, p[0], c[1]), c[0]));
}

static tensor_t *fn_transpose(tensor_pool_t *pool, tensor_t **p, tensor_t **c)
{
    return tensor_sum(pool, tensor_mul(pool, tensor_transpose(pool, p[0], 1, 2), c[0]));
}

static tensor_t *fn_transpose_ends(tensor_pool_t *pool, tensor_t **p, tensor_t **c)
{
    return tensor_sum(pool, tensor_mul(pool, tensor_transpose(pool, p[0], 3, 0), c[0]));
}

static tensor_t *fn_layernorm(tensor_pool_t *pool, tensor_t **p, tensor_t **c)
{
    return tensor_sum(pool, tensor_mul(pool, tensor_layernorm(pool, p[0]), c[0]));
}

static tensor_t *fn_silu(tensor_pool_t *pool, tensor_t **p, tensor_t **c)
{
    return tensor_sum(pool, tensor_mul(pool, tensor_silu(pool, p[0]), c[0]));
}

static tensor_t *fn_rmsnorm(tensor_pool_t *pool, tensor_t **p, tensor_t **c)
{
    return tensor_sum(pool, tensor_mul(pool, tensor_rmsnorm(pool, p[0], 1e-5f), c[0]));
}

static tensor_t *fn_rotate(tensor_pool_t *pool, tensor_t **p, tensor_t **c)
{
    return tensor_sum(pool, tensor_mul(pool, tensor_rotate(pool, p[0], tensor_turns(pool, 5, 3, 4, 100)), c[0]));
}

// One head of attention, with a mask: x is used as queries, keys and values
static tensor_t *fn_attention(tensor_pool_t *pool, tensor_t **p, tensor_t **c)
{
    tensor_t *mask = tensor_mat(pool, 3, 3, (float[]){0, -INFINITY, -INFINITY, 0, 0, -INFINITY, 0, 0, 0});
    tensor_t *scores = tensor_matmul(pool, tensor_matmul(pool, p[0], p[1]), tensor_transpose(pool, p[0], 1, 2));
    tensor_t *weights = tensor_softmax(pool, tensor_add(pool, scores, mask));
    return tensor_sum(pool, tensor_mul(pool, tensor_matmul(pool, weights, p[0]), c[0]));
}

// A two-layer network with a mean squared error loss
static tensor_t *fn_mlp(tensor_pool_t *pool, tensor_t **p, tensor_t **c)
{
    tensor_t *h = tensor_tanh(pool, tensor_add(pool, tensor_matmul(pool, c[0], p[0]), p[1]));
    tensor_t *y = tensor_sigmoid(pool, tensor_add(pool, tensor_matmul(pool, h, p[2]), p[3]));
    tensor_t *d = tensor_sub(pool, y, c[1]);
    return tensor_mean(pool, tensor_mul(pool, d, d));
}

///////////////////////////////////////////////////////////////////////////////

static int check(tensor_pool_t *pool, gradcheck_t *g)
{
    const float eps = 1e-2f, tol = 1e-2f;
    int failures = 0;

    // Analytic gradients, from backprop
    tensor_pool_zero(pool);
    if (!tensor_backward(g->fn(pool, g->p, g->c)))
    {
        printf("FAIL %s: backward failed\n", g->name);
        return 1;
    }

    // Numerical gradients
    float worst = 0;
    for (int i = 0; i < MAX_TENSORS && g->p[i]; i++)
    {
        float *data = tensor_data(g->p[i]);
        float *grad = tensor_grad(g->p[i]);
        for (uint32_t j = 0; j < tensor_nelems(g->p[i]); j++)
        {
            float x = data[j];
            data[j] = x + eps;
            tensor_pool_zero(pool);
            float up = tensor_item(g->fn(pool, g->p, g->c));
            data[j] = x - eps;
            tensor_pool_zero(pool);
            float down = tensor_item(g->fn(pool, g->p, g->c));
            data[j] = x;

            float numeric = (up - down) / (2 * eps);
            float err = fabsf(numeric - grad[j]) / fmaxf(1.0f, fabsf(numeric));
            worst = fmaxf(worst, err);
            if (err > tol)
            {
                printf("FAIL %s: param %d [%u] backprop=%f numeric=%f\n", g->name, i, j, grad[j], numeric);
                failures++;
            }
        }
        tensor_zero_grad(g->p[i]);
    }
    if (failures == 0)
    {
        printf("ok   %-12s worst error %.5f\n", g->name, worst);
    }
    return failures;
}

// Far from zero, the gradient of gelu is 0 or 1, even where x^2 is too large
static bool check_large_gelu(tensor_pool_t *pool)
{
    tensor_t *x = tensor_param(pool, tensor_vec(pool, 6, (float[]){6, -6, 1000, -1000, 1e20f, -1e20f}));
    bool ok = tensor_backward(tensor_sum(pool, tensor_gelu(pool, x)));
    for (uint32_t i = 0; ok && i < 6; i++)
    {
        ok = fabsf(tensor_grad(x)[i] - (i % 2 == 0 ? 1 : 0)) < 1e-6f;
    }
    printf("%s gelu of large numbers\n", ok ? "ok  " : "FAIL");
    return ok;
}

int main(void)
{
    fixed = tensor_pool_create(1 << 20);
    tensor_pool_t *pool = tensor_pool_create(1 << 20);
    rng = tensor_math_rand_generator_create(fixed, 42);

    gradcheck_t checks[] = {
        {"add", {param(3, 2), param(0, 2)}, {constant(3, 2)}, fn_add},
        {"sub", {param(3, 2), param(0, 2)}, {constant(3, 2)}, fn_sub},
        {"mul", {param(3, 2), param(0, 2)}, {constant(3, 2)}, fn_mul},
        {"matmul", {param(3, 4), param(4, 2)}, {constant(3, 2)}, fn_matmul},
        {"matmul 3d", {tensor_param(fixed, tensor_randn(fixed, rng, (uint32_t[]){2, 3, 4, 0}, 1)), param(4, 2)}, {tensor_randn(fixed, rng, (uint32_t[]){2, 3, 2, 0}, 1)}, fn_matmul},
        {"matmul 4d", {tensor_param(fixed, image(2, 2, 3, 4)), tensor_param(fixed, image(2, 2, 4, 2))}, {image(2, 2, 3, 2)}, fn_matmul},
        {"transpose", {tensor_param(fixed, image(2, 3, 4, 2))}, {image(2, 4, 3, 2)}, fn_transpose},
        {"swap ends", {tensor_param(fixed, image(2, 3, 4, 5))}, {image(5, 3, 4, 2)}, fn_transpose_ends},
        {"layernorm", {param(3, 4)}, {constant(3, 4)}, fn_layernorm},
        {"rmsnorm", {param(3, 4)}, {constant(3, 4)}, fn_rmsnorm},
        {"rotate", {tensor_param(fixed, tensor_randn(fixed, rng, (uint32_t[]){2, 3, 4, 0}, 1))}, {tensor_randn(fixed, rng, (uint32_t[]){2, 3, 4, 0}, 1)}, fn_rotate},
        {"silu", {param(3, 2)}, {constant(3, 2)}, fn_silu},
        {"attention", {tensor_param(fixed, tensor_randn(fixed, rng, (uint32_t[]){2, 3, 4, 0}, 1)), param(4, 4)}, {tensor_randn(fixed, rng, (uint32_t[]){2, 3, 4, 0}, 1)}, fn_attention},
        {"tanh", {param(3, 2)}, {constant(3, 2)}, fn_tanh},
        {"sigmoid", {param(3, 2)}, {constant(3, 2)}, fn_sigmoid},
        {"relu", {param(3, 2)}, {constant(3, 2)}, fn_relu},
        {"gelu", {param(3, 2)}, {constant(3, 2)}, fn_gelu},
        {"matmul_t", {param(3, 4), param(2, 4)}, {constant(3, 2)}, fn_matmul_t},
        {"matmul_t 3d", {tensor_param(fixed, tensor_randn(fixed, rng, (uint32_t[]){2, 3, 4, 0}, 1)), param(5, 4)}, {tensor_randn(fixed, rng, (uint32_t[]){2, 3, 5, 0}, 1)}, fn_matmul_t},
        {"shared", {param(4, 3)}, {constant(3, 4), tensor_create_int32(fixed, (uint32_t[]){3, 0}, (int32_t[]){1, 0, 1})}, fn_shared},
        {"mean", {param(3, 2)}, {NULL}, fn_mean_square},
        {"mse", {param(3, 2), param(3, 2)}, {NULL}, fn_mse},
        {"softmax", {param(3, 4)}, {constant(3, 4)}, fn_softmax},
        {"xentropy", {param(4, 3)}, {tensor_create_int32(fixed, (uint32_t[]){4, 0}, (int32_t[]){2, 0, 1, 2})}, fn_cross_entropy},
        {"ignore", {param(4, 3)}, {tensor_create_int32(fixed, (uint32_t[]){4, 0}, (int32_t[]){2, TENSOR_IGNORE, 1, TENSOR_IGNORE})}, fn_cross_entropy},
        {"logchance", {param(4, 3)}, {tensor_create_int32(fixed, (uint32_t[]){4, 0}, (int32_t[]){2, TENSOR_IGNORE, 1, 0})}, fn_log_chance},
        {"prefer", {param(5, 3)}, {tensor_create_int32(fixed, (uint32_t[]){5, 0}, (int32_t[]){2, 0, 1, TENSOR_IGNORE, 2})}, fn_prefer},
        {"slice", {param(3, 4)}, {constant(2, 4)}, fn_slice},
        {"reshape", {param(3, 4)}, {constant(2, 6)}, fn_reshape},
        {"dropout", {param(3, 4)}, {constant(3, 4)}, fn_dropout},
        {"gather", {param(4, 2)}, {constant(4, 2), tensor_create_int32(fixed, (uint32_t[]){4, 0}, (int32_t[]){1, 0, 2, 1})}, fn_gather},
        {"unfold", {tensor_param(fixed, image(2, 4, 3, 2))}, {constant(24, 18)}, fn_unfold},
        {"conv2d", {tensor_param(fixed, image(2, 4, 5, 2)), tensor_param(fixed, image(3, 3, 2, 3))}, {image(2, 4, 5, 3)}, fn_conv2d},
        {"maxpool2d", {tensor_param(fixed, image(2, 4, 5, 2))}, {image(2, 2, 2, 2)}, fn_maxpool2d},
        {"mlp", {param(2, 3), param(0, 3), param(3, 1), param(0, 1)}, {constant(4, 2), constant(4, 1)}, fn_mlp},
    };

    int failures = 0;
    for (size_t i = 0; i < sizeof(checks) / sizeof(checks[0]); i++)
    {
        failures += check(pool, &checks[i]);
    }

    tensor_pool_zero(pool);
    failures += !check_large_gelu(pool);

    tensor_pool_destroy(pool);
    tensor_pool_destroy(fixed);
    return failures ? 1 : 0;
}
