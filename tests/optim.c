// Checks the optimisers against values worked out separately in Python, with
// float64 arithmetic.
//
// Each minimises sum(c * p^2) for 10 steps. The gradients of the three values
// differ in size by up to 1000 times, change every step, and the last
// overshoots zero, so a wrong average or correction would show.

#include <stdio.h>
#include <math.h>
#include <tensor/tensor.h>

static bool sgd(tensor_t **p, size_t n) { tensor_sgd(p, n, 0.01f); return true; }
static bool momentum(tensor_t **p, size_t n) { return tensor_momentum(p, n, 0.01f, 0.9f); }
static bool adam(tensor_t **p, size_t n) { return tensor_adam(p, n, 0.1f); }

static const struct
{
    const char *name;
    bool (*update)(tensor_t **params, size_t nparams);
    float want[3];
} checks[] = {
    {"sgd", sgd, {0.998002f, -1.634146f, 0.003023f}},
    {"momentum", momentum, {0.999173f, -1.837347f, -0.076387f}},
    {"adam", adam, {0.076250f, -1.024587f, -0.203323f}},
};

static int check(int i)
{
    tensor_pool_t *pool = tensor_pool_create(4096);
    tensor_pool_t *step = tensor_pool_create(4096);
    tensor_t *c = tensor_vec(pool, 3, (float[]){0.01f, 1.0f, 20.0f});
    tensor_t *p = tensor_param(pool, tensor_vec(pool, 3, (float[]){1.0f, -2.0f, 0.5f}));

    int failures = 0;
    for (int s = 0; s < 10; s++)
    {
        tensor_pool_zero(step);
        tensor_t *loss = tensor_sum(step, tensor_mul(step, tensor_mul(step, p, p), c));
        if (!tensor_backward(loss) || !checks[i].update(&p, 1))
        {
            printf("FAIL %s: step %d failed\n", checks[i].name, s);
            failures++;
        }
    }
    for (int j = 0; j < 3; j++)
    {
        if (!(fabsf(tensor_data(p)[j] - checks[i].want[j]) < 1e-5f))
        {
            printf("FAIL %s: [%d] got %f want %f\n", checks[i].name, j, tensor_data(p)[j], checks[i].want[j]);
            failures++;
        }
        if (tensor_grad(p)[j] != 0)
        {
            printf("FAIL %s: [%d] gradient not zeroed\n", checks[i].name, j);
            failures++;
        }
    }
    if (failures == 0)
    {
        printf("ok   %s\n", checks[i].name);
    }
    tensor_pool_destroy(step);
    tensor_pool_destroy(pool);
    return failures;
}

// With no room for the averages, the update fails and nothing changes
static int check_full(void)
{
    tensor_pool_t *pool = tensor_pool_create(1024);
    tensor_t *p = tensor_param(pool, tensor_vec(pool, 64, NULL));
    if (p == NULL)
    {
        printf("FAIL full: no room for the parameter\n");
        return 1;
    }
    tensor_grad(p)[0] = 1.0f;
    bool ok = !tensor_adam(&p, 1, 0.1f) && tensor_data(p)[0] == 0 && tensor_grad(p)[0] == 1.0f;
    printf("%s full pool\n", ok ? "ok  " : "FAIL");
    tensor_pool_destroy(pool);
    return ok ? 0 : 1;
}

int main(void)
{
    int failures = check_full();
    for (int i = 0; i < 3; i++)
    {
        failures += check(i);
    }
    return failures ? 1 : 0;
}
