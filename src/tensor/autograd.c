#include <math.h>
#include <string.h>
#include "tensor_private.h"
#include "kernel/cpu/kernels.h"

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

// Depth-first walk from t through its inputs. A tensor is added to the front
// of the list only after all its inputs have been, so the list ends up with
// every tensor ahead of the inputs it was made from: the order backprop
// needs, since a tensor's grad must be complete before it's passed on.
static void tensor_visit(tensor_t *t, tensor_t **list)
{
    if (t == NULL || !t->needs_grad || t->visited)
    {
        return;
    }
    t->visited = true;
    tensor_visit(t->a, list);
    tensor_visit(t->b, list);
    t->next = *list;
    *list = t;
}

// Allocate the optimiser's buffers for every parameter that doesn't have them,
// before any parameter changes. They come from the parameter's own pool, so
// they last as long as it does.
static bool tensor_alloc_state(tensor_t **params, size_t nparams, bool need_v)
{
    for (size_t i = 0; i < nparams; i++)
    {
        tensor_t *p = params[i];
        assert(p && p->grad);
        if (p->m == NULL)
        {
            p->m = tensor_pool_alloc(p->pool, p->nelems * sizeof(float), NULL);
        }
        if (need_v && p->v == NULL)
        {
            p->v = tensor_pool_alloc(p->pool, p->nelems * sizeof(float), NULL);
        }
        if (p->m == NULL || (need_v && p->v == NULL))
        {
            return false;
        }
    }
    return true;
}

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

tensor_t *tensor_param(tensor_pool_t *pool, tensor_t *t)
{
    if (t == NULL || t->data == NULL || !tensor_alloc_grad(pool, t))
    {
        return NULL;
    }
    return t;
}

bool tensor_backward(tensor_t *loss)
{
    if (loss == NULL || loss->nelems != 1 || !loss->needs_grad)
    {
        debug("tensor_backward: need a scalar which depends on a parameter\n");
        return false;
    }

    // Order the graph, loss first
    tensor_t *list = NULL;
    tensor_visit(loss, &list);

    bool ok = true;
    if (loss->pending)
    {
        // Nothing has run yet, so run it all, forwards and then backwards
        ok = tensor_list_run(loss->pool, loss, list);
    }
    else
    {
        // d(loss)/d(loss) = 1
        loss->grad[0] = 1.0f;

        // Run each operation backwards
        for (tensor_t *t = list; t != NULL; t = t->next)
        {
            tensor_op_backward(t);
        }
    }

    // Clear the marks so the parameters can be visited again next step
    for (tensor_t *t = list; t != NULL; t = t->next)
    {
        t->visited = false;
    }
    return ok;
}

void tensor_zero_grad(tensor_t *t)
{
    assert(t);
    if (t->grad)
    {
        memset(t->grad, 0, t->nelems * sizeof(float));
    }
}

void tensor_sgd(tensor_t **params, size_t nparams, float lr)
{
    for (size_t i = 0; i < nparams; i++)
    {
        tensor_t *p = params[i];
        assert(p && p->grad);
        cpu_axpy_acc(p->nelems, -lr, p->grad, p->data);
        tensor_zero_grad(p);
    }
}

bool tensor_momentum(tensor_t **params, size_t nparams, float lr, float beta)
{
    if (!tensor_alloc_state(params, nparams, false))
    {
        return false;
    }
    for (size_t i = 0; i < nparams; i++)
    {
        tensor_t *p = params[i];
        cpu_momentum(p->nelems, lr, beta, p->grad, p->m, p->data);
        tensor_zero_grad(p);
    }
    return true;
}

bool tensor_adam(tensor_t **params, size_t nparams, float lr)
{
    if (!tensor_alloc_state(params, nparams, true))
    {
        return false;
    }
    for (size_t i = 0; i < nparams; i++)
    {
        tensor_t *p = params[i];
        cpu_adam(p->nelems, lr, 0.9f, 0.999f, ++p->steps, p->grad, p->m, p->v, p->data);
        tensor_zero_grad(p);
    }
    return true;
}

void tensor_weight_decay(tensor_t **params, size_t nparams, float lr, float decay)
{
    for (size_t i = 0; i < nparams; i++)
    {
        assert(params[i]);
        cpu_scale(params[i]->nelems, 1.0f - lr * decay, params[i]->data);
    }
}

float tensor_clip_grad(tensor_t **params, size_t nparams, float max)
{
    double sum = 0;
    for (size_t i = 0; i < nparams; i++)
    {
        assert(params[i] && params[i]->grad);
        sum += cpu_sum_squares(params[i]->nelems, params[i]->grad);
    }
    float size = (float)sqrt(sum);
    if (isfinite(size) && size > max)
    {
        for (size_t i = 0; i < nparams; i++)
        {
            cpu_scale(params[i]->nelems, max / size, params[i]->grad);
        }
    }
    return size;
}
