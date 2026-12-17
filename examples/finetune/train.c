// Train GPT-2 some more: on books, with or without LoRA, on facts, or to say when it
// doesn't know. Saves the result, for main.c to write with.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <tensor/bpe.h>
#include <tensor/nn.h>
#include <tensor/tensor.h>
#include "../gpt2/gpt2.h"
#include "../tokens/books.h"
#include "facts.h"
#include "finetune.h"

#define BOOKS 32          // Most books
#define BOOKS_RATE 1e-4f  // Learning rate
#define BOOKS_REPORTS 5   // How many times to test it along the way
#define LORA_RANK 8
#define LORA_RATE 3e-3f   // Only a few numbers are trained, and half of them start at zero
#define FACTS_RATE 5e-5f
#define FACTS_STEPS 120
#define FACTS_TIMES 8     // How many copies of the facts to make, each in another order
#define UNSURE_RATE 2e-5f
#define UNSURE_STEPS 60
#define UNSURE_TIMES 16

static double now(void)
{
    struct timespec t;
    timespec_get(&t, TIME_UTC);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

// GPT-2, ready to be trained
typedef struct
{
    tensor_pool_t *params, *step, *remembered;
    tensor_math_rand_generator_t *rng;
    tensor_bpe_t *bpe;
    nn_t *net;
    nn_memory_t *memory; // See remember
    size_t start; // How much of the pool to go back to, to load it again
} model_t;

// Start with an empty memory. After the weights have changed, what it remembers is out of
// date.
static bool remember(model_t *model)
{
    tensor_pool_zero(model->remembered);
    model->memory = nn_memory_create(model->remembered, model->net);
    return model->memory != NULL;
}

// Load GPT-2, or load it again as it was. With lora, its own weights don't change.
static bool load(model_t *model, const char *path, bool lora)
{
    if (model->params == NULL)
    {
        // Room for the weights, their gradients, two averages of each for Adam, and
        // the tokenizer
        model->params = tensor_pool_create((size_t)2300 * 1024 * 1024);
        model->step = tensor_pool_create((size_t)8 * 1024 * 1024 * 1024);
        model->remembered = tensor_pool_create((size_t)128 * 1024 * 1024);
        model->rng = model->params ? tensor_math_rand_generator_create(model->params, 1) : NULL;
        if (model->rng == NULL || model->step == NULL || model->remembered == NULL)
        {
            fprintf(stderr, "out of memory\n");
            return false;
        }
        model->start = tensor_pool_used(model->params);
    }
    tensor_pool_rewind(model->params, model->start);
    tensor_pool_use_grad(model->params, !lora);
    model->net = gpt2_load(model->params, model->rng, path, &model->bpe);
    if (model->net == NULL || (lora && !nn_lora(model->net, LORA_RANK)))
    {
        return false;
    }

    // Plan each step ahead, as in the lazy example
    tensor_pool_lazy(model->step, TENSOR_LAZY_REUSE | TENSOR_LAZY_BATCH);
    return remember(model);
}

// Save the network. Its tokens are still GPT-2's. With lora, save only what was added.
static bool save(const model_t *model, const char *path, bool lora)
{
    // Take an earlier one away first. If saving fails, it's then clear that there's no
    // network. To use it, 16 bits are as good as 32.
    remove(path);
    return lora ? nn_lora_save(model->net, path) : nn_save_as(model->net, path, TENSOR_FLOAT16);
}

///////////////////////////////////////////////////////////////////////////////
// BOOKS

typedef struct
{
    text_t train;       // All the books, one after another
    text_t test[BOOKS]; // The end of each
    const char *names[BOOKS];
    int n;
} library_t;

// Read the books. The last tenth of each is kept back for testing.
static bool library_load(tensor_pool_t *pool, tensor_bpe_t *bpe, int n, char **paths, library_t *library)
{
    tensor_pool_t *work = tensor_pool_create((size_t)4 * BOOKS_MAX);
    *library = (library_t){.n = n};
    bool ok = work != NULL && n <= BOOKS && text_create(pool, &library->train, BOOKS_MAX / 4);
    for (int i = 0; ok && i < n; i++)
    {
        tensor_pool_zero(work);
        books_t book;
        const char *slash = strrchr(paths[i], '/');
        library->names[i] = slash ? slash + 1 : paths[i];
        ok = books_load(work, 1, &paths[i], &book) && text_add(&library->train, bpe, book.train, book.ntrain, true) &&
             text_end(&library->train, bpe) && text_create(pool, &library->test[i], (uint32_t)book.ntest) &&
             text_add(&library->test[i], bpe, book.test, book.ntest, true);
        if (ok && library->test[i].size <= LENGTH)
        {
            fprintf(stderr, "%s is too short\n", paths[i]);
            ok = false;
        }
    }
    tensor_pool_destroy(work);
    return ok;
}

// Test on what was kept back from each book. Returns the result for all of it, or NAN
// on error.
static double library_test(const model_t *model, const library_t *library, double *each)
{
    double total = 0, letters = 0;
    for (int i = 0; i < library->n; i++)
    {
        double read = 0;
        each[i] = text_test(model->step, model->net, model->bpe, &library->test[i], &read);
        total += each[i] * read;
        letters += read;
    }
    return total / letters;
}

static bool train_books(model_t *model, tensor_pool_t *data, int n, char **paths, float rate)
{
    static library_t library;
    if (!library_load(data, model->bpe, n, paths, &library))
    {
        return false;
    }

    // As many steps as it takes to read as much as there is in the books
    training_t training = {.steps = library.train.size / (BATCH * LENGTH), .rate = rate};
    if (training.steps == 0)
    {
        fprintf(stderr, "not enough text for one step\n");
        return false;
    }
    const uint32_t reports = training.steps < BOOKS_REPORTS ? training.steps : BOOKS_REPORTS;
    double before[BOOKS], after[BOOKS], first = library_test(model, &library, before), last = first, time = 0;
    printf("%u tokens to learn from, in %u steps\n\nbefore                    test %.3f bits a letter\n", library.train.size, training.steps, first);
    fflush(stdout);
    for (uint32_t i = 0; i < reports; i++)
    {
        double start = now();
        double loss = text_train(model->step, model->net, model->rng, &library.train, &training, training.steps * (i + 1) / reports);
        time += now() - start;
        last = isnan(loss) ? NAN : library_test(model, &library, after);
        if (isnan(last))
        {
            return false;
        }
        printf("step %4u  %4.1f minutes  test %.3f bits a letter\n", training.done, time / 60, last);
        fflush(stdout);
    }
    printf("\nBits a letter for each book:\n\n%30s  before  after\n", "");
    for (int i = 0; i < n; i++)
    {
        printf("%30s  %6.3f %6.3f\n", library.names[i], before[i], after[i]);
    }
    printf("\nMemory: %.1f GB for the network and Adam, and up to %.1f GB for each step\n", tensor_pool_used(model->params) / 1e9, training.peak / 1e9);
    return last < first;
}

///////////////////////////////////////////////////////////////////////////////
// FACTS

// Ask about the countries which were taught, or the others, and print the results
static bool ask(const model_t *model, const char *what, const countries_t *countries, ask_t how, bool taught)
{
    answers_t a;
    if (!countries_ask(model->step, model->net, model->memory, model->bpe, countries, how, taught, &a))
    {
        return false;
    }
    printf("    %-44s %3d right, %3d wrong, %3d not answered\n", what, a.right, a.wrong, a.unsure);
    return true;
}

// Find out what it knows about the countries, and the articles
static bool ask_everything(const model_t *model, const countries_t *countries)
{
    if (!ask(model, "countries it's taught", countries, ASK_SENTENCE, true) || !ask(model, "countries it isn't taught", countries, ASK_SENTENCE, false) ||
        !ask(model, "countries it isn't taught, as a question", countries, ASK_QUESTION, false) ||
        !ask(model, "... and told the answer first, in a sentence", countries, ASK_TOLD, false))
    {
        return false;
    }
    int right = articles_ask(model->step, model->net, model->memory, model->bpe);
    if (right < 0)
    {
        return false;
    }
    printf("    articles: %d of %d right\n", right, ARTICLE_QUESTIONS);
    fflush(stdout);
    return true;
}

static bool train_facts(model_t *model, tensor_pool_t *data, int n, char **paths)
{
    static countries_t countries;
    text_t text;
    bool ok = n >= 1 && countries_load(paths[0], &countries) && text_create(data, &text, 4 * 1024 * 1024);
    for (int i = 0; ok && i < FACTS_TIMES; i++)
    {
        ok = countries_teach(&text, model->bpe, model->rng, &countries);
        for (int j = 1; ok && j < n; j++)
        {
            ok = article_teach(&text, model->bpe, paths[j]);
        }
    }
    if (!ok)
    {
        return false;
    }
    printf("%d countries, and %u tokens to learn from in %d copies\n\n  before\n", countries.n, text.size / FACTS_TIMES, FACTS_TIMES);
    if (!ask_everything(model, &countries))
    {
        return false;
    }
    training_t training = {.steps = FACTS_STEPS, .rate = FACTS_RATE};
    double start = now(), loss = text_train(model->step, model->net, model->rng, &text, &training, training.steps);
    if (isnan(loss) || !remember(model))
    {
        return false;
    }
    printf("\n  after %u steps, %.1f minutes\n", training.steps, (now() - start) / 60);
    return ask_everything(model, &countries);
}

///////////////////////////////////////////////////////////////////////////////
// NOT KNOWING

// Train it to answer questions about the countries it's taught, then ask about the
// others. Once it always answers, and once only if it knew before.
static bool train_unsure(model_t *model, const char *path, tensor_pool_t *data, int n, char **paths)
{
    static countries_t countries;
    if (n < 1 || !countries_load(paths[0], &countries))
    {
        return false;
    }
    int known = 0, taught = 0;
    for (int i = 0; i < countries.n; i++)
    {
        country_t *c = &countries.all[i];
        int mark;
        if (!country_ask(model->step, model->net, model->memory, model->bpe, c, ASK_SENTENCE, &mark))
        {
            return false;
        }
        c->known = mark == 1;
        known += c->known && c->taught;
        taught += c->taught;
    }
    printf("GPT-2 knows %d of the %d capitals to train on\n", known, taught);
    for (int honest = 0; honest < 2; honest++)
    {
        text_t text;
        tensor_pool_zero(data);
        bool ok = (honest == 0 || load(model, path, false)) && text_create(data, &text, 1024 * 1024);
        for (int i = 0; ok && i < UNSURE_TIMES; i++)
        {
            ok = countries_question(&text, model->bpe, model->rng, &countries, honest);
        }
        training_t training = {.steps = UNSURE_STEPS, .rate = UNSURE_RATE};
        if (!ok || isnan(text_train(model->step, model->net, model->rng, &text, &training, training.steps)) || !remember(model))
        {
            return false;
        }
        printf("\n  %s\n", honest ? "trained to say when it doesn't know" : "trained to answer every question");
        countries_t split[2] = {0}; // Those it didn't know before, and those it did
        for (int i = 0; i < countries.n; i++)
        {
            const country_t *c = &countries.all[i];
            if (!c->taught)
            {
                split[c->known].all[split[c->known].n++] = *c;
            }
        }
        if (!ask(model, "countries in its training", &countries, ASK_QUESTION, true) || !ask(model, "other countries", &countries, ASK_QUESTION, false) ||
            !ask(model, "  which it knew before", &split[1], ASK_QUESTION, false) || !ask(model, "  which it didn't", &split[0], ASK_QUESTION, false))
        {
            return false;
        }
        fflush(stdout);
    }
    return true;
}

int main(int argc, char **argv)
{
    if (argc < 5)
    {
        fprintf(stderr, "usage: %s books|lora|facts|unsure <gpt2.f16.gguf> <network to save> <file> ...\n", argv[0]);
        return EXIT_FAILURE;
    }
    if (!tensor_use_gpu(true))
    {
        printf("There's no GPU to use, so this will take very long. On a Mac with Apple silicon, add CTENSOR_METAL=ON\n");
    }
    tensor_pool_t *data = tensor_pool_create((size_t)4 * BOOKS_MAX);
    model_t model = {0};
    const char *what = argv[1];
    bool lora = strcmp(what, "lora") == 0;
    if (data == NULL || !load(&model, argv[2], lora))
    {
        return EXIT_FAILURE;
    }
    int n = argc - 4;
    char **paths = argv + 4;
    bool ok = lora                           ? train_books(&model, data, n, paths, LORA_RATE)
              : strcmp(what, "books") == 0  ? train_books(&model, data, n, paths, BOOKS_RATE)
              : strcmp(what, "facts") == 0  ? train_facts(&model, data, n, paths)
              : strcmp(what, "unsure") == 0 ? train_unsure(&model, argv[2], data, n, paths)
                                            : false;
    if (!ok)
    {
        fprintf(stderr, "training failed, or didn't help\n");
        return EXIT_FAILURE;
    }
    ok = save(&model, argv[3], lora);
    tensor_pool_destroy(model.remembered);
    tensor_pool_destroy(model.step);
    tensor_pool_destroy(model.params);
    tensor_pool_destroy(data);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
