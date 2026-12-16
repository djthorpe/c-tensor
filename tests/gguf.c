// Checks reading and writing GGUF files, and saving and loading networks.
// Damaged files are expected to print errors.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor/tensor.h>
#include <tensor/gguf.h>
#include <tensor/nn.h>

#define PATH "gguf_test.gguf"
#define MAX_FILE 8192

static int failures = 0;

static void check(const char *name, bool ok)
{
    printf("%s %s\n", ok ? "ok  " : "FAIL", name);
    failures += !ok;
}

static size_t slurp(uint8_t *buf)
{
    FILE *f = fopen(PATH, "rb");
    size_t size = f ? fread(buf, 1, MAX_FILE, f) : 0;
    if (f)
    {
        fclose(f);
    }
    return size;
}

static void spit(const uint8_t *buf, size_t size)
{
    FILE *f = fopen(PATH, "wb");
    if (f == NULL || fwrite(buf, 1, size, f) != size || fclose(f) != 0)
    {
        printf("FAIL can't write " PATH "\n");
        exit(1);
    }
}

///////////////////////////////////////////////////////////////////////////////

// Compare a small file with one written out by hand from the specification
static void test_bytes(tensor_pool_t *pool)
{
    static const uint8_t want[] = {
        'G', 'G', 'U', 'F', 3, 0, 0, 0,         // magic, version
        1, 0, 0, 0, 0, 0, 0, 0,                 // 1 tensor
        1, 0, 0, 0, 0, 0, 0, 0,                 // 1 metadata
        1, 0, 0, 0, 0, 0, 0, 0, 'k',            // key
        4, 0, 0, 0, 7, 0, 0, 0,                 // uint32, 7
        1, 0, 0, 0, 0, 0, 0, 0, 't',            // name
        2, 0, 0, 0,                             // 2 dimensions:
        3, 0, 0, 0, 0, 0, 0, 0,                 // 3 columns, then
        1, 0, 0, 0, 0, 0, 0, 0,                 // 1 row
        0, 0, 0, 0,                             // float32
        0, 0, 0, 0, 0, 0, 0, 0,                 // offset
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 14 bytes of padding, from 82 to 96
        0, 0, 0x80, 0x3f, 0, 0, 0, 0xc0, 0, 0, 0, 0x3f, // 1, -2, 0.5
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // padding
    };
    tensor_gguf_t *g = tensor_gguf_create(pool);
    tensor_gguf_set_uint32(g, "k", 7);
    tensor_gguf_add(g, "t", tensor_mat(pool, 1, 3, (float[]){1, -2, 0.5f}));
    uint8_t got[MAX_FILE];
    check("bytes match the specification", tensor_gguf_write(g, PATH) && slurp(got) == sizeof(want) && memcmp(got, want, sizeof(want)) == 0);
}

static void test_round_trip(tensor_pool_t *pool)
{
    float f[24];
    for (int i = 0; i < 24; i++)
    {
        f[i] = i * 0.1f;
    }
    tensor_gguf_t *g = tensor_gguf_create(pool);
    bool ok = tensor_gguf_set_string(g, "a.string", "héllo") && tensor_gguf_set_string(g, "an.empty.string", "") &&
              tensor_gguf_set_uint32(g, "a.uint32", UINT32_MAX) && tensor_gguf_set_float32(g, "a.float32", 0.1f) &&
              tensor_gguf_add(g, "four", tensor_create(pool, (uint32_t[]){2, 3, 4, 1, 0}, f)) &&
              tensor_gguf_add(g, "ints", tensor_create_int32(pool, (uint32_t[]){3, 0}, (int32_t[]){-1, 0, INT32_MAX})) &&
              tensor_gguf_add(g, "scalar", tensor_scalar(pool, 42));
    check("add", ok);
    check("add: names and keys can't repeat", !tensor_gguf_add(g, "ints", tensor_scalar(pool, 1)) && !tensor_gguf_set_uint32(g, "a.string", 1));
    check("write", tensor_gguf_write(g, PATH));

    g = tensor_gguf_read(pool, PATH);
    check("read", g != NULL);
    uint32_t u = 0;
    float v = 0;
    const char *s = tensor_gguf_get_string(g, "a.string"), *e = tensor_gguf_get_string(g, "an.empty.string");
    check("strings", s && strcmp(s, "héllo") == 0 && e && strcmp(e, "") == 0);
    check("numbers", tensor_gguf_get_uint32(g, "a.uint32", &u) && u == UINT32_MAX && tensor_gguf_get_float32(g, "a.float32", &v) && v == 0.1f);
    check("missing, or the wrong type", !tensor_gguf_get_uint32(g, "a.string", &u) && !tensor_gguf_get_string(g, "nope") && !tensor_gguf_get(g, "nope"));
    tensor_t *t = tensor_gguf_get(g, "four");
    check("float32 tensor", t && tensor_ndims(t) == 4 && tensor_dim(t, 0) == 2 && tensor_dim(t, 2) == 4 && tensor_dim(t, 3) == 1 &&
                                memcmp(tensor_data(t), f, sizeof(f)) == 0);
    t = tensor_gguf_get(g, "ints");
    check("int32 tensor", t && tensor_dtype(t) == TENSOR_INT32 && tensor_data_int32(t)[0] == -1 && tensor_data_int32(t)[2] == INT32_MAX);
    t = tensor_gguf_get(g, "scalar");
    check("scalar", t && tensor_ndims(t) == 0 && tensor_item(t) == 42);
    check("can't write to a missing directory", !tensor_gguf_write(g, "no/such/directory.gguf"));
}

// Lists of strings, and lists of anything else, which are skipped
static void test_arrays(tensor_pool_t *pool)
{
    const char *const words[] = {"one", "", "h\xc3\xa9llo"};
    tensor_gguf_t *g = tensor_gguf_create(pool);
    bool ok = tensor_gguf_set_strings(g, "words", words, 3) && tensor_gguf_set_strings(g, "none", NULL, 0) && tensor_gguf_set_uint32(g, "after", 7);
    check("lists: keys can't repeat", !tensor_gguf_set_strings(g, "words", words, 1) && !tensor_gguf_set_strings(g, "null", (const char *[]){NULL}, 1));
    ok = ok && tensor_gguf_write(g, PATH);
    g = ok ? tensor_gguf_read(pool, PATH) : NULL;
    uint32_t n = 0, none = 1, after = 0;
    const char *const *got = tensor_gguf_get_strings(g, "words", &n);
    ok = got && n == 3;
    for (uint32_t i = 0; ok && i < n; i++)
    {
        ok = strcmp(got[i], words[i]) == 0;
    }
    check("lists: strings", ok && tensor_gguf_get_strings(g, "none", &none) && none == 0);
    check("lists: what comes after", tensor_gguf_get_uint32(g, "after", &after) && after == 7);
    check("lists: missing, or the wrong type", !tensor_gguf_get_strings(g, "after", &n) && !tensor_gguf_get_strings(g, "nope", &n) && !tensor_gguf_get_string(g, "words"));

    static const uint8_t numbers[] = {
        'G', 'G', 'U', 'F', 3, 0, 0, 0,                   // magic, version
        0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0,   // no tensors, 2 metadata
        1, 0, 0, 0, 0, 0, 0, 0, 'n', 9, 0, 0, 0,          // key, array
        2, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0,               // of 3 uint16
        1, 0, 2, 0, 3, 0,                                 // 1, 2, 3
        1, 0, 0, 0, 0, 0, 0, 0, 'k', 4, 0, 0, 0, 7, 0, 0, 0, // key, uint32, 7
    };
    spit(numbers, sizeof(numbers));
    g = tensor_gguf_read(pool, PATH);
    check("lists: numbers are skipped", g && !tensor_gguf_get_strings(g, "n", &n) && tensor_gguf_get_uint32(g, "k", &after) && after == 7);
    check("lists: what was skipped can't be written", !tensor_gguf_write(g, PATH));

    static const uint8_t zero[] = {
        'G', 'G', 'U', 'F', 3, 0, 0, 0,                   // magic, version
        0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0,   // no tensors, 2 metadata
        1, 0, 0, 0, 0, 0, 0, 0, 's', 9, 0, 0, 0,          // key, array
        8, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0,               // of 2 strings
        3, 0, 0, 0, 0, 0, 0, 0, 'a', 0, 'b',              // "a", a zero, "b"
        1, 0, 0, 0, 0, 0, 0, 0, 'c',                      // "c"
        1, 0, 0, 0, 0, 0, 0, 0, 'k', 4, 0, 0, 0, 7, 0, 0, 0, // key, uint32, 7
    };
    spit(zero, sizeof(zero));
    after = 0;
    g = tensor_gguf_read(pool, PATH);
    check("lists: skipped if there's a zero in a string", g && !tensor_gguf_get_strings(g, "s", &n) && tensor_gguf_get_uint32(g, "k", &after) && after == 7 && !tensor_gguf_write(g, PATH));
}

static void test_alignment(tensor_pool_t *pool)
{
    tensor_gguf_t *g = tensor_gguf_create(pool);
    tensor_gguf_set_uint32(g, "general.alignment", 64);
    tensor_gguf_add(g, "a", tensor_scalar(pool, 1));
    tensor_gguf_add(g, "b", tensor_scalar(pool, 2));
    bool ok = tensor_gguf_write(g, PATH);
    g = tensor_gguf_read(pool, PATH);
    check("another alignment", ok && g && tensor_item(tensor_gguf_get(g, "a")) == 1 && tensor_item(tensor_gguf_get(g, "b")) == 2);

    g = tensor_gguf_create(pool);
    tensor_gguf_set_uint32(g, "general.alignment", 12);
    check("a bad alignment isn't written", !tensor_gguf_write(g, PATH));
}

// Writing must not touch a file which has the name it would use temporarily
static void test_temporary(tensor_pool_t *pool)
{
    FILE *f = fopen(PATH ".0.tmp", "wb");
    bool ok = f != NULL && fputs("mine", f) >= 0 && fclose(f) == 0;
    tensor_gguf_t *g = tensor_gguf_create(pool);
    ok = ok && tensor_gguf_write(g, PATH) && tensor_gguf_read(pool, PATH) != NULL;
    char text[8] = {0};
    f = fopen(PATH ".0.tmp", "rb");
    ok = ok && f != NULL && fread(text, 1, 7, f) == 4 && strcmp(text, "mine") == 0;
    if (f != NULL)
    {
        fclose(f);
    }
    remove(PATH ".0.tmp");
    f = fopen(PATH ".1.tmp", "rb");
    check("temporary files", ok && f == NULL);
}

static nn_t *build(tensor_pool_t *pool, tensor_math_rand_generator_t *rng)
{
    nn_t *net = nn_create(pool, rng);
    nn_image(net, 6, 5, 1);
    nn_conv2d(net, 1, 2, 3);
    nn_relu(net);
    nn_maxpool2d(net, 2);
    nn_flatten(net);
    nn_linear(net, 12, 4);
    nn_tanh(net);
    nn_dropout(net, 0.25f);
    nn_linear(net, 4, 3);
    nn_sigmoid(net);
    return net;
}

static void test_network(tensor_pool_t *pool, tensor_math_rand_generator_t *rng)
{
    nn_t *net = build(pool, rng);
    tensor_t *x = tensor_randn(pool, rng, (uint32_t[]){2, 30, 0}, 1);
    check("nn_save", nn_save(net, PATH));
    nn_t *loaded = nn_load(pool, NULL, PATH);
    tensor_t *want = nn_forward(pool, net, x), *got = nn_forward(pool, loaded, x);
    check("nn_load gives identical outputs", want && got && memcmp(tensor_data(want), tensor_data(got), 6 * sizeof(float)) == 0);
    check("dropout needs a generator", nn_forward_train(pool, loaded, x) == NULL);

    // A loaded network can be trained further
    loaded = nn_load(pool, rng, PATH);
    tensor_t *target = tensor_mat(pool, 2, 3, NULL);
    bool trained = tensor_backward(tensor_mse(pool, nn_forward_train(pool, loaded, x), target));
    nn_sgd(loaded, 0.1f);
    got = nn_forward(pool, loaded, x);
    check("train after loading", trained && got && memcmp(tensor_data(want), tensor_data(got), 6 * sizeof(float)) != 0);

    nn_t *broken = nn_create(pool, rng);
    nn_linear(broken, 0, 1);
    check("nn_save: a network which failed to build", !nn_save(broken, PATH));
}

// Cut the file short at every length, then damage each byte of it in turn
static void test_damage(tensor_pool_t *pool, tensor_pool_t *scratch)
{
    static uint8_t file[MAX_FILE], copy[MAX_FILE];
    nn_save(build(pool, tensor_math_rand_generator_create(pool, 1)), PATH);
    size_t size = slurp(file);
    tensor_t *x = tensor_mat(pool, 1, 30, NULL);

    // The last tensor has 3 values, so the final 20 bytes are padding
    bool rejected = true;
    for (size_t n = 0; n < size - 20; n++)
    {
        spit(file, n);
        tensor_pool_zero(scratch);
        rejected = rejected && tensor_gguf_read(scratch, PATH) == NULL;
    }
    check("a file cut short is rejected", size > 0 && rejected);

    // Some damage goes unnoticed, such as to a weight. It just mustn't crash.
    const uint8_t values[] = {0x00, 0x01, 0x7f, 0x80, 0xff};
    for (size_t n = 0; n < size; n++)
    {
        for (size_t v = 0; v < sizeof(values); v++)
        {
            memcpy(copy, file, size);
            copy[n] = values[v];
            spit(copy, size);
            tensor_pool_zero(scratch);
            nn_forward(scratch, nn_load(scratch, NULL, PATH), x);
        }
    }
    check("a damaged file doesn't crash", true);
}

int main(void)
{
    tensor_pool_t *pool = tensor_pool_create(1 << 20), *scratch = tensor_pool_create(1 << 20);
    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(pool, 1);
    test_bytes(pool);
    test_round_trip(pool);
    test_arrays(pool);
    test_alignment(pool);
    test_temporary(pool);
    test_network(pool, rng);
    test_damage(pool, scratch);
    remove(PATH);
    tensor_pool_destroy(scratch);
    tensor_pool_destroy(pool);
    return failures ? 1 : 0;
}
