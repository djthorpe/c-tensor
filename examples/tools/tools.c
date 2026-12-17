#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "tools.h"

#define OPEN " <tool>"
#define CLOSE "</tool>"
#define ANSWER_TOKENS 60

///////////////////////////////////////////////////////////////////////////////
// TOOLS

const char *const tools_rules =
    "root  ::= call | text\n"
    "call  ::= \" <tool>\" (\"calculator: \" sum | (\"capital: \" | \"people: \") name) \"</tool>\"\n"
    "sum   ::= [0-9]{1,9} \" \" [-+*] \" \" [0-9]{1,9}\n"
    "name  ::= [A-Z] [^<>\\x01-\\x1f]{0,40}\n"
    "text  ::= \" \" [^<] [^<]*\n";

static const char *without_the(const char *name)
{
    return strncmp(name, "the ", 4) == 0 ? name + 4 : name;
}

// Large numbers are hard to copy, so people are counted in millions
static void write_people(double people, char result[RESULT])
{
    snprintf(result, RESULT, people < 1e9 ? "%.1f million" : "%.2f billion", people < 1e9 ? people / 1e6 : people / 1e9);
}

bool tool_run(const countries_t *countries, const char *call, char result[RESULT])
{
    long a, b;
    char sign, name[64];
    int used = 0;
    if (sscanf(call, "calculator: %9ld %c %9ld%n", &a, &sign, &b, &used) == 3 && call[used] == 0 && strchr("+-*", sign) != NULL)
    {
        snprintf(result, RESULT, "%lld", sign == '+' ? (long long)a + b : sign == '-' ? (long long)a - b : (long long)a * b);
        return true;
    }
    const bool capital = sscanf(call, "capital: %63[^\n]", name) == 1;
    if (!capital && sscanf(call, "people: %63[^\n]", name) != 1)
    {
        return false;
    }
    snprintf(result, RESULT, "unknown");
    for (int i = 0; i < countries->n; i++)
    {
        const country_t *c = &countries->all[i];
        if (strcmp(without_the(c->name), without_the(name)) == 0)
        {
            if (capital)
            {
                snprintf(result, RESULT, "%s", c->capital);
            }
            else
            {
                write_people(c->people, result);
            }
        }
    }
    return true;
}

///////////////////////////////////////////////////////////////////////////////
// EXAMPLES

#define WAYS 16

// Ways to ask, for training and then for testing. %s is a country.
static const char *const ask_capital[2][WAYS] = {
    {"What is the capital of %s?", "What's the capital of %s?", "Which city is the capital of %s?", "Tell me the capital of %s.", "Name the capital city of %s.", "What is the name of the capital of %s?", "Can you tell me the capital of %s?", "I'd like to know what the capital of %s is.",
     "Please find the capital of %s.", "What city is %s's capital?", "Where is the government of %s?", "Do you remember the capital of %s?"},
    {"Do you know what the capital of %s is?", "I need to know the capital of %s.", "Which is the capital city in %s?"},
};
static const char *const ask_people[2][WAYS] = {
    {"How many people live in %s?", "What is the population of %s?", "What's the population of %s?", "How big is the population of %s?", "Tell me how many people there are in %s.", "Can you tell me the population of %s?", "I'd like to know how many people %s has.", "How many people does %s have?",
     "What's the number of inhabitants of %s?", "Please find the population of %s.", "About how many people are there in %s?", "How large is %s's population?"},
    {"How many inhabitants does %s have?", "Do you know the population of %s?", "How many people are living in %s today?"},
};

// The same for sums, where the first %d is the first number of the call. After a - at the
// start, it's the second.
static const char *const ask_sum[3][2][WAYS] = {
    {{"What is %d + %d?", "What's %d + %d?", "How much is %d plus %d?", "What is %d plus %d?", "Add %d and %d.", "Work out %d + %d.", "%d + %d", "%d + %d is what?", "Find the sum of %d and %d.", "What do I get if I add %d to %d?", "Please calculate %d + %d.", "What does %d plus %d make?"},
     {"Can you tell me what %d + %d is?", "%d + %d = ?", "What's the sum of %d and %d?"}},
    {{"What is %d - %d?", "What's %d - %d?", "How much is %d minus %d?", "What is %d minus %d?", "Work out %d - %d.", "-Take %d away from %d.", "%d - %d", "%d - %d is what?", "Find the difference between %d and %d.", "-What do I get if I subtract %d from %d?", "Please calculate %d - %d.", "-Take %d from %d."},
     {"Can you tell me what %d - %d is?", "%d - %d = ?", "-Subtract %d from %d."}},
    {{"What is %d * %d?", "What's %d * %d?", "How much is %d times %d?", "What is %d times %d?", "Multiply %d by %d.", "Work out %d * %d.", "%d * %d", "%d * %d is what?", "Find the product of %d and %d.", "What do I get if I multiply %d by %d?", "Please calculate %d * %d.", "What does %d times %d make?"},
     {"Can you tell me what %d * %d is?", "%d * %d = ?", "What's the product of %d and %d?"}},
};
static const char *const ask_story[3][2][WAYS] = {
    {{"Anna has %d stamps and gets %d more. How many does she have?", "There are %d boys and %d girls in a school. How many children are there?", "I walked %d steps before lunch and %d after it. How many did I walk?", "A farm has %d cows and %d sheep. How many animals does it have?", "Tom saved %d dollars, and then another %d. How much has he saved?",
      "A bus had %d people on it, and %d got on. How many are on it now?", "We sold %d tickets on Monday and %d on Tuesday. How many did we sell?", "One bag weighs %d grams and another weighs %d grams. What do they weigh together?", "There were %d birds in a tree, and %d more came. How many birds are there?", "My book has %d pages and yours has %d. How many pages are there in both?"},
     {"I have %d apples and buy %d more. How many do I have now?", "There are %d red cars and %d blue cars. How many cars are there?", "A book costs %d pounds and a pen costs %d pounds. What do they cost together?"}},
    {{"Anna had %d stamps and gave away %d. How many does she have left?", "There were %d birds in a tree, and %d flew away. How many are still there?", "Tom had %d dollars and spent %d. How much does he have left?", "A bottle had %d drops in it, and %d leaked out. How many are left?", "There are %d seats, and %d are taken. How many are free?",
      "A farm had %d sheep and lost %d. How many does it have now?", "I need %d points and I have %d. How many more do I need?", "The road is %d miles long, and I've done %d. How far is there to go?", "We baked %d cakes and sold %d. How many do we still have?", "There were %d children in a park, and %d went home. How many stayed?"},
     {"I had %d apples and ate %d of them. How many are left?", "There were %d people on a train, and %d got off. How many are still on it?", "A shop had %d books and sold %d. How many does it still have?"}},
    {{"Anna has %d bags with %d stamps in each. How many stamps does she have?", "There are %d rows with %d seats in each. How many seats are there?", "A farm has %d fields with %d cows in each. How many cows does it have?", "Tom saves %d dollars a month for %d months. How much does he save?", "A wall has %d rows of %d bricks. How many bricks are in it?",
      "I run %d miles a week for %d weeks. How far do I run?", "We have %d tables with %d chairs each. How many chairs do we have?", "One ticket costs %d dollars. What do %d tickets cost?", "There are %d shelves, and each has %d books. How many books are there?", "A machine makes %d toys an hour. How many does it make in %d hours?"},
     {"There are %d boxes with %d apples in each. How many apples are there?", "A train has %d coaches with %d seats each. How many seats does it have?", "I read %d pages a day for %d days. How many pages is that?"}},
};
static const char *const nowhere[2][8] = {
    {"Atlantis", "Narnia", "Mordor", "Wonderland", "Gondor", "Utopia", "Neverland", "Lilliput"},
    {"Westeros", "Wakanda", "Ruritania", "Zubrowka", "Genovia", "Shangri-La", "Freedonia", "Florin"},
};

static const char *pick(tensor_math_rand_generator_t *rng, const char *const *from, size_t max)
{
    size_t n = 0;
    while (n < max && from[n] != NULL)
    {
        n++;
    }
    return from[tensor_math_rand_uint64(rng) % n];
}

static int number(tensor_math_rand_generator_t *rng, int digits)
{
    int from = 1, to = 10;
    digits = digits ? digits : 1 + (int)(tensor_math_rand_uint64(rng) % 4);
    for (int i = 1; i < digits; i++)
    {
        from = to;
        to *= 10;
    }
    return from + (int)(tensor_math_rand_uint64(rng) % (uint64_t)(to - from));
}

// The question wordings aren't literals here, so that the compiler can't check them
#pragma GCC diagnostic ignored "-Wformat-nonliteral"
void example_create(tensor_math_rand_generator_t *rng, const countries_t *countries, kind_t kind, bool test, int digits, size_t ways, example_t *e)
{
    ways = ways ? ways : WAYS;
    *e = (example_t){.kind = kind};
    if (kind == KIND_SUM || kind == KIND_STORY)
    {
        const int sign = (int)(tensor_math_rand_uint64(rng) % 3);
        int a = number(rng, digits), b = number(rng, digits);
        if (sign == 1 && a < b)
        {
            const int c = a;
            a = b;
            b = c;
        }
        const char *ask = kind == KIND_STORY ? pick(rng, ask_story[sign][test], ways) : pick(rng, ask_sum[sign][test], ways);
        const bool swap = ask[0] == '-';
        snprintf(e->question, sizeof(e->question), ask + swap, swap ? b : a, swap ? a : b);
        snprintf(e->call, sizeof(e->call), "calculator: %d %c %d", a, "+-*"[sign], b);
        tool_run(countries, e->call, e->result);
        snprintf(e->answer, sizeof(e->answer), "%d %c %d is %s.", a, "+-*"[sign], b, e->result);
        return;
    }
    const char *name;
    bool capital = kind == KIND_CAPITAL;
    if (kind == KIND_UNKNOWN)
    {
        name = pick(rng, nowhere[test], 8);
        capital = tensor_math_rand_uint64(rng) % 2;
    }
    else
    {
        const country_t *c;
        do
        {
            c = &countries->all[tensor_math_rand_uint64(rng) % (uint64_t)countries->n];
        } while (c->taught == test);
        name = c->name;
    }
    snprintf(e->question, sizeof(e->question), pick(rng, capital ? ask_capital[test] : ask_people[test], ways), name);
    snprintf(e->call, sizeof(e->call), "%s: %s", capital ? "capital" : "people", without_the(name));
    tool_run(countries, e->call, e->result);
    if (kind == KIND_UNKNOWN)
    {
        snprintf(e->answer, sizeof(e->answer), capital ? "I don't know the capital of %s." : "I don't know how many people live in %s.", name);
    }
    else if (capital)
    {
        snprintf(e->answer, sizeof(e->answer), "The capital of %s is %s.", name, e->result);
    }
    else
    {
        snprintf(e->answer, sizeof(e->answer), "There are %s people in %s.", e->result, name);
    }
}

///////////////////////////////////////////////////////////////////////////////
// TRAINING

// Add a text to a row, and whether to learn it. After the last token which is learned
// comes the one which ends a text, even where more follows: it's the program which writes
// the result, so the network has to stop for it.
static bool add(tensor_pool_t *work, tensor_bpe_t *bpe, lesson_t *lesson, uint32_t *n, const char *text, bool learn)
{
    tensor_t *t = tensor_bpe_encode(work, bpe, text, strlen(text));
    const uint32_t size = t ? tensor_nelems(t) : 0;
    if (size == 0 || *n + size > ROW)
    {
        return false;
    }
    const int32_t *tokens = tensor_data_int32(t);
    for (uint32_t i = 0; i < size; i++)
    {
        lesson->tokens[*n + i] = tokens[i];
        lesson->next[*n + i] = !learn ? TENSOR_IGNORE : i + 1 < size ? tokens[i + 1] : tensor_bpe_end(bpe);
    }
    if (learn)
    {
        lesson->next[*n - 1] = tokens[0];
    }
    *n += size;
    return true;
}

bool lesson_create(tensor_pool_t *work, tensor_bpe_t *bpe, const example_t *e, lesson_t *lesson)
{
    tensor_pool_zero(work);
    for (uint32_t i = 0; i < ROW; i++)
    {
        lesson->tokens[i] = tensor_bpe_end(bpe);
        lesson->next[i] = TENSOR_IGNORE;
    }
    uint32_t n = 0;
    char *text = tensor_pool_alloc(work, 8192, NULL);
    if (text == NULL || snprintf(text, 8192, "Question: %s\nAnswer:", e->question) >= 8192 || !add(work, bpe, lesson, &n, text, false))
    {
        return false;
    }
    if (e->call[0] != 0)
    {
        snprintf(text, 8192, OPEN "%s" CLOSE, e->call);
        bool ok = add(work, bpe, lesson, &n, text, true);
        snprintf(text, 8192, "<result>%s</result>", e->result);
        if (!ok || !add(work, bpe, lesson, &n, text, false))
        {
            return false;
        }
    }
    return snprintf(text, 8192, " %s", e->answer) < 8192 && add(work, bpe, lesson, &n, text, true);
}

tensor_t *lessons_loss(tensor_pool_t *pool, nn_t *net, lesson_t *const *lessons, uint32_t n)
{
    tensor_t *x = tensor_create_int32(pool, (uint32_t[]){n, ROW, 0}, NULL);
    tensor_t *y = tensor_create_int32(pool, (uint32_t[]){n * ROW, 0}, NULL);
    if (x == NULL || y == NULL)
    {
        return NULL;
    }
    for (uint32_t i = 0; i < n; i++)
    {
        memcpy(tensor_data_int32(x) + (size_t)i * ROW, lessons[i]->tokens, ROW * sizeof(int32_t));
        memcpy(tensor_data_int32(y) + (size_t)i * ROW, lessons[i]->next, ROW * sizeof(int32_t));
    }
    tensor_t *scores = nn_forward_train(pool, net, x);
    return scores ? tensor_cross_entropy(pool, tensor_reshape(pool, scores, (uint32_t[]){n * ROW, tensor_dim(scores, 2), 0}), y) : NULL;
}

///////////////////////////////////////////////////////////////////////////////
// ASKING

bool tools_answer(const tools_t *tools, const char *question, reply_t *reply)
{
    const asked_t *asked = &tools->asked;
    *reply = (reply_t){0};
    int32_t tokens[512 + ANSWER_TOKENS];
    uint32_t n = 0;
    char text[2048];
    if (snprintf(text, sizeof(text), "Question: %s\nAnswer:", question) >= (int)sizeof(text))
    {
        fprintf(stderr, "the question is too long\n");
        return false;
    }
    for (int turn = 0; turn <= MAX_CALLS; turn++)
    {
        // Add what the program writes: the question, and then each result
        tensor_pool_zero(asked->pool);
        tensor_t *t = tensor_bpe_encode(asked->pool, asked->bpe, text, strlen(text));
        if (t == NULL || n + tensor_nelems(t) > 512)
        {
            fprintf(stderr, "the question is too long\n");
            return false;
        }
        memcpy(tokens + n, tensor_data_int32(t), tensor_bytes(t));
        n += tensor_nelems(t);

        tensor_pick_t pick;
        if (tools->grammar != NULL)
        {
            pick = tensor_grammar_pick(tools->grammar, (tensor_pick_t){0});
        }
        const uint32_t total = nn_generate(asked->pool, asked->net, asked->memory, tokens, n, n + ANSWER_TOKENS, tensor_bpe_end(asked->bpe), tools->grammar ? &pick : NULL);
        const char *said = total > n ? tensor_bpe_decode(asked->pool, asked->bpe, tokens + n, total - n) : total == n ? "" : NULL;
        if (said == NULL)
        {
            return false;
        }
        n = total;
        const size_t size = strlen(said), open = strlen(OPEN), close = strlen(CLOSE);
        if (strncmp(said, OPEN, open) != 0 || size < open + close || strcmp(said + size - close, CLOSE) != 0 || size - open - close >= CALL || turn == MAX_CALLS)
        {
            snprintf(reply->answer, sizeof(reply->answer), "%s", said + (said[0] == ' '));
            reply->unread = reply->unread || strstr(said, "<tool>") != NULL;
            return true;
        }

        char call[CALL], result[RESULT];
        snprintf(call, sizeof(call), "%.*s", (int)(size - open - close), said + open);
        if (!tool_run(tools->countries, call, result))
        {
            reply->unread = true;
            snprintf(result, sizeof(result), "unknown");
        }
        if (reply->calls++ == 0)
        {
            memcpy(reply->call, call, sizeof(call));
            memcpy(reply->result, result, sizeof(result));
        }
        snprintf(text, sizeof(text), "<result>%s</result>", result);
    }
    return true;
}

bool tools_last_number(const char *text, const char *want)
{
    char number[RESULT] = "";
    for (const char *at = text; *at != 0;)
    {
        if (!isdigit((unsigned char)*at))
        {
            at++;
            continue;
        }
        size_t n = 0;
        if (at > text && at[-1] == '-' && (at - 1 == text || !isalnum((unsigned char)at[-2])))
        {
            number[n++] = '-';
        }
        // A point or a comma is part of it when there's a digit after it
        for (; isdigit((unsigned char)*at) || ((*at == '.' || *at == ',') && isdigit((unsigned char)at[1])); at++)
        {
            if (*at != ',' && n + 1 < sizeof(number))
            {
                number[n++] = *at;
            }
        }
        number[n] = 0;
    }
    return strcmp(number, want) == 0;
}
