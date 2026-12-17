#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor/grammar.h>

// Each rule is a list of choices, and each choice is a list of items. An item is either
// one byte out of a set, or another rule. Everything else is turned into those: "a*" is a
// new rule, which is either "a" and then itself again, or nothing.
//
// To follow some text, a grammar has to remember what comes after the rule it's in, and
// after the rule which that one is in, and so on. That's a stack. With choices, there are
// several ways which still fit, so there are several stacks.

#define NONE UINT32_MAX
#define MAX_NAME 64
#define MAX_TIMES 1000   // In a{n}
#define MAX_DEPTH 256    // Of brackets in the rules
#define MAX_NODES 262144 // In all the stacks, for one step
#define MAX_WAYS 4096    // Stacks at one place in the text

typedef struct
{
    bool is_rule;
    uint32_t value; // Which rule, or which set
} symbol_t;

typedef struct
{
    symbol_t symbol;
    uint32_t next; // The item after this one, or NONE
} item_t;

typedef struct
{
    uint32_t first; // Item, or NONE if there's nothing in it
    uint32_t next;  // The next choice for the same rule, or NONE
} choice_t;

typedef struct
{
    char name[MAX_NAME]; // Empty if it was made from brackets, or a repeat
    uint32_t first;      // Choice, or NONE if the rule hasn't been read yet
    bool empty;          // Whether nothing at all fits it
    bool ends;           // Whether any text which fits it is ever complete
    uint8_t seen;        // For finding rules which start with themselves
} rule_t;

// 256 bits: one for each byte
typedef struct
{
    uint64_t bits[4];
} set_t;

// An item which is waiting in a stack, and what's below it. The same item on the same
// stack is always the same node, so two stacks are equal if their numbers are.
typedef struct
{
    uint32_t item, below;
    uint32_t chain; // The next node in the same bucket
    uint32_t seen;  // The last step which got here
} node_t;

// An array which grows
typedef struct
{
    void *data;
    uint32_t n, max;
} list_t;

struct tensor_grammar_instance
{
    tensor_pool_t *pool;
    tensor_bpe_t *bpe;
    int32_t end;
    list_t items, choices, rules, sets;
    uint32_t root;

    // The stacks for each place in the token being checked. Those for the first place are
    // where the text is. DONE is the empty stack, for a text which fits the rules.
    uint32_t *ways;  // [MAX_WAYS] for the text, then those for each byte of a token
    uint32_t *place; // Where those for each byte start
    uint32_t nways;  // For the text

    node_t *nodes, *old;
    uint32_t *buckets;
    uint32_t nnodes;
    uint32_t *waiting; // [MAX_NODES] rules which expand still has to look into
    uint32_t nwaiting;
    uint32_t turn;     // Goes up by one for each step
    bool full;         // Whether the last step had too many ways or nodes

    // Tokens in alphabetical order, so that those which start in the same way are next
    // to each other, and which of them are allowed
    uint32_t *order, ntokens;
    bool *allowed;
    bool ready;
};

#define DONE UINT32_MAX
#define BUCKETS 65536 // A power of two

#define ITEM(g, i) (&((item_t *)(g)->items.data)[i])
#define CHOICE(g, i) (&((choice_t *)(g)->choices.data)[i])
#define RULE(g, i) (&((rule_t *)(g)->rules.data)[i])
#define SET(g, i) (&((set_t *)(g)->sets.data)[i])

///////////////////////////////////////////////////////////////////////////////
// BUILDING THE RULES

// Add a value to the end of a list, and return its number, or NONE if the pool is full
static uint32_t add(tensor_pool_t *pool, list_t *list, const void *value, size_t size)
{
    if (list->n == list->max)
    {
        uint32_t max = list->max ? list->max * 2 : 64;
        void *data = tensor_pool_alloc(pool, max * size, NULL);
        if (data == NULL)
        {
            return NONE;
        }
        if (list->n > 0)
        {
            memcpy(data, list->data, list->n * size);
        }
        list->data = data;
        list->max = max;
    }
    memcpy((char *)list->data + list->n * size, value, size);
    return list->n++;
}

static uint32_t add_rule(tensor_grammar_t *g)
{
    return add(g->pool, &g->rules, &(rule_t){.first = NONE}, sizeof(rule_t));
}

// Add a choice to a rule, made of n symbols
static bool add_choice(tensor_grammar_t *g, uint32_t rule, const symbol_t *symbols, uint32_t n)
{
    uint32_t next = NONE;
    for (uint32_t i = n; i > 0; i--)
    {
        next = add(g->pool, &g->items, &(item_t){symbols[i - 1], next}, sizeof(item_t));
        if (next == NONE)
        {
            return false;
        }
    }

    // They're tried in any order, so it can go at the front
    uint32_t choice = add(g->pool, &g->choices, &(choice_t){next, RULE(g, rule)->first}, sizeof(choice_t));
    if (choice == NONE)
    {
        return false;
    }
    RULE(g, rule)->first = choice;
    return true;
}

static void set_range(set_t *set, uint32_t from, uint32_t to)
{
    for (uint32_t i = from; i <= to; i++)
    {
        set->bits[i / 64] |= (uint64_t)1 << (i % 64);
    }
}

static bool add_set(tensor_grammar_t *g, const set_t *set, symbol_t *symbol)
{
    *symbol = (symbol_t){false, add(g->pool, &g->sets, set, sizeof(set_t))};
    return symbol->value != NONE;
}

// Add to a rule every character which isn't ASCII: from two to four bytes of UTF-8. The
// second byte has a smaller range after some of the first ones, as there's only one right
// way to write each character.
static bool add_others(tensor_grammar_t *g, uint32_t rule)
{
    static const struct
    {
        uint8_t from, to, second_from, second_to, more;
    } forms[] = {
        {0xC2, 0xDF, 0x80, 0xBF, 0}, {0xE0, 0xE0, 0xA0, 0xBF, 1}, {0xE1, 0xEC, 0x80, 0xBF, 1}, {0xED, 0xED, 0x80, 0x9F, 1}, {0xEE, 0xEF, 0x80, 0xBF, 1},
        {0xF0, 0xF0, 0x90, 0xBF, 2}, {0xF1, 0xF3, 0x80, 0xBF, 2}, {0xF4, 0xF4, 0x80, 0x8F, 2},
    };
    for (size_t i = 0; i < sizeof(forms) / sizeof(forms[0]); i++)
    {
        set_t first = {0}, second = {0}, more = {0};
        set_range(&first, forms[i].from, forms[i].to);
        set_range(&second, forms[i].second_from, forms[i].second_to);
        set_range(&more, 0x80, 0xBF);
        symbol_t symbols[4];
        if (!add_set(g, &first, &symbols[0]) || !add_set(g, &second, &symbols[1]) || !add_set(g, &more, &symbols[2]))
        {
            return false;
        }
        symbols[3] = symbols[2];
        if (!add_choice(g, rule, symbols, 2u + forms[i].more))
        {
            return false;
        }
    }
    return true;
}

// Make a rule for a symbol, from min to max times. A max of NONE is any number.
static bool add_repeat(tensor_grammar_t *g, symbol_t *symbol, uint32_t min, uint32_t max)
{
    // What can follow those which have to be there: for a{2,4}, that's (a a?)?
    const symbol_t one = *symbol;
    symbol_t rest = {true, NONE};
    if (max == NONE)
    {
        rest.value = add_rule(g);
        if (rest.value == NONE || !add_choice(g, rest.value, NULL, 0) || !add_choice(g, rest.value, (symbol_t[]){one, rest}, 2))
        {
            return false;
        }
    }
    for (uint32_t i = min; max != NONE && i < max; i++)
    {
        uint32_t rule = add_rule(g);
        if (rule == NONE || !add_choice(g, rule, NULL, 0) || !add_choice(g, rule, (symbol_t[]){one, rest}, rest.value == NONE ? 1 : 2))
        {
            return false;
        }
        rest.value = rule;
    }
    symbol_t symbols[MAX_TIMES + 1];
    for (uint32_t i = 0; i < min; i++)
    {
        symbols[i] = one;
    }
    symbols[min] = rest;
    *symbol = (symbol_t){true, add_rule(g)};
    return symbol->value != NONE && add_choice(g, symbol->value, symbols, min + (rest.value != NONE));
}

///////////////////////////////////////////////////////////////////////////////
// READING THE RULES

typedef struct
{
    tensor_grammar_t *g;
    const char *start, *at;
    const char *error; // NULL if there's none so far
} reader_t;

static bool fail(reader_t *r, const char *error)
{
    r->error = r->error ? r->error : error;
    return false;
}

static void skip_space(reader_t *r, bool lines)
{
    for (;; r->at++)
    {
        if (*r->at == '#')
        {
            r->at += strcspn(r->at, "\r\n");
        }
        if (*r->at == 0 || strchr(lines ? " \t\r\n" : " \t", *r->at) == NULL)
        {
            return;
        }
    }
}

static bool is_name(char c)
{
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_';
}

// Read a name, and find its rule. If there isn't one yet, make it, as it may come later.
static uint32_t read_name(reader_t *r)
{
    size_t n = 0;
    while (is_name(r->at[n]))
    {
        n++;
    }
    if (n == 0 || n >= MAX_NAME)
    {
        fail(r, n == 0 ? "expected a name" : "the name is too long");
        return NONE;
    }
    const char *name = r->at;
    r->at += n;
    for (uint32_t i = 0; i < r->g->rules.n; i++)
    {
        const char *other = RULE(r->g, i)->name;
        if (strncmp(other, name, n) == 0 && other[n] == 0)
        {
            return i;
        }
    }
    uint32_t rule = add_rule(r->g);
    if (rule == NONE)
    {
        fail(r, "out of memory");
        return NONE;
    }
    memcpy(RULE(r->g, rule)->name, name, n);
    return rule;
}

static int hex(char c)
{
    return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
}

// Read from inside "" or []: one byte of the text as it is, or a whole character written
// after a backslash. Returns -1 on error.
static int read_byte(reader_t *r, bool *character)
{
    *character = *r->at == '\\';
    const char c = *r->at;
    if (c == 0 || c == '\n')
    {
        fail(r, "expected the end of the text before the end of the line");
        return -1;
    }
    r->at++;
    if (c != '\\')
    {
        return (unsigned char)c;
    }
    const char e = *r->at;
    if (e == 'x')
    {
        int a = hex(r->at[1]), b = a < 0 ? -1 : hex(r->at[2]);
        if (b < 0)
        {
            fail(r, "expected two digits after \\x");
            return -1;
        }
        r->at += 3;
        return 16 * a + b;
    }
    const char *from = "nrt\\\"[]-^", *to = "\n\r\t\\\"[]-^", *found = e ? strchr(from, e) : NULL;
    if (found == NULL)
    {
        fail(r, "this can't come after a \\");
        return -1;
    }
    r->at++;
    return (unsigned char)to[found - from];
}

// Read what's in quotes, as a rule with one choice
static bool read_text(reader_t *r, symbol_t *symbol)
{
    uint32_t first = NONE, last = NONE;
    r->at++;
    while (*r->at != '"')
    {
        bool character;
        const int c = read_byte(r, &character);
        if (c < 0)
        {
            return false;
        }

        // \xE9 is the character é, which is two bytes in UTF-8
        const bool two = character && c > 127;
        const uint32_t bytes[] = {two ? 0xC0u | (uint32_t)c >> 6 : (uint32_t)c, 0x80u | ((uint32_t)c & 0x3F)};
        for (int b = 0; b < 1 + two; b++)
        {
            set_t set = {0};
            set_range(&set, bytes[b], bytes[b]);
            item_t item = {.next = NONE};
            uint32_t i = add_set(r->g, &set, &item.symbol) ? add(r->g->pool, &r->g->items, &item, sizeof(item_t)) : NONE;
            if (i == NONE)
            {
                return fail(r, "out of memory");
            }
            if (last != NONE)
            {
                ITEM(r->g, last)->next = i;
            }
            first = first == NONE ? i : first;
            last = i;
        }
    }
    r->at++;
    *symbol = (symbol_t){true, add_rule(r->g)};
    if (symbol->value == NONE || !add_choice(r->g, symbol->value, NULL, 0))
    {
        return fail(r, "out of memory");
    }
    CHOICE(r->g, RULE(r->g, symbol->value)->first)->first = first;
    return true;
}

// Read one character out of several
static bool read_class(reader_t *r, symbol_t *symbol)
{
    set_t set = {0};
    r->at++;
    const bool but = *r->at == '^';
    r->at += but;
    while (*r->at != ']')
    {
        bool character;
        int from = read_byte(r, &character), to = from;
        if (from >= 0 && r->at[0] == '-' && r->at[1] != ']')
        {
            r->at++;
            to = read_byte(r, &character);
        }
        if (from < 0 || to < 0)
        {
            return false;
        }
        if (from > 127 || to > 127)
        {
            return fail(r, "only ASCII characters can be in [ ]");
        }
        if (from > to)
        {
            return fail(r, "the range is the wrong way round");
        }
        set_range(&set, (uint32_t)from, (uint32_t)to);
    }
    r->at++;
    if (!but)
    {
        if ((set.bits[0] | set.bits[1]) == 0)
        {
            return fail(r, "there's nothing in the [ ]");
        }
        return add_set(r->g, &set, symbol) || fail(r, "out of memory");
    }
    set = (set_t){{~set.bits[0] & ~(uint64_t)1, ~set.bits[1], 0, 0}};
    symbol_t ascii;
    *symbol = (symbol_t){true, add_rule(r->g)};
    if (symbol->value == NONE || !add_set(r->g, &set, &ascii) || !add_choice(r->g, symbol->value, &ascii, 1) || !add_others(r->g, symbol->value))
    {
        return fail(r, "out of memory");
    }
    return true;
}

static bool read_number(reader_t *r, uint32_t *n)
{
    *n = 0;
    if (*r->at < '0' || *r->at > '9')
    {
        return fail(r, "expected a number");
    }
    while (*r->at >= '0' && *r->at <= '9')
    {
        *n = *n * 10 + (uint32_t)(*r->at++ - '0');
        if (*n > MAX_TIMES)
        {
            return fail(r, "it can't be repeated more than 1000 times");
        }
    }
    skip_space(r, false);
    return true;
}

// Read how often the last symbol can be there, if it says so
static bool read_repeat(reader_t *r, symbol_t *symbol)
{
    uint32_t min, max;
    switch (*r->at)
    {
    case '?':
        min = 0, max = 1;
        break;
    case '*':
        min = 0, max = NONE;
        break;
    case '+':
        min = 1, max = NONE;
        break;
    case '{':
        r->at++;
        skip_space(r, false);
        if (!read_number(r, &min))
        {
            return false;
        }
        max = min;
        if (*r->at == ',')
        {
            r->at++;
            skip_space(r, false);
            max = NONE;
            if (*r->at != '}' && !read_number(r, &max))
            {
                return false;
            }
        }
        if (*r->at != '}' || max < min)
        {
            return fail(r, max < min ? "the numbers are the wrong way round" : "expected a }");
        }
        break;
    default:
        return true;
    }
    r->at++;
    return add_repeat(r->g, symbol, min, max) || fail(r, "out of memory");
}

// Read choices up to the end of the line, or if depth is more than 0, up to a )
static bool read_choices(reader_t *r, uint32_t rule, uint32_t depth)
{
    if (depth > MAX_DEPTH)
    {
        return fail(r, "there are too many brackets inside each other");
    }
    for (;;)
    {
        // Link the items together as they come
        uint32_t first = NONE, last = NONE;
        for (;;)
        {
            skip_space(r, depth > 0);
            symbol_t symbol;
            const char c = *r->at;
            if (c == '"')
            {
                if (!read_text(r, &symbol))
                {
                    return false;
                }
            }
            else if (c == '[')
            {
                if (!read_class(r, &symbol))
                {
                    return false;
                }
            }
            else if (c == '.')
            {
                set_t ascii = {{~(uint64_t)1, ~(uint64_t)0, 0, 0}};
                symbol_t s;
                r->at++;
                symbol = (symbol_t){true, add_rule(r->g)};
                if (symbol.value == NONE || !add_set(r->g, &ascii, &s) || !add_choice(r->g, symbol.value, &s, 1) || !add_others(r->g, symbol.value))
                {
                    return fail(r, "out of memory");
                }
            }
            else if (c == '(')
            {
                r->at++;
                symbol = (symbol_t){true, add_rule(r->g)};
                if (symbol.value == NONE)
                {
                    return fail(r, "out of memory");
                }
                if (!read_choices(r, symbol.value, depth + 1))
                {
                    return false;
                }
                r->at++;
            }
            else if (is_name(c))
            {
                symbol = (symbol_t){true, read_name(r)};
                if (symbol.value == NONE)
                {
                    return false;
                }
            }
            else
            {
                break;
            }
            skip_space(r, depth > 0);
            if (!read_repeat(r, &symbol))
            {
                return false;
            }
            uint32_t item = add(r->g->pool, &r->g->items, &(item_t){symbol, NONE}, sizeof(item_t));
            if (item == NONE)
            {
                return fail(r, "out of memory");
            }
            if (last != NONE)
            {
                ITEM(r->g, last)->next = item;
            }
            first = first == NONE ? item : first;
            last = item;
        }
        if (!add_choice(r->g, rule, NULL, 0))
        {
            return fail(r, "out of memory");
        }
        CHOICE(r->g, RULE(r->g, rule)->first)->first = first;
        if (*r->at == '|')
        {
            r->at++;
            skip_space(r, true);
            continue;
        }
        if (depth > 0)
        {
            return *r->at == ')' || fail(r, "expected a )");
        }
        return *r->at == 0 || *r->at == '\n' || *r->at == '\r' || fail(r, "expected something else here");
    }
}

// Whether a rule can start with itself. Following one would never end, as it has to get
// through the rule before it has read anything.
static bool starts_with_itself(tensor_grammar_t *g, uint32_t rule)
{
    RULE(g, rule)->seen = 1;
    for (uint32_t c = RULE(g, rule)->first; c != NONE; c = CHOICE(g, c)->next)
    {
        // Any item can be the first, if all those before it can be empty
        for (uint32_t i = CHOICE(g, c)->first; i != NONE && ITEM(g, i)->symbol.is_rule; i = ITEM(g, i)->next)
        {
            const uint32_t to = ITEM(g, i)->symbol.value;
            if (RULE(g, to)->seen == 1 || (RULE(g, to)->seen == 0 && starts_with_itself(g, to)))
            {
                return true;
            }
            if (!RULE(g, to)->empty)
            {
                break;
            }
        }
    }
    RULE(g, rule)->seen = 2;
    return false;
}

// Whether a rule has a choice where every item can be empty, or where every item ends. This
// depends on what's known so far about the other rules.
static bool has_choice(tensor_grammar_t *g, uint32_t rule, bool empty)
{
    for (uint32_t c = RULE(g, rule)->first; c != NONE; c = CHOICE(g, c)->next)
    {
        uint32_t i = CHOICE(g, c)->first;
        for (; i != NONE; i = ITEM(g, i)->next)
        {
            const symbol_t symbol = ITEM(g, i)->symbol;
            if (symbol.is_rule ? !(empty ? RULE(g, symbol.value)->empty : RULE(g, symbol.value)->ends) : empty)
            {
                break;
            }
        }
        if (i == NONE)
        {
            return true;
        }
    }
    return false;
}

static bool check_rules(tensor_grammar_t *g)
{
    g->root = NONE;
    for (uint32_t i = 0; i < g->rules.n; i++)
    {
        if (RULE(g, i)->first == NONE)
        {
            fprintf(stderr, "grammar: there's no rule called %s\n", RULE(g, i)->name);
            return false;
        }
        g->root = strcmp(RULE(g, i)->name, "root") == 0 ? i : g->root;
    }
    if (g->root == NONE)
    {
        fprintf(stderr, "grammar: there's no rule called root\n");
        return false;
    }

    // Go round until nothing changes, as each rule depends on others
    for (bool again = true; again;)
    {
        again = false;
        for (uint32_t i = 0; i < g->rules.n; i++)
        {
            rule_t *rule = RULE(g, i);
            const bool empty = !rule->empty && has_choice(g, i, true), ends = !rule->ends && has_choice(g, i, false);
            rule->empty = rule->empty || empty;
            rule->ends = rule->ends || ends;
            again = again || empty || ends;
        }
    }
    for (uint32_t i = 0; i < g->rules.n; i++)
    {
        if (RULE(g, i)->seen == 0 && starts_with_itself(g, i))
        {
            fprintf(stderr, "grammar: a rule can start with itself, or repeats something which can be empty%s%s\n", RULE(g, i)->name[0] ? ": " : "", RULE(g, i)->name);
            return false;
        }
    }
    for (uint32_t i = 0; i < g->rules.n; i++)
    {
        // With one of these, a text could get to where it can never end
        if (!RULE(g, i)->ends)
        {
            fprintf(stderr, "grammar: a rule always needs more text, so it never ends%s%s\n", RULE(g, i)->name[0] ? ": " : "", RULE(g, i)->name);
            return false;
        }
    }
    return true;
}

static bool read_rules(tensor_grammar_t *g, const char *rules)
{
    reader_t r = {.g = g, .start = rules, .at = rules};
    for (skip_space(&r, true); *r.at != 0 && r.error == NULL; skip_space(&r, true))
    {
        const uint32_t rule = read_name(&r);
        if (rule == NONE)
        {
            break;
        }
        skip_space(&r, false);
        if (strncmp(r.at, "::=", 3) != 0)
        {
            fail(&r, "expected ::=");
            break;
        }
        if (RULE(g, rule)->first != NONE)
        {
            fail(&r, "there are two rules with this name");
            break;
        }
        r.at += 3;
        skip_space(&r, true);
        read_choices(&r, rule, 0);
    }
    if (r.error != NULL)
    {
        uint32_t line = 1;
        const char *from = r.start;
        for (const char *c = r.start; c < r.at; c++)
        {
            if (*c == '\n')
            {
                line++;
                from = c + 1;
            }
        }
        fprintf(stderr, "grammar: line %u, column %u: %s\n", line, (uint32_t)(r.at - from) + 1, r.error);
        return false;
    }
    return check_rules(g);
}

///////////////////////////////////////////////////////////////////////////////
// FOLLOWING A TEXT

// Find the node for an item on top of a stack, or make it
static uint32_t node(tensor_grammar_t *g, uint32_t item, uint32_t below)
{
    uint32_t *bucket = &g->buckets[(item * 2654435761u ^ below * 2246822519u) >> 7 & (BUCKETS - 1)];
    for (uint32_t i = *bucket; i != NONE; i = g->nodes[i].chain)
    {
        if (g->nodes[i].item == item && g->nodes[i].below == below)
        {
            return i;
        }
    }
    if (g->nnodes == MAX_NODES)
    {
        g->full = true;
        return NONE;
    }
    g->nodes[g->nnodes] = (node_t){item, below, *bucket, 0};
    *bucket = g->nnodes;
    return g->nnodes++;
}

// Reach an item on top of a stack. If it's a byte, the stack is one of the ways. If it's a
// rule, it waits for expand. Two choices can lead to the same place, so each node only
// counts once in a turn.
static void reach(tensor_grammar_t *g, uint32_t item, uint32_t below, uint32_t *ways, uint32_t *n)
{
    // At the end of a choice, carry on with what was waiting
    while (item == NONE && below != DONE)
    {
        item = g->nodes[below].item;
        below = g->nodes[below].below;
    }
    const uint32_t way = item == NONE ? DONE : node(g, item, below);
    if (g->full)
    {
        return;
    }
    if (way == DONE)
    {
        for (uint32_t i = 0; i < *n; i++)
        {
            if (ways[i] == DONE)
            {
                return;
            }
        }
    }
    else
    {
        if (g->nodes[way].seen == g->turn)
        {
            return;
        }
        g->nodes[way].seen = g->turn;
        if (ITEM(g, item)->symbol.is_rule)
        {
            g->waiting[g->nwaiting++] = way;
            return;
        }
    }
    if (*n == MAX_WAYS)
    {
        g->full = true;
        return;
    }
    ways[(*n)++] = way;
}

// Add the stacks for an item, and everything after it, to the n in ways. Each rule is
// replaced by the start of each of its choices, until every stack has a byte on top.
static void expand(tensor_grammar_t *g, uint32_t item, uint32_t below, uint32_t *ways, uint32_t *n)
{
    g->nwaiting = 0;
    reach(g, item, below, ways, n);
    while (g->nwaiting > 0 && !g->full)
    {
        // There's no need to come back here if nothing comes next
        const node_t top = g->nodes[g->waiting[--g->nwaiting]];
        const item_t *rule = ITEM(g, top.item);
        const uint32_t under = rule->next == NONE ? top.below : node(g, rule->next, top.below);
        for (uint32_t c = RULE(g, rule->symbol.value)->first; !g->full && c != NONE; c = CHOICE(g, c)->next)
        {
            reach(g, CHOICE(g, c)->first, under, ways, n);
        }
    }
}

// Find which of the n stacks can read a byte, and put what's left of them in to. Returns
// how many there are, or 0 if there are too many, which also sets full.
static uint32_t step(tensor_grammar_t *g, const uint32_t *ways, uint32_t n, uint8_t byte, uint32_t *to)
{
    uint32_t count = 0;
    g->full = false;
    g->turn++;
    for (uint32_t i = 0; i < n && !g->full; i++)
    {
        if (ways[i] == DONE)
        {
            continue;
        }
        const node_t top = g->nodes[ways[i]];
        const item_t *item = ITEM(g, top.item);
        if (SET(g, item->symbol.value)->bits[byte / 64] >> (byte % 64) & 1)
        {
            expand(g, item->next, top.below, to, &count);
        }
    }
    return g->full ? 0 : count;
}

// Copy a stack from the old nodes
static uint32_t copy(tensor_grammar_t *g, uint32_t way)
{
    // From the bottom up. Turn the links round on the way down, to find the way back.
    uint32_t above = DONE;
    while (way != DONE)
    {
        const uint32_t below = g->old[way].below;
        g->old[way].below = above;
        above = way;
        way = below;
    }
    uint32_t made = DONE;
    while (above != DONE)
    {
        const uint32_t next = g->old[above].below;
        g->old[above].below = way;
        way = above;
        made = node(g, g->old[above].item, made);
        above = next;
    }
    return made;
}

// Checking tokens makes many nodes which aren't needed again. So keep only those for the
// first n of the stacks.
static void tidy(tensor_grammar_t *g, uint32_t n)
{
    node_t *nodes = g->old;
    g->old = g->nodes;
    g->nodes = nodes;
    g->nnodes = 0;
    memset(g->buckets, 0xFF, BUCKETS * sizeof(uint32_t));
    for (uint32_t i = 0; i < n; i++)
    {
        g->ways[i] = copy(g, g->ways[i]);
    }
}

// Work out which tokens can come next. Each one starts from where the last one was still
// the same, so "the", "then" and "there" only read "the" once. If that didn't fit, none
// of them do.
static void check_tokens(tensor_grammar_t *g)
{
    tidy(g, g->nways);
    bool full = false;
    const char *last = "";
    uint32_t fits = 0; // How many bytes of the last token fit
    g->place[0] = 0;
    g->place[1] = g->nways;
    for (uint32_t i = 0; i < g->ntokens; i++)
    {
        uint32_t size = 0, same = 0;
        const int32_t token = (int32_t)g->order[i];
        const char *text = tensor_bpe_token(g->bpe, token, &size);
        while (same < fits && same < size && text[same] == last[same])
        {
            same++;
        }
        const bool stopped = same == fits && last[same] != 0 && same < size && text[same] == last[same];
        last = text;
        if (stopped)
        {
            g->allowed[token] = false;
            continue;
        }
        if (g->nnodes > MAX_NODES / 2)
        {
            tidy(g, g->place[same + 1]);
        }
        for (fits = same; fits < size; fits++)
        {
            const uint32_t from = g->place[fits], n = g->place[fits + 1] - from, to = g->place[fits + 1];
            const uint32_t left = step(g, g->ways + from, n, (uint8_t)text[fits], g->ways + to);
            if (left == 0)
            {
                // With too many ways to follow, it can't be picked, as if it didn't fit
                full = full || g->full;
                break;
            }
            g->place[fits + 2] = to + left;
        }
        g->allowed[token] = size > 0 && fits == size && !tensor_bpe_is_special(g->bpe, token);
    }
    if (g->end >= 0 && (uint32_t)g->end < g->ntokens)
    {
        g->allowed[g->end] = tensor_grammar_can_end(g);
    }
    if (full)
    {
        fprintf(stderr, "grammar: there are too many ways to fit the rules, so some tokens can't be picked\n");
    }
    g->ready = true;
}

///////////////////////////////////////////////////////////////////////////////
// PUBLIC

// qsort has no way to pass this on
static _Thread_local tensor_bpe_t *sorting;

static int in_order(const void *a, const void *b)
{
    uint32_t x, y;
    const char *s = tensor_bpe_token(sorting, (int32_t) * (const uint32_t *)a, &x), *t = tensor_bpe_token(sorting, (int32_t) * (const uint32_t *)b, &y);
    int order = memcmp(s, t, x < y ? x : y);
    return order != 0 ? order : (x > y) - (x < y);
}

tensor_grammar_t *tensor_grammar_create(tensor_pool_t *pool, tensor_bpe_t *bpe, int32_t end, const char *rules)
{
    tensor_grammar_t *g = bpe && rules ? tensor_pool_alloc(pool, sizeof(tensor_grammar_t), NULL) : NULL;
    if (g == NULL)
    {
        return NULL;
    }
    memset(g, 0, sizeof(*g));
    g->pool = pool;
    g->bpe = bpe;
    g->end = end;
    g->ntokens = tensor_bpe_count(bpe);
    uint32_t longest = 0;
    for (uint32_t i = 0; i < g->ntokens; i++)
    {
        uint32_t size = 0;
        tensor_bpe_token(bpe, (int32_t)i, &size);
        longest = size > longest ? size : longest;
    }

    // For the text, and then for each byte of the longest token. Reading one needs three.
    g->ways = tensor_pool_alloc(pool, (size_t)(longest < 2 ? 3 : longest + 1) * MAX_WAYS * sizeof(uint32_t), NULL);
    g->place = tensor_pool_alloc(pool, (longest + 2) * sizeof(uint32_t), NULL);
    g->nodes = tensor_pool_alloc(pool, MAX_NODES * sizeof(node_t), NULL);
    g->old = tensor_pool_alloc(pool, MAX_NODES * sizeof(node_t), NULL);
    g->waiting = tensor_pool_alloc(pool, MAX_NODES * sizeof(uint32_t), NULL);
    g->buckets = tensor_pool_alloc(pool, BUCKETS * sizeof(uint32_t), NULL);
    g->order = tensor_pool_alloc(pool, g->ntokens * sizeof(uint32_t), NULL);
    g->allowed = tensor_pool_alloc(pool, g->ntokens * sizeof(bool), NULL);
    if (g->ways == NULL || g->place == NULL || g->nodes == NULL || g->old == NULL || g->waiting == NULL || g->buckets == NULL || g->order == NULL || g->allowed == NULL)
    {
        fprintf(stderr, "grammar: out of memory\n");
        return NULL;
    }
    if (!read_rules(g, rules))
    {
        return NULL;
    }
    for (uint32_t i = 0; i < g->ntokens; i++)
    {
        g->order[i] = i;
    }
    sorting = bpe;
    qsort(g->order, g->ntokens, sizeof(uint32_t), in_order);
    tensor_grammar_start(g);
    if (g->full)
    {
        fprintf(stderr, "grammar: there are too many ways to start\n");
        return NULL;
    }
    return g;
}

void tensor_grammar_start(tensor_grammar_t *g)
{
    g->nnodes = g->nways = 0;
    g->full = g->ready = false;
    g->turn++;
    memset(g->buckets, 0xFF, BUCKETS * sizeof(uint32_t));
    for (uint32_t c = RULE(g, g->root)->first; c != NONE; c = CHOICE(g, c)->next)
    {
        expand(g, CHOICE(g, c)->first, DONE, g->ways, &g->nways);
    }
}

bool tensor_grammar_allows(tensor_grammar_t *g, int32_t token)
{
    if (token < 0 || (uint32_t)token >= g->ntokens)
    {
        return false;
    }
    if (!g->ready)
    {
        check_tokens(g);
    }
    return g->allowed[token];
}

bool tensor_grammar_accept(tensor_grammar_t *g, int32_t token)
{
    if (token < 0 || (uint32_t)token >= g->ntokens || (g->ready && !g->allowed[token]))
    {
        return false;
    }
    if (token == g->end)
    {
        return tensor_grammar_can_end(g);
    }
    if (tensor_bpe_is_special(g->bpe, token))
    {
        return false; // Even if its name fits the rules
    }
    if (g->nnodes > MAX_NODES / 2)
    {
        tidy(g, g->nways);
    }

    // Read its bytes, and only then replace the stacks for the text
    uint32_t size = 0, n = g->nways;
    const char *text = tensor_bpe_token(g->bpe, token, &size);
    uint32_t *from = g->ways, *to = g->ways + MAX_WAYS, *other = to + MAX_WAYS;
    for (uint32_t i = 0; i < size; i++)
    {
        n = step(g, from, n, (uint8_t)text[i], to);
        from = to;
        to = other;
        other = from;
    }
    if (size == 0 || n == 0)
    {
        return false;
    }
    memcpy(g->ways, from, n * sizeof(uint32_t));
    g->nways = n;
    g->ready = false;
    return true;
}

bool tensor_grammar_can_end(tensor_grammar_t *g)
{
    for (uint32_t i = 0; i < g->nways; i++)
    {
        if (g->ways[i] == DONE)
        {
            return true;
        }
    }
    return false;
}

static bool pick_allowed(void *data, int32_t token)
{
    return tensor_grammar_allows(data, token);
}

static void pick_picked(void *data, int32_t token)
{
    tensor_grammar_accept(data, token);
}

tensor_pick_t tensor_grammar_pick(tensor_grammar_t *g, tensor_pick_t pick)
{
    tensor_grammar_start(g);
    pick.allowed = pick_allowed;
    pick.picked = pick_picked;
    pick.data = g;
    return pick;
}
