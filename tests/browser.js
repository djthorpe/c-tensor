// Checks the library from JavaScript, in Node, as a page in a web browser uses it:
//
//   node browser.js <tensor.js, in a folder with the examples, compiled for WebAssembly>

const { execFileSync } = require("node:child_process");
const { existsSync, readdirSync } = require("node:fs");
const { dirname, join, resolve } = require("node:path");
const tensor = require(resolve(process.argv[2]));
const { xor, inputs, targets } = require("../examples/xor/xor.js");

let failures = 0;
function check(name, ok) {
  console.log(`${ok ? "ok  " : "FAIL"} ${name}`);
  failures += !ok;
}

// Whether a call is an error, with these words in it
function fails(words, call) {
  try {
    call();
  } catch (error) {
    if (!error.message.includes(words)) {
      console.log(`     the error is: ${error.message}`);
    }
    return error.message.includes(words);
  }
  return false;
}
const same = (a, b) => a.length === b.length && Array.from(a).every((x, i) => x === b[i]);

(async () => {
  const lines = [], t = await tensor({ print: (line) => lines.push(line) });
  let pool = t.tensor_pool_create(64 * 1024);
  const a = t.tensor_mat(pool, 2, 2, [1, 2, 3, 4]);
  check("numbers in, and out", same(t.tensor_data(t.tensor_matmul(pool, a, a)), [7, 10, 15, 22]));
  check("a shape", t.tensor_dim(t.tensor_reshape(pool, a, [4, 1]), 0) === 4 && t.tensor_ndims(t.tensor_create(pool, [1, 2, 2], [1, 2, 3, 4])) === 3);
  check("whole numbers", same(t.tensor_data_int32(t.tensor_create_int32(pool, [3], [-1, 0, 7])), [-1, 0, 7]));
  t.tensor_data(a)[3] = 5;
  check("changing a tensor", same(t.tensor_data(a), [1, 2, 3, 5]));
  check("no gradient", t.tensor_grad(a) === null);
  check("true and false", t.tensor_use_gpu(true) === false && t.tensor_pool_use_grad(pool, true) === true);
  t.tensor_print("a", a);
  check("printing", lines.length > 0 && lines.join().includes("a"));

  const rng = t.tensor_math_rand_generator_create(pool, 2n ** 63n);
  check("64 bits", t.tensor_math_rand_uint64(t.tensor_math_rand_generator_create(pool, 1)) === 10451216379200822465n);
  check("a single number", t.tensor_item(t.tensor_create(pool, null, [5])) === 5 && t.tensor_ndims(t.tensor_create(pool, [], [5])) === 0);
  const net = t.nn_create(pool, rng);
  t.nn_tokens(net, 5, 8, 6);
  t.nn_linear(net, 8, 5);
  check("a name", t.tensor_dim(t.nn_find(net, 0, "weight"), 0) === 5);
  const tokens = new Int32Array([1, 2, 0, 0, 0, 0]);
  check("an array to write to", t.nn_generate(pool, net, null, tokens, 2, 6, -1, null) === 6 && tokens[0] === 1 && tokens[1] === 2 && tokens.every((token) => token >= 0 && token < 5));

  const text = "the then there ".repeat(20), bpe = t.tensor_bpe_train(pool, text, text.length, 260);
  const encoded = t.tensor_bpe_encode(pool, bpe, "the then é", 11);
  check("text", t.tensor_bpe_decode(pool, bpe, t.tensor_data_int32(encoded).slice(), t.tensor_nelems(encoded)) === "the then é");

  const gguf = t.tensor_gguf_create(pool), count = new Uint32Array(1);
  t.tensor_gguf_set_strings(gguf, "words", ["one", "é"], 2);
  check("a list of text", t.tensor_gguf_get_strings(gguf, "words", count).join() === "one,é" && count[0] === 2 && t.tensor_gguf_get_strings(gguf, "none", count) === null);

  // A count which is in the memory of a tensor
  const inside = t.tensor_data(t.tensor_vec(pool, 1, null)), where = new Uint32Array(inside.buffer, inside.byteOffset, 1);
  check("a tensor's memory for a result", t.tensor_gguf_get_strings(gguf, "words", where).length === 2 && where[0] === 2);

  // Copying this many tokens takes more memory than there is, which moves all of it
  const small = await tensor(), n = 2500000, other = small.tensor_pool_create(15 << 20);
  const many = small.tensor_data_int32(small.tensor_create_int32(other, [n], null));
  many.fill(97);
  check("a tensor's own memory", small.tensor_bpe_decode(other, small.tensor_bpe_train(other, "ababab", 6, 257), many, n) === "a".repeat(n));

  // Mistakes
  check("shapes which don't fit", fails("tensor_matmul: ", () => t.tensor_matmul(pool, a, t.tensor_vec(pool, 3, null))));
  check("too few numbers", fails("needs 4 values, and not 3", () => t.tensor_mat(pool, 2, 2, [1, 2, 3])) && fails("needs 6 values", () => t.tensor_create(pool, [2, 3], [1])));
  check("too few arguments", fails("needs 3 arguments, and not 2", () => t.tensor_add(pool, a)));
  check("the wrong type", fails("needs a number", () => t.tensor_vec(pool, "3", null)) && fails("can't use", () => t.tensor_add(pool, a, "b")) && fails("can't use", () => t.nn_generate(pool, net, null, [1, 2], 1, 2, -1, null)));
  check("a shape with a zero", [[2, 0], [0], [-1], [1.5]].every((dims) => fails("above zero", () => t.tensor_randn(pool, rng, dims, 1))) && fails("above zero", () => t.tensor_create(pool, [2, 0], [])));
  check("a size of zero", [[2, 0], [0, 2], [-1, 2], [1.5, 2]].every(([rows, cols]) => fails("above zero", () => t.tensor_mat(pool, rows, cols, []))) && fails("above zero", () => t.tensor_vec(pool, 0, [])) && fails("above zero", () => t.tensor_mat(pool, 2, 0, null)));
  check("a size which isn't a number", [false, true, 2n, "2"].every((cols) => fails("needs a number", () => t.tensor_mat(pool, 2, cols, [])) && fails("needs a number", () => t.tensor_vec(pool, cols, null))));
  check("a count which isn't a number", fails("needs a number", () => t.tensor_sgd([a], true, 1)));
  check("tokens which don't exist", fails("tensor_bpe_decode: ", () => t.tensor_bpe_decode(pool, bpe, [9999], 1)));
  check("a list which is too short", fails("needs 6 values, and not 2", () => t.nn_generate(pool, net, null, new Int32Array([1, 2]), 2, 6, -1, null))
    && fails("needs 2 values, and not 1", () => t.tensor_sgd([a], 2, 1)) && fails("needs 3 values", () => t.tensor_bpe_decode(pool, bpe, [1], 3)) && fails("needs 9 bytes, and not 4", () => t.tensor_bpe_encode(pool, bpe, "thé", 9)));
  check("a count below zero", fails("needs a whole number", () => t.tensor_sgd([a], -1, 1)));
  check("a list of tensors with a gap", fails("needs a list of tensors", () => t.tensor_sgd([a, undefined], 2, 1)) && fails("needs a list of tensors", () => t.tensor_sgd([a, , ], 2, 1)));
  check("a pool which is full", fails("tensor_vec: ", () => t.tensor_vec(pool, 1 << 20, null)));
  check("still works after those", same(t.tensor_data(t.tensor_add(pool, a, a)), [2, 4, 6, 10]));

  // More memory than it starts with, again and again, so that anything left behind shows
  t.tensor_pool_destroy(pool);
  let ok = true;
  for (let i = 0; i < 100; i++) {
    pool = t.tensor_pool_create(200 << 20);
    ok &&= t.tensor_data(t.tensor_vec(pool, 2, [i, 1]))[0] === i;
    t.tensor_pool_destroy(pool);
  }
  check("a lot of memory", ok);

  // The XOR example prints the same as main.c
  const run = (...args) => execFileSync(process.execPath, args, { encoding: "utf8" });
  const examples = resolve(__dirname, "../examples"), both = readdirSync(examples).filter((name) => existsSync(join(examples, name, "main.js")));
  both.forEach((name) => check(`${name}: the same as main.c`, run(join(examples, name, "main.js"), process.argv[2]) === run(join(dirname(process.argv[2]), `${name}.js`))));

  const net4 = xor(t, 1, 4);
  for (let i = 0; i < 5000; i++) {
    net4.train(1);
  }
  check("XOR: asking", net4.ask(inputs.flat()).every((answer, i) => Math.round(answer) === targets[i]));
  net4.destroy();
  process.exitCode = failures ? 1 : 0;
})();
