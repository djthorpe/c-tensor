// The same as main.c, in Node.
//
//   node main.js <tensor.js, from make web>

const { resolve } = require("node:path");
const tensor = require(resolve(process.argv[2]));

const WORDS = 6;
const SIZE = 4; // The numbers for each word, which are two pairs
const BASE = 100;

function print_rows(t, it, first) {
  const cols = t.tensor_dim(it, 1), values = [...t.tensor_data(it)];
  for (let i = 0; i < t.tensor_dim(it, 0); i++) {
    // Without this, a tiny number below zero is -0.000
    const tidy = values.slice(i * cols, (i + 1) * cols).map((x) => Math.abs(x) < 0.0005 ? 0 : x);
    console.log([String(first + i), ...tidy.map((x) => x.toFixed(3))].map((text) => text.padStart(8)).join(""));
  }
}

// The same word in every position, as a query and as a key. Print the score of each query
// with each key, with the first word at this position.
function print_scores(t, pool, words, first) {
  const turns = t.tensor_turns(pool, first, WORDS, SIZE, BASE);
  const turned = t.tensor_rotate(pool, words, turns);
  console.log(" ".repeat(8) + Array.from({ length: WORDS }, (_, i) => String(first + i).padStart(8)).join(""));
  print_rows(t, t.tensor_matmul_t(pool, turned, turned), first);
}

async function main() {
  const t = await tensor();
  const pool = t.tensor_pool_create(64 * 1024);

  // Each word is two points, both at 1, 0
  const words = t.tensor_add(pool, t.tensor_mat(pool, WORDS, SIZE, null), t.tensor_vec(pool, SIZE, [1, 0, 1, 0]));

  // Without positions, every score is the same
  console.log("scores, with no positions");
  print_rows(t, t.tensor_matmul_t(pool, words, words), 0);

  // Turn each by its position: the first point quickly, and the second slowly
  console.log("\nturned");
  print_rows(t, t.tensor_rotate(pool, words, t.tensor_turns(pool, 0, WORDS, SIZE, BASE)), 0);

  console.log("\nscores, after turning");
  print_scores(t, pool, words, 0);

  // The same words, further on in the text
  console.log("\nscores, 100 positions later");
  print_scores(t, pool, words, 100);

  t.tensor_pool_destroy(pool);
}
main();
