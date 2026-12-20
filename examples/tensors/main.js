// The same as main.c, in Node.
//
//   node main.js <tensor.js, from make web>

const { resolve } = require("node:path");
const tensor = require(resolve(process.argv[2]));

async function main() {
  const t = await tensor();

  // Every tensor is in a pool of memory, which is freed all at once
  const pool = t.tensor_pool_create(64 * 1024);

  // Two rows, for two days, and three columns: apples, pears and plums
  const morning = t.tensor_mat(pool, 2, 3, [5, 2, 8, 3, 4, 6]);
  const afternoon = t.tensor_mat(pool, 2, 3, [1, 0, 2, 2, 1, 0]);
  const returned = t.tensor_mat(pool, 2, 3, [0, 1, 0, 0, 0, 3]);
  t.tensor_print("morning", morning);

  // One number at a time, with the one in the same place
  let sold = t.tensor_add(pool, morning, afternoon);
  t.tensor_print("\nmorning + afternoon", sold);
  sold = t.tensor_sub(pool, sold, returned);
  t.tensor_print("\nless what was returned", sold);

  // A price for each fruit, which is used for both days
  let price = t.tensor_vec(pool, 3, [3, 4, 1]);
  const money = t.tensor_mul(pool, sold, price);
  t.tensor_print("\nsold x price", money);

  // All of the numbers together
  t.tensor_print("\nsum", t.tensor_sum(pool, money));
  t.tensor_print("\nmean", t.tensor_mean(pool, money));

  // The same numbers, seen in another way: only the second day, and then in three rows
  t.tensor_print("\nthe second day", t.tensor_slice(pool, sold, 1, 1));
  t.tensor_print("\nreshaped", t.tensor_reshape(pool, sold, [3, 2]));

  // How much the total changes with each price. As a parameter, the price has a gradient,
  // which tensor_backward works out.
  price = t.tensor_param(pool, price);
  const total = t.tensor_sum(pool, t.tensor_mul(pool, sold, price));
  if (!t.tensor_backward(total)) {
    throw new Error("backward failed");
  }
  t.tensor_print("\nprice", price);

  t.tensor_pool_destroy(pool);
}
main();
