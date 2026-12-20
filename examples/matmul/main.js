// The same as main.c, in Node.
//
//   node main.js <tensor.js, from make web>

const { resolve } = require("node:path");
const tensor = require(resolve(process.argv[2]));

async function main() {
  const t = await tensor();
  const pool = t.tensor_pool_create(64 * 1024);

  // What was sold: a row for each day, and a column for each fruit
  const sold = t.tensor_mat(pool, 2, 3, [6, 1, 10, 5, 5, 3]);
  t.tensor_print("sold", sold);

  // The prices: a row for each fruit, and a column for each stall
  let prices = t.tensor_mat(pool, 3, 2, [3, 2, 4, 5, 1, 2]);
  t.tensor_print("\nprices", prices);

  // Each day with each stall's prices: a row of one, and a column of the other
  const money = t.tensor_matmul(pool, sold, prices);
  t.tensor_print("\nsold x prices", money);

  // The rent for each stall is the same every day
  const rent = t.tensor_vec(pool, 2, [-5, -8]);
  t.tensor_print("\nafter the rent", t.tensor_add(pool, money, rent));

  // Rows as columns, and columns as rows
  const turned = t.tensor_transpose(pool, prices, 0, 1);
  t.tensor_print("\nprices, transposed", turned);

  // With a row for each stall, tensor_matmul_t gives the same answer
  t.tensor_print("\nsold x prices, again", t.tensor_matmul_t(pool, sold, turned));

  // How much the total changes with each price. As a parameter, they have a gradient,
  // which tensor_backward works out.
  prices = t.tensor_param(pool, prices);
  if (!t.tensor_backward(t.tensor_sum(pool, t.tensor_matmul(pool, sold, prices)))) {
    throw new Error("backward failed");
  }
  t.tensor_print("\nprices", prices);

  t.tensor_pool_destroy(pool);
}
main();
