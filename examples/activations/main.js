// The same as main.c, in Node.
//
//   node main.js <tensor.js, from make web>

const { resolve } = require("node:path");
const tensor = require(resolve(process.argv[2]));

function print_row(name, values) {
  // Without this, a tiny number below zero is -0.000
  const tidy = Array.from(values, (x) => Math.abs(x) < 0.0005 ? 0 : x);
  console.log(name.padEnd(9) + tidy.map((x) => x.toFixed(3).padStart(8)).join(""));
}

// Print what an activation makes of each number, and its slope there: how much the result
// changes when the number does
function print_activation(t, pool, name, activation, numbers) {
  const x = t.tensor_param(pool, t.tensor_vec(pool, numbers.length, numbers));
  const y = activation(pool, x);
  if (!t.tensor_backward(t.tensor_sum(pool, y))) {
    throw new Error("backward failed");
  }
  print_row(name, t.tensor_data(y));
  print_row("  slope", t.tensor_grad(x));
}

async function main() {
  const t = await tensor();
  const pool = t.tensor_pool_create(64 * 1024);

  const numbers = [-10, -2, -1, 0, 1, 2, 10];
  print_row("", numbers);
  print_activation(t, pool, "sigmoid", t.tensor_sigmoid, numbers);
  print_activation(t, pool, "tanh", t.tensor_tanh, numbers);
  print_activation(t, pool, "relu", t.tensor_relu, numbers);
  print_activation(t, pool, "gelu", t.tensor_gelu, numbers);
  print_activation(t, pool, "silu", t.tensor_silu, numbers);

  // A plant which grows 0.5 cm each week, until it's moved into the sun in week 3. After
  // that it's 1.5 cm: the second part is 0 until then, and adds another 1 cm each week.
  const week = t.tensor_mat(pool, 7, 1, [0, 1, 2, 3, 4, 5, 6]);
  const line = t.tensor_add(pool, t.tensor_mul(pool, week, t.tensor_vec(pool, 1, [0.5])), t.tensor_vec(pool, 1, [2]));
  const sun = t.tensor_relu(pool, t.tensor_add(pool, week, t.tensor_vec(pool, 1, [-3])));
  console.log();
  print_row("week", t.tensor_data(week));
  print_row("line", t.tensor_data(line));
  print_row("sun", t.tensor_data(sun));
  print_row("height", t.tensor_data(t.tensor_add(pool, line, sun)));

  t.tensor_pool_destroy(pool);
}
main();
