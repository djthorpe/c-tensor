// The same as main.c, in Node.
//
//   node main.js <tensor.js, from make web>

const { resolve } = require("node:path");
const tensor = require(resolve(process.argv[2]));

const DAYS = 5, LAYERS = 20, WIDTH = 16, EPSILON = 1e-5;

// Print a tensor, with a name for each row
function print_rows(t, names, it, digits) {
  const cols = t.tensor_dim(it, 1), values = t.tensor_data(it);
  names.forEach((name, i) => {
    // Without this, a tiny number below zero is -0.000
    const tidy = Array.from(values.slice(i * cols, (i + 1) * cols), (x) => Math.abs(x) < 0.0005 ? 0 : x);
    console.log(name.padEnd(12) + tidy.map((x) => x.toFixed(digits).padStart(8)).join(""));
  });
}

// The typical size of the numbers: the square root of the mean of their squares
const size_of = (t, pool, it) => Math.sqrt(t.tensor_item(t.tensor_mean(pool, t.tensor_mul(pool, it, it))));

// Send some numbers through many layers, and print their size on the way. Each layer has random
// weights of its own, which are the same every time apart from their size.
function print_layers(t, pool, name, weights, norm) {
  t.tensor_pool_zero(pool);
  const rng = t.tensor_math_rand_generator_create(pool, 1);
  let x = t.tensor_randn(pool, rng, [1, WIDTH], 1), line = name.padEnd(18);
  for (let i = 0; i <= LAYERS; i++) {
    if ([0, 1, 5, 10, LAYERS].includes(i)) {
      const size = size_of(t, pool, x);
      line += size.toFixed(size < 0.01 ? 6 : 2).padStart(11);
    }
    x = t.tensor_matmul(pool, x, t.tensor_randn(pool, rng, [WIDTH, WIDTH], weights));
    if (norm === "layernorm") {
      x = t.tensor_layernorm(pool, x);
    } else if (norm === "rmsnorm") {
      x = t.tensor_rmsnorm(pool, x, EPSILON);
    }
  }
  console.log(line);
}

async function main() {
  const t = await tensor();
  const pool = t.tensor_pool_create(256 * 1024);

  // The same five days, on two scales
  const scales = ["celsius", "fahrenheit"];
  const weather = t.tensor_mat(pool, 2, DAYS, [10, 15, 20, 25, 30, 50, 59, 68, 77, 86]);
  console.log("temperatures");
  print_rows(t, scales, weather, 0);
  console.log("\nlayernorm");
  print_rows(t, scales, t.tensor_layernorm(pool, weather), 3);
  console.log("\nrmsnorm");
  print_rows(t, scales, t.tensor_rmsnorm(pool, weather, EPSILON), 3);

  // Five runs, where 0 is the same on both scales
  const units = ["miles", "kilometres"];
  const runs = t.tensor_mat(pool, 2, DAYS, [5, 10, 5, 15, 10, 8.05, 16.09, 8.05, 24.14, 16.09]);
  console.log("\nruns");
  print_rows(t, units, runs, 2);
  console.log("\nrmsnorm");
  print_rows(t, units, t.tensor_rmsnorm(pool, runs, EPSILON), 3);

  // The size of the numbers in a network with many layers
  console.log(`\n${"after layer".padEnd(18)}${[0, 1, 5, 10, LAYERS].map((i) => String(i).padStart(11)).join("")}`);
  print_layers(t, pool, "weights of 0.4", 0.4);
  print_layers(t, pool, "weights of 0.15", 0.15);
  print_layers(t, pool, "0.4, layernorm", 0.4, "layernorm");
  print_layers(t, pool, "0.15, layernorm", 0.15, "layernorm");
  print_layers(t, pool, "0.4, rmsnorm", 0.4, "rmsnorm");
  print_layers(t, pool, "0.15, rmsnorm", 0.15, "rmsnorm");

  t.tensor_pool_destroy(pool);
}
main();
