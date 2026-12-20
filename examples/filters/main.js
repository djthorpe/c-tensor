// The same as main.c, in Node.
//
//   node main.js <tensor.js, from make web>

const { resolve } = require("node:path");
const tensor = require(resolve(process.argv[2]));

const SIDE = 8; // The picture is 8 x 8 pixels
const SIZE = 3; // and a filter is 3 x 3
const STEPS = 100, LEARNING_RATE = 0.5;

const picture = [
  "........",
  ".#..#...",
  ".#..#...",
  ".####...",
  "....#...",
  "....#...",
  "....#...",
  "........",
];

// Print one channel of an image, with a row of numbers for each row of pixels
function print_channel(t, name, image, channel, digits) {
  const [rows, cols, channels] = [1, 2, 3].map((i) => t.tensor_dim(image, i));
  const values = [...t.tensor_data(image)].filter((_, i) => i % channels === channel);
  console.log(name);
  for (let row = 0; row < rows; row++) {
    // Without this, a tiny number below zero is -0.00
    const tidy = values.slice(row * cols, (row + 1) * cols).map((x) => Math.abs(x) < 0.005 ? 0 : x);
    console.log(tidy.map((x) => x.toFixed(digits).padStart(digits ? 6 : 3)).join(""));
  }
}

// Learn a filter from a picture and what should come out, starting with a filter of zeros
function learn(t, params, step, image, target) {
  const filter = t.tensor_param(params, t.tensor_create(params, [SIZE, SIZE, 1, 1], null));
  for (let i = 0; i <= STEPS; i++) {
    t.tensor_pool_zero(step);
    const loss = t.tensor_mse(step, t.tensor_conv2d(step, image, filter), target);
    if (!t.tensor_backward(loss)) {
      throw new Error("backward failed");
    }
    if ([0, 1, 10, STEPS].includes(i)) {
      console.log(`step ${String(i).padStart(3)}  loss ${t.tensor_item(loss).toFixed(4)}`);
    }
    if (i < STEPS) {
      t.tensor_sgd([filter], 1, LEARNING_RATE);
    }
  }
  print_channel(t, "\nthe learned filter", t.tensor_reshape(step, filter, [1, SIZE, SIZE, 1]), 0, 2);
}

async function main() {
  const t = await tensor();
  const params = t.tensor_pool_create(64 * 1024);
  const pool = t.tensor_pool_create(256 * 1024);

  // One picture, with one number for each pixel: 1 for ink, and 0 for paper
  picture.forEach((row) => console.log([...row].map((pixel) => ` ${pixel}`).join("")));
  const image = t.tensor_create(params, [1, SIDE, SIDE, 1], [...picture.join("")].map((pixel) => pixel === "#" ? 1 : 0));

  // Two filters, one in each row: the first for upright edges, and the second for flat ones.
  // Then a column for each, which is what they need to be.
  const weights = t.tensor_transpose(pool, t.tensor_mat(pool, 2, SIZE * SIZE, [
    -1, 0, 1, -1, 0, 1, -1, 0, 1,
    -1, -1, -1, 0, 0, 0, 1, 1, 1,
  ]), 0, 1);
  const found = t.tensor_conv2d(pool, image, t.tensor_reshape(pool, weights, [SIZE, SIZE, 1, 2]));
  print_channel(t, "\nupright edges", found, 0, 0);
  print_channel(t, "\nflat edges", found, 1, 0);

  // The same for one pixel: the patch around it, times each filter
  const row = 2, col = 3;
  const patch = t.tensor_slice(pool, t.tensor_unfold(pool, image, SIZE), row * SIDE + col, 1);
  print_channel(t, `\nthe patch around row ${row}, column ${col}`, t.tensor_reshape(pool, patch, [1, SIZE, SIZE, 1]), 0, 0);
  const sums = t.tensor_data(t.tensor_matmul(pool, patch, weights));
  console.log(`times each filter: ${sums[0].toFixed(0)} and ${sums[1].toFixed(0)}`);

  // Keep what's above zero, then the largest in each 2 x 2 block
  const smaller = t.tensor_maxpool2d(pool, t.tensor_relu(pool, found), 2);
  print_channel(t, "\nupright edges, smaller", smaller, 0, 0);
  print_channel(t, "\nflat edges, smaller", smaller, 1, 0);

  // The first filter again, from only the picture and the edges
  const edges = [...t.tensor_data(found)].filter((_, i) => i % 2 === 0);
  console.log("\nlearning the first filter");
  learn(t, params, pool, image, t.tensor_create(params, [1, SIDE, SIDE, 1], edges));

  t.tensor_pool_destroy(pool);
  t.tensor_pool_destroy(params);
}
main();
