// The same as main.c, in Node.
//
//   node main.js <tensor.js, from make web>

const { resolve } = require("node:path");
const tensor = require(resolve(process.argv[2]));

const PICKS = 1000, LEARNING_RATE = 1;
const names = ["sun", "cloud", "rain"], KINDS = names.length;

const columns = (values, digits) => Array.from(values, (x) => x.toFixed(digits).padStart(8)).join("");
const print_row = (name, values) => console.log(name.padEnd(16) + columns(values, 3));

// Pick the weather many times, and print how often it was each kind
function print_picks(t, pool, rng, values, temperature) {
  // The same scores in every row, as each row gives one pick
  const rows = t.tensor_add(pool, t.tensor_mat(pool, PICKS, KINDS, null), t.tensor_vec(pool, KINDS, values));
  const counts = [0, 0, 0];
  t.tensor_data_int32(t.tensor_sample(pool, rng, rows, temperature)).forEach((kind) => counts[kind]++);
  console.log(`temperature ${temperature.toFixed(1)} ${columns(counts, 0)}`);
}

// The loss for each kind of weather that it could turn out to be, and which way to change the
// scores
function print_loss(t, pool, values, happened) {
  const scores = t.tensor_param(pool, t.tensor_mat(pool, 1, KINDS, values));
  const label = t.tensor_create_int32(pool, [1], [happened]);
  const loss = t.tensor_cross_entropy(pool, scores, label);
  if (!t.tensor_backward(loss)) {
    throw new Error("backward failed");
  }
  console.log(names[happened].padEnd(8) + columns([t.tensor_item(loss), ...t.tensor_grad(scores)], 3));
}

// Learn the scores from ten days of weather
function learn(t, params, step) {
  const weather = [0, 0, 1, 0, 2, 0, 1, 0, 1, 0];
  const labels = t.tensor_create_int32(params, [weather.length], weather);
  const scores = t.tensor_param(params, t.tensor_vec(params, KINDS, null));
  console.log(`\n${weather.length} days: 6 of sun, 3 of cloud, 1 of rain`);
  for (let i = 0; i <= 100; i++) {
    t.tensor_pool_zero(step);
    const rows = t.tensor_add(step, t.tensor_mat(step, weather.length, KINDS, null), scores);
    const loss = t.tensor_cross_entropy(step, rows, labels);
    if (!t.tensor_backward(loss)) {
      throw new Error("backward failed");
    }
    if ([0, 1, 10, 100].includes(i)) {
      const chances = Array.from(t.tensor_data(t.tensor_softmax(step, scores)), (x) => x.toFixed(3));
      console.log(`step ${String(i).padStart(3)}  loss ${t.tensor_item(loss).toFixed(4)}  chances ${chances.join(" ")}`);
    }
    t.tensor_sgd([scores], 1, LEARNING_RATE);
  }
}

async function main() {
  const t = await tensor();
  const params = t.tensor_pool_create(64 * 1024);
  const pool = t.tensor_pool_create(1024 * 1024);
  const rng = t.tensor_math_rand_generator_create(params, 1);

  // From scores to chances
  const values = [2, 1, -1];
  const scores = t.tensor_mat(pool, 1, KINDS, values);
  const higher = t.tensor_add(pool, scores, t.tensor_vec(pool, KINDS, [5, 5, 5]));
  console.log(" ".repeat(16) + names.map((name) => name.padStart(8)).join(""));
  print_row("scores", values);
  print_row("chances", t.tensor_data(t.tensor_softmax(pool, scores)));
  print_row("scores + 5", t.tensor_data(higher));
  print_row("chances", t.tensor_data(t.tensor_softmax(pool, higher)));
  console.log(`the likeliest is ${names[t.tensor_data_int32(t.tensor_argmax(pool, scores))[0]]}`);

  // Pick one, with each temperature
  console.log(`\npicked, of ${PICKS}`);
  [0, 0.5, 1, 2].forEach((temperature) => print_picks(t, pool, rng, values, temperature));

  // How wrong the scores were, once the weather is known
  console.log(`\n${"it was".padEnd(8)}${"loss".padStart(8)}  gradients`);
  names.forEach((_, i) => print_loss(t, pool, values, i));

  learn(t, params, pool);

  t.tensor_pool_destroy(pool);
  t.tensor_pool_destroy(params);
}
main();
