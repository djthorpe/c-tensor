// The network from main.c, with the same calls to the library. index.html draws it, and
// tests/browser.js checks that it learns in exactly the same way.

const inputs = [[0, 0], [0, 1], [1, 0], [1, 1]];
const targets = [0, 1, 1, 0];

// t is the library, from tensor.js. main.c uses a seed of 1, 4 hidden units, and biases.
function xor(t, seed, hidden, biases = true) {
  // Parameters live for the whole run, and each step's tensors in a pool that is reset
  // after the step
  const params = t.tensor_pool_create(64 * 1024);
  const step = t.tensor_pool_create(64 * 1024);
  const rng = t.tensor_math_rand_generator_create(params, seed);

  const x = t.tensor_mat(params, 4, 2, inputs.flat());
  const target = t.tensor_mat(params, 4, 1, targets);

  // Small random weights, zero biases
  const w1 = t.tensor_param(params, t.tensor_randn(params, rng, [2, hidden], 1));
  const b1 = t.tensor_param(params, t.tensor_vec(params, hidden, null));
  const w2 = t.tensor_param(params, t.tensor_randn(params, rng, [hidden, 1], 1));
  const b2 = t.tensor_param(params, t.tensor_vec(params, 1, null));

  function forward(pool, x) {
    const add = (x, b) => biases ? t.tensor_add(pool, x, b) : x;
    const h = t.tensor_tanh(pool, add(t.tensor_matmul(pool, x, w1), b1));
    return t.tensor_sigmoid(pool, add(t.tensor_matmul(pool, h, w2), b2));
  }

  return {
    // One step of training. Returns the loss, and the four answers, from before the update.
    train(rate) {
      t.tensor_pool_zero(step);
      const y = forward(step, x);
      const diff = t.tensor_sub(step, y, target);
      const loss = t.tensor_mean(step, t.tensor_mul(step, diff, diff));
      if (!t.tensor_backward(loss)) {
        throw new Error("backward failed");
      }
      t.tensor_sgd([w1, b1, w2, b2], 4, rate);
      return { loss: t.tensor_item(loss), answers: [...t.tensor_data(y)] };
    },

    // What it says for any points, which are pairs of numbers, one after the other
    ask(points) {
      const n = points.length / 2, pool = t.tensor_pool_create(64 * 1024 + n * hidden * 64);
      const answers = [...t.tensor_data(forward(pool, t.tensor_mat(pool, n, 2, points)))];
      t.tensor_pool_destroy(pool);
      return answers;
    },

    destroy() {
      t.tensor_pool_destroy(step);
      t.tensor_pool_destroy(params);
    },
  };
}

if (typeof module === "object") {
  module.exports = { xor, inputs, targets };
}
