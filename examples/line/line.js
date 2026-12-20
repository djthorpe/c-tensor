// The network from main.c, with the same calls to the library. main.js trains it, and
// index.html draws it.

const weeks = [0, 1, 2, 3, 4];
const heights = [2.1, 2.4, 3.2, 3.3, 4.1];

// t is the library, from tensor.js. Each point has an x and a y.
function line(t, xs, ys, with_bias) {
  // The weight and the bias are kept, and each step's tensors are in a pool of their own,
  // which is emptied before the next
  const params = t.tensor_pool_create(64 * 1024);
  const step = t.tensor_pool_create(64 * 1024);

  const x = t.tensor_mat(params, xs.length, 1, xs);
  const target = t.tensor_mat(params, ys.length, 1, ys);

  // Both start at zero, so the line is flat, along the bottom
  const weight = t.tensor_param(params, t.tensor_vec(params, 1, null));
  const bias = t.tensor_param(params, t.tensor_vec(params, 1, null));

  return {
    // One step of training. Returns how things were before it.
    train(rate) {
      t.tensor_pool_zero(step);

      // What it says for each x, and how far that is from each y
      let y = t.tensor_mul(step, x, weight);
      if (with_bias) {
        y = t.tensor_add(step, y, bias);
      }
      const loss = t.tensor_mse(step, y, target);

      // Which way to change the weight and the bias
      if (!t.tensor_backward(loss)) {
        throw new Error("backward failed");
      }
      const before = {
        loss: t.tensor_item(loss),
        values: [t.tensor_item(weight), t.tensor_item(bias)],
        gradients: [t.tensor_grad(weight)[0], t.tensor_grad(bias)[0]],
      };

      // A small step that way. It sets the gradients back to zero for the next one.
      t.tensor_sgd([weight, bias], 2, rate);
      return before;
    },

    // Change the points, or the weight and the bias
    move(xs, ys) {
      t.tensor_data(x).set(xs);
      t.tensor_data(target).set(ys);
    },
    set(values) {
      t.tensor_data(weight)[0] = values[0];
      t.tensor_data(bias)[0] = values[1];
    },

    destroy() {
      t.tensor_pool_destroy(step);
      t.tensor_pool_destroy(params);
    },
  };
}

if (typeof module === "object") {
  module.exports = { line, weeks, heights };
}
