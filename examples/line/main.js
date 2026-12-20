// The same as main.c, in Node. The network is in line.js.
//
//   node main.js <tensor.js, from make web>

const { resolve } = require("node:path");
const tensor = require(resolve(process.argv[2]));
const { line, weeks, heights } = require("./line.js");

const STEPS = 100, LEARNING_RATE = 0.1;

// Learn the line, with or without a bias, and print how it goes
function learn(t, with_bias) {
  const net = line(t, weeks, heights, with_bias);
  let last;
  for (let i = 0; i <= STEPS; i++) {
    last = net.train(i < STEPS ? LEARNING_RATE : 0);
    if (i < 3 || [10, 20, 50, STEPS].includes(i)) {
      const [weight, bias] = last.values, [first, second] = last.gradients;
      console.log(`step ${String(i).padStart(3)}  loss ${last.loss.toFixed(4)}  weight ${weight.toFixed(3)}  bias ${bias.toFixed(3)}  gradients ${first.toFixed(3)} ${second.toFixed(3)}`);
    }
  }
  console.log(`in week 10: ${(10 * last.values[0] + last.values[1]).toFixed(2)} cm`);
  net.destroy();
}

async function main() {
  const t = await tensor();
  learn(t, true);
  console.log("\nwithout a bias");
  learn(t, false);
}
main();
