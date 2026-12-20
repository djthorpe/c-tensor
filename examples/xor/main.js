// The same as main.c, in Node. The network is in xor.js.
//
//   node main.js <tensor.js, from make web>

const { resolve } = require("node:path");
const tensor = require(resolve(process.argv[2]));
const { xor, inputs, targets } = require("./xor.js");

const STEPS = 5000, SEED = 1, HIDDEN = 4, LEARNING_RATE = 1;

async function main() {
  const net = xor(await tensor(), SEED, HIDDEN);

  let last;
  for (let i = 0; i <= STEPS; i++) {
    last = net.train(LEARNING_RATE);
    if (i % 500 === 0) {
      console.log(`step ${String(i).padStart(5)}  loss ${last.loss.toFixed(6)}`);
    }
  }

  // The answers are from the last step, before its update
  console.log();
  inputs.forEach(([a, b], i) => console.log(`${a} xor ${b} = ${last.answers[i].toFixed(3)}  (want ${targets[i]})`));
  net.destroy();
}
main();
