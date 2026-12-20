// Read the public headers, to find out what JavaScript can call:
//
//   node signatures.mjs <folder for the results> <header> ...
//
// Writes exports.txt, with the names for the linker to keep, and signatures.js, with the
// types that tensor.js needs to pass values to each function and get its result.

import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const [folder, ...headers] = process.argv.slice(2);

// tensor_printf takes any number of values, tensor_panic ends the program, and
// tensor_grammar_pick and nn_transformer_as need a struct
const skip = new Set(["tensor_printf", "tensor_panic", "tensor_grammar_pick", "nn_transformer_as"]);

const signatures = {};
for (const header of headers) {
  const code = readFileSync(header, "utf8")
    .replace(/\/\*[\s\S]*?\*\//g, "") // Comments
    .replace(/\/\/.*/g, "")
    .replace(/^\s*#(.*\\\n)*.*/gm, "") // Macros, which can go on for several lines
    .replace(/\{[^{}]*\}/g, ""); // What's in a struct or enum
  for (const [, result, name, list] of code.matchAll(/([\w\s*]*[\s*])(\w+)\(([^()]*)\)\s*;/g)) {
    if (skip.has(name)) {
      continue;
    }
    // "const float *data" is the type "const float *"
    const types = list.trim() === "void" ? [] : list.split(",").map((one) => one.trim().replace(/\w+$/, ""));
    signatures[name] = [result, ...types].map((type) => type.replace(/\s+/g, " ").replace(/ ?\* ?/g, "*").trim());
  }
}

const names = Object.keys(signatures);
if (names.length === 0) {
  throw new Error("there are no functions in the headers");
}
writeFileSync(join(folder, "exports.txt"), [...names, "malloc", "free"].map((name) => `_${name}`).join("\n") + "\n");
writeFileSync(join(folder, "signatures.js"), `const tensor_signatures = ${JSON.stringify(signatures)};\n`);
