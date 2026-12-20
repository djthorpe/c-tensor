// Call the library from JavaScript, in a web browser or in Node:
//
//   const t = await tensor();
//   const pool = t.tensor_pool_create(64 * 1024);
//   const a = t.tensor_mat(pool, 2, 2, [1, 2, 3, 4]);
//   console.log(t.tensor_data(t.tensor_matmul(pool, a, a))); // 7, 10, 15, 22
//
// Every function in the headers is there, with the same name and the same arguments.
// These are the differences:
//
// - A shape is an array, without the zero at the end: [2, 2].
// - Other lists of numbers, and of tensors, are arrays too. The text of a name is a string.
// - Whatever can't be made is an error, with the reason, and not NULL.
// - tensor_data, tensor_grad and tensor_data_int32 return the numbers as an array. It's the
//   tensor's own memory, so changing it changes the tensor. Use it straight away: it can stop
//   working when something else is created.
// - A struct can't be made here, so those arguments have to be null.
//
// Tensors, pools and networks are only numbers here: where they are in memory. As in C,
// nothing checks that they're still there, and a pool has to be destroyed.

// print is called with each line which the library writes
async function tensor({ print = console.log } = {}) {
  let problems = [];
  const module = await tensor_module({ print, printErr: (line) => problems.push(line) });

  // The numbers for a new tensor: which argument they are, and how many it needs. Without a
  // shape there's one.
  const product = (dims) => typeof dims === "number" ? undefined : (dims ?? []).reduce((n, dim) => n * dim, 1);
  const exactly = {
    tensor_create: [2, (pool, dims) => product(dims)],
    tensor_create_int32: [2, (pool, dims) => product(dims)],
    tensor_vec: [2, (pool, n) => n],
    tensor_mat: [3, (pool, rows, cols) => rows * cols],
  };
  // The sizes of these are arguments of their own. As in a shape, C takes a zero as the end.
  const sizes = { tensor_vec: [1], tensor_mat: [1, 2] };
  // Lists which come with a count. The library can't tell when they're shorter than that.
  const params = [0, (list, n) => n];
  const at_least = {
    tensor_sgd: params,
    tensor_momentum: params,
    tensor_adam: params,
    tensor_weight_decay: params,
    tensor_clip_grad: params,
    tensor_pick: [4, (pool, rng, scores, pick, tokens, n) => n],
    tensor_bpe_train: [1, (pool, text, size) => size],
    tensor_bpe_encode: [2, (pool, bpe, text, size) => size],
    tensor_bpe_decode: [2, (pool, bpe, tokens, n) => n],
    tensor_gguf_set_strings: [2, (gguf, key, strings, count) => count],
    tensor_gguf_get_strings: [2, () => 1],
    nn_generate: [3, (pool, net, memory, tokens, n, max) => Math.max(n, max)], // It adds to them
  };
  const ranges = { int32_t: [-(2 ** 31), 2 ** 31 - 1], uint32_t: [0, 2 ** 32 - 1], size_t: [0, 2 ** 32 - 1] };
  const whole = (type, value) => Number.isInteger(value) && value >= ranges[type][0] && value <= ranges[type][1];
  const arrays = { float: Float32Array, int32_t: Int32Array, uint32_t: Uint32Array };

  // Where the numbers of a tensor are
  const view = (type, at, n) => new arrays[type](module.HEAPU8.buffer, at, n);

  // Copy into the library's memory, until the call is over
  function copy(made, bytes) {
    const at = module._malloc(bytes.byteLength || 1) >>> 0; // Addresses past 2 GB are negative
    if (at === 0) {
      throw new Error("out of memory");
    }
    made.push(at);
    module.HEAPU8.set(new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength), at);
    return at;
  }
  const text = (made, string) => copy(made, new TextEncoder().encode(`${string}\0`));

  // Stop before the library reads or writes past the end of a list
  function check(name, values) {
    for (const i of sizes[name] ?? []) {
      if (typeof values[i] !== "number") {
        throw new TypeError(`needs a number for a size, and not ${values[i]}`);
      }
      if (!whole("uint32_t", values[i]) || values[i] === 0) {
        throw new TypeError(`needs whole numbers above zero for a shape, and not ${values[i]}`);
      }
    }
    for (const [table, enough] of [[exactly, (has, n) => has === n], [at_least, (has, n) => has >= n]]) {
      const [index, count] = table[name] ?? [], list = values[index];
      if (index === undefined || typeof list === "number" || (table === exactly && (list === null || list === undefined))) {
        continue;
      }
      const n = count(...values), has = typeof list === "string" ? new TextEncoder().encode(list).length : list?.length ?? 0;
      if (n !== undefined && !enough(has, n)) {
        throw new TypeError(`needs ${n} ${typeof list === "string" ? "bytes" : "values"}, and not ${has}`);
      }
    }
  }

  // An array can be a tensor's own memory, from tensor_data_int32. Making a copy of another
  // argument can move all of the memory, so use where it is, before that. A shape is always
  // copied, for the zero at its end.
  function settle(type, value) {
    if (!ArrayBuffer.isView(value) || value.buffer !== module.HEAPU8.buffer) {
      return value;
    }
    const [, numbers] = type.match(/^(?:const )?(float|int32_t)\*$|^(uint32_t)\*$/)?.filter(Boolean) ?? [];
    return numbers && value instanceof arrays[numbers] && value.length > 0 ? value.byteOffset : value.slice();
  }

  // Turn an argument into the number which the library needs
  function argument(made, after, type, value) {
    if (!type.endsWith("*")) {
      // Nothing else is turned into a number, as false would be a size of zero
      if (typeof value !== "number" && !(type === "bool" && typeof value === "boolean") && !(type === "uint64_t" && typeof value === "bigint")) {
        throw new TypeError(`needs a number (${type}), and not ${value}`);
      }
      if (type in ranges && !whole(type, Number(value))) {
        throw new TypeError(`needs a whole number (${type}), and not ${value}`);
      }
      return type === "uint64_t" ? BigInt(value) : Number(value);
    }
    if (value === null || value === undefined) {
      return 0;
    }
    if (typeof value === "number") {
      return value;
    }
    if (type === "const char*" && typeof value === "string") {
      return text(made, value);
    }
    if (type === "const char*const*" && Array.isArray(value)) {
      return copy(made, Uint32Array.from(value, (string) => text(made, string)));
    }
    if (type === "tensor_t**" && Array.isArray(value)) {
      if (!Array.from(value).every((one) => whole("uint32_t", one) && one > 0)) { // every skips gaps
        throw new TypeError("needs a list of tensors");
      }
      return copy(made, Uint32Array.from(value));
    }
    const [, constant, numbers] = type.match(/^(const )?(float|int32_t|uint32_t)\*$/) ?? [];
    if (constant && (Array.isArray(value) || ArrayBuffer.isView(value))) {
      // Only shapes are uint32_t, and they end with a zero, so there can't be one before that
      if (numbers === "uint32_t" && !Array.from(value).every((dim) => whole(numbers, dim) && dim > 0)) {
        throw new TypeError(`needs whole numbers above zero for a shape, and not [${value}]`);
      }
      return copy(made, arrays[numbers].from(numbers === "uint32_t" ? [...value, 0] : value));
    }
    if (numbers && value instanceof arrays[numbers] && value.length > 0) {
      // The library writes to this one, so copy the result back
      const at = copy(made, value);
      after.push(() => value.set(view(numbers, at, value.length)));
      return at;
    }
    throw new TypeError(`can't use ${Array.isArray(value) ? "an array" : typeof value} as ${type}`);
  }

  function result(type, value, numbers) {
    if (type.endsWith("*")) {
      value >>>= 0;
    }
    if (type === "uint64_t") {
      return BigInt.asUintN(64, value);
    }
    if (type === "const char*const*") {
      // Only tensor_gguf_get_strings, and its last argument is where the count is
      return value === 0 ? null : Array.from(view("uint32_t", value, view("uint32_t", numbers.at(-1), 1)[0]), (at) => module.UTF8ToString(at));
    }
    if (type === "bool") {
      return Boolean(value);
    }
    // What it was asked to make. Where a name or a list can be missing, the type is const.
    if (value === 0 && /^(\w+_t|char)\*$/.test(type) && type !== "int32_t*") {
      throw new Error("failed");
    }
    if (/^(const )?char\*$/.test(type)) {
      return value === 0 ? null : module.UTF8ToString(value);
    }
    if (type === "float*" || type === "int32_t*") {
      return value === 0 ? null : view(type.slice(0, -1), value, module._tensor_nelems(numbers[0]));
    }
    return type === "uint32_t" || type === "size_t" ? value >>> 0 : value;
  }

  function call(name, [type, ...types], values) {
    const made = [], after = [];
    problems = [];
    try {
      if (values.length !== types.length) {
        throw new TypeError(`needs ${types.length} arguments, and not ${values.length}`);
      }
      check(name, values);
      const settled = types.map((one, i) => settle(one, values[i]));
      const numbers = types.map((one, i) => argument(made, after, one, settled[i]));
      const value = result(type, module[`_${name}`](...numbers), numbers);
      after.forEach((back) => back());
      // Something went wrong, but the function has another way to say so
      problems.forEach((line) => console.error(line));
      return value;
    } catch (error) {
      const kind = error instanceof TypeError ? TypeError : Error;
      throw new kind(`${name}: ${problems.join("\n") || error.message}`, { cause: error });
    } finally {
      made.forEach((at) => module._free(at));
    }
  }

  return Object.fromEntries(Object.entries(tensor_signatures).map(([name, types]) => [name, (...values) => call(name, types, values)]));
}

if (typeof module === "object" && module.exports) {
  module.exports = tensor;
}
