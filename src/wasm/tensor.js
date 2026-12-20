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

  // How many numbers have to be in an array. The library can't tell when there are too few.
  const product = (dims) => dims.reduce((n, dim) => n * dim, 1);
  const needs = {
    tensor_create: (pool, dims) => product(dims),
    tensor_create_int32: (pool, dims) => product(dims),
    tensor_vec: (pool, n) => n,
    tensor_mat: (pool, rows, cols) => rows * cols,
  };
  const arrays = { float: Float32Array, int32_t: Int32Array, uint32_t: Uint32Array };

  // Where the numbers of a tensor are
  const view = (type, at, n) => new arrays[type](module.HEAPU8.buffer, at, n);

  // Copy into the library's memory, until the call is over
  function copy(made, bytes) {
    const at = module._malloc(bytes.byteLength || 1);
    if (at === 0) {
      throw new Error("out of memory");
    }
    made.push(at);
    module.HEAPU8.set(new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength), at);
    return at;
  }
  const text = (made, string) => copy(made, new TextEncoder().encode(`${string}\0`));

  // Turn an argument into the number which the library needs
  function argument(made, after, type, value) {
    if (!type.endsWith("*")) {
      if (typeof value !== "number" && typeof value !== "boolean" && typeof value !== "bigint") {
        throw new TypeError(`needs a number (${type}), and not ${value}`);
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
      return copy(made, Uint32Array.from(value));
    }
    const [, constant, numbers] = type.match(/^(const )?(float|int32_t|uint32_t)\*$/) ?? [];
    if (constant && (Array.isArray(value) || ArrayBuffer.isView(value))) {
      // Only shapes are uint32_t, and they end with a zero
      return copy(made, arrays[numbers].from(numbers === "uint32_t" ? [...value, 0] : value));
    }
    if (numbers && value instanceof arrays[numbers]) {
      // The library writes to this one, so copy the result back
      const at = copy(made, value);
      after.push(() => value.set(view(numbers, at, value.length)));
      return at;
    }
    throw new TypeError(`can't use ${Array.isArray(value) ? "an array" : typeof value} as ${type}`);
  }

  function result(name, type, value, first) {
    if (type === "bool") {
      return Boolean(value);
    }
    if (/^(const )?char\*$/.test(type)) {
      return value === 0 ? null : module.UTF8ToString(value);
    }
    if (type === "float*" || type === "int32_t*") {
      return value === 0 ? null : view(type.slice(0, -1), value, module._tensor_nelems(first));
    }
    if (value === 0 && /_t\*$/.test(type)) {
      throw new Error("failed");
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
      const list = values.at(-1), needed = list && typeof list === "object" ? needs[name]?.(...values) : undefined;
      if (needed !== undefined && list.length !== needed) {
        throw new TypeError(`needs ${needed} numbers, and not ${list.length}`);
      }
      const numbers = types.map((one, i) => argument(made, after, one, values[i]));
      const value = result(name, type, module[`_${name}`](...numbers), numbers[0]);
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
