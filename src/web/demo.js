// What the demo pages share. Each is an index.html next to its example, which loads
// tensor.js, then this. See examples/xor/index.html.
//
// A page has a line with the id "status". For trainer, it has buttons with the ids "start"
// and "one".

const $ = (id) => document.getElementById(id);

// Charts are 320 across and 320 down, with the axes inside that
const SIDE = 320, BOTTOM = 296;

// Load the library, and give it to the page. If anything goes wrong, say so.
async function demo(main) {
  document.body.classList.toggle("alone", window === window.parent);
  try {
    if (typeof tensor === "undefined") {
      throw new Error("The library isn't here. Run make web, then open the page in build/web.");
    }
    await main(await tensor());
  } catch (error) {
    $("status").textContent = error.message;
    throw error;
  }
}

// Training, a little for each frame, with a button to start and pause, and one for a single
// step. train takes one step, and draw shows how things are. Call reset for a new network.
function trainer({ steps, each, train, draw }) {
  let step = 0, next;

  // Start or stop. There's never more than one frame waiting.
  function run(on) {
    const running = on && step < steps;
    cancelAnimationFrame(next);
    $("start").textContent = running ? "Pause" : "Start";
    $("start").disabled = $("one").disabled = step === steps;
    $("start").onclick = () => run(!running);
    draw(step);
    if (running) {
      next = requestAnimationFrame(() => {
        go(each);
        run(true);
      });
    }
  }
  function go(count) {
    for (let i = 0; i < count && step < steps; i++, step++) {
      train();
    }
  }
  $("one").onclick = () => {
    go(1);
    run(false);
  };
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => draw(step));
  return {
    reset() {
      step = 0;
      run(false);
    },
  };
}

// Fill a table with rows, each a list of what's in it
function rows(table, list) {
  table.tBodies[0].replaceChildren(...list.map((cells) => {
    const row = document.createElement("tr");
    row.append(...cells.map((cell) => Object.assign(document.createElement("td"), { textContent: cell })));
    return row;
  }));
}

// A number as short as it can be, as float32 turns 0.1 into 0.10000000149
const short = (x) => String(Number(x.toFixed(4)));

// A tensor, as a table of its numbers: [2, 3] is two rows of three. With change, they can be
// edited, and it's called after each edit. With point, it's called with the place of the
// number which is pointed at, or undefined.
function grid(figure, { name, change, point }) {
  const title = figure.appendChild(document.createElement("h2")), table = figure.appendChild(document.createElement("table"));
  table.className = "tensor";
  const cells = () => [...table.querySelectorAll("td")];
  if (point) {
    const at = (event) => {
      const i = cells().indexOf(event.target.closest("td"));
      point(i < 0 ? undefined : i);
    };
    ["pointerover", "focusin"].forEach((type) => table.addEventListener(type, at));
    ["pointerleave", "focusout"].forEach((type) => table.addEventListener(type, () => point(undefined)));
  }
  const it = {
    dims: [],
    values: [],
    show(dims, values) {
      const cols = dims.at(-1) ?? 1;
      if (String(dims) !== String(it.dims) || cells().length === 0) {
        table.replaceChildren(...Array.from({ length: values.length / cols }, (_, row) => {
          const line = document.createElement("tr");
          line.append(...Array.from({ length: cols }, (_, col) => {
            const cell = document.createElement("td"), i = row * cols + col;
            if (change) {
              const input = cell.appendChild(Object.assign(document.createElement("input"), { type: "number", step: "any" }));
              input.setAttribute("aria-label", `${name}, row ${row + 1}, column ${col + 1}`);
              input.oninput = () => {
                it.values[i] = Number(input.value);
                change();
              };
            } else if (point) {
              cell.tabIndex = 0;
            }
            return cell;
          }));
          return line;
        }));
      }
      it.dims = dims;
      it.values = [...values];
      title.textContent = `${name} [${dims.join(", ")}]`;
      cells().forEach((cell, i) => {
        if (!change) {
          cell.textContent = short(values[i]);
        } else if (cell.firstChild !== document.activeElement) {
          cell.firstChild.value = short(values[i]);
        }
      });
    },
    // Mark the numbers in these places
    light(places) {
      cells().forEach((cell, i) => cell.classList.toggle("lit", places.includes(i)));
    },
  };
  return it;
}

// A square, with a colour between 0 and 1 for every point. Both axes go between two numbers.
//
//   ask     gives the answers for a list of points: x and y, then the next x and y
//   names   of the axes
//   points  to mark, each [x, y, text]
function square(figure, { label, between: [from, to], names, points, ask }) {
  const left = 24, pixels = 74;
  const across = (x) => left + (x - from) / (to - from) * (SIDE - left);
  const up = (y) => BOTTOM - (y - from) / (to - from) * BOTTOM;
  const middle = (from + to) / 2;
  figure.insertAdjacentHTML("beforeend", `<div class="plot"><canvas width="${pixels}" height="${pixels}"></canvas>
    <svg viewBox="0 0 ${SIDE} ${SIDE}" role="img" aria-label="${label}">
    ${points.map(([x, y, text]) => `<circle class="dot" cx="${across(x)}" cy="${up(y)}" r="11"/><text class="want" x="${across(x)}" y="${up(y) + 4}">${text}</text>`).join("")}
    ${[[0, 0, 0], [1, 1, 1], [middle, ...names]].map(([at, x, y]) => `<text x="${across(at)}" y="312" text-anchor="middle">${x}</text><text x="16" y="${up(at) + 4}" text-anchor="end">${y}</text>`).join("")}
    </svg></div><div class="key"><span>0</span><i></i><span>1</span></div>`);

  // The point in the middle of each pixel
  const all = new Float32Array(pixels * pixels * 2);
  for (let i = 0; i < pixels * pixels; i++) {
    all[2 * i] = from + (i % pixels + 0.5) / pixels * (to - from);
    all[2 * i + 1] = to - (Math.floor(i / pixels) + 0.5) / pixels * (to - from);
  }
  hover(figure, (x, y) => {
    const a = from + (x - left) / (SIDE - left) * (to - from), b = to - y / BOTTOM * (to - from);
    return x < left || y > BOTTOM ? undefined : `${a.toFixed(2)}, ${b.toFixed(2)}: says ${ask([a, b])[0].toFixed(3)}`;
  });

  return {
    draw() {
      // The three colours of the key, which are others in dark mode
      const key = getComputedStyle(figure.querySelector(".key i")).backgroundImage;
      const [low, half, high] = key.match(/rgb\([^)]*\)/g).map((one) => one.match(/[\d.]+/g).map(Number));
      const paint = figure.querySelector("canvas").getContext("2d"), image = paint.createImageData(pixels, pixels);
      ask(all).forEach((answer, i) => {
        const [a, b, much] = answer < 0.5 ? [low, half, answer * 2] : [half, high, answer * 2 - 1];
        image.data.set([...a.map((one, j) => one + (b[j] - one) * much), 255], 4 * i);
      });
      paint.putImageData(image, 0, 0);
    },
  };
}

// A line of the loss after each step. Each line of the grid is ten times less than the one
// above it, for this many powers of ten. It starts at 1, or with above, that power of ten. each
// is what a step is called.
function loss_chart(figure, { label, steps, powers, above = 0, each = "Step" }) {
  const grid = Array.from({ length: powers + 1 }, (_, i) => [i / powers * BOTTOM, (10 ** (above - i)).toFixed(Math.max(i - above, 0))]);
  const left = Math.max(52, 12 + 7 * Math.max(...grid.map(([, text]) => text.length))); // Room for the longest
  const across = (step) => left + step / steps * (SIDE - left);
  const down = (loss) => BOTTOM * Math.min(Math.max((above - Math.log10(loss)) / powers, 0), 1);
  figure.insertAdjacentHTML("beforeend", `<svg viewBox="0 0 ${SIDE} ${SIDE}" role="img" aria-label="${label}">
    ${grid.map(([y, text]) => `<line class="grid" x1="${left}" x2="${SIDE}" y1="${y}" y2="${y}"/><text x="${left - 6}" y="${y + 4}" text-anchor="end">${text}</text>`).join("")}
    ${[0, 1, 2, 3, 4, 5].map((i) => `<text x="${across(i * steps / 5)}" y="312" text-anchor="${["start", "middle", "middle", "middle", "middle", "end"][i]}">${i * steps / 5}</text>`).join("")}
    <path class="curve"/>
    <g class="point" visibility="hidden"><line class="cross" y1="0" y2="${BOTTOM}"/><circle class="mark" r="5"/></g></svg>`);

  let losses = [];
  const point = figure.querySelector(".point");
  hover(figure, (x) => {
    const step = Math.min(Math.round((x - left) / (SIDE - left) * steps), losses.length - 1);
    if (x < left || losses.length < 2) {
      return undefined;
    }
    point.setAttribute("transform", `translate(${across(step)} 0)`);
    point.querySelector(".mark").setAttribute("cy", down(losses[step]));
    point.setAttribute("visibility", "visible");
    return `${each} ${step}: ${losses[step].toFixed(6)}`;
  }, () => point.setAttribute("visibility", "hidden"));

  return {
    draw(list) {
      losses = list;
      const every = Math.ceil(steps / 500); // There isn't room to show more
      const line = losses.map((loss, i) => `${across(i).toFixed(1)},${down(loss).toFixed(1)}`);
      figure.querySelector(".curve").setAttribute("d", `M${line.filter((_, i) => i % every === 0 || i === line.length - 1).join("L")}`);
    },
  };
}

// Points which can be moved up and down, and a line: y = x * weight + bias. Both axes start at
// zero, and end at across and up. moved is called with which point it is, and its new y.
function points_chart(figure, { label, across, up, names, moved }) {
  const left = 24, place = (x) => left + x / across * (SIDE - left), height = (y) => BOTTOM - y / up * BOTTOM;
  const numbers = (n) => [...Array(n + 1).keys()];
  figure.insertAdjacentHTML("beforeend", `<svg class="points" viewBox="0 0 ${SIDE} ${SIDE}" role="group" aria-label="${label}">
    <clipPath id="inside"><rect x="${left}" width="${SIDE - left}" height="${BOTTOM}"/></clipPath>
    ${numbers(up).map((y) => `<line class="grid" x1="${left}" x2="${SIDE}" y1="${height(y)}" y2="${height(y)}"/><text x="${left - (y === up ? 4 : 8)}" y="${height(y) + 4}" text-anchor="end">${y === up ? names[1] : y}</text>`).join("")}
    ${numbers(across).map((x) => `<text x="${place(x)}" y="312" text-anchor="${x === across ? "end" : "middle"}">${x === across ? names[0] : x}</text>`).join("")}
    <g clip-path="url(#inside)"><g class="gaps"></g><path class="curve"/></g><g class="handles"></g></svg>`);
  const svg = figure.querySelector("svg"), handles = figure.querySelector(".handles");
  let points = [];

  const move = (i, y) => moved(i, Math.round(Math.min(Math.max(y, 0), up) * 10) / 10);
  function add(i) {
    // The larger circle can't be seen, and makes it easier to pick up
    const handle = document.createElementNS("http://www.w3.org/2000/svg", "g");
    handle.innerHTML = `<circle r="16" fill="transparent"/><circle class="mark" r="6"/>`;
    Object.entries({ tabindex: 0, role: "slider", "aria-orientation": "vertical", "aria-valuemin": 0, "aria-valuemax": up }).forEach(([name, value]) => handle.setAttribute(name, value));
    handle.onpointerdown = (event) => handle.setPointerCapture(event.pointerId);
    handle.onpointermove = (event) => {
      if (handle.hasPointerCapture(event.pointerId)) {
        const box = svg.getBoundingClientRect();
        move(i, (BOTTOM - (event.clientY - box.top) / box.height * SIDE) / BOTTOM * up);
      }
    };
    handle.onkeydown = (event) => {
      const by = { ArrowUp: 0.1, ArrowDown: -0.1 }[event.key];
      if (by) {
        event.preventDefault();
        move(i, points[i][1] + by);
      }
    };
    handles.append(handle);
  }

  return {
    draw(list, weight, bias) {
      points = list;
      while (handles.children.length < points.length) {
        add(handles.children.length);
      }
      points.forEach(([x, y], i) => {
        handles.children[i].setAttribute("transform", `translate(${place(x)} ${height(y)})`);
        handles.children[i].setAttribute("aria-valuenow", y);
        handles.children[i].setAttribute("aria-label", `${names[1]} in ${names[0]} ${x}`);
      });
      // Far outside the chart, a drawing can't hold the numbers
      const at = (x) => height(Math.min(Math.max(x * weight + bias, -100 * up), 100 * up));
      figure.querySelector(".gaps").innerHTML = points.map(([x, y]) => `<line class="gap" x1="${place(x)}" x2="${place(x)}" y1="${height(y)}" y2="${at(x)}"/>`).join("");
      figure.querySelector(".curve").setAttribute("d", `M${place(0)},${at(0)}L${place(across)},${at(across)}`);
    },
  };
}

// A curve, from a list of its heights at even steps between from and to
function curve_chart(figure, { label, from, to }) {
  const left = 24, across = (x) => left + (x - from) / (to - from) * (SIDE - left);
  const whole = (low, high, step = 1) => Array.from({ length: Math.floor(high / step) - Math.ceil(low / step) + 1 }, (_, i) => (Math.ceil(low / step) + i) * step);
  figure.insertAdjacentHTML("beforeend", `<svg viewBox="0 0 ${SIDE} ${SIDE}" role="img" aria-label="${label}">
    <clipPath id="${figure.id}_inside"><rect x="${left}" width="${SIDE - left}" height="${BOTTOM}"/></clipPath>
    <g class="shade"></g><g class="lines"></g>
    ${whole(from, to, to - from > 10 ? 5 : 1).map((x) => `<text x="${across(x)}" y="312" text-anchor="${x === to ? "end" : "middle"}">${x}</text>`).join("")}
    <path class="curve" clip-path="url(#${figure.id}_inside)"/><circle class="mark" r="5" visibility="hidden"/></svg>`);
  let values = [];
  hover(figure, (x, y) => {
    const i = Math.round((x - left) / (SIDE - left) * (values.length - 1));
    return x < left || y > BOTTOM || !(i in values) ? undefined : `${short(from + i / (values.length - 1) * (to - from))}: ${values[i].toFixed(3)}`;
  });

  return {
    // shaded says which steps have a darker background, and the chart goes from low to high.
    // With point, the place x, y is marked, at the edge if it's outside.
    draw(list, shaded, [low, high], point) {
      values = list;
      const place = (i) => across(from + i / (values.length - 1) * (to - from)), width = (SIDE - left) / (values.length - 1);
      const down = (y) => (high - y) / (high - low) * BOTTOM;
      figure.querySelector(".lines").innerHTML = whole(low, high, high - low > 10 ? 5 : 1).map((y) => `<line class="${y === 0 ? "cross" : "grid"}" x1="${left}" x2="${SIDE}" y1="${down(y)}" y2="${down(y)}"/><text x="${left - 8}" y="${down(y) + 4}" text-anchor="end">${y}</text>`).join("");
      // One block for each run of shaded steps
      const edges = shaded.flatMap((is, i) => is !== (shaded[i - 1] ?? false) ? [i] : []).concat(shaded.at(-1) ? [shaded.length] : []);
      const at = (i) => Math.min(Math.max(place(i) - width / 2, left), SIDE);
      figure.querySelector(".shade").innerHTML = edges.flatMap((start, i) => i % 2 ? [] : [`<rect x="${at(start)}" width="${at(edges[i + 1]) - at(start)}" height="${BOTTOM}"/>`]).join("");
      figure.querySelector(".curve").setAttribute("d", `M${values.map((y, i) => `${place(i).toFixed(1)},${down(y).toFixed(1)}`).join("L")}`);
      if (point) {
        const mark = figure.querySelector(".mark");
        mark.setAttribute("cx", across(point[0]));
        mark.setAttribute("cy", down(Math.min(Math.max(point[1], low), high)));
        mark.setAttribute("visibility", "visible");
      }
    },
  };
}

// A bar for each name, between 0 and 1. One of them can be marked, in another colour.
function bar_chart(figure, { label, names }) {
  const left = 40, each = (SIDE - left) / names.length, down = (y) => (1 - y) * BOTTOM;
  figure.insertAdjacentHTML("beforeend", `<svg viewBox="0 0 ${SIDE} ${SIDE}" role="img" aria-label="${label}">
    ${[0, 0.25, 0.5, 0.75, 1].map((y) => `<line class="${y === 0 ? "cross" : "grid"}" x1="${left}" x2="${SIDE}" y1="${down(y)}" y2="${down(y)}"/><text x="${left - 6}" y="${down(y) + 4}" text-anchor="end">${y * 100}%</text>`).join("")}
    ${names.map((name, i) => `<text x="${left + (i + 0.5) * each}" y="312" text-anchor="middle">${name}</text>`).join("")}
    <g class="bars"></g></svg>`);
  return {
    draw(values, marked) {
      figure.querySelector(".bars").innerHTML = values.map((y, i) => {
        // The number is above the bar, or inside it if there's no room
        const middle = left + (i + 0.5) * each, inside = y > 0.9;
        return `<rect class="bar${i === marked ? " marked" : ""}" x="${middle - each * 0.3}" width="${each * 0.6}" y="${down(y)}" height="${y * BOTTOM}"/><text class="${inside ? "inside" : ""}" x="${middle}" y="${down(y) + (inside ? 18 : -6)}" text-anchor="middle">${(y * 100).toFixed(1)}%</text>`;
      }).join("");
    },
  };
}

// A bar for each of count numbers, up from zero or down from it, as far as most
function signed_chart(figure, { label, count, most }) {
  const left = 24, each = (SIDE - left) / count, down = (y) => (most - y) / (2 * most) * BOTTOM, top = Math.floor(most);
  figure.insertAdjacentHTML("beforeend", `<svg viewBox="0 0 ${SIDE} ${SIDE}" role="img" aria-label="${label}">
    ${Array.from({ length: 2 * top + 1 }, (_, i) => i - top).map((y) => `<line class="${y === 0 ? "cross" : "grid"}" x1="${left}" x2="${SIDE}" y1="${down(y)}" y2="${down(y)}"/><text x="${left - 8}" y="${down(y) + 4}" text-anchor="end">${y}</text>`).join("")}
    <g class="bars"></g></svg>`);
  return {
    draw(values) {
      // The label has the numbers too, for those who can't see the bars
      figure.querySelector("svg").setAttribute("aria-label", `${label} ${values.map((value) => short(Number(value.toFixed(3)))).join(", ")}`);
      figure.querySelector(".bars").innerHTML = values.map((value, i) => {
        // The number is at the end of the bar
        const y = Math.min(Math.max(value, -most), most), middle = left + (i + 0.5) * each;
        return `<rect class="bar${y < 0 ? "" : " marked"}" x="${middle - each * 0.3}" width="${each * 0.6}" y="${down(Math.max(y, 0))}" height="${Math.abs(y) / (2 * most) * BOTTOM}"/><text x="${middle}" y="${down(y) + (y < 0 ? 14 : -6)}" text-anchor="middle">${short(Number(value.toFixed(3)))}</text>`;
      }).join("");
    },
  };
}

// A square of pixels, side by side. With ink, they go from paper to ink, and without, from
// below zero to above it, in two colours. With paint, they can be drawn on: it's called with
// the place of a pixel, and 1 for ink or 0 to rub it out. With point, it's called with the
// place which is pointed at, or undefined.
function pixel_chart(figure, { name, side, ink, paint, point }) {
  figure.insertAdjacentHTML("beforeend", `<h2>${name} [${side}, ${side}]</h2><svg class="pixels" viewBox="0 0 ${side} ${side}" tabindex="0" role="${paint ? "application" : "img"}" aria-label="${name}. The arrow keys move${paint ? ", and space draws" : ""}.">
    ${Array.from({ length: side * side }, (_, i) => `<rect x="${i % side}" y="${Math.floor(i / side)}" width="1" height="1"/>`).join("")}<path class="frame"/></svg><p class="said" aria-live="polite"></p>`);
  const svg = figure.querySelector("svg"), cells = [...svg.querySelectorAll("rect")], frame = svg.querySelector(".frame");
  let values = [], at = 0, drawing;

  // Where it is, for those who can't see it
  function say() {
    const value = ink ? (values[at] ? "ink" : "paper") : short(values[at]);
    figure.querySelector(".said").textContent = `Row ${Math.floor(at / side) + 1}, column ${at % side + 1}: ${value}`;
  }
  const show = (row, col, size) => frame.setAttribute("d", size ? `M${col},${row}h${size}v${size}h${-size}z` : "");
  function place(event) {
    const box = svg.getBoundingClientRect(), x = Math.floor((event.clientX - box.left) / box.width * side), y = Math.floor((event.clientY - box.top) / box.height * side);
    return x >= 0 && x < side && y >= 0 && y < side ? y * side + x : undefined;
  }
  svg.onpointermove = (event) => {
    const i = place(event);
    if (point) {
      point(i);
    } else if (event.buttons && drawing !== undefined && i !== undefined && values[i] !== drawing) {
      paint(i, drawing);
    }
  };
  if (paint) {
    svg.classList.add("paint");
    svg.onpointerdown = (event) => {
      const i = place(event);
      if (i !== undefined) {
        svg.setPointerCapture(event.pointerId);
        at = i;
        drawing = values[i] ? 0 : 1;
        paint(i, drawing);
      }
    };
    svg.onpointerup = svg.onpointercancel = () => { drawing = undefined; };
  } else {
    svg.onpointerdown = svg.onpointermove;
    svg.onpointerleave = () => point(undefined);
  }
  function arrive() {
    if (paint) {
      show(Math.floor(at / side), at % side, 1);
    } else {
      point(at);
    }
    say();
  }
  svg.addEventListener("focus", () => svg.matches(":focus-visible") && arrive());
  svg.addEventListener("blur", () => point ? point(undefined) : show());
  svg.onkeydown = (event) => {
    const row = Math.floor(at / side), col = at % side;
    const next = { ArrowUp: [row - 1, col], ArrowDown: [row + 1, col], ArrowLeft: [row, col - 1], ArrowRight: [row, col + 1], " ": [row, col] }[event.key];
    if (!next) {
      return;
    }
    event.preventDefault();
    const [y, x] = next.map((one) => Math.min(Math.max(one, 0), side - 1));
    at = y * side + x;
    if (paint && event.key === " ") {
      paint(at, values[at] ? 0 : 1);
    }
    arrive();
  };

  return {
    draw(list) {
      values = list;
      const most = Math.max(...values.map(Math.abs)) || 1;
      values.forEach((x, i) => { cells[i].style.fill = `color-mix(in srgb, var(--${ink ? "text" : x < 0 ? "low" : "high"}) ${(Math.abs(x) / most * 100).toFixed(1)}%, var(--middle))`; });
    },
    // Draw a line around a block of pixels, or with nothing, take it away
    frame: show,
  };
}

// Shows text next to the pointer. what says which, from a place on the chart, and gone is
// called when there's none.
function hover(figure, what, gone = () => {}) {
  const svg = figure.querySelector("svg"), tip = Object.assign(document.createElement("div"), { className: "tip", hidden: true });
  figure.append(tip);
  const leave = () => {
    tip.hidden = true;
    gone();
  };
  svg.addEventListener("pointerleave", leave);
  svg.addEventListener("pointermove", (event) => {
    const box = svg.getBoundingClientRect(), x = event.clientX - box.left, y = event.clientY - box.top;
    const text = what(x / box.width * SIDE, y / box.height * SIDE);
    if (text === undefined) {
      return leave();
    }
    tip.textContent = text;
    tip.hidden = false;
    tip.style.left = `${x + 14 + tip.offsetWidth > box.width ? Math.max(0, x - 14 - tip.offsetWidth) : x + 14}px`;
    tip.style.top = `${event.clientY - figure.getBoundingClientRect().top - 34}px`;
  });
}
