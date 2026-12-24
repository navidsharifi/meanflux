/*
 * Interactive figures of the MeanFlux documentation.
 *
 * A figure is a `<div class="mf-figure" data-figure="name" data-src="...">`
 * in a page. Its data is a JSON file written by `python -m tools.figures`,
 * which runs MeanFlux itself. Colours are CSS variables of the site, so a
 * figure follows the colour scheme of the page without being redrawn.
 * Animations respect `prefers-reduced-motion` and pause off screen.
 */
(function () {
  "use strict";

  const SVG = "http://www.w3.org/2000/svg";

  /* ------------------------------------------------------------------ */
  /* Pure helpers (no DOM), also loaded by the tests under Node.         */
  /* ------------------------------------------------------------------ */

  /** Children of every node, from `edge_index`, sorted by label. */
  function children(network) {
    const lists = network.supplier.map(() => []);
    const [suppliers, customers] = network.edge_index;
    suppliers.forEach((supplier, edge) => lists[supplier].push(customers[edge]));
    lists.forEach((list) => list.sort((a, b) => a - b));
    return lists;
  }

  /**
   * Tidy layout of a tree from the root to the leaves. Leaves take
   * consecutive slots in depth-first order, and a node sits halfway
   * between its first and its last customer.
   */
  function treeLayout(network) {
    const lists = children(network);
    const root = network.supplier.indexOf(null);
    const slot = new Array(network.supplier.length).fill(0);
    let leaves = 0;
    const stack = [[root, false]];
    while (stack.length) {
      const [node, visited] = stack.pop();
      const below = lists[node];
      if (!below.length) {
        slot[node] = leaves++;
      } else if (visited) {
        slot[node] = (slot[below[0]] + slot[below[below.length - 1]]) / 2;
      } else {
        stack.push([node, true]);
        for (let i = below.length - 1; i >= 0; i--) stack.push([below[i], false]);
      }
    }
    return { slot, leaves, depth: Math.max(...network.level), children: lists, root };
  }

  /** Subsystem of every row after `levels` reduction levels. */
  function subsystems(size, levels) {
    const count = 1 << levels;
    return Array.from({ length: size }, (_, row) => row % count);
  }

  /** Rows that the Thomas phase updates at sequential step `step`. */
  function sweepRows(size, levels, step) {
    const count = 1 << levels;
    const rows = [];
    for (let row = step * count; row < Math.min(size, (step + 1) * count); row++) {
      rows.push(row);
    }
    return rows;
  }

  /** Points of the uniform grid with `size` points on [lower, upper]. */
  function gridPoints(lower, upper, size) {
    const spacing = (upper - lower) / (size - 1);
    return Array.from({ length: size }, (_, index) => lower + index * spacing);
  }

  /** Gaussian density with the given mean and variance at `x`. */
  function gaussian(x, mean, variance) {
    return Math.exp(-((x - mean) ** 2) / (2 * variance)) / Math.sqrt(2 * Math.PI * variance);
  }

  /** Index of the grid point closest to `x`, clamped to the grid. */
  function nearestIndex(lower, upper, size, x) {
    const index = Math.round(((x - lower) / (upper - lower)) * (size - 1));
    return Math.min(size - 1, Math.max(0, index));
  }

  /** Length of the part of the cell around `centre` that lies below `a`. */
  function coveredWidth(a, centre, spacing) {
    return Math.min(spacing, Math.max(0, a - (centre - spacing / 2)));
  }

  /** Map [low, high] to [from, to] on a logarithmic axis. */
  function logScale(low, high, from, to) {
    const [a, b] = [Math.log10(low), Math.log10(high)];
    return (value) => from + ((to - from) * (Math.log10(value) - a)) / (b - a || 1);
  }

  /** Powers of ten, with 2 and 5 between them when few decades are shown. */
  function logTicks(low, high) {
    const ticks = [];
    const steps = Math.log10(high / low) < 2.5 ? [1, 2, 5] : [1];
    for (let power = Math.floor(Math.log10(low)); power <= Math.ceil(Math.log10(high)); power++) {
      for (const step of steps) {
        // Parsing the decimal string rounds correctly on every engine, while
        // `10 ** power` is one ulp off for negative powers in some versions
        // of V8, which dropped the tick 1e-4 from [1e-4, 5e-3] on CI.
        const tick = Number(`${step}e${power}`);
        if (tick >= low && tick <= high) ticks.push(tick);
      }
    }
    return ticks;
  }

  /** Ticks from zero at a step of 1, 2 or 5 times a power of ten, the last at or above `high`. */
  function linearTicks(high, count = 4) {
    const rough = high / count;
    const power = Math.floor(Math.log10(rough));
    const step = [1, 2, 5, 10].map((factor) => Number(`${factor}e${power}`)).find((value) => value >= rough);
    const ticks = [];
    for (let index = 0; index * step < high + step; index++) ticks.push(Number((index * step).toPrecision(12)));
    return ticks;
  }

  /** A tick of a logarithmic axis, in decimals down to 0.001 and as a power of ten below. */
  function logLabel(tick) {
    return tick >= 1e-3 ? String(Number(tick.toPrecision(3))) : tick.toExponential(0);
  }

  /** A duration in seconds with the unit that keeps it between 1 and 1000. */
  function formatSeconds(seconds) {
    const units = [[1, "s"], [1e-3, "ms"], [1e-6, "µs"], [1e-9, "ns"]];
    const [scale, unit] = units.find(([size]) => seconds >= size) || units[units.length - 1];
    const value = seconds / scale;
    const digits = value >= 100 ? 0 : value >= 10 ? 1 : 2;
    return `${Number(value.toFixed(digits))} ${unit}`;
  }

  /* ------------------------------------------------------------------ */
  /* DOM helpers                                                         */
  /* ------------------------------------------------------------------ */

  function svg(name, attributes, parent) {
    const element = document.createElementNS(SVG, name);
    for (const [key, value] of Object.entries(attributes || {})) {
      element.setAttribute(key, value);
    }
    if (parent) parent.appendChild(element);
    return element;
  }

  function html(name, attributes, parent, text) {
    const element = document.createElement(name);
    for (const [key, value] of Object.entries(attributes || {})) {
      element.setAttribute(key, value);
    }
    if (text !== undefined) element.textContent = text;
    if (parent) parent.appendChild(element);
    return element;
  }

  function button(parent, label, onClick, pressed) {
    const element = html("button", { type: "button", class: "mf-button" }, parent, label);
    if (pressed !== undefined) element.setAttribute("aria-pressed", String(pressed));
    element.addEventListener("click", onClick);
    return element;
  }

  function press(buttons, active) {
    buttons.forEach((element, index) =>
      element.setAttribute("aria-pressed", String(index === active))
    );
  }

  /**
   * Run `step(seconds)` on every frame while the figure is on screen and
   * playing. Stops for good once the figure leaves the page.
   */
  function animate(container, step) {
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const state = { playing: !reduced, visible: true };
    const observer = new IntersectionObserver((entries) => {
      state.visible = entries[0].isIntersecting;
    });
    observer.observe(container);
    let last = null;
    function frame(time) {
      if (!container.isConnected) {
        observer.disconnect();
        return;
      }
      const seconds = last === null ? 0 : Math.min((time - last) / 1000, 0.1);
      last = time;
      if (state.playing && state.visible) step(seconds);
      requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
    return state;
  }

  function playButton(parent, state) {
    const element = button(parent, "", () => {
      state.playing = !state.playing;
      label();
    });
    element.classList.add("mf-button--play");
    function label() {
      element.textContent = state.playing ? "Pause" : "Play";
      element.setAttribute("aria-label", state.playing ? "Pause animation" : "Play animation");
    }
    label();
    return label;
  }

  function tooltip(container) {
    const element = html("div", { class: "mf-tooltip", role: "status" }, container);
    return {
      show(lines, x, y) {
        element.replaceChildren(...lines.map((line) => html("div", {}, null, line)));
        const box = container.getBoundingClientRect();
        element.style.left = `${Math.min(x - box.left + 14, box.width - 190)}px`;
        element.style.top = `${y - box.top + 14}px`;
        element.classList.add("mf-tooltip--visible");
      },
      hide() {
        element.classList.remove("mf-tooltip--visible");
      },
    };
  }

  const format = (value, digits = 2) =>
    Number(value).toLocaleString("en", { maximumFractionDigits: digits });

  /* ------------------------------------------------------------------ */
  /* Supply network: goods move downstream, orders upstream.             */
  /* ------------------------------------------------------------------ */

  function renderNetwork(container, data) {
    const bar = html("div", { class: "mf-toolbar" }, container);
    const selector = html("div", { class: "mf-segmented", role: "group", "aria-label": "Network" }, bar);
    const choices = data.networks.map((network, index) =>
      button(selector, network.name, () => show(index), index === 0)
    );
    const legend = html("div", { class: "mf-legend" }, bar);
    html("span", { class: "mf-key mf-key--goods" }, legend, "goods");
    html("span", { class: "mf-key mf-key--orders" }, legend, "orders");
    const stage = html("div", { class: "mf-stage" }, container);
    const facts = html("div", { class: "mf-facts" }, container);
    const tip = tooltip(container);
    let particles = [];
    function move(seconds) {
      for (const particle of particles) {
        particle.phase = (particle.phase + seconds * particle.speed) % 1;
        const fraction = particle.upstream ? 1 - particle.phase : particle.phase;
        const point = particle.path.getPointAtLength(fraction * particle.length);
        particle.element.setAttribute("transform", `translate(${point.x} ${point.y})`);
        particle.element.style.opacity = String(Math.sin(Math.PI * particle.phase) ** 0.6);
      }
    }
    const state = animate(container, move);
    playButton(bar, state);

    function show(index) {
      press(choices, index);
      const network = data.networks[index];
      const layout = treeLayout(network);
      // A narrow container gets a narrower drawing, so that nodes and
      // labels keep their size on a phone instead of shrinking with it.
      const width = Math.round(Math.max(400, Math.min(720, 1.15 * container.clientWidth)));
      const gap = Math.max(46, Math.min(70, 360 / Math.max(layout.leaves - 1, 1)));
      const height = 84 + gap * Math.max(layout.leaves - 1, 0);
      const x = (node) => 40 + ((width - 80) * network.level[node]) / Math.max(layout.depth, 1);
      const y = (node) => 54 + gap * layout.slot[node];
      const largest = Math.max(...network.total);
      const radius = (node) => 7 + 11 * Math.sqrt(network.total[node] / largest);

      const figure = svg("svg", {
        viewBox: `0 0 ${width} ${height}`,
        role: "img",
        "aria-label": `${network.name} supply network with ${network.supplier.length} nodes`,
        class: "mf-svg mf-fade",
      });
      for (let level = 0; level <= layout.depth; level++) {
        const label = svg("text", { x: x(level === 0 ? layout.root : network.level.indexOf(level)), y: 12, class: "mf-axis-label", "text-anchor": "middle" }, figure);
        label.textContent = `level ${level}`;
      }
      const edges = svg("g", {}, figure);
      const moving = svg("g", {}, figure);
      const nodes = svg("g", {}, figure);
      const [suppliers, customers] = network.edge_index;
      const edgeOf = new Map();
      particles = [];
      suppliers.forEach((supplier, edge) => {
        const customer = customers[edge];
        const [x0, y0, x1, y1] = [x(supplier), y(supplier), x(customer), y(customer)];
        const middle = (x0 + x1) / 2;
        const path = svg("path", {
          d: `M${x0},${y0} C${middle},${y0} ${middle},${y1} ${x1},${y1}`,
          class: "mf-edge",
          "stroke-width": String(1.5 + 4 * (network.total[customer] / largest)),
        }, edges);
        edgeOf.set(customer, path);
        const length = path.getTotalLength();
        const count = 1 + Math.round(2 * (network.total[customer] / largest));
        for (let i = 0; i < count; i++) {
          particles.push({
            path, length, upstream: false, speed: 0.32, phase: i / count,
            element: svg("circle", { r: 3.6, class: "mf-particle mf-particle--goods" }, moving),
          });
        }
        particles.push({
          path, length, upstream: true, speed: 0.22, phase: (edge * 0.37) % 1,
          element: svg("rect", { x: -3, y: -3, width: 6, height: 6, rx: 1, class: "mf-particle mf-particle--orders" }, moving),
        });
      });
      network.supplier.forEach((supplier, node) => {
        const group = svg("g", { class: "mf-node", tabindex: "0", transform: `translate(${x(node)} ${y(node)})` }, nodes);
        const leaf = !layout.children[node].length;
        svg("circle", { r: radius(node), class: leaf ? "mf-node__leaf" : supplier === null ? "mf-node__root" : "mf-node__inner" }, group);
        const label = svg("text", { class: "mf-node__label", "text-anchor": "middle", dy: "0.35em" }, group);
        label.textContent = String(node);
        const details = [
          `node ${node}, level ${network.level[node]}`,
          supplier === null ? "root, no supplier" : `supplier ${supplier}`,
          `${layout.children[node].length} customers`,
          leaf ? `demand ${format(network.demand[node])}` : `total demand ${format(network.total[node])}`,
        ];
        const related = [edgeOf.get(node), ...layout.children[node].map((child) => edgeOf.get(child))].filter(Boolean);
        const enter = (event) => {
          figure.classList.add("mf-svg--focus");
          related.forEach((path) => path.classList.add("mf-edge--active"));
          const box = event.target.getBoundingClientRect ? event.target.getBoundingClientRect() : null;
          tip.show(details, event.clientX ?? box.right, event.clientY ?? box.bottom);
        };
        const leave = () => {
          figure.classList.remove("mf-svg--focus");
          related.forEach((path) => path.classList.remove("mf-edge--active"));
          tip.hide();
        };
        group.addEventListener("pointerenter", enter);
        group.addEventListener("pointermove", (event) => tip.show(details, event.clientX, event.clientY));
        group.addEventListener("pointerleave", leave);
        group.addEventListener("focus", (event) => enter(event));
        group.addEventListener("blur", leave);
      });
      stage.replaceChildren(figure);
      // Place the particles once, so that a paused figure shows them too.
      move(0);
      facts.replaceChildren(
        ...[
          `${network.supplier.length} nodes`,
          `${suppliers.length} edges`,
          `${network.level_sizes.length} levels`,
          `total demand ${format(network.total[layout.root])}`,
        ].map((text) => html("span", {}, null, text))
      );
    }
    show(0);
  }

  /* ------------------------------------------------------------------ */
  /* Tridiagonal solve: reduction levels, then the Thomas sweep.         */
  /* ------------------------------------------------------------------ */

  function renderTridiagonal(container, data) {
    const size = data.size;
    const full = data.patterns.length - 1;
    const bar = html("div", { class: "mf-toolbar" }, container);
    html("span", { class: "mf-toolbar__label" }, bar, "Reduction levels k");
    const selector = html("div", { class: "mf-segmented", role: "group", "aria-label": "Reduction levels" }, bar);
    const choices = data.patterns.map((_, levels) =>
      button(selector, String(levels), () => {
        state.playing = false;
        relabel();
        set(levels);
      }, levels === 0)
    );
    const layout = html("div", { class: "mf-split" }, container);

    const cell = 20;
    const offset = 24;
    const extent = offset + size * cell + 4;
    const matrix = svg("svg", {
      viewBox: `0 0 ${extent} ${extent}`,
      role: "img",
      "aria-label": `Nonzero pattern of a tridiagonal system of ${size} unknowns`,
      class: "mf-svg mf-matrix",
    }, layout);
    const rows = [];
    const cells = [];
    for (let row = 0; row < size; row++) {
      rows.push(svg("rect", { x: offset - 2, y: offset + row * cell - 1, width: size * cell + 4, height: cell + 2, rx: 4, class: "mf-row" }, matrix));
    }
    for (let row = 0; row < size; row++) {
      for (let column = 0; column < size; column++) {
        cells.push(svg("rect", { x: offset + column * cell + 2, y: offset + row * cell + 2, width: cell - 4, height: cell - 4, rx: 3, class: "mf-cell" }, matrix));
      }
      const label = svg("text", { x: offset - 8, y: offset + row * cell + cell / 2, class: "mf-axis-label", "text-anchor": "end", dy: "0.35em" }, matrix);
      label.textContent = String(row);
    }

    const chart = costChart(layout, data.cost);
    const readout = html("div", { class: "mf-facts" }, container);
    const state = animate(container, tick);
    const relabel = playButton(bar, state);
    let levels = 0;
    let step = -1;
    let clock = 0;

    function paint() {
      const groups = subsystems(size, levels);
      const coupled = new Set(data.patterns[levels].map(([row, column]) => row * size + column));
      cells.forEach((element, index) => {
        const row = Math.floor(index / size);
        const column = index % size;
        const filled = row === column || coupled.has(index);
        element.style.fill = filled ? `var(--mf-series-${groups[row] % 8})` : "";
        element.classList.toggle("mf-cell--filled", filled);
        element.classList.toggle("mf-cell--diagonal", row === column);
      });
      const active = new Set(step >= 0 ? sweepRows(size, levels, step) : []);
      rows.forEach((element, row) => element.classList.toggle("mf-row--active", active.has(row)));
      const systems = 1 << levels;
      const steps = levels === full ? 0 : Math.ceil(size / systems);
      readout.replaceChildren(
        ...[
          `k = ${levels}`,
          `${systems} independent ${systems === 1 ? "system" : "systems"}`,
          `couples rows i ± ${2 ** levels}`,
          steps ? `${steps} sequential Thomas steps` : "solved by one division",
        ].map((text) => html("span", {}, null, text))
      );
      chart.highlight(levels);
    }

    function set(value) {
      levels = value;
      step = -1;
      clock = 0;
      press(choices, levels);
      paint();
    }

    function tick(seconds) {
      clock += seconds;
      const steps = levels === full ? 0 : Math.ceil(size / (1 << levels));
      if (step < 0 && clock > 1.1) {
        clock = 0;
        if (steps) {
          step = 0;
          paint();
        } else {
          set((levels + 1) % (full + 1));
        }
      } else if (step >= 0 && clock > 0.28) {
        clock = 0;
        if (step + 1 < steps) {
          step += 1;
          paint();
        } else {
          set((levels + 1) % (full + 1));
        }
      }
    }
    set(0);
  }

  /** Bars of tensor operations and a line of elements written, per level. */
  function costChart(parent, cost) {
    const points = cost.levels;
    const width = 360;
    const height = 260;
    const left = 44;
    const right = 44;
    const top = 18;
    const bottom = 40;
    const plot = width - left - right;
    const band = plot / points.length;
    const chart = svg("svg", {
      viewBox: `0 0 ${width} ${height}`,
      role: "img",
      "aria-label": `Operations and elements written per number of levels, ${cost.systems} systems of ${cost.size} unknowns`,
      class: "mf-svg mf-chart",
    }, parent);
    const logMax = Math.log10(2000);
    const logMin = Math.log10(50);
    const yOps = (value) => top + (height - top - bottom) * (1 - (Math.log10(value) - logMin) / (logMax - logMin));
    const most = Math.max(...points.map((point) => point.elements));
    const yWork = (value) => top + (height - top - bottom) * (1 - value / most);
    for (const tick of [100, 1000]) {
      svg("line", { x1: left, x2: width - right, y1: yOps(tick), y2: yOps(tick), class: "mf-grid" }, chart);
      const label = svg("text", { x: left - 6, y: yOps(tick), class: "mf-axis-label", "text-anchor": "end", dy: "0.35em" }, chart);
      label.textContent = format(tick, 0);
    }
    const bars = points.map((point, index) => {
      const x = left + index * band + band * 0.18;
      const bar = svg("rect", { x, y: yOps(point.operations), width: band * 0.64, height: height - bottom - yOps(point.operations), rx: 3, class: "mf-bar" }, chart);
      const label = svg("text", { x: x + band * 0.32, y: height - bottom + 16, class: "mf-axis-label", "text-anchor": "middle" }, chart);
      label.textContent = String(point.levels);
      return bar;
    });
    const line = points.map((point, index) => `${index ? "L" : "M"}${left + (index + 0.5) * band},${yWork(point.elements)}`).join(" ");
    svg("path", { d: line, class: "mf-line" }, chart);
    points.forEach((point, index) => svg("circle", { cx: left + (index + 0.5) * band, cy: yWork(point.elements), r: 3.2, class: "mf-dot" }, chart));
    const axis = svg("text", { x: left + plot / 2, y: height - 6, class: "mf-axis-label", "text-anchor": "middle" }, chart);
    axis.textContent = "reduction levels k";
    const leftTitle = svg("text", { x: 12, y: (height - bottom + top) / 2, class: "mf-axis-label mf-axis-label--bars", "text-anchor": "middle", transform: `rotate(-90 12 ${(height - bottom + top) / 2})` }, chart);
    leftTitle.textContent = "operations (log)";
    const rightTitle = svg("text", { x: width - 12, y: (height - bottom + top) / 2, class: "mf-axis-label mf-axis-label--line", "text-anchor": "middle", transform: `rotate(90 ${width - 12} ${(height - bottom + top) / 2})` }, chart);
    rightTitle.textContent = "elements written";
    const tip = tooltip(parent.parentElement);
    bars.forEach((bar, index) => {
      const point = points[index];
      const lines = [
        `k = ${point.levels}`,
        `${format(point.operations, 0)} operations`,
        `${format(point.elements / 1e6, 1)} million elements`,
        `${point.steps} sequential steps`,
      ];
      bar.addEventListener("pointermove", (event) => tip.show(lines, event.clientX, event.clientY));
      bar.addEventListener("pointerleave", () => tip.hide());
    });
    return {
      highlight(levels) {
        bars.forEach((bar, index) => bar.classList.toggle("mf-bar--active", index === levels));
      },
    };
  }

  /* ------------------------------------------------------------------ */
  /* Upwind operators: a density moved by implicit Fokker-Planck steps.  */
  /* ------------------------------------------------------------------ */

  function renderOperators(container, data) {
    const bar = html("div", { class: "mf-toolbar" }, container);
    html("span", { class: "mf-toolbar__label" }, bar, "Grid points");
    const selector = html("div", { class: "mf-segmented", role: "group", "aria-label": "Grid points" }, bar);
    const choices = data.grids.map((grid, index) =>
      button(selector, String(grid.size), () => choose(index), index === 0)
    );
    const legend = html("div", { class: "mf-legend" }, bar);
    html("span", { class: "mf-key mf-key--scheme" }, legend, "upwind scheme");
    html("span", { class: "mf-key mf-key--exact" }, legend, "exact");
    const stage = html("div", { class: "mf-stage" }, container);
    const facts = html("div", { class: "mf-facts" }, container);
    const tip = tooltip(container);

    // A narrow container gets a narrower drawing, so that the labels keep
    // their size on a phone instead of shrinking with it.
    const width = Math.round(Math.max(380, Math.min(680, container.clientWidth)));
    const height = 290;
    const [left, right, top, bottom] = [40, 14, 14, 38];
    const frames = data.times.length;
    const fine = gridPoints(data.lower, data.upper, 241);
    const exact = data.moments.map(([mean, variance]) => fine.map((point) => gaussian(point, mean, variance)));
    const peak = Math.max(...exact.flat(), ...data.grids.flatMap((grid) => grid.density.flat()));
    const yMax = Math.ceil(peak * 4) / 4;
    const x = (value) => left + ((width - left - right) * (value - data.lower)) / (data.upper - data.lower);
    const y = (value) => top + (height - top - bottom) * (1 - value / yMax);
    const path = (xs, ys) =>
      xs.map((value, index) => `${index ? "L" : "M"}${x(value).toFixed(1)},${y(ys[index]).toFixed(1)}`).join("");

    const figure = svg("svg", {
      viewBox: `0 0 ${width} ${height}`,
      role: "img",
      "aria-label": "Density of an Ornstein-Uhlenbeck process under implicit upwind steps, next to the exact Gaussian density",
      class: "mf-svg mf-fade",
    });
    svg("rect", { x: x(data.lower), y: top, width: x(0) - x(data.lower), height: height - top - bottom, class: "mf-backlog" }, figure);
    const backlog = svg("text", { x: x(data.lower) + 6, y: top + 12, class: "mf-axis-label" }, figure);
    backlog.textContent = "backlog, x < 0";
    for (let tick = 0; tick <= yMax + 1e-9; tick += 0.25) {
      svg("line", { x1: left, x2: width - right, y1: y(tick), y2: y(tick), class: "mf-grid" }, figure);
      const label = svg("text", { x: left - 6, y: y(tick), class: "mf-axis-label", "text-anchor": "end", dy: "0.35em" }, figure);
      label.textContent = format(tick);
    }
    for (let tick = Math.ceil(data.lower); tick <= data.upper; tick += 1) {
      const label = svg("text", { x: x(tick), y: height - bottom + 16, class: "mf-axis-label", "text-anchor": "middle" }, figure);
      label.textContent = String(tick);
    }
    const axis = svg("text", { x: (left + width - right) / 2, y: height - 4, class: "mf-axis-label", "text-anchor": "middle" }, figure);
    axis.textContent = "inventory x";
    const area = svg("path", { class: "mf-area" }, figure);
    const scheme = svg("path", { class: "mf-line mf-line--scheme" }, figure);
    const reference = svg("path", { class: "mf-line mf-line--exact" }, figure);
    const marker = svg("circle", { r: 4, class: "mf-marker", visibility: "hidden" }, figure);
    stage.replaceChildren(figure);

    let gridIndex = 0;
    let frame = 0;
    let clock = 0;
    let pointer = null;

    function paint() {
      const grid = data.grids[gridIndex];
      const points = gridPoints(data.lower, data.upper, grid.size);
      const line = path(points, grid.density[frame]);
      scheme.setAttribute("d", line);
      area.setAttribute("d", `${line}L${x(data.upper)},${y(0)}L${x(data.lower)},${y(0)}Z`);
      reference.setAttribute("d", path(fine, exact[frame]));
      facts.replaceChildren(
        ...[
          `t = ${data.times[frame].toFixed(2)}`,
          `h = ${format(grid.spacing, 3)}`,
          `largest error ${grid.error[frame].toFixed(3)}`,
          `mass drift ${grid.mass_drift.toExponential(0)}`,
          grid.minimum >= 0 ? "density ≥ 0" : `smallest density ${grid.minimum}`,
        ].map((text) => html("span", {}, null, text))
      );
      if (pointer !== null) inspect(pointer);
    }

    function inspect(event) {
      const box = figure.getBoundingClientRect();
      const drawn = ((event.clientX - box.left) / box.width) * width;
      const value = data.lower + ((drawn - left) / (width - left - right)) * (data.upper - data.lower);
      const grid = data.grids[gridIndex];
      const index = nearestIndex(data.lower, data.upper, grid.size, value);
      const point = gridPoints(data.lower, data.upper, grid.size)[index];
      const density = grid.density[frame][index];
      const [mean, variance] = data.moments[frame];
      marker.setAttribute("cx", x(point));
      marker.setAttribute("cy", y(density));
      marker.setAttribute("visibility", "visible");
      tip.show(
        [`x = ${format(point, 3)}`, `scheme ${format(density, 3)}`, `exact ${format(gaussian(point, mean, variance), 3)}`],
        event.clientX,
        event.clientY
      );
    }

    figure.addEventListener("pointermove", (event) => {
      pointer = { clientX: event.clientX, clientY: event.clientY };
      inspect(pointer);
    });
    figure.addEventListener("pointerleave", () => {
      pointer = null;
      marker.setAttribute("visibility", "hidden");
      tip.hide();
    });

    function choose(index) {
      gridIndex = index;
      press(choices, index);
      paint();
    }

    function tick(seconds) {
      clock += seconds;
      const hold = frame === frames - 1 ? 1.6 : frame === 0 ? 0.8 : 0.16;
      if (clock > hold) {
        clock = 0;
        frame = (frame + 1) % frames;
        paint();
      }
    }

    const state = animate(container, tick);
    playButton(bar, state);
    // With reduced motion the figure starts paused, so it shows the end state.
    if (!state.playing) frame = frames - 1;
    paint();
  }

  /* ------------------------------------------------------------------ */
  /* Quadrature: a threshold moved across a cell-constant density.       */
  /* ------------------------------------------------------------------ */

  function renderQuadrature(container, data) {
    const bar = html("div", { class: "mf-toolbar" }, container);
    html("span", { class: "mf-toolbar__label" }, bar, "Drag the threshold a");
    const legend = html("div", { class: "mf-legend" }, bar);
    html("span", { class: "mf-key mf-key--probability" }, legend, "P(X ≤ a)");
    html("span", { class: "mf-key mf-key--shortfall" }, legend, "E[(a − X)⁺]");
    html("span", { class: "mf-key mf-key--exact" }, legend, "Gaussian");
    const stage = html("div", { class: "mf-stage" }, container);
    const facts = html("div", { class: "mf-facts" }, container);

    const width = Math.round(Math.max(380, Math.min(680, container.clientWidth)));
    const [left, right] = [44, 44];
    const top = { from: 12, to: 160 };
    const bottom = { from: 196, to: 330 };
    const height = 364;
    const half = data.spacing / 2;
    const span = data.thresholds;
    const xMin = span.lower;
    const xMax = span.upper;
    const x = (value) => left + ((width - left - right) * (value - xMin)) / (xMax - xMin);
    const fromX = (pixel) => xMin + ((pixel - left) / (width - left - right)) * (xMax - xMin);
    const centres = gridPoints(data.lower, data.upper, data.size);
    const variance = data.deviation ** 2;
    const fine = gridPoints(xMin, xMax, 241);
    const pdf = fine.map((point) => gaussian(point, data.mean, variance));
    const densityMax = Math.ceil(Math.max(...data.density, ...pdf) * 10) / 10;
    const yDensity = (value) => top.to - ((top.to - top.from) * value) / densityMax;
    const shortfallMax = Math.ceil(Math.max(...data.shortfall, ...data.gaussian_shortfall));
    const yProbability = (value) => bottom.to - (bottom.to - bottom.from) * value;
    const yShortfall = (value) => bottom.to - ((bottom.to - bottom.from) * value) / shortfallMax;
    const thresholds = gridPoints(span.lower, span.upper, span.size);
    const line = (ys, scale) => thresholds.map((value, index) => `${index ? "L" : "M"}${x(value).toFixed(1)},${scale(ys[index]).toFixed(1)}`).join("");

    const figure = svg("svg", {
      viewBox: `0 0 ${width} ${height}`,
      role: "img",
      "aria-label": "Cell-constant density with a movable threshold, and its lower partial moments of order 0 and 1 against the threshold",
      class: "mf-svg mf-fade mf-draggable",
    });
    for (const [from, to] of [[top.from, top.to], [bottom.from, bottom.to]]) {
      svg("line", { x1: left, x2: width - right, y1: to, y2: to, class: "mf-grid" }, figure);
      svg("line", { x1: left, x2: width - right, y1: from, y2: from, class: "mf-grid" }, figure);
    }
    for (let tick = Math.ceil(xMin); tick <= xMax; tick += 1) {
      for (const y of [top.to + 14, bottom.to + 14]) {
        const label = svg("text", { x: x(tick), y, class: "mf-axis-label", "text-anchor": "middle" }, figure);
        label.textContent = String(tick);
      }
    }
    for (const [value, text] of [[0, "0"], [0.5, "0.5"], [1, "1"]]) {
      const label = svg("text", { x: left - 6, y: yProbability(value), class: "mf-axis-label mf-axis-label--probability", "text-anchor": "end", dy: "0.35em" }, figure);
      label.textContent = text;
    }
    for (const value of [0, shortfallMax / 2, shortfallMax]) {
      const label = svg("text", { x: width - right + 6, y: yShortfall(value), class: "mf-axis-label mf-axis-label--shortfall", dy: "0.35em" }, figure);
      label.textContent = format(value, 1);
    }
    const densityLabel = svg("text", { x: left - 6, y: top.from + 8, class: "mf-axis-label", "text-anchor": "end" }, figure);
    densityLabel.textContent = "m";

    const cells = centres.map((centre, index) => {
      const height = top.to - yDensity(data.density[index]);
      svg("rect", { x: x(centre - half) + 0.5, y: yDensity(data.density[index]), width: x(centre + half) - x(centre - half) - 1, height, class: "mf-cell-bar" }, figure);
      return svg("rect", { x: x(centre - half) + 0.5, y: yDensity(data.density[index]), width: 0, height, class: "mf-cell-bar mf-cell-bar--below" }, figure);
    });
    svg("path", { d: fine.map((point, index) => `${index ? "L" : "M"}${x(point).toFixed(1)},${yDensity(pdf[index]).toFixed(1)}`).join(""), class: "mf-line mf-line--exact" }, figure);

    svg("path", { d: line(data.gaussian_probability, yProbability), class: "mf-line mf-line--exact" }, figure);
    svg("path", { d: line(data.gaussian_shortfall, yShortfall), class: "mf-line mf-line--exact" }, figure);
    svg("path", { d: line(data.probability, yProbability), class: "mf-line mf-line--probability" }, figure);
    svg("path", { d: line(data.shortfall, yShortfall), class: "mf-line mf-line--shortfall" }, figure);
    const markerProbability = svg("circle", { r: 4, class: "mf-marker mf-marker--probability" }, figure);
    const markerShortfall = svg("circle", { r: 4, class: "mf-marker mf-marker--shortfall" }, figure);

    const rule = svg("line", { y1: top.from - 4, y2: bottom.to, class: "mf-threshold" }, figure);
    const handle = svg("circle", { r: 7, cy: top.from + 2, class: "mf-threshold__handle", tabindex: "0", role: "slider", "aria-label": "Threshold a", "aria-valuemin": String(xMin), "aria-valuemax": String(xMax) }, figure);
    stage.replaceChildren(figure);

    let index = nearestIndex(span.lower, span.upper, span.size, 0);
    let direction = 1;
    let clock = 0;

    function paint() {
      const a = thresholds[index];
      const pixel = x(a);
      rule.setAttribute("x1", pixel);
      rule.setAttribute("x2", pixel);
      handle.setAttribute("cx", pixel);
      handle.setAttribute("aria-valuenow", a.toFixed(2));
      cells.forEach((cell, cellIndex) => {
        const covered = coveredWidth(a, centres[cellIndex], data.spacing);
        cell.setAttribute("width", Math.max(0, x(centres[cellIndex] - half + covered) - x(centres[cellIndex] - half) - 1));
      });
      markerProbability.setAttribute("cx", pixel);
      markerProbability.setAttribute("cy", yProbability(data.probability[index]));
      markerShortfall.setAttribute("cx", pixel);
      markerShortfall.setAttribute("cy", yShortfall(data.shortfall[index]));
      facts.replaceChildren(
        ...[
          `a = ${a.toFixed(2)}`,
          `P(X ≤ a) = ${data.probability[index].toFixed(4)} (Gaussian ${data.gaussian_probability[index].toFixed(4)})`,
          `E[(a − X)⁺] = ${data.shortfall[index].toFixed(4)} (Gaussian ${data.gaussian_shortfall[index].toFixed(4)})`,
        ].map((text) => html("span", {}, null, text))
      );
    }

    function moveTo(value) {
      index = nearestIndex(span.lower, span.upper, span.size, value);
      paint();
    }

    const state = animate(container, (seconds) => {
      clock += seconds;
      if (clock < 0.06) return;
      clock = 0;
      if (index + direction < 0 || index + direction >= span.size) direction = -direction;
      index += direction;
      paint();
    });
    const relabel = playButton(bar, state);

    function stop() {
      state.playing = false;
      relabel();
    }

    function fromPointer(event) {
      const box = figure.getBoundingClientRect();
      return fromX(((event.clientX - box.left) / box.width) * width);
    }

    let dragging = false;
    figure.addEventListener("pointerdown", (event) => {
      dragging = true;
      stop();
      figure.setPointerCapture(event.pointerId);
      moveTo(fromPointer(event));
    });
    figure.addEventListener("pointermove", (event) => {
      if (dragging) moveTo(fromPointer(event));
    });
    figure.addEventListener("pointerup", () => {
      dragging = false;
    });
    handle.addEventListener("keydown", (event) => {
      const step = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 }[event.key];
      if (!step) return;
      event.preventDefault();
      stop();
      index = Math.min(span.size - 1, Math.max(0, index + step));
      paint();
    });
    paint();
  }

  /* ------------------------------------------------------------------ */
  /* Benchmarks page: tiles, tables, scaling charts, allocator.          */
  /* ------------------------------------------------------------------ */

  function benchmarkRow(data, key) {
    return data.summary.find((row) => row.key === key);
  }

  function renderBenchmarkTiles(container, data) {
    container.classList.add("mf-figure--plain");
    const step = benchmarkRow(data, "implicit_step");
    const solve = benchmarkRow(data, "solve_tridiagonal");
    const thomas = benchmarkRow(data, "thomas");
    const syncs = data.summary.reduce((total, row) => total + row.host_syncs, 0);
    const shape = `${data.workload.systems} systems × ${data.workload.size} points`;
    const tiles = [
      ["Implicit upwind step", formatSeconds(step.median), `generator and solve, ${shape}, ${data.environment.device_name}`],
      ["Against looped Thomas", `${format(thomas.median / solve.median, 1)}×`, "faster than a Thomas solve that loops over the rows in Python"],
      ["Host syncs", String(syncs), "in every routine on this page"],
      ["Operations per step", String(step.operations), "tensor operations of one implicit step, fixed by the shapes"],
    ];
    const grid = html("div", { class: "stat-grid" }, container);
    for (const [label, value, note] of tiles) {
      const tile = html("div", { class: "stat" }, grid);
      html("span", { class: "stat__label" }, tile, label);
      html("span", { class: "stat__value" }, tile, value);
      html("span", { class: "stat__note" }, tile, note);
    }
  }

  function table(container, header, rows, label) {
    container.classList.add("mf-figure--plain");
    // The two wrappers the theme puts around a Markdown table, so a table
    // wider than the screen scrolls sideways and the page keeps its width.
    const scroll = html("div", { class: "md-typeset__scrollwrap" }, container);
    const wrapper = html("div", { class: "md-typeset__table" }, scroll);
    const element = html("table", { "aria-label": label }, wrapper);
    const head = html("tr", {}, html("thead", {}, element));
    header.forEach((cell) => html("th", {}, head, cell));
    const body = html("tbody", {}, element);
    rows.forEach((row) => {
      const line = html("tr", {}, body);
      row.forEach((cell, index) => {
        const item = html("td", {}, line);
        // A Python name is shown as code, a description as plain text.
        if (index === 0 && /^[a-z_]+$/.test(cell)) html("code", {}, item, cell);
        else item.textContent = cell;
      });
    });
  }

  function renderBenchmarkSummary(container, data) {
    table(
      container,
      ["Routine", "Median", "Best", "Operations", "Host syncs"],
      data.summary.map((row) => [row.label, formatSeconds(row.median), formatSeconds(row.best), String(row.operations), String(row.host_syncs)]),
      "Time, operations and host syncs of every routine"
    );
  }

  function renderBenchmarkEnvironment(container, data) {
    const env = data.environment;
    table(
      container,
      ["Item", "Value"],
      [
        ["date", env.date],
        ["commit", env.commit || "unknown"],
        ["device", `${env.device} (${env.device_name})`],
        ["processor", env.processor],
        ["threads", String(env.threads)],
        ["system", env.system],
        ["python", env.python],
        ["torch", env.torch],
        ["meanflux", env.meanflux],
        ["dtype", env.dtype],
      ],
      "Machine and software of the measurements"
    );
  }

  function scalingChart(container, data, part) {
    const scaling = data[part];
    const perUnit = part === "systems" ? "system" : "grid point";
    const unitCount = (value) => (part === "systems" ? value : value * scaling.fixed);
    const bar = html("div", { class: "mf-toolbar" }, container);
    const selector = html("div", { class: "mf-segmented", role: "group", "aria-label": "Time shown" }, bar);
    let normalised = false;
    const modes = [
      button(selector, "per call", () => setMode(false), true),
      button(selector, `per ${perUnit}`, () => setMode(true), false),
    ];
    const legend = html("div", { class: "mf-legend mf-legend--toggles" }, bar);
    const visible = new Set(scaling.series.map((series) => series.key));
    const toggles = scaling.series.map((series, index) => {
      const toggle = button(legend, series.label, () => {
        if (visible.has(series.key)) visible.delete(series.key);
        else visible.add(series.key);
        toggle.setAttribute("aria-pressed", String(visible.has(series.key)));
        draw();
      }, true);
      toggle.classList.add("mf-button--series");
      toggle.style.setProperty("--mf-series", `var(--mf-series-${index % 8})`);
      return toggle;
    });
    const stage = html("div", { class: "mf-stage" }, container);
    const tip = tooltip(container);
    const width = Math.round(Math.max(380, Math.min(720, container.clientWidth)));
    const height = 300;
    const [left, right, top, bottom] = [58, 16, 14, 42];
    const xs = scaling.values;
    const x = logScale(Math.min(...xs), Math.max(...xs), left, width - right);

    function values(series) {
      return series.median.map((seconds, index) => (normalised ? seconds / unitCount(xs[index]) : seconds));
    }

    function draw() {
      const shown = scaling.series.filter((series) => visible.has(series.key));
      const all = (shown.length ? shown : scaling.series).flatMap(values);
      const [low, high] = [Math.min(...all), Math.max(...all)];
      const y = logScale(high * 1.4, low / 1.4, top, height - bottom);
      const figure = svg("svg", {
        viewBox: `0 0 ${width} ${height}`,
        role: "img",
        "aria-label": `Median time ${normalised ? `per ${perUnit}` : "per call"} against the ${part === "systems" ? "number of systems" : "grid size"}, logarithmic axes`,
        class: "mf-svg",
      });
      for (const tick of logTicks(low / 1.4, high * 1.4)) {
        svg("line", { x1: left, x2: width - right, y1: y(tick), y2: y(tick), class: "mf-grid" }, figure);
        const label = svg("text", { x: left - 6, y: y(tick), class: "mf-axis-label", "text-anchor": "end", dy: "0.35em" }, figure);
        label.textContent = formatSeconds(tick);
      }
      xs.forEach((value) => {
        const label = svg("text", { x: x(value), y: height - bottom + 16, class: "mf-axis-label", "text-anchor": "middle" }, figure);
        label.textContent = format(value, 0);
      });
      const axis = svg("text", { x: (left + width - right) / 2, y: height - 4, class: "mf-axis-label", "text-anchor": "middle" }, figure);
      axis.textContent = part === "systems" ? `systems of ${scaling.fixed} points` : `grid points, ${scaling.fixed} systems`;
      const guide = svg("line", { y1: top, y2: height - bottom, class: "mf-guide", visibility: "hidden" }, figure);
      scaling.series.forEach((series, index) => {
        if (!visible.has(series.key)) return;
        const ys = values(series);
        const colour = `var(--mf-series-${index % 8})`;
        svg("path", {
          d: xs.map((value, point) => `${point ? "L" : "M"}${x(value).toFixed(1)},${y(ys[point]).toFixed(1)}`).join(""),
          class: `mf-line mf-line--series${series.key === "thomas" ? " mf-line--reference" : ""}`,
          style: `stroke: ${colour}`,
        }, figure);
        xs.forEach((value, point) => svg("circle", { cx: x(value), cy: y(ys[point]), r: 3, style: `fill: ${colour}` }, figure));
      });
      figure.addEventListener("pointermove", (event) => {
        const box = figure.getBoundingClientRect();
        const drawn = ((event.clientX - box.left) / box.width) * width;
        let index = 0;
        xs.forEach((value, point) => {
          if (Math.abs(x(value) - drawn) < Math.abs(x(xs[index]) - drawn)) index = point;
        });
        guide.setAttribute("x1", x(xs[index]));
        guide.setAttribute("x2", x(xs[index]));
        guide.setAttribute("visibility", "visible");
        const lines = [part === "systems" ? `${format(xs[index], 0)} systems` : `${format(xs[index], 0)} points`];
        scaling.series.forEach((series) => {
          if (visible.has(series.key)) lines.push(`${series.label}: ${formatSeconds(values(series)[index])}`);
        });
        tip.show(lines, event.clientX, event.clientY);
      });
      figure.addEventListener("pointerleave", () => {
        guide.setAttribute("visibility", "hidden");
        tip.hide();
      });
      stage.replaceChildren(figure);
    }

    function setMode(value) {
      normalised = value;
      press(modes, value ? 1 : 0);
      draw();
    }

    toggles.forEach((toggle) => toggle.setAttribute("aria-pressed", "true"));
    draw();
  }

  function renderBenchmarkAllocator(container, data) {
    const result = data.allocator;
    if (!result) {
      container.classList.add("mf-figure--missing");
      container.textContent = `Measured on Linux only, since only glibc has these thresholds. This build ran on ${data.environment.system}.`;
      return;
    }
    const legend = html("div", { class: "mf-legend" }, html("div", { class: "mf-toolbar" }, container));
    html("span", { class: "mf-key mf-key--default" }, legend, "default allocator");
    html("span", { class: "mf-key mf-key--fixed" }, legend, "fixed thresholds");
    const layout = html("div", { class: "mf-split" }, container);
    const group = (row) => `${row.label}: ${row.shape.join(" × ")}`;
    const groups = [...new Set(result.rows.map(group))];
    // Fault counts compare across routines, so they share one scale. Times
    // differ by orders of magnitude, so each routine has its own.
    for (const [field, title, formatter, shared] of [
      ["faults", "minor page faults per solve", (value) => format(value, 0), true],
      ["milliseconds", "time per solve", (value) => formatSeconds(value / 1000), false],
    ]) {
      const largest = Math.max(...result.rows.map((row) => row[field]), 1e-12);
      const width = 340;
      const height = 230;
      const [left, right, top, bottom] = [16, 16, 42, 52];
      const chart = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": `${title} with the default allocator and with fixed thresholds`, class: "mf-svg" }, layout);
      const heading = svg("text", { x: width / 2, y: 14, class: "mf-axis-label", "text-anchor": "middle" }, chart);
      heading.textContent = title;
      const band = (width - left - right) / groups.length;
      groups.forEach((name, index) => {
        const rows = result.rows.filter((row) => group(row) === name);
        const most = shared ? largest : Math.max(...rows.map((row) => row[field]), 1e-12);
        // Two labels at nearly the same height that are too wide for the
        // distance between their bars would overlap, so the second one moves
        // up by a line. Widths are estimated at 6.5 px per character.
        let previous = null;
        rows.forEach((row, offset) => {
          const barHeight = ((height - top - bottom) * row[field]) / most;
          const barX = left + index * band + band * (0.18 + 0.33 * offset);
          svg("rect", { x: barX, y: height - bottom - barHeight, width: band * 0.3, height: barHeight, rx: 3, class: `mf-bar mf-bar--${row.setting}` }, chart);
          const text = formatter(row[field]);
          let labelY = height - bottom - barHeight - 4;
          const wide = previous && (6.5 * (text.length + previous.text.length)) / 2 + 2 > band * 0.33;
          if (wide && Math.abs(labelY - previous.y) < 12) labelY = Math.min(labelY, previous.y) - 12;
          previous = { text, y: labelY };
          const value = svg("text", { x: barX + band * 0.15, y: labelY, class: "mf-axis-label", "text-anchor": "middle" }, chart);
          value.textContent = text;
        });
        const shape = svg("text", { x: left + (index + 0.5) * band, y: height - bottom + 16, class: "mf-axis-label", "text-anchor": "middle" }, chart);
        shape.textContent = rows[0].shape.join(" × ");
        const routine = svg("text", { x: left + (index + 0.5) * band, y: height - bottom + 32, class: "mf-axis-label", "text-anchor": "middle" }, chart);
        routine.textContent = rows[0].label;
      });
    }
    const facts = html("div", { class: "mf-facts" }, container);
    const solves = [...new Map(result.rows.map((row) => [row.label, row.solves])).entries()];
    html("span", {}, facts, `median of ${result.processes} fresh processes per setting`);
    solves.forEach(([label, count]) => html("span", {}, facts, `${count} ${label} solves each`));
  }

  /* ------------------------------------------------------------------ */
  /* Hamiltonian: Engquist-Osher splitting and the drifts it gives.      */
  /* ------------------------------------------------------------------ */

  function renderHamiltonians(container, data) {
    const bar = html("div", { class: "mf-toolbar" }, container);
    html("span", { class: "mf-toolbar__label" }, bar, "Fill φ");
    const fillGroup = html("div", { class: "mf-segmented", role: "group", "aria-label": "Fill factor" }, bar);
    const fills = data.fills.map((fill, index) => button(fillGroup, String(fill), () => set(index, demand), index === 0));
    html("span", { class: "mf-toolbar__label" }, bar, "Demand D");
    const demandGroup = html("div", { class: "mf-segmented", role: "group", "aria-label": "Demand" }, bar);
    const demands = data.demands.map((value, index) => button(demandGroup, String(value), () => set(fill, index), index === 1));
    const legend = html("div", { class: "mf-legend mf-legend--wide" }, container);
    html("span", { class: "mf-key mf-key--scheme" }, legend, "H₀");
    html("span", { class: "mf-key mf-key--forward" }, legend, "from q₁ = D⁺u");
    html("span", { class: "mf-key mf-key--backward" }, legend, "from q₂ = D⁻u");
    html("span", { class: "mf-key mf-key--exact" }, legend, "split term by term");
    const stage = html("div", { class: "mf-stage" }, container);
    const facts = html("div", { class: "mf-facts" }, container);
    const tip = tooltip(container);
    const width = Math.round(Math.max(380, Math.min(680, container.clientWidth)));
    const [left, right] = [44, 14];
    const panels = { top: [14, 168], bottom: [204, 338] };
    const height = 372;
    const xs = data.momenta;
    const x = (value) => left + ((width - left - right) * (value - xs[0])) / (xs[xs.length - 1] - xs[0]);
    let fill = 0;
    let demand = 1;

    function scale([top, bottom], values) {
      const low = Math.min(0, ...values);
      const high = Math.max(...values, low + 1e-9);
      return (value) => bottom - ((bottom - top) * (value - low)) / (high - low);
    }

    function path(ys, y) {
      return xs.map((value, index) => `${index ? "L" : "M"}${x(value).toFixed(1)},${y(ys[index]).toFixed(1)}`).join("");
    }

    function draw() {
      const series = data.cases[`${fill}-${demand}`];
      const figure = svg("svg", {
        viewBox: `0 0 ${width} ${height}`,
        role: "img",
        "aria-label": "Momentum part of the Hamiltonian with its decreasing and increasing parts, and the upwind drifts against the momentum",
        class: "mf-svg",
      });
      const top = scale(panels.top, [...series.hamiltonian, ...series.decreasing, ...series.increasing]);
      const bottom = scale(panels.bottom, [...series.upward, ...series.downward, ...series.orders, data.demands[demand]]);
      for (const [panel, y, label] of [[panels.top, top, "H₀ and its parts"], [panels.bottom, bottom, "drift"]]) {
        svg("line", { x1: left, x2: width - right, y1: y(0), y2: y(0), class: "mf-grid" }, figure);
        const title = svg("text", { x: left, y: panel[0] - 2, class: "mf-axis-label" }, figure);
        title.textContent = label;
      }
      for (let tick = Math.ceil(xs[0]); tick <= xs[xs.length - 1]; tick += 1) {
        svg("line", { x1: x(tick), x2: x(tick), y1: panels.top[0], y2: panels.bottom[1], class: "mf-grid" }, figure);
        const label = svg("text", { x: x(tick), y: panels.bottom[1] + 16, class: "mf-axis-label", "text-anchor": "middle" }, figure);
        label.textContent = String(tick);
      }
      const axis = svg("text", { x: (left + width - right) / 2, y: height - 2, class: "mf-axis-label", "text-anchor": "middle" }, figure);
      axis.textContent = "momentum p = ∂ₓu";
      const lines = [
        [series.decreasing, top, "mf-line mf-line--forward", "decreasing part"],
        [series.increasing, top, "mf-line mf-line--backward", "increasing part"],
        [series.hamiltonian, top, "mf-line mf-line--scheme", "H₀"],
        [series.orders, bottom, "mf-line mf-line--exact", "order drift φq*"],
        [series.upward, bottom, "mf-line mf-line--forward", "upward drift"],
        [series.downward, bottom, "mf-line mf-line--backward", "downward drift"],
      ];
      for (const [ys, y, className] of lines) svg("path", { d: path(ys, y), class: className }, figure);
      svg("line", { x1: left, x2: width - right, y1: bottom(data.demands[demand]), y2: bottom(data.demands[demand]), class: "mf-line mf-line--exact" }, figure);
      const guide = svg("line", { y1: panels.top[0], y2: panels.bottom[1], class: "mf-guide", visibility: "hidden" }, figure);
      figure.addEventListener("pointermove", (event) => {
        const box = figure.getBoundingClientRect();
        const value = xs[0] + ((((event.clientX - box.left) / box.width) * width - left) / (width - left - right)) * (xs[xs.length - 1] - xs[0]);
        const index = nearestIndex(xs[0], xs[xs.length - 1], xs.length, value);
        guide.setAttribute("x1", x(xs[index]));
        guide.setAttribute("x2", x(xs[index]));
        guide.setAttribute("visibility", "visible");
        tip.show([`p = ${format(xs[index], 2)}`, ...lines.map(([ys, , , name]) => `${name}: ${format(ys[index], 3)}`)], event.clientX, event.clientY);
      });
      figure.addEventListener("pointerleave", () => {
        guide.setAttribute("visibility", "hidden");
        tip.hide();
      });
      stage.replaceChildren(figure);
      // Numerical diffusion grows with the sum of the two rates. Where the
      // netted drift is smallest, compare it with the sum of a split.
      const netted = series.upward.map((value, index) => value + series.downward[index]);
      const index = netted.indexOf(Math.min(...netted));
      const split = series.orders[index] + data.demands[demand];
      facts.replaceChildren(
        ...[
          `φ = ${data.fills[fill]}, D = ${data.demands[demand]}`,
          `rates at p = ${format(xs[index], 2)}: ${format(netted[index], 2)} netted, ${format(split, 2)} split`,
        ].map((text) => html("span", {}, null, text))
      );
    }

    function set(fillIndex, demandIndex) {
      fill = fillIndex;
      demand = demandIndex;
      press(fills, fill);
      press(demands, demand);
      draw();
    }

    set(0, 1);
  }

  /* ------------------------------------------------------------------ */
  /* Coupling: Gaussian equilibrium of the mean-target game.             */
  /* ------------------------------------------------------------------ */

  function renderCoupling(container, data) {
    const bar = html("div", { class: "mf-toolbar" }, container);
    html("span", { class: "mf-toolbar__label" }, bar, "Weight θ");
    const group = html("div", { class: "mf-segmented", role: "group", "aria-label": "Weight of the mean" }, bar);
    const choices = data.runs.map((run, index) => button(group, String(run.mean_weight), () => select(index), index === 2));
    const legend = html("div", { class: "mf-legend mf-legend--wide" }, container);
    html("span", { class: "mf-key mf-key--scheme" }, legend, "mean of the chosen θ");
    html("span", { class: "mf-key mf-key--exact" }, legend, "stationary mean");
    html("span", { class: "mf-key mf-key--band" }, legend, "± 2 standard deviations");
    const stage = html("div", { class: "mf-stage" }, container);
    const facts = html("div", { class: "mf-facts" }, container);
    const tip = tooltip(container);
    const width = Math.round(Math.max(380, Math.min(680, container.clientWidth)));
    const height = 300;
    const [left, right, top, bottom] = [40, 14, 14, 40];
    const ts = data.times;
    const values = data.runs.flatMap((run) => run.mean.flatMap((mean, index) => [mean - 2 * run.deviation[index], mean + 2 * run.deviation[index]]));
    const [low, high] = [Math.min(...values), Math.max(...values)];
    const x = (t) => left + ((width - left - right) * (t - ts[0])) / (ts[ts.length - 1] - ts[0]);
    const y = (value) => height - bottom - ((height - top - bottom) * (value - low)) / (high - low);
    const path = (ys) => ts.map((t, index) => `${index ? "L" : "M"}${x(t).toFixed(1)},${y(ys[index]).toFixed(1)}`).join("");
    let chosen = 2;

    function draw() {
      const run = data.runs[chosen];
      const figure = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": `Mean inventory of the equilibrium over time for weight ${run.mean_weight}, with a band of two standard deviations`, class: "mf-svg" });
      for (let tick = Math.ceil(low); tick <= high; tick += 1) {
        svg("line", { x1: left, x2: width - right, y1: y(tick), y2: y(tick), class: "mf-grid" }, figure);
        const label = svg("text", { x: left - 6, y: y(tick), class: "mf-axis-label", "text-anchor": "end", dy: "0.35em" }, figure);
        label.textContent = String(tick);
      }
      for (let tick = Math.ceil(ts[0]); tick <= ts[ts.length - 1]; tick += 1) {
        const label = svg("text", { x: x(tick), y: height - bottom + 16, class: "mf-axis-label", "text-anchor": "middle" }, figure);
        label.textContent = String(tick);
      }
      const axis = svg("text", { x: (left + width - right) / 2, y: height - 4, class: "mf-axis-label", "text-anchor": "middle" }, figure);
      axis.textContent = "time t";
      const upper = run.mean.map((mean, index) => mean + 2 * run.deviation[index]);
      const lower = run.mean.map((mean, index) => mean - 2 * run.deviation[index]);
      svg("path", { d: `${path(upper)}${[...ts].reverse().map((t, index) => `L${x(t).toFixed(1)},${y(lower[ts.length - 1 - index]).toFixed(1)}`).join("")}Z`, class: "mf-area" }, figure);
      data.runs.forEach((other, index) => {
        if (index !== chosen) svg("path", { d: path(other.mean), class: "mf-line", style: "opacity: 0.25" }, figure);
      });
      svg("line", { x1: left, x2: width - right, y1: y(run.stationary_mean), y2: y(run.stationary_mean), class: "mf-line mf-line--exact" }, figure);
      svg("path", { d: path(run.mean), class: "mf-line mf-line--scheme" }, figure);
      const guide = svg("line", { y1: top, y2: height - bottom, class: "mf-guide", visibility: "hidden" }, figure);
      figure.addEventListener("pointermove", (event) => {
        const box = figure.getBoundingClientRect();
        const t = ts[0] + ((((event.clientX - box.left) / box.width) * width - left) / (width - left - right)) * (ts[ts.length - 1] - ts[0]);
        const index = nearestIndex(ts[0], ts[ts.length - 1], ts.length, t);
        guide.setAttribute("x1", x(ts[index]));
        guide.setAttribute("x2", x(ts[index]));
        guide.setAttribute("visibility", "visible");
        tip.show([`t = ${format(ts[index], 2)}`, ...data.runs.map((item) => `θ = ${item.mean_weight}: mean ${format(item.mean[index], 3)}, sd ${format(item.deviation[index], 3)}`)], event.clientX, event.clientY);
      });
      figure.addEventListener("pointerleave", () => {
        guide.setAttribute("visibility", "hidden");
        tip.hide();
      });
      stage.replaceChildren(figure);
      facts.replaceChildren(
        ...[
          `θ = ${run.mean_weight}: stationary mean ${format(run.stationary_mean, 3)}`,
          run.monotone ? "κθ ≤ 0, monotone coupling" : "κθ > 0, firms herd to the mean",
        ].map((text) => html("span", {}, null, text))
      );
    }

    function select(index) {
      chosen = index;
      press(choices, chosen);
      draw();
    }

    select(2);
  }

  /** Stockout probability of run `index` minus that of the first run, in percentage points. */
  function stockoutChange(runs, index, frame) {
    return Math.round(1000 * (runs[index].stockout[frame] - runs[0].stockout[frame])) / 10;
  }

  function renderCouplingCongestion(container, data) {
    const study = data.congestion;
    const runs = study.runs;
    const frames = study.times.length;
    const bar = html("div", { class: "mf-toolbar" }, container);
    html("span", { class: "mf-toolbar__label" }, bar, "Congestion cost β");
    const group = html("div", { class: "mf-segmented", role: "group", "aria-label": "Congestion cost" }, bar);
    const choices = runs.map((run, index) => button(group, String(run.congestion_cost), () => select(index), index === runs.length - 1));
    const legend = html("div", { class: "mf-legend mf-legend--wide" }, container);
    runs.forEach((run, index) => {
      const key = html("span", { class: "mf-key mf-key--series" }, legend, `β = ${run.congestion_cost}`);
      key.style.setProperty("--mf-series", `var(--mf-series-${index})`);
    });
    const layout = html("div", { class: "mf-split" }, container);
    const facts = html("div", { class: "mf-facts" }, container);
    const tip = tooltip(container);
    const points = gridPoints(study.lower, study.upper, study.size);
    const [width, height] = [340, 250];
    const [left, right, top, bottom] = [40, 10, 26, 40];
    const peak = Math.max(...runs.flatMap((run) => run.density.flat()));
    const yMax = Math.ceil(peak * 4) / 4;
    const xDensity = (value) => left + ((width - left - right) * (value - study.lower)) / (study.upper - study.lower);
    const yDensity = (value) => height - bottom - ((height - top - bottom) * value) / yMax;
    const ts = study.times;
    const risk = Math.max(...runs.flatMap((run) => run.stockout));
    const riskTicks = linearTicks(risk);
    const riskMax = riskTicks[riskTicks.length - 1];
    const xTime = (t) => left + ((width - left - right) * (t - ts[0])) / (ts[frames - 1] - ts[0]);
    const yRisk = (value) => height - bottom - ((height - top - bottom) * value) / riskMax;

    function panel(title, axis) {
      const chart = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": title, class: "mf-svg" }, html("div", {}, layout));
      const heading = svg("text", { x: left, y: top - 12, class: "mf-axis-label" }, chart);
      heading.textContent = title;
      const label = svg("text", { x: (left + width - right) / 2, y: height - 4, class: "mf-axis-label", "text-anchor": "middle" }, chart);
      label.textContent = axis;
      return chart;
    }

    const densityChart = panel("density of the inventory at time t", "inventory x");
    svg("rect", { x: xDensity(study.lower), y: top, width: xDensity(0) - xDensity(study.lower), height: height - top - bottom, class: "mf-backlog" }, densityChart);
    for (let tick = 0; tick <= yMax + 1e-9; tick += 0.25) {
      svg("line", { x1: left, x2: width - right, y1: yDensity(tick), y2: yDensity(tick), class: "mf-grid" }, densityChart);
      const label = svg("text", { x: left - 6, y: yDensity(tick), class: "mf-axis-label", "text-anchor": "end", dy: "0.35em" }, densityChart);
      label.textContent = format(tick);
    }
    for (let tick = Math.ceil(study.lower); tick <= study.upper; tick += 2) {
      const label = svg("text", { x: xDensity(tick), y: height - bottom + 16, class: "mf-axis-label", "text-anchor": "middle" }, densityChart);
      label.textContent = String(tick);
    }
    const densityLines = runs.map((run, index) => svg("path", { class: "mf-line mf-line--series", style: `stroke: var(--mf-series-${index})` }, densityChart));

    const riskChart = panel("stockout probability π(t)", "time t");
    riskTicks.forEach((tick) => {
      svg("line", { x1: left, x2: width - right, y1: yRisk(tick), y2: yRisk(tick), class: "mf-grid" }, riskChart);
      const label = svg("text", { x: left - 6, y: yRisk(tick), class: "mf-axis-label", "text-anchor": "end", dy: "0.35em" }, riskChart);
      label.textContent = format(tick);
    });
    [0, 0.5, 1].map((share) => ts[0] + share * (ts[frames - 1] - ts[0])).forEach((t) => {
      const label = svg("text", { x: xTime(t), y: height - bottom + 16, class: "mf-axis-label", "text-anchor": "middle" }, riskChart);
      label.textContent = format(t, 2);
    });
    const riskLines = runs.map((run, index) =>
      svg("path", {
        d: ts.map((t, point) => `${point ? "L" : "M"}${xTime(t).toFixed(1)},${yRisk(run.stockout[point]).toFixed(1)}`).join(""),
        class: "mf-line mf-line--series",
        style: `stroke: var(--mf-series-${index})`,
      }, riskChart)
    );
    const cursor = svg("line", { y1: top, y2: height - bottom, class: "mf-guide" }, riskChart);
    const markers = runs.map((run, index) => svg("circle", { r: 3.5, style: `fill: var(--mf-series-${index})` }, riskChart));

    let chosen = runs.length - 1;
    let frame = 0;
    let clock = 0;

    function paint() {
      runs.forEach((run, index) => {
        const emphasis = index === chosen ? "1" : "0.3";
        densityLines[index].setAttribute("d", points.map((x, point) => `${point ? "L" : "M"}${xDensity(x).toFixed(1)},${yDensity(run.density[frame][point]).toFixed(1)}`).join(""));
        densityLines[index].style.opacity = emphasis;
        riskLines[index].style.opacity = emphasis;
        markers[index].setAttribute("cx", xTime(ts[frame]));
        markers[index].setAttribute("cy", yRisk(run.stockout[frame]));
      });
      cursor.setAttribute("x1", xTime(ts[frame]));
      cursor.setAttribute("x2", xTime(ts[frame]));
      const run = runs[chosen];
      facts.replaceChildren(
        ...[
          `t = ${format(ts[frame], 2)}`,
          `β = ${run.congestion_cost}: π(t) = ${format(run.stockout[frame], 3)}`,
          `${stockoutChange(runs, chosen, frame) >= 0 ? "+" : ""}${format(stockoutChange(runs, chosen, frame), 1)} points against β = ${runs[0].congestion_cost}`,
          `peak density ${format(Math.max(...run.density[frame]), 3)}`,
          `${run.iterations} iterations at ω = ${study.relaxation}`,
        ].map((text) => html("span", {}, null, text))
      );
    }

    riskChart.addEventListener("pointermove", (event) => {
      const box = riskChart.getBoundingClientRect();
      const t = ts[0] + ((((event.clientX - box.left) / box.width) * width - left) / (width - left - right)) * (ts[frames - 1] - ts[0]);
      frame = nearestIndex(ts[0], ts[frames - 1], frames, t);
      paint();
      tip.show([`t = ${format(ts[frame], 2)}`, ...runs.map((item) => `β = ${item.congestion_cost}: π = ${format(item.stockout[frame], 3)}`)], event.clientX, event.clientY);
    });
    riskChart.addEventListener("pointerleave", () => tip.hide());

    function select(index) {
      chosen = index;
      press(choices, index);
      paint();
    }

    function tick(seconds) {
      clock += seconds;
      const hold = frame === frames - 1 ? 1.6 : frame === 0 ? 0.8 : 0.2;
      if (clock > hold) {
        clock = 0;
        frame = (frame + 1) % frames;
        paint();
      }
    }

    const state = animate(container, tick);
    playButton(bar, state);
    if (!state.playing) frame = frames - 1;
    select(chosen);
  }

  /* ------------------------------------------------------------------ */
  /* Long horizon: the finite-horizon equilibrium settles near one       */
  /* stationary profile, and the cost grows at a fixed rate.             */
  /* ------------------------------------------------------------------ */

  /** Length of the longest time interval on which the distance stays at or below `level`. */
  function settledSpan(times, distance, level) {
    let best = 0;
    let start = null;
    distance.forEach((value, point) => {
      if (value <= level) {
        if (start === null) start = point;
        best = Math.max(best, times[point] - times[start]);
      } else {
        start = null;
      }
    });
    return Math.round(best * 1e6) / 1e6;
  }

  /** Smallest and largest grid point, widened to even integers, where some row reaches `share` of the peak. */
  function densityBand(points, rows, share) {
    const peak = Math.max(...rows.flat());
    const reached = points.filter((x, point) => rows.some((row) => row[point] >= share * peak));
    return [Math.floor(Math.min(...reached) / 2) * 2, Math.ceil(Math.max(...reached) / 2) * 2];
  }

  function renderErgodic(container, data) {
    const runs = data.runs;
    const reference = data.reference.density;
    const level = 0.01;
    const bar = html("div", { class: "mf-toolbar" }, container);
    html("span", { class: "mf-toolbar__label" }, bar, "Horizon T");
    const group = html("div", { class: "mf-segmented", role: "group", "aria-label": "Horizon" }, bar);
    const choices = runs.map((run, index) => button(group, String(run.horizon), () => select(index), index === runs.length - 1));
    const legend = html("div", { class: "mf-legend mf-legend--wide" }, container);
    html("span", { class: "mf-key mf-key--band" }, legend, "density m(t, x)");
    html("span", { class: "mf-key mf-key--exact" }, legend, "stationary density of ErgodicSolver");
    html("span", { class: "mf-key mf-key--gap" }, legend, "difference");
    const upperRow = html("div", { class: "mf-split" }, container);
    const lowerRow = html("div", { class: "mf-split" }, container);
    const facts = html("div", { class: "mf-facts" }, container);
    const tip = tooltip(container);
    const points = gridPoints(data.lower, data.upper, data.size);
    const [width, height] = [340, 250];
    const [left, right, top, bottom] = [40, 10, 26, 40];
    const plotWidth = width - left - right;
    const plotHeight = height - top - bottom;
    const longest = runs[runs.length - 1].horizon;
    const peak = Math.max(...reference, ...runs.flatMap((run) => run.density.flat()));
    const yMax = Math.ceil(peak * 4) / 4;
    const [bandLow, bandHigh] = densityBand(points, [reference, ...runs.flatMap((run) => run.density)], 0.005);
    const xInventory = (x) => left + (plotWidth * (x - data.lower)) / (data.upper - data.lower);
    const yInventory = (x) => height - bottom - (plotHeight * (x - bandLow)) / (bandHigh - bandLow);
    const yDensity = (value) => height - bottom - (plotHeight * value) / yMax;
    const xTime = (t) => left + (plotWidth * t) / longest;
    const floor = 1e-4;
    const distanceMax = 10 ** Math.ceil(Math.log10(Math.max(...runs.flatMap((run) => run.distance))));
    const distanceTicks = logTicks(floor, distanceMax);
    const distanceScale = logScale(floor, distanceMax, height - bottom, top);
    const yDistance = (value) => distanceScale(Math.max(value, floor));
    const constant = data.reference.ergodic_constant;
    const rates = [constant, ...runs.flatMap((run) => [run.cost_rate, run.cost_slope])].filter((value) => value !== null);
    const [rateLow, rateHigh] = [Math.floor(Math.min(...rates) * 20) / 20, Math.ceil(Math.max(...rates) * 20) / 20];
    const xHorizon = (index) => left + 24 + ((plotWidth - 48) * index) / (runs.length - 1);
    const yRate = (value) => height - bottom - (plotHeight * (value - rateLow)) / (rateHigh - rateLow);

    function panel(row, title, axis) {
      const chart = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": title, class: "mf-svg" }, html("div", {}, row));
      const heading = svg("text", { x: left, y: top - 12, class: "mf-axis-label" }, chart);
      heading.textContent = title;
      const label = svg("text", { x: left + plotWidth / 2, y: height - 4, class: "mf-axis-label", "text-anchor": "middle" }, chart);
      label.textContent = axis;
      return chart;
    }

    function yLabels(chart, ticks, scale, digits = 2) {
      ticks.forEach((tick) => {
        svg("line", { x1: left, x2: width - right, y1: scale(tick), y2: scale(tick), class: "mf-grid" }, chart);
        const label = svg("text", { x: left - 6, y: scale(tick), class: "mf-axis-label", "text-anchor": "end", dy: "0.35em" }, chart);
        label.textContent = format(tick, digits);
      });
    }

    function timeLabels(chart) {
      for (let t = 0; t <= longest; t += longest / 4) {
        const label = svg("text", { x: xTime(t), y: height - bottom + 16, class: "mf-axis-label", "text-anchor": "middle" }, chart);
        label.textContent = format(t);
      }
    }

    const heatChart = panel(upperRow, "density m(t, x) over the horizon", "time t");
    const heatLayer = svg("g", { "shape-rendering": "crispEdges" }, heatChart);
    for (let x = bandLow; x <= bandHigh; x += 2) {
      const label = svg("text", { x: left - 6, y: yInventory(x), class: "mf-axis-label", "text-anchor": "end", dy: "0.35em" }, heatChart);
      label.textContent = String(x);
    }
    const inventoryLabel = svg("text", { x: 10, y: top + plotHeight / 2, class: "mf-axis-label", "text-anchor": "middle", transform: `rotate(-90 10 ${top + plotHeight / 2})` }, heatChart);
    inventoryLabel.textContent = "inventory x";
    svg("line", { x1: left, x2: width - right, y1: yInventory(0), y2: yInventory(0), class: "mf-guide" }, heatChart);
    timeLabels(heatChart);
    const heatCursor = svg("line", { y1: top, y2: height - bottom, class: "mf-cursor" }, heatChart);

    const profileChart = panel(upperRow, "density at time t against the stationary density", "inventory x");
    svg("rect", { x: xInventory(data.lower), y: top, width: xInventory(0) - xInventory(data.lower), height: plotHeight, class: "mf-backlog" }, profileChart);
    const densityTicks = [];
    for (let tick = 0; tick <= yMax + 1e-9; tick += 0.25) densityTicks.push(tick);
    yLabels(profileChart, densityTicks, yDensity);
    for (let x = Math.ceil(data.lower / 2) * 2; x <= data.upper; x += 2) {
      const label = svg("text", { x: xInventory(x), y: height - bottom + 16, class: "mf-axis-label", "text-anchor": "middle" }, profileChart);
      label.textContent = String(x);
    }
    const gap = svg("path", { class: "mf-area mf-area--gap" }, profileChart);
    const curve = (values) => points.map((x, point) => `${xInventory(x).toFixed(1)},${yDensity(values[point]).toFixed(1)}`);
    svg("path", { d: `M${curve(reference).join("L")}`, class: "mf-line mf-line--exact" }, profileChart);
    const profile = svg("path", { class: "mf-line mf-line--scheme" }, profileChart);
    const clockLabel = svg("text", { x: width - right, y: top + 4, class: "mf-axis-label", "text-anchor": "end" }, profileChart);

    const distanceChart = panel(lowerRow, "L¹ distance to the stationary density", "time t");
    yLabels(distanceChart, distanceTicks, yDistance, 4);
    timeLabels(distanceChart);
    svg("line", { x1: left, x2: width - right, y1: yDistance(level), y2: yDistance(level), class: "mf-guide" }, distanceChart);
    const distanceLines = runs.map((run, index) =>
      svg("path", {
        d: run.times.map((t, point) => `${point ? "L" : "M"}${xTime(t).toFixed(1)},${yDistance(run.distance[point]).toFixed(1)}`).join(""),
        class: "mf-line mf-line--series",
        style: `stroke: var(--mf-series-${index})`,
      }, distanceChart)
    );
    const distanceMarker = svg("circle", { r: 4, class: "mf-marker" }, distanceChart);

    const rateChart = panel(lowerRow, "cost per unit time", "horizon T");
    const rateTicks = [];
    for (let tick = rateLow; tick <= rateHigh + 1e-9; tick += 0.05) rateTicks.push(Math.round(tick * 100) / 100);
    yLabels(rateChart, rateTicks, yRate);
    const rateColumn = svg("rect", { y: top, width: 30, height: plotHeight, class: "mf-column" }, rateChart);
    svg("line", { x1: left, x2: width - right, y1: yRate(constant), y2: yRate(constant), class: "mf-line mf-line--exact" }, rateChart);
    const constantLabel = svg("text", { x: width - right, y: yRate(constant) - 6, class: "mf-axis-label", "text-anchor": "end" }, rateChart);
    constantLabel.textContent = `ergodic constant λ = ${format(constant, 4)}`;
    runs.forEach((run, index) => {
      const label = svg("text", { x: xHorizon(index), y: height - bottom + 16, class: "mf-axis-label", "text-anchor": "middle" }, rateChart);
      label.textContent = String(run.horizon);
    });
    const series = [
      ["cost_slope", 1, "slope (J(T) − J(T/2)) / (T/2)"],
      ["cost_rate", 0, "average J(T) / T"],
    ];
    series.forEach(([key, colour, name], order) => {
      const present = runs.map((run, index) => [index, run[key]]).filter(([, value]) => value !== null);
      svg("path", {
        d: present.map(([index, value], point) => `${point ? "L" : "M"}${xHorizon(index).toFixed(1)},${yRate(value).toFixed(1)}`).join(""),
        class: "mf-line mf-line--series",
        style: `stroke: var(--mf-series-${colour})`,
      }, rateChart);
      present.forEach(([index, value]) => {
        const dot = svg("circle", { cx: xHorizon(index), cy: yRate(value), r: 4, style: `fill: var(--mf-series-${colour})`, class: "mf-dot" }, rateChart);
        dot.addEventListener("pointermove", (event) => tip.show([`T = ${runs[index].horizon}`, `${name} = ${format(value, 4)}`], event.clientX, event.clientY));
        dot.addEventListener("pointerleave", () => tip.hide());
      });
      const tag = svg("text", { x: left + 8, y: top + 12 + 16 * order, class: "mf-axis-label", style: `fill: var(--mf-series-${colour})` }, rateChart);
      tag.textContent = name;
    });

    let chosen = runs.length - 1;
    let frame = 0;
    let clock = 0;

    function drawHeat() {
      const run = runs[chosen];
      const spacing = (data.upper - data.lower) / (data.size - 1);
      const columns = run.times.map((t, step) => Math.round(left + (step * (xTime(run.horizon) - left)) / run.times.length));
      columns.push(Math.round(xTime(run.horizon)));
      heatLayer.replaceChildren();
      run.density.forEach((row, step) => {
        row.forEach((value, point) => {
          const x = points[point];
          if (value < 1e-3 * peak || x < bandLow || x > bandHigh) return;
          const [edgeLow, edgeHigh] = [Math.max(x - spacing / 2, bandLow), Math.min(x + spacing / 2, bandHigh)];
          const [y0, y1] = [Math.round(yInventory(edgeHigh)), Math.round(yInventory(edgeLow))];
          svg("rect", {
            x: columns[step],
            y: y0,
            width: columns[step + 1] - columns[step],
            height: y1 - y0,
            class: "mf-density-cell",
            "fill-opacity": Math.min(1, (value / peak) ** 0.7).toFixed(3),
          }, heatLayer);
        });
      });
    }

    function paint() {
      const run = runs[chosen];
      const t = run.times[frame];
      const values = run.density[frame];
      profile.setAttribute("d", `M${curve(values).join("L")}`);
      gap.setAttribute("d", `M${curve(values).join("L")}L${curve(reference).reverse().join("L")}Z`);
      clockLabel.textContent = `t = ${format(t)} of ${run.horizon}`;
      const cursorX = xTime(run.times.length > 1 ? t : 0);
      heatCursor.setAttribute("x1", cursorX);
      heatCursor.setAttribute("x2", cursorX);
      distanceMarker.setAttribute("cx", cursorX);
      distanceMarker.setAttribute("cy", yDistance(run.distance[frame]));
      distanceMarker.style.fill = `var(--mf-series-${chosen})`;
      distanceLines.forEach((line, index) => {
        line.style.opacity = index === chosen ? "1" : "0.3";
      });
      rateColumn.setAttribute("x", xHorizon(chosen) - 15);
      const slope = run.cost_slope === null ? "" : `, slope ${format(run.cost_slope, 4)}`;
      facts.replaceChildren(
        ...[
          `t = ${format(t)}`,
          `distance ${format(run.distance[frame], 3)}`,
          `within ${level} for ${format(settledSpan(run.times, run.distance, level), 1)} of ${run.horizon} time units`,
          `J(T) / T = ${format(run.cost_rate, 4)}${slope}, λ = ${format(constant, 4)}`,
          `${run.iterations} iterations at ω = ${data.relaxation}`,
        ].map((text) => html("span", {}, null, text))
      );
    }

    function timeAt(chart, event) {
      const box = chart.getBoundingClientRect();
      return ((((event.clientX - box.left) / box.width) * width - left) / plotWidth) * longest;
    }

    function scrub(chart, describe) {
      chart.addEventListener("pointermove", (event) => {
        const run = runs[chosen];
        const t = Math.min(Math.max(timeAt(chart, event), 0), run.horizon);
        frame = nearestIndex(0, run.horizon, run.times.length, t);
        paint();
        tip.show(describe(run, event), event.clientX, event.clientY);
      });
      chart.addEventListener("pointerleave", () => tip.hide());
    }

    scrub(heatChart, (run, event) => {
      const box = heatChart.getBoundingClientRect();
      const x = bandLow + ((height - bottom - ((event.clientY - box.top) / box.height) * height) / plotHeight) * (bandHigh - bandLow);
      const point = nearestIndex(data.lower, data.upper, data.size, x);
      return [`t = ${format(run.times[frame])}`, `x = ${format(points[point])}`, `m = ${format(run.density[frame][point], 3)}`];
    });
    scrub(distanceChart, (run) => [`T = ${run.horizon}, t = ${format(run.times[frame])}`, `distance ${format(run.distance[frame], 4)}`]);

    function select(index) {
      const t = runs[chosen].times[frame] / runs[chosen].horizon;
      chosen = index;
      frame = Math.round(t * (runs[index].times.length - 1));
      press(choices, index);
      drawHeat();
      paint();
    }

    function tick(seconds) {
      clock += seconds;
      const run = runs[chosen];
      const last = run.times.length - 1;
      const hold = frame === last ? 1.6 : frame === 0 ? 0.8 : 6 / last;
      if (clock > hold) {
        clock = 0;
        frame = (frame + 1) % (last + 1);
        paint();
      }
    }

    const state = animate(container, tick);
    playButton(bar, state);
    if (!state.playing) frame = Math.floor((runs[chosen].times.length - 1) / 2);
    select(chosen);
  }

  /* ------------------------------------------------------------------ */
  /* Time steps: Newton's method inside one implicit HJB step.           */
  /* ------------------------------------------------------------------ */

  /** Scientific notation with two significant digits, as 7.8e-13. */
  function formatResidual(value) {
    return Number(value).toExponential(1);
  }

  function renderTimeSteps(container, data) {
    const bar = html("div", { class: "mf-toolbar" }, container);
    html("span", { class: "mf-toolbar__label" }, bar, "Step Δt");
    const group = html("div", { class: "mf-segmented", role: "group", "aria-label": "Step size" }, bar);
    const choices = data.runs.map((run, index) => button(group, String(run.step_size), () => select(index), index === 1));
    const state = animate(container, advance);
    const relabel = playButton(bar, state);
    const legend = html("div", { class: "mf-legend mf-legend--wide" }, container);
    data.runs.forEach((item, index) => {
      const key = html("span", { class: "mf-key mf-key--series" }, legend, `Δt = ${item.step_size}`);
      key.style.setProperty("--mf-series", `var(--mf-series-${index})`);
    });
    html("span", { class: "mf-key mf-key--exact" }, legend, "uⁿ⁺¹");
    const layout = html("div", { class: "mf-split" }, container);
    const left = html("div", {}, layout);
    const right = html("div", {}, layout);
    const facts = html("div", { class: "mf-facts" }, container);
    const tip = tooltip(container);
    const count = data.runs[0].residual.length;
    const floor = data.epsilon;
    let run = 1;
    let iteration = 0;
    let clock = 0;

    function residualChart() {
      const [width, height] = [340, 250];
      const [l, r, t, b] = [52, 12, 14, 40];
      const all = data.runs.flatMap((item) => item.residual).map((value) => Math.max(value, floor));
      const y = logScale(Math.max(...all) * 3, Math.min(...all) / 3, t, height - b);
      const x = (k) => l + ((width - l - r) * k) / (count - 1);
      const chart = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "Residual of the implicit HJB equation against the Newton iteration, logarithmic axis, one line per step size", class: "mf-svg" });
      for (const tick of logTicks(Math.min(...all) / 3, Math.max(...all) * 3).filter((tick) => Math.round(Math.log10(tick)) % 3 === 0)) {
        svg("line", { x1: l, x2: width - r, y1: y(tick), y2: y(tick), class: "mf-grid" }, chart);
        const label = svg("text", { x: l - 6, y: y(tick), class: "mf-axis-label", "text-anchor": "end", dy: "0.35em" }, chart);
        label.textContent = `1e${Math.round(Math.log10(tick))}`;
      }
      for (let k = 0; k < count; k++) {
        const label = svg("text", { x: x(k), y: height - b + 16, class: "mf-axis-label", "text-anchor": "middle" }, chart);
        label.textContent = String(k);
      }
      svg("line", { x1: x(data.default_iterations), x2: x(data.default_iterations), y1: t, y2: height - b, class: "mf-line--exact" }, chart);
      const note = svg("text", { x: x(data.default_iterations) + 4, y: t + 10, class: "mf-axis-label" }, chart);
      note.textContent = "default";
      const axis = svg("text", { x: (l + width - r) / 2, y: height - 4, class: "mf-axis-label", "text-anchor": "middle" }, chart);
      axis.textContent = "Newton iteration k";
      data.runs.forEach((item, index) => {
        const colour = `var(--mf-series-${index})`;
        const opacity = index === run ? 1 : 0.3;
        const ys = item.residual.map((value) => y(Math.max(value, floor)));
        svg("path", { d: ys.map((value, k) => `${k ? "L" : "M"}${x(k).toFixed(1)},${value.toFixed(1)}`).join(""), class: "mf-line mf-line--series", style: `stroke: ${colour}; opacity: ${opacity}` }, chart);
        ys.forEach((value, k) => svg("circle", { cx: x(k), cy: value, r: k === iteration && index === run ? 5 : 2.6, style: `fill: ${colour}; opacity: ${opacity}` }, chart));
      });
      chart.addEventListener("pointermove", (event) => {
        const box = chart.getBoundingClientRect();
        const k = Math.max(0, Math.min(count - 1, Math.round((((event.clientX - box.left) / box.width) * width - l) / ((width - l - r) / (count - 1)))));
        tip.show([`k = ${k}`, ...data.runs.map((item) => `Δt = ${item.step_size}: ${formatResidual(item.residual[k])}`)], event.clientX, event.clientY);
      });
      chart.addEventListener("pointerleave", () => tip.hide());
      left.replaceChildren(chart);
    }

    function iterateChart() {
      const [width, height] = [340, 250];
      const [l, r, t, b] = [40, 12, 14, 40];
      const xs = data.points;
      const iterates = data.runs[run].iterates;
      const values = iterates.flat();
      const [low, high] = [Math.min(...values), Math.max(...values)];
      const x = (value) => l + ((width - l - r) * (value - xs[0])) / (xs[xs.length - 1] - xs[0]);
      const y = (value) => height - b - ((height - t - b) * (value - low)) / (high - low || 1);
      const path = (ys) => xs.map((value, index) => `${index ? "L" : "M"}${x(value).toFixed(1)},${y(ys[index]).toFixed(1)}`).join("");
      const chart = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": `Newton iterates of the value function at step size ${data.runs[run].step_size}`, class: "mf-svg" });
      for (let tick = Math.ceil(xs[0] / 5) * 5; tick <= xs[xs.length - 1]; tick += 5) {
        svg("line", { x1: x(tick), x2: x(tick), y1: t, y2: height - b, class: "mf-grid" }, chart);
        const label = svg("text", { x: x(tick), y: height - b + 16, class: "mf-axis-label", "text-anchor": "middle" }, chart);
        label.textContent = String(tick);
      }
      const axis = svg("text", { x: (l + width - r) / 2, y: height - 4, class: "mf-axis-label", "text-anchor": "middle" }, chart);
      axis.textContent = "inventory x";
      const title = svg("text", { x: l, y: t - 2, class: "mf-axis-label" }, chart);
      title.textContent = `iterates u_k up to k = ${iteration}`;
      svg("path", { d: path(iterates[0]), class: "mf-line mf-line--exact" }, chart);
      for (let k = 1; k <= iteration; k++) {
        const current = k === iteration;
        svg("path", { d: path(iterates[k]), class: current ? "mf-line mf-line--scheme" : "mf-line", style: current ? "" : `opacity: ${0.15 + 0.5 * (k / iteration)}` }, chart);
      }
      right.replaceChildren(chart);
    }

    function draw() {
      residualChart();
      iterateChart();
      const item = data.runs[run];
      const reached = item.residual.findIndex((value, k) => k > 0 && value <= 10 * item.residual[count - 1]);
      facts.replaceChildren(
        ...[
          `Δt = ${item.step_size}, k = ${iteration}: residual ${formatResidual(item.residual[iteration])}`,
          `rounding level after ${reached} iterations`,
          `mass change of the Fokker-Planck step: ${formatResidual(item.mass_drift)}`,
        ].map((text) => html("span", {}, null, text))
      );
    }

    function advance(seconds) {
      clock += seconds;
      if (clock < 0.9) return;
      clock = 0;
      iteration = (iteration + 1) % count;
      draw();
    }

    function select(index) {
      run = index;
      press(choices, run);
      draw();
    }

    relabel();
    select(1);
  }

  /* ------------------------------------------------------------------ */
  /* Solvers: damped fixed-point iteration on the mean-target game.      */
  /* ------------------------------------------------------------------ */

  /** Name of a column of the solver figure: its relaxation, or the rule that chooses it. */
  function relaxationLabel(column) {
    return column.acceleration === "aitken" ? "Aitken" : String(column.relaxation);
  }

  /** The relaxation of a column in words, for a tooltip or a caption line. */
  function relaxationPhrase(column) {
    return column.acceleration === "aitken" ? "ω by Aitken's rule" : `ω = ${column.relaxation}`;
  }

  /** Index of the relaxation that converged in the fewest iterations, or -1. */
  function fastestColumn(columns, row) {
    let best = -1;
    columns.forEach((column, index) => {
      if (column.converged[row] && (best < 0 || column.iterations[row] < columns[best].iterations[row])) best = index;
    });
    return best;
  }

  function renderSolvers(container, data) {
    const columns = data.columns;
    const bar = html("div", { class: "mf-toolbar" }, container);
    html("span", { class: "mf-toolbar__label" }, bar, "Weight θ");
    const group = html("div", { class: "mf-segmented", role: "group", "aria-label": "Weight of the mean" }, bar);
    const choices = data.mean_weights.map((weight, index) => button(group, String(weight), () => select(index), index === 0));
    const legend = html("div", { class: "mf-legend mf-legend--wide" }, container);
    html("span", { class: "mf-key mf-key--heat" }, legend, "fewer iterations");
    html("span", { class: "mf-key mf-key--scheme" }, legend, "solved mean");
    html("span", { class: "mf-key mf-key--exact" }, legend, "closed form");
    const layout = html("div", { class: "mf-split" }, container);
    const left = html("div", {}, layout);
    const right = html("div", {}, layout);
    const facts = html("div", { class: "mf-facts" }, container);
    const tip = tooltip(container);
    let chosen = 0;

    function heatTable() {
      const [width, height] = [340, 250];
      const [l, r, t, b] = [52, 8, 30, 40];
      const cellWidth = (width - l - r) / columns.length;
      const cellHeight = (height - t - b) / data.mean_weights.length;
      const chart = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "Number of fixed-point iterations for each weight of the mean and each relaxation, a cross where the solve did not converge", class: "mf-svg" });
      const title = svg("text", { x: l, y: t - 16, class: "mf-axis-label" }, chart);
      title.textContent = `iterations to residual ${formatResidual(data.tol)}`;
      columns.forEach((column, j) => {
        const label = svg("text", { x: l + (j + 0.5) * cellWidth, y: height - b + 16, class: "mf-axis-label", "text-anchor": "middle" }, chart);
        label.textContent = relaxationLabel(column);
      });
      const axis = svg("text", { x: (l + width - r) / 2, y: height - 4, class: "mf-axis-label", "text-anchor": "middle" }, chart);
      axis.textContent = "relaxation ω";
      data.mean_weights.forEach((weight, i) => {
        const y = t + i * cellHeight;
        const label = svg("text", { x: l - 8, y: y + cellHeight / 2, class: "mf-axis-label", "text-anchor": "end", dy: "0.35em" }, chart);
        label.textContent = `θ = ${weight}`;
        columns.forEach((column, j) => {
          const x = l + j * cellWidth;
          const converged = column.converged[i];
          const share = converged ? 0.1 + 0.5 * (1 - column.iterations[i] / data.max_iter) : 0;
          const cell = svg("rect", { x: x + 1.5, y: y + 1.5, width: cellWidth - 3, height: cellHeight - 3, rx: 4, class: i === chosen ? "mf-heat mf-heat--chosen" : "mf-heat", style: `fill-opacity: ${share.toFixed(2)}` }, chart);
          const text = svg("text", { x: x + cellWidth / 2, y: y + cellHeight / 2, class: "mf-heat__label", "text-anchor": "middle", dy: "0.35em" }, chart);
          text.textContent = converged ? String(column.iterations[i]) : "×";
          for (const element of [cell, text]) {
            element.addEventListener("click", () => select(i));
            element.addEventListener("pointermove", (event) =>
              tip.show([`θ = ${weight}, ${relaxationPhrase(column)}`, converged ? `converged in ${column.iterations[i]} iterations` : `not converged in ${data.max_iter}`, `residual ${formatResidual(column.residual[i])}`], event.clientX, event.clientY)
            );
            element.addEventListener("pointerleave", () => tip.hide());
          }
        });
      });
      left.replaceChildren(chart);
    }

    function meanChart() {
      const [width, height] = [340, 250];
      const [l, r, t, b] = [40, 12, 30, 40];
      const ts = data.times;
      const exact = data.exact_mean[chosen];
      // Every converged relaxation reaches the same fixed point, so one line shows it.
      const best = fastestColumn(columns, chosen);
      const solved = best < 0 ? null : columns[best].mean[chosen];
      const values = solved ? [...exact, ...solved] : exact;
      const [low, high] = [Math.min(...values), Math.max(...values)];
      const pad = 0.08 * (high - low || 1);
      const x = (time) => l + ((width - l - r) * (time - ts[0])) / (ts[ts.length - 1] - ts[0]);
      const y = (value) => height - b - ((height - t - b) * (value - low + pad)) / (high - low + 2 * pad);
      const path = (ys) => ts.map((time, index) => `${index ? "L" : "M"}${x(time).toFixed(1)},${y(ys[index]).toFixed(1)}`).join("");
      const chart = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": `Mean inventory of the solved equilibrium and of the closed form for weight ${data.mean_weights[chosen]}`, class: "mf-svg" });
      const title = svg("text", { x: l, y: t - 16, class: "mf-axis-label" }, chart);
      title.textContent = `mean inventory, θ = ${data.mean_weights[chosen]}`;
      const step = high - low > 1.5 ? 0.5 : high - low > 0.6 ? 0.2 : 0.1;
      for (let tick = Math.ceil((low - pad) / step) * step; tick <= high + pad; tick += step) {
        svg("line", { x1: l, x2: width - r, y1: y(tick), y2: y(tick), class: "mf-grid" }, chart);
        const label = svg("text", { x: l - 6, y: y(tick), class: "mf-axis-label", "text-anchor": "end", dy: "0.35em" }, chart);
        label.textContent = format(Math.abs(tick) < 1e-9 ? 0 : tick, 1);
      }
      for (let tick = Math.ceil(ts[0] / 0.5) * 0.5; tick <= ts[ts.length - 1] + 1e-9; tick += 0.5) {
        const label = svg("text", { x: x(tick), y: height - b + 16, class: "mf-axis-label", "text-anchor": "middle" }, chart);
        label.textContent = String(tick);
      }
      const axis = svg("text", { x: (l + width - r) / 2, y: height - 4, class: "mf-axis-label", "text-anchor": "middle" }, chart);
      axis.textContent = "time t";
      svg("path", { d: path(exact), class: "mf-line mf-line--exact" }, chart);
      if (solved) svg("path", { d: path(solved), class: "mf-line mf-line--scheme" }, chart);
      chart.addEventListener("pointermove", (event) => {
        const box = chart.getBoundingClientRect();
        const time = ts[0] + ((((event.clientX - box.left) / box.width) * width - l) / (width - l - r)) * (ts[ts.length - 1] - ts[0]);
        const k = nearestIndex(ts[0], ts[ts.length - 1], ts.length, time);
        tip.show([`t = ${format(ts[k], 2)}`, `closed form ${format(exact[k], 3)}`, solved ? `solved ${format(solved[k], 3)}` : "not converged"], event.clientX, event.clientY);
      });
      chart.addEventListener("pointerleave", () => tip.hide());
      right.replaceChildren(chart);
    }

    function draw() {
      heatTable();
      meanChart();
      const best = fastestColumn(columns, chosen);
      const exact = data.exact_mean[chosen];
      const lines = [`θ = ${data.mean_weights[chosen]}`];
      if (best < 0) lines.push(`no relaxation converged in ${data.max_iter} iterations`);
      else {
        const gap = Math.max(...columns[best].mean[chosen].map((value, k) => Math.abs(value - exact[k])));
        lines.push(`fastest: ${relaxationPhrase(columns[best])} in ${columns[best].iterations[chosen]} iterations`, `largest gap to the closed form ${format(gap, 3)}`);
      }
      facts.replaceChildren(...lines.map((text) => html("span", {}, null, text)));
    }

    function select(index) {
      chosen = index;
      press(choices, chosen);
      draw();
    }

    select(0);
  }

  /* ------------------------------------------------------------------ */
  /* Solver launches: tensor operations of one iteration, by part.      */
  /* ------------------------------------------------------------------ */

  /** Share of each part in percent, rounded to one decimal. */
  function shares(parts) {
    const total = parts.reduce((sum, part) => sum + part.operations, 0);
    return parts.map((part) => Math.round((1000 * part.operations) / total) / 10);
  }

  function renderSolverLaunches(container, data) {
    const launches = data.launches;
    const parts = launches.parts;
    const percent = shares(parts);
    const tip = tooltip(container);
    const width = Math.round(Math.max(300, Math.min(680, container.clientWidth)));
    const height = 70;
    const [left, right, top] = [4, 4, 14];
    const total = launches.per_iteration;
    const chart = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": `Tensor operations of one solver iteration, ${total} in total, split by part`, class: "mf-svg" }, container);
    const title = svg("text", { x: left, y: top - 4, class: "mf-axis-label" }, chart);
    title.textContent = `${total} tensor operations per iteration`;
    let x = left;
    parts.forEach((part, index) => {
      const span = ((width - left - right) * part.operations) / total;
      const segment = svg("rect", { x, y: top + 4, width: Math.max(span - 1.5, 0.5), height: 34, rx: 3, class: "mf-launch", style: `fill: var(--mf-series-${index})` }, chart);
      if (span > 44) {
        const label = svg("text", { x: x + span / 2, y: top + 25, class: "mf-launch__label", "text-anchor": "middle" }, chart);
        label.textContent = `${percent[index]}%`;
      }
      segment.addEventListener("pointermove", (event) => tip.show([part.label, `${part.operations} operations`, `${percent[index]}% of an iteration`], event.clientX, event.clientY));
      segment.addEventListener("pointerleave", () => tip.hide());
      x += span;
    });
    const legend = html("div", { class: "mf-legend mf-legend--wide" }, container);
    parts.forEach((part, index) => {
      const key = html("span", { class: "mf-key mf-key--series" }, legend, `${part.label} (${part.operations})`);
      key.style.setProperty("--mf-series", `var(--mf-series-${index})`);
    });
    const facts = html("div", { class: "mf-facts" }, container);
    [
      `${launches.scenarios} scenarios, ${launches.size} points, ${launches.steps} steps`,
      `${launches.newton_iterations} Newton iterations per HJB step`,
      "a CUDA graph replays them all with one launch",
    ].forEach((text) => html("span", {}, facts, text));
  }

  /** First budget of iterations at which a residual is below `level`, or null. */
  function firstBelow(iterations, residuals, level) {
    const index = residuals.findIndex((value) => value < level);
    return index < 0 ? null : iterations[index];
  }

  /** Name of a series of the residual figure: Newton's method, or the fixed point with its relaxation. */
  function solverLabel(series) {
    return series.solver === "NewtonSolver" ? "Newton" : `fixed point, ${relaxationPhrase(series)}`;
  }

  function renderSolverResiduals(container, data) {
    const study = data.residuals;
    const all = study.series;
    const bar = html("div", { class: "mf-toolbar" }, container);
    html("span", { class: "mf-toolbar__label" }, bar, "Congestion cost β");
    const costGroup = html("div", { class: "mf-segmented", role: "group", "aria-label": "Congestion cost" }, bar);
    const costChoices = study.congestion_costs.map((cost, index) =>
      button(costGroup, String(cost), () => select(index, measure), index === 0),
    );
    html("span", { class: "mf-toolbar__label" }, bar, "Against");
    const axisGroup = html("div", { class: "mf-segmented", role: "group", "aria-label": "Horizontal axis" }, bar);
    const axisChoices = ["iterations", "tensor operations"].map((label, index) =>
      button(axisGroup, label, () => select(chosen, index), index === 0),
    );
    const legend = html("div", { class: "mf-legend mf-legend--toggles" }, container);
    const visible = new Set(all.map((_, index) => index));
    all.forEach((series, index) => {
      const toggle = button(legend, solverLabel(series), () => {
        if (visible.has(index)) visible.delete(index);
        else visible.add(index);
        toggle.setAttribute("aria-pressed", String(visible.has(index)));
        draw();
      }, true);
      toggle.classList.add("mf-button--series");
      toggle.style.setProperty("--mf-series", `var(--mf-series-${index})`);
    });
    html(
      "span",
      { class: "mf-key mf-key--exact" },
      html("div", { class: "mf-legend" }, container),
      `residual ${study.level.toExponential(0)}`,
    );
    const stage = html("div", { class: "mf-stage" }, container);
    const facts = html("div", { class: "mf-facts" }, container);
    const tip = tooltip(container);
    const width = Math.round(Math.max(380, Math.min(680, container.clientWidth)));
    const height = 300;
    const [left, right, top, bottom] = [52, 16, 14, 42];
    const values = all.flatMap((series) => series.residual.flat());
    const [low, high] = [Math.min(...values) / 4, Math.max(...values) * 4];
    const y = logScale(high, low, top, height - bottom);
    const thousands = (value) => (value >= 1e4 ? `${format(value / 1e3, 0)}k` : format(value, 0));
    let [chosen, measure] = [0, 0];

    /** Work of a series after `count` iterations, in the unit of the chosen axis. */
    const work = (series, count) => (measure ? count * series.operations : count);

    function draw() {
      const reach = Math.max(...all.map((series) => work(series, series.iterations[series.iterations.length - 1])));
      const ticks = linearTicks(reach, 5).filter((tick) => tick <= reach);
      const x = (value) => left + ((width - left - right - 8) * value) / reach;
      const figure = svg("svg", {
        viewBox: `0 0 ${width} ${height}`,
        role: "img",
        "aria-label": `Residual of the discrete system against the ${measure ? "tensor operations" : "iterations"} of every solver, logarithmic axis`,
        class: "mf-svg",
      });
      for (const tick of logTicks(low, high).filter((value) => Math.round(Math.log10(value)) % 2 === 0)) {
        svg("line", { x1: left, x2: width - right, y1: y(tick), y2: y(tick), class: "mf-grid" }, figure);
        const label = svg("text", { x: left - 6, y: y(tick), class: "mf-axis-label", "text-anchor": "end", dy: "0.35em" }, figure);
        label.textContent = `1e${Math.round(Math.log10(tick))}`;
      }
      ticks.forEach((tick) => {
        const label = svg("text", { x: x(tick), y: height - bottom + 16, class: "mf-axis-label", "text-anchor": "middle" }, figure);
        label.textContent = thousands(tick);
      });
      const axisLabel = svg("text", { x: (left + width - right) / 2, y: height - 4, class: "mf-axis-label", "text-anchor": "middle" }, figure);
      axisLabel.textContent = measure ? "tensor operations" : "iterations";
      svg("line", { x1: left, x2: width - right, y1: y(study.level), y2: y(study.level), class: "mf-line mf-line--exact" }, figure);
      all.forEach((series, index) => {
        if (!visible.has(index)) return;
        const colour = `var(--mf-series-${index})`;
        const points = series.iterations.map((count, point) => [x(work(series, count)), y(series.residual[point][chosen])]);
        svg("path", {
          d: points.map(([px, py], point) => `${point ? "L" : "M"}${px.toFixed(1)},${py.toFixed(1)}`).join(""),
          class: "mf-line mf-line--series",
          style: `stroke: ${colour}`,
        }, figure);
        points.forEach(([px, py]) => svg("circle", { cx: px, cy: py, r: 2.5, style: `fill: ${colour}` }, figure));
      });
      const marker = svg("line", { y1: top, y2: height - bottom, class: "mf-guide", visibility: "hidden" }, figure);
      figure.addEventListener("pointermove", (event) => {
        const box = figure.getBoundingClientRect();
        const drawn = Math.max(left, Math.min(width - right, ((event.clientX - box.left) / box.width) * width));
        marker.setAttribute("x1", drawn);
        marker.setAttribute("x2", drawn);
        marker.setAttribute("visibility", "visible");
        const lines = [`β = ${study.congestion_costs[chosen]}`];
        all.forEach((series, index) => {
          if (!visible.has(index)) return;
          let point = 0;
          series.iterations.forEach((count, candidate) => {
            if (Math.abs(x(work(series, count)) - drawn) < Math.abs(x(work(series, series.iterations[point])) - drawn)) point = candidate;
          });
          const count = series.iterations[point];
          const after = measure ? `${thousands(count * series.operations)} operations` : `${count} iterations`;
          lines.push(`${solverLabel(series)}: ${formatResidual(series.residual[point][chosen])} after ${after}`);
        });
        tip.show(lines, event.clientX, event.clientY);
      });
      figure.addEventListener("pointerleave", () => {
        marker.setAttribute("visibility", "hidden");
        tip.hide();
      });
      stage.replaceChildren(figure);
    }

    function select(cost, axis) {
      [chosen, measure] = [cost, axis];
      press(costChoices, chosen);
      press(axisChoices, measure);
      facts.replaceChildren();
      all.forEach((series) => {
        const count = firstBelow(series.iterations, series.residual.map((row) => row[chosen]), study.level);
        const reached = count === null
          ? `not within ${series.iterations[series.iterations.length - 1]} iterations`
          : `${count} iterations, ${thousands(count * series.operations)} operations`;
        html("span", {}, facts, `${series.solver === "NewtonSolver" ? "Newton" : relaxationPhrase(series)}: ${reached}`);
      });
      html("span", {}, facts, `${study.size} points, ${study.steps} steps, T = ${study.horizon}`);
      draw();
    }

    select(0, 0);
  }

  /** Peak memory in percent of one chunk, and operations as a multiple of it. */
  function chunkTradeOff(rows, index) {
    const [whole, row] = [rows[0], rows[index]];
    return {
      memory: Math.round((1000 * row.peak) / whole.peak) / 10,
      operations: Math.round((10 * row.operations) / whole.operations) / 10,
    };
  }

  function renderSolverChunks(container, data) {
    const chunks = data.chunks;
    const rows = chunks.rows;
    const outputs = 3 * chunks.scenarios;
    const bar = html("div", { class: "mf-toolbar" }, container);
    html("span", { class: "mf-toolbar__label" }, bar, "Chunk size");
    const group = html("div", { class: "mf-segmented", role: "group", "aria-label": "Chunk size" }, bar);
    const choices = rows.map((row, index) => button(group, String(row.chunk_size), () => select(index), index === 0));
    const legend = html("div", { class: "mf-legend mf-legend--wide" }, container);
    html("span", { class: "mf-key mf-key--exact" }, legend, `outputs of all ${chunks.scenarios} scenarios`);
    const layout = html("div", { class: "mf-split" }, container);
    const facts = html("div", { class: "mf-facts" }, container);
    const tip = tooltip(container);
    const megabytes = (row) => (row.peak * chunks.trajectory_bytes) / 1e6;
    const describe = (row) => [
      `chunk size ${row.chunk_size}, ${row.chunks} ${row.chunks === 1 ? "chunk" : "chunks"}`,
      `peak ${format(row.peak, 1)} trajectories (${format(megabytes(row), 1)} MB)`,
      `${format(row.operations, 0)} tensor operations`,
    ];
    const panels = [
      { key: "peak", title: "peak memory, trajectories of one scenario", floor: outputs },
      { key: "operations", title: "tensor operations per solve", floor: null },
    ];
    const bars = panels.map((panel, series) => {
      const [width, height] = [340, 240];
      const [left, right, top, bottom] = [52, 8, 26, 40];
      const ticks = linearTicks(Math.max(...rows.map((row) => row[panel.key])));
      const high = ticks[ticks.length - 1];
      const y = (value) => height - bottom - ((height - top - bottom) * value) / high;
      const band = (width - left - right) / rows.length;
      const chart = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": `${panel.title} against the chunk size`, class: "mf-svg" }, html("div", {}, layout));
      const title = svg("text", { x: left, y: top - 12, class: "mf-axis-label" }, chart);
      title.textContent = panel.title;
      ticks.forEach((value) => {
        svg("line", { x1: left, x2: width - right, y1: y(value), y2: y(value), class: "mf-grid" }, chart);
        const label = svg("text", { x: left - 6, y: y(value), class: "mf-axis-label", "text-anchor": "end", dy: "0.35em" }, chart);
        label.textContent = value >= 1e4 ? `${format(value / 1e3, 0)}k` : format(value, 0);
      });
      const axis = svg("text", { x: (left + width - right) / 2, y: height - 4, class: "mf-axis-label", "text-anchor": "middle" }, chart);
      axis.textContent = "chunk size";
      const drawn = rows.map((row, index) => {
        const x = left + index * band + band * 0.18;
        const rect = svg("rect", { x, y: y(row[panel.key]), width: band * 0.64, height: y(0) - y(row[panel.key]), rx: 3, class: "mf-bar", style: `fill: var(--mf-series-${series})` }, chart);
        const label = svg("text", { x: x + band * 0.32, y: height - bottom + 16, class: "mf-axis-label", "text-anchor": "middle" }, chart);
        label.textContent = String(row.chunk_size);
        rect.addEventListener("pointermove", (event) => tip.show(describe(row), event.clientX, event.clientY));
        rect.addEventListener("pointerleave", () => tip.hide());
        rect.addEventListener("click", () => select(index));
        return rect;
      });
      if (panel.floor !== null) {
        svg("line", { x1: left, x2: width - right, y1: y(panel.floor), y2: y(panel.floor), class: "mf-line mf-line--exact" }, chart);
      }
      return drawn;
    });

    function select(index) {
      press(choices, index);
      bars.forEach((drawn) => drawn.forEach((rect, point) => rect.classList.toggle("mf-bar--active", point === index)));
      const change = chunkTradeOff(rows, index);
      const row = rows[index];
      facts.replaceChildren();
      [
        `${row.chunks} ${row.chunks === 1 ? "chunk" : "chunks"} of ${row.chunk_size} scenarios`,
        `peak ${format(change.memory, 1)}% of one chunk`,
        `operations ×${format(change.operations, 1)}`,
        `${chunks.scenarios} scenarios, ${chunks.size} points, ${chunks.steps} steps`,
      ].forEach((text) => html("span", {}, facts, text));
    }

    select(0);
  }

  const ORDINALS = ["zeroth", "first", "second", "third"];

  /** Smallest and largest observed order between the two finest grids. */
  function finestOrders(orders) {
    const last = Object.values(orders).map((values) => values[values.length - 1]);
    return [Math.min(...last), Math.max(...last)];
  }

  /**
   * Largest errors against a closed form on grids that halve the spacing,
   * on logarithmic axes, with a guide of slope `order` (one by default).
   * `quantities` lists the keys of `row.errors` with their labels,
   * `describe(row)` heads the tooltip and `facts` follow the observed
   * orders under the chart.
   */
  function convergenceChart(container, study, { quantities, axis, describe, facts, order = 1 }) {
    const rows = study.rows;
    const bar = html("div", { class: "mf-toolbar" }, container);
    const legend = html("div", { class: "mf-legend mf-legend--toggles" }, bar);
    const visible = new Set(quantities.map(([key]) => key));
    quantities.forEach(([key, label], index) => {
      const toggle = button(legend, label, () => {
        if (visible.has(key)) visible.delete(key);
        else visible.add(key);
        toggle.setAttribute("aria-pressed", String(visible.has(key)));
        draw();
      }, true);
      toggle.classList.add("mf-button--series");
      toggle.style.setProperty("--mf-series", `var(--mf-series-${index})`);
    });
    const guideKey = html("div", { class: "mf-legend" }, bar);
    html("span", { class: "mf-key mf-key--exact" }, guideKey, `${ORDINALS[order]} order, slope ${order}`);
    const stage = html("div", { class: "mf-stage" }, container);
    const factsRow = html("div", { class: "mf-facts" }, container);
    const tip = tooltip(container);
    const width = Math.round(Math.max(380, Math.min(680, container.clientWidth)));
    const height = 290;
    const [left, right, top, bottom] = [52, 16, 14, 42];
    const spacings = rows.map((row) => row.spacing);
    const [hLow, hHigh] = [Math.min(...spacings), Math.max(...spacings)];
    const x = logScale(hLow / 1.25, hHigh * 1.25, left, width - right);
    const errors = rows.flatMap((row) => Object.values(row.errors));
    const [eLow, eHigh] = [Math.min(...errors) / 2.5, Math.max(...errors) * 1.6];
    const y = logScale(eHigh, eLow, top, height - bottom);
    const guide = (h) => 0.5 * Math.min(...Object.values(rows[rows.length - 1].errors)) * (h / hLow) ** order;

    function draw() {
      const figure = svg("svg", {
        viewBox: `0 0 ${width} ${height}`,
        role: "img",
        "aria-label": "Largest errors against the closed-form equilibrium as the grid spacing shrinks, logarithmic axes",
        class: "mf-svg",
      });
      for (const tick of logTicks(eLow, eHigh)) {
        svg("line", { x1: left, x2: width - right, y1: y(tick), y2: y(tick), class: "mf-grid" }, figure);
        const label = svg("text", { x: left - 6, y: y(tick), class: "mf-axis-label", "text-anchor": "end", dy: "0.35em" }, figure);
        label.textContent = logLabel(tick);
      }
      spacings.forEach((h) => {
        const label = svg("text", { x: x(h), y: height - bottom + 16, class: "mf-axis-label", "text-anchor": "middle" }, figure);
        label.textContent = format(h, 3);
      });
      const axisLabel = svg("text", { x: (left + width - right) / 2, y: height - 4, class: "mf-axis-label", "text-anchor": "middle" }, figure);
      axisLabel.textContent = axis;
      svg("path", {
        d: `M${x(hLow).toFixed(1)},${y(guide(hLow)).toFixed(1)}L${x(hHigh).toFixed(1)},${y(guide(hHigh)).toFixed(1)}`,
        class: "mf-line mf-line--exact",
      }, figure);
      quantities.forEach(([key], index) => {
        if (!visible.has(key)) return;
        const colour = `var(--mf-series-${index})`;
        svg("path", {
          d: rows.map((row, point) => `${point ? "L" : "M"}${x(row.spacing).toFixed(1)},${y(row.errors[key]).toFixed(1)}`).join(""),
          class: "mf-line mf-line--series",
          style: `stroke: ${colour}`,
        }, figure);
        rows.forEach((row) => svg("circle", { cx: x(row.spacing), cy: y(row.errors[key]), r: 3, style: `fill: ${colour}` }, figure));
      });
      const marker = svg("line", { y1: top, y2: height - bottom, class: "mf-guide", visibility: "hidden" }, figure);
      figure.addEventListener("pointermove", (event) => {
        const box = figure.getBoundingClientRect();
        const drawn = ((event.clientX - box.left) / box.width) * width;
        let index = 0;
        rows.forEach((row, point) => {
          if (Math.abs(x(row.spacing) - drawn) < Math.abs(x(rows[index].spacing) - drawn)) index = point;
        });
        const row = rows[index];
        marker.setAttribute("x1", x(row.spacing));
        marker.setAttribute("x2", x(row.spacing));
        marker.setAttribute("visibility", "visible");
        const lines = [describe(row)];
        quantities.forEach(([key, label]) => {
          if (!visible.has(key)) return;
          const order = index ? `, order ${format(study.orders[key][index - 1], 2)}` : "";
          lines.push(`${label}: ${row.errors[key].toExponential(2)}${order}`);
        });
        tip.show(lines, event.clientX, event.clientY);
      });
      figure.addEventListener("pointerleave", () => {
        marker.setAttribute("visibility", "hidden");
        tip.hide();
      });
      stage.replaceChildren(figure);
    }

    const [low, high] = finestOrders(study.orders);
    [`observed order ${format(low, 2)} to ${format(high, 2)} on the finest grids`, ...facts].forEach((text) =>
      html("span", {}, factsRow, text),
    );
    draw();
  }

  function renderSolverConvergence(container, data) {
    const study = data.convergence;
    const drift = Math.max(...study.rows.map((row) => row.mass_drift));
    const smallest = Math.min(...study.rows.map((row) => row.min_density));
    convergenceChart(container, study, {
      quantities: [
        ["value", "value u(0, x)"],
        ["order_rate", "order rate q*(0, x)"],
        ["mean", "mean of m"],
        ["variance", "variance of m"],
      ],
      axis: "grid spacing h, with Δt = h / 2",
      describe: (row) => `${row.size} points, ${row.steps} steps, ${row.iterations} iterations`,
      facts: [
        `mass drift at most ${drift.toExponential(1)}`,
        smallest > 0 ? `smallest density ${smallest.toExponential(1)} > 0` : `smallest density ${smallest}`,
        `T = ${study.horizon}, errors in x ∈ (${study.bulk[0]}, ${study.bulk[1]})`,
      ],
    });
  }

  function renderErgodicConvergence(container, data) {
    const study = data.convergence;
    const mean = Math.max(...study.rows.map((row) => row.mean_error));
    const mass = Math.max(...study.rows.map((row) => row.mass_error));
    const smallest = Math.min(...study.rows.map((row) => row.min_density));
    convergenceChart(container, study, {
      quantities: [
        ["value", "value u(x)"],
        ["order_rate", "order rate q*(x)"],
        ["ergodic_constant", "ergodic constant λ"],
        ["variance", "variance of m"],
        ["density", "density m(x)"],
      ],
      axis: "grid spacing h",
      describe: (row) => `${row.size} points, ${row.iterations} Newton iterations`,
      facts: [
        `error of the mean at most ${mean.toExponential(1)}`,
        `error of the mass at most ${mass.toExponential(1)}`,
        smallest > 0 ? `smallest density ${smallest.toExponential(1)} > 0` : `smallest density ${smallest}`,
        `θ = ${study.mean_weight}, u and q* within 4 standard deviations of the mean`,
      ],
    });
  }

  /* ------------------------------------------------------------------ */
  /* Newsvendor ratio: without a coupling cost the stationary stockout   */
  /* probability of every node is h / (h + b).                           */
  /* ------------------------------------------------------------------ */

  /** Largest distance of the stockout probabilities of a cost pair from its newsvendor ratio. */
  function newsvendorGap(pair) {
    return Math.max(...pair.stockout.map((value) => Math.abs(value - pair.ratio)));
  }

  /** Short description of a node by its ordering cost, demand, volatility and fill factor. */
  function nodeLabel(node) {
    return `c ${node.ordering_cost}, D ${node.demand}, σ ${node.volatility}, φ ${node.fill_factor}`;
  }

  function renderErgodicNewsvendor(container, data) {
    const study = data.newsvendor;
    const pairs = study.pairs;
    const nodes = study.nodes;
    const bar = html("div", { class: "mf-toolbar" }, container);
    html("span", { class: "mf-toolbar__label" }, bar, "Critical ratio h / (h + b)");
    const group = html("div", { class: "mf-segmented", role: "group", "aria-label": "Critical ratio" }, bar);
    const choices = pairs.map((pair, index) => button(group, format(pair.ratio, 2), () => choose(index), index === 0));
    const legend = html("div", { class: "mf-legend mf-legend--wide" }, container);
    nodes.forEach((node, index) => {
      const key = html("span", { class: "mf-key mf-key--series" }, legend, nodeLabel(node));
      key.style.setProperty("--mf-series", `var(--mf-series-${index})`);
    });
    html("span", { class: "mf-key mf-key--exact" }, legend, "h / (h + b)");
    const layout = html("div", { class: "mf-split" }, container);
    const facts = html("div", { class: "mf-facts" }, container);
    const tip = tooltip(container);
    const points = gridPoints(study.lower, study.upper, study.size);
    const [width, height] = [340, 250];
    const [left, right, top, bottom] = [40, 10, 26, 40];
    const [xLow, xHigh] = densityBand(points, pairs.flatMap((pair) => pair.density), 0.002);
    const densityTicks = linearTicks(Math.max(...pairs.flatMap((pair) => pair.density.flat())));
    const yMax = densityTicks[densityTicks.length - 1];
    const xDensity = (value) => left + ((width - left - right) * (value - xLow)) / (xHigh - xLow);
    const yDensity = (value) => height - bottom - ((height - top - bottom) * value) / yMax;
    const ratioTicks = linearTicks(Math.max(...pairs.flatMap((pair) => [pair.ratio, ...pair.stockout])));
    const ratioMax = ratioTicks[ratioTicks.length - 1];
    const xRatio = (value) => left + ((width - left - right) * value) / ratioMax;
    const yRatio = (value) => height - bottom - ((height - top - bottom) * value) / ratioMax;
    const shown = points.map((x, point) => [x, point]).filter(([x]) => x >= xLow && x <= xHigh);
    const below = shown.filter(([x]) => x <= 0);

    function panel(title, axis) {
      const chart = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": title, class: "mf-svg" }, html("div", {}, layout));
      const heading = svg("text", { x: left, y: top - 12, class: "mf-axis-label" }, chart);
      heading.textContent = title;
      const label = svg("text", { x: (left + width - right) / 2, y: height - 4, class: "mf-axis-label", "text-anchor": "middle" }, chart);
      label.textContent = axis;
      return chart;
    }

    const densityChart = panel("stationary density m(x), P(X < 0) shaded", "inventory x");
    densityTicks.forEach((tick) => {
      svg("line", { x1: left, x2: width - right, y1: yDensity(tick), y2: yDensity(tick), class: "mf-grid" }, densityChart);
      const label = svg("text", { x: left - 6, y: yDensity(tick), class: "mf-axis-label", "text-anchor": "end", dy: "0.35em" }, densityChart);
      label.textContent = format(tick);
    });
    for (let tick = xLow; tick <= xHigh; tick += 2) {
      const label = svg("text", { x: xDensity(tick), y: height - bottom + 16, class: "mf-axis-label", "text-anchor": "middle" }, densityChart);
      label.textContent = String(tick);
    }
    svg("line", { x1: xDensity(0), x2: xDensity(0), y1: top, y2: height - bottom, class: "mf-guide" }, densityChart);
    const areas = nodes.map((node, index) => svg("path", { style: `fill: var(--mf-series-${index}); opacity: 0.14` }, densityChart));
    const curves = nodes.map((node, index) => svg("path", { class: "mf-line mf-line--series", style: `stroke: var(--mf-series-${index})` }, densityChart));

    const ratioChart = panel("stockout probability P(X < 0)", "newsvendor ratio h / (h + b)");
    ratioTicks.forEach((tick) => {
      svg("line", { x1: left, x2: width - right, y1: yRatio(tick), y2: yRatio(tick), class: "mf-grid" }, ratioChart);
      const label = svg("text", { x: left - 6, y: yRatio(tick), class: "mf-axis-label", "text-anchor": "end", dy: "0.35em" }, ratioChart);
      label.textContent = format(tick);
      const axisLabel = svg("text", { x: xRatio(tick), y: height - bottom + 16, class: "mf-axis-label", "text-anchor": "middle" }, ratioChart);
      axisLabel.textContent = format(tick);
    });
    svg("path", { d: `M${xRatio(0)},${yRatio(0)}L${xRatio(ratioMax)},${yRatio(ratioMax)}`, class: "mf-line mf-line--exact" }, ratioChart);
    // One ring per node, of growing radius, so that coinciding points stay visible.
    const dots = pairs.map((pair) =>
      pair.stockout.map((value, node) => svg("circle", { cx: xRatio(pair.ratio), cy: yRatio(value), class: "mf-ring", style: `stroke: var(--mf-series-${node})` }, ratioChart))
    );

    function describe(index) {
      const pair = pairs[index];
      return [
        `h = ${pair.holding_cost}, b = ${pair.backlog_cost}, h / (h + b) = ${format(pair.ratio, 4)}`,
        ...pair.stockout.map((value, node) => `${nodeLabel(nodes[node])}: P(X < 0) = ${format(value, 4)}`),
      ];
    }

    let chosen = 0;
    let clock = 0;

    function paint(share) {
      const [pair, next] = [pairs[chosen], pairs[(chosen + 1) % pairs.length]];
      nodes.forEach((node, index) => {
        const value = (point) => (1 - share) * pair.density[index][point] + share * next.density[index][point];
        curves[index].setAttribute("d", shown.map(([x, point], order) => `${order ? "L" : "M"}${xDensity(x).toFixed(1)},${yDensity(value(point)).toFixed(1)}`).join(""));
        const edge = below.map(([x, point]) => `L${xDensity(x).toFixed(1)},${yDensity(value(point)).toFixed(1)}`).join("");
        areas[index].setAttribute("d", `M${xDensity(below[0][0]).toFixed(1)},${yDensity(0)}${edge}L${xDensity(0).toFixed(1)},${yDensity(0)}Z`);
      });
    }

    function select(index) {
      chosen = index;
      clock = 0;
      press(choices, index);
      dots.forEach((row, point) => row.forEach((dot, node) => {
        dot.setAttribute("r", String((point === index ? 3 : 1.5) + (point === index ? 2.2 : 1) * node));
        dot.style.opacity = point === index ? "1" : "0.4";
      }));
      const pair = pairs[index];
      facts.replaceChildren(
        ...[
          `h = ${pair.holding_cost}, b = ${pair.backlog_cost}`,
          `h / (h + b) = ${format(pair.ratio, 4)}`,
          `P(X < 0) from ${format(Math.min(...pair.stockout), 4)} to ${format(Math.max(...pair.stockout), 4)}`,
          `largest gap ${newsvendorGap(pair).toExponential(1)} on ${study.size} points`,
        ].map((text) => html("span", {}, null, text))
      );
      paint(0);
    }

    ratioChart.addEventListener("pointermove", (event) => {
      const box = ratioChart.getBoundingClientRect();
      const drawn = ((event.clientX - box.left) / box.width) * width;
      let index = 0;
      pairs.forEach((pair, point) => {
        if (Math.abs(xRatio(pair.ratio) - drawn) < Math.abs(xRatio(pairs[index].ratio) - drawn)) index = point;
      });
      tip.show(describe(index), event.clientX, event.clientY);
    });
    ratioChart.addEventListener("pointerleave", () => tip.hide());
    ratioChart.addEventListener("click", (event) => {
      const box = ratioChart.getBoundingClientRect();
      const drawn = ((event.clientX - box.left) / box.width) * width;
      const distances = pairs.map((pair) => Math.abs(xRatio(pair.ratio) - drawn));
      choose(distances.indexOf(Math.min(...distances)));
    });
    densityChart.addEventListener("pointermove", (event) => tip.show(describe(chosen), event.clientX, event.clientY));
    densityChart.addEventListener("pointerleave", () => tip.hide());

    const hold = 1.4;
    const glide = 0.6;
    function tick(seconds) {
      clock += seconds;
      if (clock < hold) return;
      if (clock < hold + glide) {
        paint((clock - hold) / glide);
        return;
      }
      select((chosen + 1) % pairs.length);
    }

    const state = animate(container, tick);
    const relabel = playButton(bar, state);
    function choose(index) {
      state.playing = false;
      relabel();
      select(index);
    }

    select(0);
    const errors = html("div", { class: "mf-part" }, container);
    const refinement = study.refinement;
    convergenceChart(errors, refinement, {
      quantities: nodes.map((node, index) => [`node ${index}`, nodeLabel(node)]),
      axis: "grid spacing h",
      describe: (row) => `${row.size} points, largest gap over ${pairs.length} cost pairs`,
      facts: [`|P(X < 0) - h / (h + b)| over h / (h + b) from ${format(pairs[0].ratio, 2)} to ${format(pairs[pairs.length - 1].ratio, 2)}`],
      order: 2,
    });
  }

  /* ------------------------------------------------------------------ */
  /* Boundary density: a grid that truncates next to a longer one.       */
  /* ------------------------------------------------------------------ */

  /** First of the times at which a value lies above the level, or null. */
  function firstAbove(times, values, level) {
    const index = values.findIndex((value) => value > level);
    return index < 0 ? null : times[index];
  }

  /** The end of the grid, "lower" or "upper", with the larger ratio over time. */
  function truncatedEnd(ratio) {
    return Math.max(...ratio.lower) > Math.max(...ratio.upper) ? "lower" : "upper";
  }

  function renderBoundaryDensity(container, data) {
    const floor = 1e-12;
    // The short grid, which truncates, is orange, and the long one blue.
    const colours = ["var(--mf-series-1)", "var(--mf-series-0)"];
    const bar = html("div", { class: "mf-toolbar" }, container);
    html("span", { class: "mf-toolbar__label" }, bar, "Game");
    const group = html("div", { class: "mf-segmented", role: "group", "aria-label": "Game" }, bar);
    const choices = data.games.map((game, index) => button(group, game.label, () => select(index), index === 0));
    const legend = html("div", { class: "mf-legend mf-legend--wide" }, container);
    const keys = colours.map((colour) => {
      const key = html("span", { class: "mf-key mf-key--series" }, legend);
      key.style.setProperty("--mf-series", colour);
      return key;
    });
    html("span", { class: "mf-key mf-key--exact" }, legend, `bound ${data.bound} of validate=True`);
    const densityRow = html("div", {}, container);
    const ratioRow = html("div", { class: "mf-split" }, container);
    const facts = html("div", { class: "mf-facts" }, container);
    const tip = tooltip(container);
    const [left, right, top, bottom] = [56, 12, 26, 40];
    const exponent = (value) => (value === 0 || value >= 0.01 ? format(value) : value.toExponential(1));
    const name = (grid) => `[${format(grid.lower)}, ${format(grid.upper)}]`;
    let game = data.games[0];
    let frame = 0;
    let clock = 0;
    let paint = () => {};

    function panel(parent, width, height, title, axis) {
      const chart = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": title, class: "mf-svg" }, html("div", {}, parent));
      svg("text", { x: left, y: top - 12, class: "mf-axis-label" }, chart).textContent = title;
      svg("text", { x: (left + width - right) / 2, y: height - 4, class: "mf-axis-label", "text-anchor": "middle" }, chart).textContent = axis;
      return chart;
    }

    function scrub(chart, width, move) {
      chart.addEventListener("pointermove", (event) => {
        const box = chart.getBoundingClientRect();
        const share = (((event.clientX - box.left) / box.width) * width - left) / (width - left - right);
        tip.show(move(Math.min(Math.max(share, 0), 1)), event.clientX, event.clientY);
      });
      chart.addEventListener("pointerleave", () => tip.hide());
    }

    /** Draw the density of both grids and return the update for a time point. */
    function drawDensity() {
      const [short, long] = game.grids;
      const width = container.clientWidth > 560 ? 720 : 340;
      const height = 230;
      const chart = panel(densityRow, width, height, "density m(t, x) on both grids", "inventory x");
      const peak = Math.max(...game.grids.flatMap((grid) => grid.density.flat()));
      const ticks = linearTicks(peak);
      const high = ticks[ticks.length - 1];
      const x = (value) => left + ((width - left - right) * (value - long.lower)) / (long.upper - long.lower);
      const y = (value) => height - bottom - ((height - top - bottom) * value) / high;
      ticks.forEach((tick) => {
        svg("line", { x1: left, x2: width - right, y1: y(tick), y2: y(tick), class: "mf-grid" }, chart);
        svg("text", { x: left - 6, y: y(tick), class: "mf-axis-label", "text-anchor": "end", dy: "0.35em" }, chart).textContent = format(tick);
      });
      const step = width > 340 ? 2 : 4;
      for (let tick = Math.ceil(long.lower / step) * step; tick <= long.upper; tick += step) {
        svg("text", { x: x(tick), y: height - bottom + 16, class: "mf-axis-label", "text-anchor": "middle" }, chart).textContent = String(tick);
      }
      const end = truncatedEnd(short.ratio);
      const [from, to] = end === "lower" ? [long.lower, short.lower] : [short.upper, long.upper];
      svg("rect", { x: x(from), y: top, width: x(to) - x(from), height: height - top - bottom, class: "mf-column" }, chart);
      svg("line", { x1: x(short[end]), x2: x(short[end]), y1: top, y2: height - bottom, class: "mf-guide" }, chart);
      svg("text", { x: (x(from) + x(to)) / 2, y: top + 14, class: "mf-axis-label", "text-anchor": "middle" }, chart).textContent = width > 340 ? `only on ${name(long)}` : "long grid";
      const points = game.grids.map((grid) => gridPoints(grid.lower, grid.upper, grid.size));
      const lines = [1, 0].map((index) => [index, svg("path", { class: "mf-line mf-line--series", style: `stroke: ${colours[index]}` }, chart)]);
      scrub(chart, width, (share) => {
        const value = long.lower + share * (long.upper - long.lower);
        const values = game.grids.map((grid, index) => {
          if (value < grid.lower || value > grid.upper) return `${name(grid)}: outside the grid`;
          const point = nearestIndex(grid.lower, grid.upper, grid.size, value);
          return `${name(grid)}: m = ${format(grid.density[frame][point], 3)} at x = ${format(points[index][point])}`;
        });
        return [`t = ${format(game.times[frame])}`, ...values];
      });
      return () => lines.forEach(([index, line]) => {
        const row = game.grids[index].density[frame];
        line.setAttribute("d", `M${points[index].map((value, point) => `${x(value).toFixed(1)},${y(row[point]).toFixed(1)}`).join("L")}`);
      });
    }

    /** Draw the ratio at one end over time and return the update for a time point. */
    function drawRatio(end) {
      const [width, height] = [340, 220];
      const horizon = game.times[game.times.length - 1];
      const chart = panel(ratioRow, width, height, `${end} end, density over its peak`, "time t");
      const scale = logScale(floor, 1, height - bottom, top);
      const y = (value) => scale(Math.max(value, floor));
      const x = (t) => left + ((width - left - right) * t) / horizon;
      [1e-12, 1e-9, 1e-6, 1e-3, 1].forEach((tick) => {
        svg("line", { x1: left, x2: width - right, y1: y(tick), y2: y(tick), class: "mf-grid" }, chart);
        svg("text", { x: left - 6, y: y(tick), class: "mf-axis-label", "text-anchor": "end", dy: "0.35em" }, chart).textContent = tick === 1 ? "1" : `${tick === floor ? "≤" : ""}${logLabel(tick)}`;
      });
      for (let quarter = 0; quarter <= 4; quarter += 1) {
        svg("text", { x: x((quarter * horizon) / 4), y: height - bottom + 16, class: "mf-axis-label", "text-anchor": "middle" }, chart).textContent = format((quarter * horizon) / 4);
      }
      svg("line", { x1: left, x2: width - right, y1: y(data.bound), y2: y(data.bound), class: "mf-line mf-line--exact" }, chart);
      if (game.grids.every((grid) => Math.max(...grid.ratio[end]) < floor)) {
        svg("text", { x: (left + width - right) / 2, y: y(floor) - 10, class: "mf-axis-label", "text-anchor": "middle" }, chart).textContent = `below ${logLabel(floor)} on both grids`;
      }
      const cursor = svg("line", { y1: top, y2: height - bottom, class: "mf-guide" }, chart);
      const markers = [1, 0].map((index) => {
        const colour = colours[index];
        const path = game.times.map((t, point) => `${x(t).toFixed(1)},${y(game.grids[index].ratio[end][point]).toFixed(1)}`);
        svg("path", { d: `M${path.join("L")}`, class: "mf-line mf-line--series", style: `stroke: ${colour}` }, chart);
        return [index, svg("circle", { r: 4, class: "mf-marker", style: `fill: ${colour}` }, chart)];
      });
      scrub(chart, width, (share) => {
        frame = nearestIndex(0, horizon, game.times.length, share * horizon);
        clock = 0;
        paint();
        return [`t = ${format(game.times[frame])}, ${end} end`, ...game.grids.map((grid) => `${name(grid)}: ${exponent(grid.ratio[end][frame])}`)];
      });
      return () => {
        const t = x(game.times[frame]);
        cursor.setAttribute("x1", t);
        cursor.setAttribute("x2", t);
        markers.forEach(([index, marker]) => {
          marker.setAttribute("cx", t);
          marker.setAttribute("cy", y(game.grids[index].ratio[end][frame]));
        });
      };
    }

    function writeFacts() {
      const [short, long] = game.grids;
      const end = truncatedEnd(short.ratio);
      const since = firstAbove(game.times, short.ratio[end], data.bound);
      const warned = game.grids.filter((grid) => grid.warned).map(name);
      facts.replaceChildren(
        ...[
          `t = ${format(game.times[frame])}`,
          `${end} end: ${exponent(short.ratio[end][frame])} on ${name(short)}, ${exponent(long.ratio[end][frame])} on ${name(long)}`,
          since === null ? "never above the bound" : `above the bound from t = ${format(since)}`,
          `L¹ distance of the densities ${exponent(game.distance[frame])}`,
          warned.length ? `validate=True warns on ${warned.join(" and ")}` : "validate=True does not warn",
        ].map((text) => html("span", {}, null, text))
      );
    }

    function select(index) {
      game = data.games[index];
      frame = 0;
      clock = 0;
      press(choices, index);
      game.grids.forEach((grid, position) => {
        keys[position].textContent = `grid ${name(grid)}`;
      });
      densityRow.replaceChildren();
      ratioRow.replaceChildren();
      const updates = [drawDensity(), drawRatio("lower"), drawRatio("upper"), writeFacts];
      paint = () => updates.forEach((update) => update());
      if (!state.playing) frame = game.times.length - 1;
      paint();
    }

    function tick(seconds) {
      clock += seconds;
      const last = game.times.length - 1;
      if (clock <= (frame === last ? 2 : frame === 0 ? 0.8 : 6 / last)) return;
      clock = 0;
      frame = (frame + 1) % (last + 1);
      paint();
    }

    const state = animate(container, tick);
    playButton(bar, state);
    select(0);
  }

  /* ------------------------------------------------------------------ */
  /* Continuation: two passes over a game with three equilibria.         */
  /* ------------------------------------------------------------------ */

  /** Indices of the points of a pass in the order in which it visits them. */
  function passOrder(count, reverse) {
    return Array.from({ length: count }, (unused, step) => (reverse ? count - 1 - step : step));
  }

  /**
   * Split the curve of equilibria, sampled by increasing mean, where it
   * turns. A part on which the target falls holds the middle equilibria.
   */
  function curveBranches(curve) {
    const branches = [];
    for (let index = 0; index + 1 < curve.mean.length; index += 1) {
      const middle = curve.target[index + 1] < curve.target[index];
      let branch = branches[branches.length - 1];
      if (!branch || branch.middle !== middle) {
        branch = { middle, points: [[curve.target[index], curve.mean[index]]] };
        branches.push(branch);
      }
      branch.points.push([curve.target[index + 1], curve.mean[index + 1]]);
    }
    return branches;
  }

  /** Smallest and largest iteration count of a pass, the given steps left out. */
  function iterationRange(iterations, order, skipped) {
    const counts = order.filter((unused, step) => !skipped.includes(step)).map((index) => iterations[index]);
    return [Math.min(...counts), Math.max(...counts)];
  }

  function renderContinuation(container, data) {
    const passes = data.passes;
    const targets = data.targets;
    const count = targets.length;
    const orders = passes.map((pass) => passOrder(count, pass.reverse));
    const colours = ["var(--mf-series-0)", "var(--mf-series-1)"];
    const bar = html("div", { class: "mf-toolbar" }, container);
    html("span", { class: "mf-toolbar__label" }, bar, "Pass");
    const group = html("div", { class: "mf-segmented", role: "group", "aria-label": "Pass" }, bar);
    const choices = passes.map((pass, index) => button(group, pass.name, () => choose(index, null), index === 0));
    const legend = html("div", { class: "mf-legend mf-legend--wide" }, container);
    passes.forEach((pass, index) => {
      const key = html("span", { class: "mf-key mf-key--series" }, legend, `${pass.name} pass`);
      key.style.setProperty("--mf-series", colours[index]);
    });
    const coldKey = html("span", { class: "mf-key mf-key--series" }, legend, "without a guess");
    coldKey.style.setProperty("--mf-series", "var(--md-default-fg-color--lighter)");
    html("span", { class: "mf-key mf-key--exact" }, legend, "closed form, middle equilibrium dashed");
    const layout = html("div", { class: "mf-split" }, container);
    const facts = html("div", { class: "mf-facts" }, container);
    const tip = tooltip(container);
    const [width, height] = [340, 260];
    const [left, right, top, bottom] = [40, 10, 26, 40];

    function panel(title, axis) {
      const chart = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": title, class: "mf-svg" }, html("div", {}, layout));
      const heading = svg("text", { x: left, y: top - 12, class: "mf-axis-label" }, chart);
      heading.textContent = title;
      const label = svg("text", { x: (left + width - right) / 2, y: height - 4, class: "mf-axis-label", "text-anchor": "middle" }, chart);
      label.textContent = axis;
      return chart;
    }

    function path(pairs, x, y) {
      return pairs.map(([first, second], order) => `${order ? "L" : "M"}${x(first).toFixed(1)},${y(second).toFixed(1)}`).join("");
    }

    // Left: the mean of the stationary density against the target.
    const meanHigh = Math.ceil(Math.max(...data.curve.mean.map(Math.abs)));
    const xTarget = (value) => left + ((width - left - right) * (value - targets[0])) / (targets[count - 1] - targets[0]);
    const yMean = (value) => height - bottom - ((height - top - bottom) * (value + meanHigh)) / (2 * meanHigh);
    const diagram = panel("mean of the stationary density", "target of the Hamiltonian");
    for (let tick = -meanHigh; tick <= meanHigh; tick += 1) {
      svg("line", { x1: left, x2: width - right, y1: yMean(tick), y2: yMean(tick), class: "mf-grid" }, diagram);
      const label = svg("text", { x: left - 6, y: yMean(tick), class: "mf-axis-label", "text-anchor": "end", dy: "0.35em" }, diagram);
      label.textContent = String(tick);
    }
    for (let tick = Math.ceil(targets[0]); tick <= targets[count - 1]; tick += 2) {
      const label = svg("text", { x: xTarget(tick), y: height - bottom + 16, class: "mf-axis-label", "text-anchor": "middle" }, diagram);
      label.textContent = String(tick);
    }
    data.folds.forEach((fold) => {
      svg("line", { x1: xTarget(fold), x2: xTarget(fold), y1: top, y2: height - bottom, class: "mf-guide" }, diagram);
    });
    const foldLabel = svg("text", { x: xTarget(data.folds[1]) + 4, y: height - bottom - 6, class: "mf-axis-label" }, diagram);
    foldLabel.textContent = "fold";
    curveBranches(data.curve).forEach((branch) => {
      const line = svg("path", { d: path(branch.points, xTarget, yMean), class: "mf-line mf-line--exact" }, diagram);
      if (!branch.middle) line.style.strokeDasharray = "none";
    });
    data.cold.mean.forEach((mean, index) => {
      svg("circle", { cx: xTarget(targets[index]), cy: yMean(mean), r: 2.6, class: "mf-ring", style: "stroke: var(--md-default-fg-color--lighter)" }, diagram);
    });
    const trails = passes.map((pass, index) => svg("path", { class: "mf-line mf-line--series", style: `stroke: ${colours[index]}` }, diagram));
    const dots = passes.map((pass, index) =>
      pass.mean.map((mean, point) => svg("circle", { cx: xTarget(targets[point]), cy: yMean(mean), r: 2.6, style: `fill: ${colours[index]}` }, diagram))
    );
    const cursor = svg("circle", { r: 6.5, class: "mf-ring" }, diagram);

    // Right: the densities of both passes at the target of the cursor.
    const points = gridPoints(data.lower, data.upper, data.size);
    const rows = passes.flatMap((pass) => pass.density);
    const [xLow, xHigh] = densityBand(points, rows, 0.002);
    const densityTicks = linearTicks(Math.max(...rows.flat()));
    const densityHigh = densityTicks[densityTicks.length - 1];
    const xDensity = (value) => left + ((width - left - right) * (value - xLow)) / (xHigh - xLow);
    const yDensity = (value) => height - bottom - ((height - top - bottom) * value) / densityHigh;
    const shown = points.map((x, point) => [x, point]).filter(([x]) => x >= xLow && x <= xHigh);
    const densityChart = panel("stationary density m(x) of both passes", "inventory x");
    densityTicks.forEach((tick) => {
      svg("line", { x1: left, x2: width - right, y1: yDensity(tick), y2: yDensity(tick), class: "mf-grid" }, densityChart);
      const label = svg("text", { x: left - 6, y: yDensity(tick), class: "mf-axis-label", "text-anchor": "end", dy: "0.35em" }, densityChart);
      label.textContent = format(tick);
    });
    for (let tick = Math.ceil(xLow); tick <= xHigh; tick += 1) {
      const label = svg("text", { x: xDensity(tick), y: height - bottom + 16, class: "mf-axis-label", "text-anchor": "middle" }, densityChart);
      label.textContent = String(tick);
    }
    const curves = passes.map((pass, index) => svg("path", { class: "mf-line mf-line--series", style: `stroke: ${colours[index]}` }, densityChart));

    // The step after which each pass leaves its branch: the largest change of the mean.
    const jumps = passes.map((pass, index) => {
      const changes = orders[index].slice(1).map((point, step) => Math.abs(pass.mean[point] - pass.mean[orders[index][step]]));
      return changes.indexOf(Math.max(...changes)) + 1;
    });

    function describe(point) {
      const equilibria = data.roots[point].length;
      return [
        `target ${format(targets[point], 2)}: ${equilibria} ${equilibria === 1 ? "equilibrium" : "equilibria"} at ${data.roots[point].map((root) => format(root, 3)).join(", ")}`,
        ...passes.map((pass) => `${pass.name} pass: mean ${format(pass.mean[point], 3)}, ${pass.iterations[point]} iterations`),
        `without a guess: mean ${format(data.cold.mean[point], 3)}, ${data.cold.iterations[point]} iterations`,
      ];
    }

    let chosen = 0;
    let step = 0;
    let clock = 0;

    function paint() {
      const order = orders[chosen];
      const point = order[step];
      const other = 1 - chosen;
      trails.forEach((trail, index) => {
        const visited = index === chosen ? order.slice(0, step + 1) : [];
        trail.setAttribute("d", path(visited.map((item) => [targets[item], passes[index].mean[item]]), xTarget, yMean));
      });
      dots.forEach((row, index) => row.forEach((dot, item) => {
        const visited = index === chosen && orders[index].indexOf(item) <= step;
        dot.style.opacity = visited ? "1" : "0.3";
      }));
      cursor.setAttribute("cx", xTarget(targets[point]));
      cursor.setAttribute("cy", yMean(passes[chosen].mean[point]));
      cursor.style.stroke = colours[chosen];
      passes.forEach((pass, index) => {
        curves[index].setAttribute("d", path(shown.map(([x, item]) => [x, pass.density[point][item]]), xDensity, yDensity));
        curves[index].style.strokeDasharray = index === chosen ? "none" : "5 4";
        curves[index].style.opacity = index === chosen ? "1" : "0.75";
      });
      const gap = Math.abs(passes[chosen].mean[point] - passes[other].mean[point]);
      const [low, high] = iterationRange(passes[chosen].iterations, order, [0, jumps[chosen]]);
      facts.replaceChildren(
        ...[
          `target ${format(targets[point], 2)}, ${data.roots[point].length === 1 ? "one equilibrium" : `${data.roots[point].length} equilibria`}`,
          `${passes[chosen].name} mean ${format(passes[chosen].mean[point], 3)}, ${passes[other].name} mean ${format(passes[other].mean[point], 3)}`,
          gap > 1e-3 ? `the passes differ by ${format(gap, 3)}` : "the passes agree",
          `${passes[chosen].iterations[point]} iterations here, ${low} to ${high} along the branch, ${passes[chosen].iterations[order[jumps[chosen]]]} after the fold`,
        ].map((text) => html("span", {}, null, text))
      );
    }

    function nearest(event) {
      const box = diagram.getBoundingClientRect();
      const drawn = ((event.clientX - box.left) / box.width) * width;
      const distances = targets.map((target) => Math.abs(xTarget(target) - drawn));
      return distances.indexOf(Math.min(...distances));
    }

    diagram.addEventListener("pointermove", (event) => tip.show(describe(nearest(event)), event.clientX, event.clientY));
    diagram.addEventListener("pointerleave", () => tip.hide());
    diagram.addEventListener("click", (event) => choose(chosen, nearest(event)));
    densityChart.addEventListener("pointermove", (event) => tip.show(describe(orders[chosen][step]), event.clientX, event.clientY));
    densityChart.addEventListener("pointerleave", () => tip.hide());

    const pace = 0.24;
    const hold = 1.6;
    function tick(seconds) {
      clock += seconds;
      if (step + 1 < count) {
        if (clock < pace) return;
        clock = 0;
        step += 1;
      } else {
        if (clock < hold) return;
        clock = 0;
        step = 0;
        chosen = 1 - chosen;
        press(choices, chosen);
      }
      paint();
    }

    const state = animate(container, tick);
    const relabel = playButton(bar, state);
    /** Show a pass at a point, the one under the cursor when `point` is null. */
    function choose(index, point) {
      state.playing = false;
      relabel();
      const target = point === null ? orders[chosen][step] : point;
      chosen = index;
      step = orders[chosen].indexOf(target);
      clock = 0;
      press(choices, chosen);
      paint();
    }

    paint();
  }

  /* ------------------------------------------------------------------ */
  /* Gauss-Seidel sweeps over the levels of a supply network.            */
  /* ------------------------------------------------------------------ */

  /**
   * State of every node while sweep `sweep` of a run has solved `solved`
   * levels, from the deepest one towards the root. A solved node shows the
   * demand, the stockout probability and the mean of this sweep, and a node
   * whose supplier is solved the fill factor of this sweep. The other
   * values are those of the sweep before, or the data of the problem
   * before the first sweep.
   */
  function sweepProgress(run, nodes, level, sweep, solved) {
    const depth = Math.max(...level);
    const [now, before] = [run.sweeps[sweep], sweep > 0 ? run.sweeps[sweep - 1] : null];
    return level.map((own, node) => {
      const done = depth - own < solved;
      const supplied = own > 0 && depth - own + 1 < solved;
      const state = done ? now : before;
      const filled = supplied ? now : before;
      return {
        solved: done,
        demand: state ? state.demand[node] : nodes[node].demand,
        fill_factor: filled ? filled.fill_factor[node] : nodes[node].fill_factor,
        stockout: state ? state.stockout[node] : null,
        mean: state ? state.mean[node] : null,
      };
    });
  }

  function renderGaussSeidel(container, data) {
    const { network, nodes, runs } = data;
    const layout = treeLayout(network);
    const levels = layout.depth + 1;
    // Root, inner nodes and leaves, in colours that the two runs do not use.
    const colours = ["var(--mf-series-6)", "var(--mf-series-2)", "var(--mf-series-7)"];
    const colourOf = (node) =>
      network.supplier[node] === null ? colours[0] : layout.children[node].length ? colours[1] : colours[2];
    const bar = html("div", { class: "mf-toolbar" }, container);
    const runGroup = html("div", { class: "mf-segmented", role: "group", "aria-label": "Rationing" }, bar);
    const runChoices = runs.map((run, index) => button(runGroup, run.name, () => choose(index, 0), index === 0));
    html("span", { class: "mf-toolbar__label" }, bar, "Sweep");
    const sweepGroup = html("div", { class: "mf-segmented", role: "group", "aria-label": "Sweep" }, bar);
    const legend = html("div", { class: "mf-legend mf-legend--wide" }, container);
    for (let level = 0; level < levels; level++) {
      const node = network.level.indexOf(level);
      const key = html("span", { class: "mf-key mf-key--series" }, legend, `${nodes[node].role}, level ${level}`);
      key.style.setProperty("--mf-series", colourOf(node));
    }
    html("span", { class: "mf-key mf-key--exact" }, legend, `tolerance ${data.tol.toExponential(0)}`);
    const split = html("div", { class: "mf-split" }, container);
    const facts = html("div", { class: "mf-facts" }, container);
    const tip = tooltip(container);
    const [width, height] = [340, 250];

    // The network, drawn from the root on the left to the leaves on the right.
    const gap = (height - 96) / Math.max(layout.leaves - 1, 1);
    const x = (node) => 44 + ((width - 96) * network.level[node]) / Math.max(layout.depth, 1);
    const y = (node) => 54 + gap * layout.slot[node];
    const largest = Math.max(...runs.flatMap((run) => run.sweeps.flatMap((sweep) => sweep.demand)));
    const radius = (demand) => 8 + 12 * Math.sqrt(Math.max(demand, 0) / largest);
    const tree = svg("svg", {
      viewBox: `0 0 ${width} ${height}`,
      role: "img",
      "aria-label": `Supply network of ${nodes.length} nodes with the demand of every node and the fill factor of its orders after each sweep`,
      class: "mf-svg",
    }, html("div", {}, split));
    const bands = [];
    for (let level = 0; level < levels; level++) {
      const centre = x(network.level.indexOf(level));
      bands.push(svg("rect", { x: centre - 36, y: 20, width: 72, height: height - 24, rx: 10, class: "mf-row" }, tree));
      const label = svg("text", { x: centre, y: 12, class: "mf-axis-label", "text-anchor": "middle" }, tree);
      label.textContent = `level ${level}`;
    }
    const [suppliers, customers] = network.edge_index;
    const fillLabels = new Map();
    suppliers.forEach((supplier, edge) => {
      const customer = customers[edge];
      const [x0, y0, x1, y1] = [x(supplier), y(supplier), x(customer), y(customer)];
      const middle = (x0 + x1) / 2;
      svg("path", { d: `M${x0},${y0} C${middle},${y0} ${middle},${y1} ${x1},${y1}`, class: "mf-edge", "stroke-width": "2" }, tree);
      fillLabels.set(customer, svg("text", { x: middle, y: (y0 + y1) / 2 - 7, class: "mf-axis-label", "text-anchor": "middle" }, tree));
    });
    let shown = [];
    const marks = nodes.map((node, index) => {
      const group = svg("g", { class: "mf-node mf-node--sized", tabindex: "0", transform: `translate(${x(index)} ${y(index)})` }, tree);
      const circle = svg("circle", { r: radius(node.demand), style: `fill: ${colourOf(index)}` }, group);
      const name = svg("text", { class: "mf-node__label", "text-anchor": "middle", dy: "0.35em" }, group);
      name.textContent = String(index);
      const demand = svg("text", { class: "mf-axis-label", "text-anchor": "middle" }, group);
      const details = () => {
        const state = shown[index];
        return [
          `node ${index}, ${node.role}, level ${network.level[index]}`,
          `h ${node.holding_cost}, b ${node.backlog_cost}, σ ${node.volatility}, own demand ${node.demand}`,
          `demand ${format(state.demand, 3)}`,
          `fill factor ${format(state.fill_factor, 4)}`,
          state.stockout === null
            ? "not solved yet"
            : `P(X < 0) = ${format(state.stockout, 4)}, h / (h + b) = ${format(node.ratio, 4)}`,
          ...(state.mean === null ? [] : [`mean inventory ${format(state.mean, 2)}`]),
        ];
      };
      const enter = (event) => {
        const box = group.getBoundingClientRect();
        tip.show(details(), event.clientX ?? box.right, event.clientY ?? box.bottom);
      };
      group.addEventListener("pointerenter", enter);
      group.addEventListener("pointermove", enter);
      group.addEventListener("pointerleave", () => tip.hide());
      group.addEventListener("focus", enter);
      group.addEventListener("blur", () => tip.hide());
      return { group, circle, demand };
    });

    // The residual of every sweep, with zero drawn on the lowest line.
    const [left, right, top, bottom] = [46, 12, 26, 40];
    const most = Math.max(...runs.map((run) => run.sweeps.length));
    const floor = 1e-16;
    const xSweep = (sweep) => left + ((width - left - right) * (sweep + 0.5)) / most;
    const yLog = logScale(1, floor, top, height - bottom);
    const yResidual = (value) => yLog(Math.max(value, floor));
    const chart = svg("svg", {
      viewBox: `0 0 ${width} ${height}`,
      role: "img",
      "aria-label": "Largest change of the fill factor in every sweep, with and without rationing, logarithmic axis",
      class: "mf-svg",
    }, html("div", {}, split));
    const heading = svg("text", { x: left, y: top - 12, class: "mf-axis-label" }, chart);
    heading.textContent = "largest change of a fill factor in the sweep";
    const axis = svg("text", { x: (left + width - right) / 2, y: height - 4, class: "mf-axis-label", "text-anchor": "middle" }, chart);
    axis.textContent = "sweep";
    for (const tick of [1, 1e-4, 1e-8, 1e-12, floor]) {
      svg("line", { x1: left, x2: width - right, y1: yLog(tick), y2: yLog(tick), class: "mf-grid" }, chart);
      const label = svg("text", { x: left - 6, y: yLog(tick), class: "mf-axis-label", "text-anchor": "end", dy: "0.35em" }, chart);
      label.textContent = tick === floor ? "0" : tick === 1 ? "1" : `1e${Math.round(Math.log10(tick))}`;
    }
    for (let sweep = 0; sweep < most; sweep++) {
      const label = svg("text", { x: xSweep(sweep), y: height - bottom + 16, class: "mf-axis-label", "text-anchor": "middle" }, chart);
      label.textContent = String(sweep + 1);
    }
    svg("line", { x1: left, x2: width - right, y1: yLog(data.tol), y2: yLog(data.tol), class: "mf-line mf-line--exact" }, chart);
    const series = runs.map((run, index) => {
      const group = svg("g", { style: `transition: opacity 0.3s` }, chart);
      const colour = `var(--mf-series-${index})`;
      svg("path", {
        d: run.sweeps.map((sweep, order) => `${order ? "L" : "M"}${xSweep(order).toFixed(1)},${yResidual(sweep.residual).toFixed(1)}`).join(""),
        class: "mf-line mf-line--series",
        style: `stroke: ${colour}`,
      }, group);
      run.sweeps.forEach((sweep, order) => svg("circle", { cx: xSweep(order), cy: yResidual(sweep.residual), r: 3.2, style: `fill: ${colour}` }, group));
      const name = svg("text", { x: xSweep(0) + 10, y: yResidual(run.sweeps[0].residual) - 7, class: "mf-axis-label" }, group);
      name.textContent = run.name;
      return group;
    });
    const ring = svg("circle", { r: 7, class: "mf-ring" }, chart);

    const change = (residual) => (residual === 0 ? "0" : formatResidual(residual));
    // `stage` counts the solved levels of the sweep, 0 before the first one.
    let [chosen, sweep, stage, clock] = [0, 0, 0, 0];
    let sweepChoices = [];

    function paint() {
      const run = runs[chosen];
      const complete = stage === levels;
      shown = sweepProgress(run, nodes, network.level, sweep, stage);
      press(runChoices, chosen);
      press(sweepChoices, sweep);
      bands.forEach((band, level) => band.classList.toggle("mf-row--active", state.playing && stage > 0 && level === levels - stage));
      marks.forEach((mark, index) => {
        const size = radius(shown[index].demand);
        mark.circle.setAttribute("r", size.toFixed(1));
        mark.demand.setAttribute("y", (size + 13).toFixed(1));
        mark.demand.textContent = `D ${format(shown[index].demand, 2)}`;
        mark.group.style.opacity = shown[index].stockout === null ? "0.5" : "1";
        const label = fillLabels.get(index);
        if (label) label.textContent = `φ ${format(shown[index].fill_factor, 2)}`;
      });
      series.forEach((group, index) => {
        group.style.opacity = index === chosen ? "1" : "0.3";
      });
      const residual = run.sweeps[sweep].residual;
      ring.setAttribute("cx", xSweep(sweep));
      ring.setAttribute("cy", yResidual(residual));
      ring.style.stroke = `var(--mf-series-${chosen})`;
      ring.style.opacity = complete ? "1" : "0";
      const progress =
        stage === 0 ? "data of the problem" : complete ? `fill factors changed by at most ${change(residual)}` : `level ${levels - stage} solved`;
      const last = complete && sweep === run.sweeps.length - 1;
      facts.replaceChildren(
        ...[
          `sweep ${sweep + 1} of ${run.sweeps.length}, ${run.name}`,
          progress,
          `demand of the ${nodes[layout.root].role} ${format(shown[layout.root].demand, 3)}`,
          ...(last ? [run.converged ? "converged" : "not converged"] : []),
        ].map((text) => html("span", {}, null, text))
      );
    }

    function show(run, at, solved) {
      if (run !== chosen || !sweepChoices.length) {
        sweepGroup.replaceChildren();
        sweepChoices = runs[run].sweeps.map((_, index) => button(sweepGroup, String(index + 1), () => choose(run, index), false));
      }
      [chosen, sweep, stage, clock] = [run, at, solved, 0];
      paint();
    }

    const [step, hold] = [0.9, 2.6];
    function tick(seconds) {
      clock += seconds;
      const run = runs[chosen];
      const last = sweep === run.sweeps.length - 1;
      if (clock < (stage === levels && last ? hold : step)) return;
      if (stage < levels) show(chosen, sweep, stage + 1);
      else if (last) show(chosen, 0, 0);
      else show(chosen, sweep + 1, 1);
    }

    const state = animate(container, tick);
    const relabel = playButton(bar, state);
    function choose(run, at) {
      state.playing = false;
      relabel();
      show(run, at, levels);
    }

    chart.addEventListener("pointermove", (event) => {
      const box = chart.getBoundingClientRect();
      const drawn = ((event.clientX - box.left) / box.width) * width;
      const at = Math.max(0, Math.min(most - 1, Math.round(((drawn - left) / (width - left - right)) * most - 0.5)));
      tip.show(
        [
          `sweep ${at + 1}`,
          ...runs.map((run) => (at < run.sweeps.length ? `${run.name}: ${change(run.sweeps[at].residual)}` : `${run.name}: done after sweep ${run.sweeps.length}`)),
        ],
        event.clientX,
        event.clientY
      );
    });
    chart.addEventListener("pointerleave", () => tip.hide());
    chart.addEventListener("click", (event) => {
      const box = chart.getBoundingClientRect();
      const drawn = ((event.clientX - box.left) / box.width) * width;
      const at = Math.round(((drawn - left) / (width - left - right)) * most - 0.5);
      choose(chosen, Math.max(0, Math.min(runs[chosen].sweeps.length - 1, at)));
    });

    show(0, state.playing ? 0 : runs[0].sweeps.length - 1, state.playing ? 0 : levels);
  }

  /* ------------------------------------------------------------------ */
  /* Benchmarks page: one sweep over networks of growing size.           */
  /* ------------------------------------------------------------------ */

  /** Tensor operations of a sweep per level of the network, at every number of nodes. */
  function operationsPerLevel(series) {
    return series.operations.map((count, index) => count / series.levels[index]);
  }

  function renderBenchmarkNetwork(container, data) {
    const study = data.network;
    const bar = html("div", { class: "mf-toolbar" }, container);
    const selector = html("div", { class: "mf-segmented", role: "group", "aria-label": "Quantity shown" }, bar);
    const modes = [
      button(selector, "tensor operations", () => setMode(0), true),
      button(selector, "median time", () => setMode(1), false),
    ];
    const legend = html("div", { class: "mf-legend" }, bar);
    study.series.forEach((series, index) => {
      const key = html("span", { class: "mf-key mf-key--series" }, legend, series.label);
      key.style.setProperty("--mf-series", `var(--mf-series-${index})`);
    });
    const stage = html("div", { class: "mf-stage" }, container);
    const facts = html("div", { class: "mf-facts" }, container);
    const tip = tooltip(container);
    const width = Math.round(Math.max(380, Math.min(720, container.clientWidth)));
    const height = 280;
    const [left, right, top, bottom] = [58, 16, 14, 42];
    const xs = study.nodes;
    const x = logScale(Math.min(...xs), Math.max(...xs), left, width - right);
    const thousands = (value) => (value >= 1e3 ? `${format(value / 1e3, 1)}k` : format(value, 0));
    let mode = 0;

    function draw() {
      const values = (series) => (mode ? series.median : series.operations);
      const label = mode ? formatSeconds : thousands;
      const all = study.series.flatMap(values);
      const [low, high] = [Math.min(...all) / 1.4, Math.max(...all) * 1.4];
      const y = logScale(high, low, top, height - bottom);
      const figure = svg("svg", {
        viewBox: `0 0 ${width} ${height}`,
        role: "img",
        "aria-label": `${mode ? "Median time" : "Tensor operations"} of one sweep against the number of nodes, logarithmic axes`,
        class: "mf-svg",
      });
      for (const tick of logTicks(low, high)) {
        svg("line", { x1: left, x2: width - right, y1: y(tick), y2: y(tick), class: "mf-grid" }, figure);
        const text = svg("text", { x: left - 6, y: y(tick), class: "mf-axis-label", "text-anchor": "end", dy: "0.35em" }, figure);
        text.textContent = label(tick);
      }
      xs.forEach((value) => {
        const text = svg("text", { x: x(value), y: height - bottom + 16, class: "mf-axis-label", "text-anchor": "middle" }, figure);
        text.textContent = String(value);
      });
      const axis = svg("text", { x: (left + width - right) / 2, y: height - 4, class: "mf-axis-label", "text-anchor": "middle" }, figure);
      axis.textContent = "nodes of the network";
      const guide = svg("line", { y1: top, y2: height - bottom, class: "mf-guide", visibility: "hidden" }, figure);
      study.series.forEach((series, index) => {
        const ys = values(series);
        const colour = `var(--mf-series-${index})`;
        svg("path", {
          d: xs.map((value, point) => `${point ? "L" : "M"}${x(value).toFixed(1)},${y(ys[point]).toFixed(1)}`).join(""),
          class: "mf-line mf-line--series",
          style: `stroke: ${colour}`,
        }, figure);
        xs.forEach((value, point) => svg("circle", { cx: x(value), cy: y(ys[point]), r: 3, style: `fill: ${colour}` }, figure));
      });
      figure.addEventListener("pointermove", (event) => {
        const box = figure.getBoundingClientRect();
        const drawn = ((event.clientX - box.left) / box.width) * width;
        let index = 0;
        xs.forEach((value, point) => {
          if (Math.abs(x(value) - drawn) < Math.abs(x(xs[index]) - drawn)) index = point;
        });
        guide.setAttribute("x1", x(xs[index]));
        guide.setAttribute("x2", x(xs[index]));
        guide.setAttribute("visibility", "visible");
        tip.show(
          [
            `${xs[index]} nodes`,
            ...study.series.map((series) => `${series.label}, ${series.levels[index]} levels: ${label(values(series)[index])}`),
          ],
          event.clientX,
          event.clientY
        );
      });
      figure.addEventListener("pointerleave", () => {
        guide.setAttribute("visibility", "hidden");
        tip.hide();
      });
      stage.replaceChildren(figure);
    }

    function setMode(value) {
      mode = value;
      press(modes, value);
      draw();
    }

    const game = study.game;
    facts.replaceChildren(
      ...[
        `${game.scenarios} scenarios, ${game.size} grid points, ${game.steps} time steps`,
        ...study.series.map((series) => {
          const each = operationsPerLevel(series);
          return `${series.label}: ${format(each[each.length - 1], 0)} operations per level at ${xs[xs.length - 1]} nodes`;
        }),
      ].map((text) => html("span", {}, null, text))
    );
    draw();
  }

  /* ------------------------------------------------------------------ */
  /* Mounting                                                            */
  /* ------------------------------------------------------------------ */

  const renderers = {
    "benchmarks-allocator": renderBenchmarkAllocator,
    "benchmarks-environment": renderBenchmarkEnvironment,
    "benchmarks-network": renderBenchmarkNetwork,
    "benchmarks-size": (container, data) => scalingChart(container, data, "size"),
    "benchmarks-summary": renderBenchmarkSummary,
    "benchmarks-systems": (container, data) => scalingChart(container, data, "systems"),
    "benchmarks-tiles": renderBenchmarkTiles,
    "boundary-density": renderBoundaryDensity,
    continuation: renderContinuation,
    coupling: renderCoupling,
    "coupling-congestion": renderCouplingCongestion,
    ergodic: renderErgodic,
    "ergodic-convergence": renderErgodicConvergence,
    "ergodic-newsvendor": renderErgodicNewsvendor,
    "gauss-seidel": renderGaussSeidel,
    hamiltonians: renderHamiltonians,
    network: renderNetwork,
    operators: renderOperators,
    quadrature: renderQuadrature,
    solvers: renderSolvers,
    "solver-chunks": renderSolverChunks,
    "solver-convergence": renderSolverConvergence,
    "solver-launches": renderSolverLaunches,
    "solver-residuals": renderSolverResiduals,
    time_steps: renderTimeSteps,
    tridiagonal: renderTridiagonal,
  };

  async function mount(container) {
    if (container.dataset.mounted) return;
    container.dataset.mounted = "true";
    const render = renderers[container.dataset.figure];
    try {
      const response = await fetch(new URL(container.dataset.src, document.baseURI));
      if (!render || !response.ok) throw new Error(`no data for ${container.dataset.figure}`);
      render(container, await response.json());
    } catch (error) {
      container.classList.add("mf-figure--missing");
      container.textContent =
        "This figure is drawn from data that `python -m tools.figures` writes. Run it, then rebuild the site.";
    }
  }

  function mountAll() {
    document.querySelectorAll(".mf-figure[data-figure]").forEach(mount);
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = {
      children,
      treeLayout,
      subsystems,
      sweepRows,
      gridPoints,
      gaussian,
      nearestIndex,
      coveredWidth,
      logScale,
      logTicks,
      logLabel,
      linearTicks,
      formatSeconds,
      formatResidual,
      fastestColumn,
      relaxationLabel,
      relaxationPhrase,
      shares,
      chunkTradeOff,
      finestOrders,
      firstAbove,
      firstBelow,
      truncatedEnd,
      solverLabel,
      stockoutChange,
      settledSpan,
      densityBand,
      newsvendorGap,
      nodeLabel,
      passOrder,
      curveBranches,
      iterationRange,
      sweepProgress,
      operationsPerLevel,
    };
  } else if (typeof document$ !== "undefined") {
    document$.subscribe(mountAll);
  } else {
    document.addEventListener("DOMContentLoaded", mountAll);
  }
})();
