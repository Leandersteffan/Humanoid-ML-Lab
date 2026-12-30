// The learning curve: one line, the saved checkpoints, and a readout on hover.

const NS = "http://www.w3.org/2000/svg";

function add(parent, tag, attributes = {}, text) {
  const element = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  if (text !== undefined) element.textContent = text;
  parent.append(element);
  return element;
}

// What the curve shows for each skill. A goal is drawn as a dashed line.
const VIEWS = {
  walk: {
    value: (p) => p.distance, unit: "m", goal: 10, goalName: "Goal: 10 m", ticks: [0, 2.5, 5, 7.5, 10],
    label: "Distance walked in 20 seconds over the course of training",
  },
  stand: {
    value: (p) => p.seconds, unit: "s", goal: 20, goalName: "Goal: 20 s", ticks: [0, 5, 10, 15, 20],
    label: "Seconds on its feet over the course of training",
  },
  javelin: {
    value: (p) => p.distance, unit: "m",
    label: "Distance of the throw over the course of training",
  },
  fencing: {
    value: (p) => p.won * 100, unit: "% of its bouts won", ticks: [0, 25, 50, 75, 100], top: 100,
    label: "Share of bouts won against the scripted partners over the course of training", of: "decisions",
  },
};

export function learningCurve(host, data) {
  const { value, unit, goal, goalName, label, ticks: fixed, top: most, of = "steps" } = VIEWS[data.name];
  const highest = Math.max(...data.curve.map(value));
  const spacing = highest > 12 ? 5 : 2;
  const ticks = fixed ?? Array.from({ length: Math.floor(highest / spacing) + 2 }, (_, i) => i * spacing);
  const top = most ? most : goal ? goal * 1.15 : Math.max(highest * 1.1, ticks.at(-1));
  const low = Math.min(0, ...data.curve.map(value));
  const last = data.curve.at(-1).steps;
  const saved = (data.stages ?? data.report.results).filter((r) => ["early", "lessons", "mid", "final"].includes(r.name));

  const draw = () => {
    host.replaceChildren();
    const width = host.clientWidth;
    const height = 300;
    const box = { left: 44, right: 16, top: 30, bottom: 46 };
    const x = (s) => box.left + (s / last) * (width - box.left - box.right);
    const y = (v) => height - box.bottom - ((v - low) / (top - low)) * (height - box.top - box.bottom);
    // Names sit to the right of their dot, or to the left at the edge of the chart.
    const beside = (at) => (at > width - 80 ? { x: at - 4, "text-anchor": "end" } : { x: at + 9 });
    const svg = add(host, "svg", {
      viewBox: `0 0 ${width} ${height}`, width, height, role: "img",
      "aria-label": label,
    });
    for (const tick of ticks) {
      add(svg, "line", { x1: box.left, x2: width - box.right, y1: y(tick), y2: y(tick), class: tick === goal ? "goal" : "grid" });
      add(svg, "text", { x: box.left - 8, y: y(tick) + 4, "text-anchor": "end" }, `${tick}`);
    }
    if (goal) add(svg, "text", { x: box.left + 6, y: y(goal) - 7 }, goalName);
    const every = last > 16e6 ? 4e6 : last > 6e6 ? 2e6 : last > 3e6 ? 1e6 : 5e5;
    for (let s = 0; s <= last; s += every) {
      add(svg, "text", { x: x(s), y: height - 26, "text-anchor": "middle" }, `${s / 1e6}`);
    }
    add(svg, "text", { x: width - box.right, y: height - 6, "text-anchor": "end" }, `million training ${of}`);
    add(svg, "path", { class: "curve", d: data.curve.map((p, i) => `${i ? "L" : "M"}${x(p.steps)},${y(value(p))}`).join("") });
    for (const { name, training_steps: at } of saved) {
      const near = data.curve.reduce((a, b) => (Math.abs(b.steps - at) < Math.abs(a.steps - at) ? b : a));
      add(svg, "circle", { class: "saved", cx: x(near.steps), cy: y(value(near)), r: 5 });
      add(svg, "text", { class: "name", ...beside(x(near.steps)), y: y(value(near)) + 20 }, name[0].toUpperCase() + name.slice(1));
    }
    const cross = add(svg, "line", { class: "cross", y1: box.top, y2: height - box.bottom, visibility: "hidden" });
    const dot = add(svg, "circle", { class: "dot", r: 5, visibility: "hidden" });
    const tip = document.createElement("p");
    tip.className = "tip";
    tip.hidden = true;
    host.append(tip);
    const show = (event) => {
      const at = ((event.offsetX - box.left) / (width - box.left - box.right)) * last;
      const p = data.curve.reduce((a, b) => (Math.abs(b.steps - at) < Math.abs(a.steps - at) ? b : a));
      const px = x(p.steps);
      cross.setAttribute("x1", px);
      cross.setAttribute("x2", px);
      dot.setAttribute("cx", px);
      dot.setAttribute("cy", y(value(p)));
      [cross, dot].forEach((e) => e.setAttribute("visibility", "visible"));
      tip.hidden = false;
      tip.innerHTML = `<b>${value(p).toFixed(unit === "m" || unit === "s" ? 1 : 0)}${unit.startsWith("%") ? "" : " "}${unit}</b> after ${(p.steps / 1e6).toFixed(1)} M ${of}<br>${Math.round(p.falls * 100)}% falls`;
      tip.style.left = `${Math.min(width - 190, Math.max(0, px + 12))}px`;
    };
    svg.addEventListener("pointermove", show);
    svg.addEventListener("pointerdown", show);
    svg.addEventListener("pointerleave", () => {
      tip.hidden = true;
      [cross, dot].forEach((e) => e.setAttribute("visibility", "hidden"));
    });
  };
  let width = 0;
  new ResizeObserver(() => {
    if (host.clientWidth !== width) {
      width = host.clientWidth;
      draw();
    }
  }).observe(host);
}
