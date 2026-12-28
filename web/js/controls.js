// Buttons shared by both pages: push from four sides, push strength, pause.

export const STRENGTHS = [
  { label: "Light", value: 0.2 },
  { label: "Firm", value: 0.4 },
  { label: "Hard", value: 0.8 },
];

export const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

export function choice(host, options, start, onPick) {
  const buttons = options.map(({ label, value, title }) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = label;
    if (title) button.title = title;
    button.addEventListener("click", () => {
      set(value);
      onPick(value);
    });
    host.append(button);
    return { button, value };
  });
  function set(value) {
    buttons.forEach((b) => b.button.setAttribute("aria-pressed", String(b.value === value)));
  }
  set(start);
  return { set };
}

export function pushControls(host, session) {
  session.strength = 0.4;
  choice(
    host.querySelector("[data-strength]"),
    STRENGTHS.map((s) => ({ ...s, title: `${s.value} m/s` })),
    session.strength,
    (value) => (session.strength = value),
  );
  const directions = { front: [-1, 0], back: [1, 0], left: [0, -1], right: [0, 1] };
  host.querySelectorAll("[data-push]").forEach((button) => {
    button.addEventListener("click", () => session.push(...directions[button.dataset.push]));
  });
}

export function pauseButton(button, session) {
  const show = () => {
    button.textContent = session.paused ? "Play" : "Pause";
  };
  button.addEventListener("click", () => {
    session.paused = !session.paused;
    show();
  });
  show();
}
