// The sea of Gaussian splats behind the masthead: noise that settles into a drifting surface.
(() => {
  const COUNT = 260;
  const RESOLUTION = 0.5;      // splats are blurry, so half resolution looks the same at a quarter of the cost
  const FRAME_MS = 1000 / 30;
  const SETTLE_MS = 2800;
  const FARTHEST = 6;          // depths run from 1 (nearest) to this
  const NEAR_DROP = 0.44;      // how far below the horizon a splat at depth 1 sits, in canvas heights
  const SEA = ["#0d6072", "#2b8c9a", "#7fbfc4", "#b9dcd9"];
  const COAST = ["#e08a6b", "#eebd7a", "#e7a9a0"];

  const canvas = document.getElementById("splats");
  const ctx = canvas.getContext("2d");
  const links = document.querySelector(".masthead .links");
  const portraitControls = document.querySelector(".portrait-controls");
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;

  const pick = (list) => list[Math.floor(Math.random() * list.length)];
  const spread = (range) => (Math.random() - 0.5) * range;

  function gaussianSprite(color) {
    const size = 64;
    const sprite = document.createElement("canvas");
    sprite.width = sprite.height = size;
    const g = sprite.getContext("2d");
    const gradient = g.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
    for (let r = 0; r <= 1; r += 0.125) {
      const alpha = Math.round(255 * Math.exp(-4.5 * r * r) * (1 - r ** 6));
      gradient.addColorStop(r, color + alpha.toString(16).padStart(2, "0"));
    }
    g.fillStyle = gradient;
    g.fillRect(0, 0, size, size);
    return sprite;
  }

  const sprites = Object.fromEntries([...SEA, ...COAST].map((c) => [c, gaussianSprite(c)]));

  // Far splats first, so nearer ones are painted over them.
  const splats = Array.from({ length: COUNT }, () => {
    const depth = 1 + (FARTHEST - 1) * Math.random() ** 1.4;
    const warm = Math.random() < 0.16;
    return {
      x: spread(1.5 * depth + 0.6),
      depth,
      size: 0.09 + 0.13 * Math.random(),
      alpha: (warm ? 0.5 : 0.34) + 0.25 * Math.random(),
      sprite: sprites[pick(warm ? COAST : SEA)],
      noiseX: spread(1.4),
      noiseY: spread(1.3),
    };
  }).sort((a, b) => b.depth - a.depth);

  // Keeps the farthest, densest splats just below the links and the portrait, never behind them.
  function horizonBelowText() {
    const box = canvas.getBoundingClientRect();
    const lowest = Math.max(...[links, portraitControls].map((e) => e.getBoundingClientRect().bottom));
    return (lowest - box.top) / box.height + 0.03 - NEAR_DROP / FARTHEST;
  }

  let horizon = 0;

  function draw(time, settled) {
    const { width, height } = canvas;
    const unit = Math.max(width, height);
    const scatter = (1 - settled) ** 3;

    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, width, height);

    for (const s of splats) {
      const phase = 1.7 * s.x + 0.5 * time;
      const swell = 0.9 * s.depth - 0.35 * time;
      const lift = 0.07 * Math.sin(phase) + 0.05 * Math.sin(swell);
      const tilt = 0.32 * Math.cos(phase);

      const x = width * (0.5 + s.x / s.depth + scatter * s.noiseX);
      const y = height * (horizon + (NEAR_DROP - lift) / s.depth + scatter * s.noiseY);
      const w = (unit * s.size * 2.4) / s.depth ** 0.8;
      const h = w * (0.3 + 0.5 * scatter);
      const cos = Math.cos(tilt);
      const sin = Math.sin(tilt);

      ctx.globalAlpha = s.alpha * (1 - 0.6 * scatter);
      ctx.setTransform(cos * w, sin * w, -sin * h, cos * h, x, y);
      ctx.drawImage(s.sprite, -0.5, -0.5, 1, 1);
    }
  }

  let frame = 0;
  let last = 0;
  let elapsed = 0;

  function tick(now) {
    frame = requestAnimationFrame(tick);
    const step = now - last;
    if (step < FRAME_MS - 2) return;
    last = now;
    elapsed += Math.min(step, 100);   // no jump after a pause
    draw(elapsed / 1000, Math.min(elapsed / SETTLE_MS, 1));
  }

  new ResizeObserver(() => {
    canvas.width = canvas.clientWidth * RESOLUTION;
    canvas.height = canvas.clientHeight * RESOLUTION;
    horizon = horizonBelowText();
    draw(elapsed / 1000, still ? 1 : Math.min(elapsed / SETTLE_MS, 1));
  }).observe(canvas);

  // Animate only while the masthead is on screen.
  if (!still) {
    new IntersectionObserver(([entry]) => {
      cancelAnimationFrame(frame);
      if (entry.isIntersecting) frame = requestAnimationFrame(tick);
    }).observe(canvas);
  }
})();
