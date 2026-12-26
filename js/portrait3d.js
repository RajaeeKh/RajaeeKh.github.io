// The portrait that opens into its own 3D point cloud (assets from tools/build_portrait.py).
// Every point is one photo pixel pushed out to its depth; the vertex shader does all the work,
// so there are no point buffers to build, upload or keep in memory.
(() => {
  const OPEN_DELAY_MS = 900;
  const OPEN_MS = 3200;
  const SWAY_FRAME_MS = 1000 / 30;
  const RESOLUTION = 2;                    // canvas pixels per CSS pixel: smooth on plain screens, enough on dense ones
  const FACE = [212, 510];                 // where the opening wave starts, in grid pixels
  const PIVOT = [-0.03, 0.04, 0.3];        // the view turns around a point just behind the person
  const SWAY = [0.06, 0.02];               // idle turn, in radians: sideways, up and down
  const LIMIT = [0.17, 0.08];              // a drag approaches this turn but never passes it
  const DRAG = 0.0025;                     // radians per CSS pixel

  const VERTEX = `#version 300 es
    precision highp float;
    uniform sampler2D depthMap, photo;
    uniform vec2 focal, center, inverseDepth, canvasSize, origin, turn, face;
    uniform vec3 pivot;
    uniform float levels, scale, open, reach, photoLod;
    uniform int stride;                    // 1 draws every pixel, 2 every 2nd one in both directions
    out vec4 color;

    const vec4 NOWHERE = vec4(2.0, 2.0, 2.0, 1.0);

    float noise(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }

    vec3 turned(vec3 p, vec2 angle) {
      vec2 c = cos(angle), s = sin(angle);
      p = vec3(p.x, c.y * p.y - s.y * p.z, s.y * p.y + c.y * p.z);
      return vec3(c.x * p.x + s.x * p.z, p.y, c.x * p.z - s.x * p.x);
    }

    void main() {
      ivec2 grid = textureSize(depthMap, 0);
      int cols = grid.x / stride;
      vec2 cell = vec2(gl_VertexID % cols, gl_VertexID / cols);
      vec2 jitter = vec2(noise(cell + 3.0), noise(cell + 11.0));   // a regular grid would show moire
      vec2 pixel = floor((cell + jitter) * float(stride));
      vec3 texel = texelFetch(depthMap, ivec2(pixel), 0).rgb * 255.0;
      float level = floor(texel.r + 0.5) * 256.0 + floor(texel.g + 0.5);

      // The wave: 0 is still photo, 1 is fully open.
      float opened = smoothstep(0.0, 0.35, open * 1.35 - distance(pixel, face) / reach);

      if (level < 0.5 || opened <= 0.0) {
        gl_Position = NOWHERE;
        return;
      }

      float z = 1.0 / mix(inverseDepth.x, inverseDepth.y, (level - 1.0) / (levels - 1.0));
      vec3 p = turned(vec3((pixel - center) / focal, 1.0) * z - pivot, turn * opened) + pivot;
      vec2 shown = p.xy / p.z * focal + center;
      float flight = sin(3.14159 * opened);
      shown += flight * 26.0 * (vec2(noise(pixel + 7.0), noise(pixel + 19.0)) - 0.5);

      vec2 at = (origin + (shown + 0.5 + (jitter - 0.5) * opened) * scale) / canvasSize * 2.0 - 1.0;

      // Thin the cloud out towards its edges, and beside the gaps that open up as it turns.
      vec2 photoEdge = min(pixel, vec2(grid) - pixel) / vec2(grid);
      vec2 canvasEdge = 0.8 * (1.0 - abs(at));
      vec2 edge = min(photoEdge, canvasEdge);
      float inside = smoothstep(0.0, 0.11, min(edge.x, edge.y));
      float turning = smoothstep(0.0, 0.05, length(turn * opened));
      float solid = inside * mix(1.0, smoothstep(-0.1, 1.0, texel.b / 255.0), turning);
      if (noise(pixel) > solid) {
        gl_Position = NOWHERE;
        return;
      }

      gl_Position = vec4(at.x, -at.y, clamp(p.z / 2.0, 0.0, 1.0) * 2.0 - 1.0, 1.0);
      float settledSize = mix(1.75, 1.3, smoothstep(0.25, 0.6, z));   // the person solid, the courtyard airy
      gl_PointSize = float(stride) * scale * z / p.z * mix(1.9, settledSize, opened) * mix(0.6, 1.0, inside);
      color = vec4(textureLod(photo, (pixel + 0.5) / vec2(grid), photoLod).rgb, smoothstep(0.0, 0.25, opened));
    }`;

  const FRAGMENT = `#version 300 es
    precision mediump float;
    in vec4 color;
    out vec4 result;
    void main() {
      float radius = 2.0 * length(gl_PointCoord - 0.5);
      float alpha = color.a * (1.0 - smoothstep(0.75, 1.05, radius));
      if (alpha < 0.05) discard;
      result = vec4(color.rgb * alpha, alpha);
    }`;

  const view = document.querySelector(".portrait-view");
  const photo = view.querySelector("img");
  const canvas = view.querySelector("canvas");
  const controls = document.querySelector(".portrait-controls");
  const [photoButton, cloudButton] = controls.querySelectorAll("button");
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const soften = (value, limit) => limit * Math.tanh(value / limit);
  const smooth = (t) => t * t * (3 - 2 * t);

  async function loadImage(src) {
    const image = new Image();
    image.src = src;
    await image.decode();
    return image;
  }

  function createProgram(gl) {
    const program = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    return program;
  }

  function addTexture(gl, unit, image, minFilter) {
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, minFilter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  }

  // Sets everything that never changes, and returns resize() and draw().
  function createRenderer(gl, depth, camera) {
    const program = createProgram(gl);
    const at = (name) => gl.getUniformLocation(program, name);
    const { naturalWidth: cols, naturalHeight: rows } = depth;
    const reach = Math.hypot(Math.max(FACE[0], cols - FACE[0]), Math.max(FACE[1], rows - FACE[1]));
    let count = 0;

    gl.useProgram(program);
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
    addTexture(gl, 0, depth, gl.NEAREST);
    addTexture(gl, 1, photo, gl.LINEAR_MIPMAP_LINEAR);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.uniform1i(at("depthMap"), 0);
    gl.uniform1i(at("photo"), 1);
    gl.uniform2fv(at("focal"), camera.focal);
    gl.uniform2fv(at("center"), camera.center);
    gl.uniform2fv(at("inverseDepth"), camera.inverseDepth);
    gl.uniform1f(at("levels"), camera.levels);
    gl.uniform3fv(at("pivot"), PIVOT);
    gl.uniform2fv(at("face"), FACE);
    gl.uniform1f(at("reach"), reach);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.SAMPLE_ALPHA_TO_COVERAGE);

    const openAt = at("open");
    const turnAt = at("turn");

    return {
      // The cloud lands exactly on the photo, wherever the stylesheet puts it.
      resize() {
        const canvasBox = canvas.getBoundingClientRect();
        const photoBox = photo.getBoundingClientRect();
        const scale = photoBox.width / cols;           // CSS pixels per photo pixel
        const left = photoBox.left - canvasBox.left;
        const top = photoBox.top - canvasBox.top;
        canvas.width = Math.round(canvasBox.width * RESOLUTION);
        canvas.height = Math.round(canvasBox.height * RESOLUTION);
        gl.viewport(0, 0, canvas.width, canvas.height);
        gl.uniform2f(at("canvasSize"), canvas.width, canvas.height);
        gl.uniform2f(at("origin"), left * RESOLUTION, top * RESOLUTION);
        gl.uniform1f(at("scale"), scale * RESOLUTION);

        // On phones the photo has more pixels than the canvas, and a quarter of the points is enough.
        const stride = scale * RESOLUTION < 1 ? 2 : 1;
        count = Math.floor(cols / stride) * Math.floor(rows / stride);
        gl.uniform1i(at("stride"), stride);
        gl.uniform1f(at("photoLod"), Math.log2((stride * photo.naturalWidth) / cols));

        const frameBox = photo.parentElement.getBoundingClientRect();
        view.style.setProperty("--face-x", `${photoBox.left - frameBox.left + FACE[0] * scale}px`);
        view.style.setProperty("--face-y", `${photoBox.top - frameBox.top + FACE[1] * scale}px`);
        view.style.setProperty("--reach", `${reach * scale}px`);
      },
      draw(open, turn) {
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        gl.uniform1f(openAt, open);
        gl.uniform2fv(turnAt, turn);
        gl.drawArrays(gl.POINTS, 0, count);
        view.style.setProperty("--open", open);
      },
    };
  }

  function run(renderer) {
    let wanted = false;          // what the switch asks for: photo or cloud
    let progress = 0;            // 0 is photo, 1 is cloud
    let visible = false;
    let frame = 0;
    let last = 0;
    let swayTime = 0;
    let grabbed = null;
    const held = [0, 0];         // turn asked for by dragging
    const turn = [0, 0];         // turn on screen, following `held` smoothly

    const moving = () => progress !== Number(wanted);
    const settling = () => Math.hypot(held[0] - turn[0], held[1] - turn[1]) > 0.0005;

    function tick(now) {
      frame = requestAnimationFrame(tick);
      const step = now - last;
      const swaying = !moving() && !grabbed && !settling();
      if (swaying && step < SWAY_FRAME_MS - 2) return;
      last = now;
      const elapsed = Math.min(step, 100);   // no jump after a pause

      progress = Math.max(0, Math.min(1, progress + (wanted ? 1 : -1.6) * elapsed / OPEN_MS));
      const follow = 1 - Math.exp(-elapsed / (grabbed ? 60 : 420));
      held.forEach((target, i) => { turn[i] += (target - turn[i]) * follow; });
      if (!still) swayTime += elapsed / 1000;

      renderer.draw(smooth(progress), [
        turn[0] + SWAY[0] * Math.sin(0.55 * swayTime),
        turn[1] + SWAY[1] * Math.sin(0.41 * swayTime),
      ]);
      const idle = !moving() && (progress === 0 || (still && !grabbed && !settling()));
      if (idle) stop();
    }

    function start() {
      if (frame || !visible) return;
      last = performance.now();
      frame = requestAnimationFrame(tick);
    }
    function stop() {
      cancelAnimationFrame(frame);
      frame = 0;
    }

    function show(cloud) {
      wanted = cloud;
      if (still) progress = Number(cloud);
      if (cloud && progress === 0) swayTime = 0;
      view.classList.toggle("is-cloud", cloud);
      photoButton.setAttribute("aria-pressed", !cloud);
      cloudButton.setAttribute("aria-pressed", cloud);
      start();
    }

    function release() {
      grabbed = null;
      held.fill(0);
      start();
    }

    view.addEventListener("pointerdown", (event) => {
      if (!wanted || event.button !== 0) return;
      view.setPointerCapture(event.pointerId);
      grabbed = { x: event.clientX, y: event.clientY, turn: [...turn] };
      start();
    });
    view.addEventListener("pointermove", (event) => {
      if (!grabbed) return;
      held[0] = soften(grabbed.turn[0] + (event.clientX - grabbed.x) * DRAG, LIMIT[0]);
      held[1] = soften(grabbed.turn[1] - (event.clientY - grabbed.y) * DRAG, LIMIT[1]);
    });
    view.addEventListener("pointerup", release);
    view.addEventListener("pointercancel", release);

    let chosen = false;          // once the visitor uses the switch, never open by itself
    photoButton.addEventListener("click", () => { chosen = true; show(false); });
    cloudButton.addEventListener("click", () => { chosen = true; show(true); });

    new ResizeObserver(() => {
      renderer.resize();
      if (progress > 0) start();
    }).observe(view);

    new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      if (!visible) stop();
      else if (moving() || progress > 0) start();
    }).observe(view);

    if (!still) {
      const opener = new IntersectionObserver(([entry]) => {
        if (!entry.isIntersecting) return;
        opener.disconnect();
        setTimeout(() => { if (!chosen) show(true); }, OPEN_DELAY_MS);
      }, { threshold: 0.6 });
      opener.observe(view);
    }

    // If the graphics card drops the canvas, fall back to the plain photo.
    canvas.addEventListener("webglcontextlost", () => {
      stop();
      wanted = false;
      progress = 0;
      view.classList.remove("is-cloud");
      view.style.setProperty("--open", 0);
      controls.classList.remove("is-ready");
      canvas.remove();
    });
  }

  async function init() {
    const gl = canvas.getContext("webgl2", { antialias: true });
    if (!gl) return;
    await photo.decode();        // the photo comes first, the depth never delays it
    const [depth, camera] = await Promise.all([
      loadImage(canvas.dataset.depth),
      fetch(canvas.dataset.camera).then((response) => response.json()),
    ]);
    const renderer = createRenderer(gl, depth, camera);
    renderer.resize();
    run(renderer);
    controls.classList.add("is-ready");
  }

  init().catch((error) => console.warn("Portrait stays a photo:", error));
})();
