/* The listening orb: one fullscreen WebGL fragment shader. Colours and energy ease toward the current emotion. */
(() => {
  const canvas = document.getElementById("orb");
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const gl = canvas.getContext("webgl", { antialias: false, alpha: true, powerPreference: "low-power" });

  // hue families: [colourA, colourB, energy 0..1]
  const FAMILY = {
    warm:  [[0.96, 0.68, 0.36], [0.82, 0.30, 0.42], 0.55],
    calm:  [[0.36, 0.78, 0.74], [0.24, 0.42, 0.78], 0.25],
    blue:  [[0.30, 0.38, 0.80], [0.40, 0.24, 0.58], 0.18],
    hot:   [[0.95, 0.30, 0.22], [0.62, 0.10, 0.28], 0.95],
    tense: [[0.66, 0.46, 0.98], [0.20, 0.30, 0.86], 0.75],
  };
  const OF = {
    joy: "warm", amusement: "warm", excitement: "warm", optimism: "warm", pride: "warm", love: "warm",
    admiration: "warm", gratitude: "warm", relief: "warm",
    neutral: "calm", approval: "calm", realization: "calm", curiosity: "calm", caring: "calm", desire: "calm",
    sadness: "blue", grief: "blue", disappointment: "blue", remorse: "blue", embarrassment: "blue",
    anger: "hot", annoyance: "hot", disapproval: "hot", disgust: "hot",
    fear: "tense", nervousness: "tense", confusion: "tense", surprise: "tense",
  };
  const hex = (c) => "#" + c.map((v) => Math.round(v * 255).toString(16).padStart(2, "0")).join("");

  const cur = { a: [...FAMILY.warm[0]], b: [...FAMILY.warm[1]], e: 0.4, x: 0, y: 0, s: 1 };
  const tgt = { a: [...FAMILY.warm[0]], b: [...FAMILY.warm[1]], e: 0.4, x: 0, y: 0, s: 1 };

  function applyCss() {
    document.documentElement.style.setProperty("--a", hex(cur.a));
    document.documentElement.style.setProperty("--b", hex(cur.b));
  }

  function setEmotion(label) {
    const f = FAMILY[OF[label] || "calm"];
    tgt.a = [...f[0]]; tgt.b = [...f[1]]; tgt.e = f[2];
    if (!gl || reduced) { cur.a = [...tgt.a]; cur.b = [...tgt.b]; cur.e = tgt.e; applyCss(); draw(0); }
  }
  function setPos(x, y, s) { tgt.x = x; tgt.y = y; if (s) tgt.s = s; }

  window.Orb = { setEmotion, setPos, labels: Object.keys(OF) };
  if (!gl) { canvas.style.display = "none"; return; } // CSS gradient on <body> is the fallback

  const vert = "attribute vec2 p; void main(){ gl_Position = vec4(p, 0., 1.); }";
  const frag = `
  precision mediump float;
  uniform vec2 uRes; uniform float uTime; uniform vec3 uA; uniform vec3 uB; uniform float uE; uniform vec2 uPos; uniform float uS;
  float h(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
  float n(vec2 p){ vec2 i = floor(p), f = fract(p); f = f*f*(3.-2.*f);
    return mix(mix(h(i), h(i+vec2(1,0)), f.x), mix(h(i+vec2(0,1)), h(i+vec2(1,1)), f.x), f.y); }
  float fbm(vec2 p){ float v = 0., a = .5; for(int i=0;i<4;i++){ v += a*n(p); p = p*2.03 + 7.1; a *= .5; } return v; }
  void main(){
    vec2 uv = (gl_FragCoord.xy - .5*uRes) / min(uRes.x, uRes.y);
    vec2 p = (uv - uPos) / uS;
    float t = uTime * (.15 + .5*uE);
    float ang = atan(p.y, p.x);
    float wob = fbm(vec2(cos(ang), sin(ang)) * (1.2 + 1.6*uE) + t) - .5;
    float r = length(p) + wob * (.10 + .22*uE);
    // smoothstep needs edge0 < edge1 (reversed edges are undefined in GLSL and render nothing on ANGLE)
    float body = 1. - smoothstep(.22, .46, r);
    float halo = (1. - smoothstep(.1, 1.1, length(p))) * .35;
    float g = fbm(p*2.2 + vec2(t, -t*.7));
    vec3 col = mix(uA, uB, clamp(g*1.3 + p.y*.6 + .1, 0., 1.));
    col += .25 * pow(max(0., 1. - length(p - vec2(-.12, .14)) * 2.4), 2.);
    float a = clamp(body + halo * .6, 0., 1.);
    gl_FragColor = vec4(col * a, a * .92);
  }`;

  const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; };
  const prog = gl.createProgram();
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, vert));
  gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, frag));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) { canvas.style.display = "none"; return; }
  gl.useProgram(prog);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(prog, "p");
  gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  const U = Object.fromEntries(["uRes", "uTime", "uA", "uB", "uE", "uPos", "uS"].map((k) => [k, gl.getUniformLocation(prog, k)]));

  function resize() {
    // The orb is a soft blur, so render at half resolution and let CSS stretch it: 4x fewer pixels to shade.
    const scale = 0.5;
    canvas.width = Math.max(2, Math.floor(innerWidth * scale));
    canvas.height = Math.max(2, Math.floor(innerHeight * scale));
    gl.viewport(0, 0, canvas.width, canvas.height);
  }
  addEventListener("resize", () => { resize(); draw(0); });
  resize();

  const mix = (a, b, k) => a + (b - a) * k;
  function draw(time) {
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniform2f(U.uRes, canvas.width, canvas.height);
    gl.uniform1f(U.uTime, time);
    gl.uniform3fv(U.uA, cur.a); gl.uniform3fv(U.uB, cur.b);
    gl.uniform1f(U.uE, cur.e);
    const wide = canvas.width / canvas.height > 1;
    gl.uniform2f(U.uPos, cur.x + (wide ? 0.28 : 0), cur.y + (wide ? 0.04 : 0.32)); // portrait: park it above the copy
    gl.uniform1f(U.uS, cur.s * (wide ? 1 : 0.7));
    gl.drawArrays(gl.TRIANGLES, 0, 3); // one oversized triangle covers the viewport
  }

  let last = 0;
  function frame(ms) {
    const k = Math.min((ms - last) / 1000 * 2.2, 1); last = ms;
    for (let i = 0; i < 3; i++) { cur.a[i] = mix(cur.a[i], tgt.a[i], k); cur.b[i] = mix(cur.b[i], tgt.b[i], k); }
    cur.e = mix(cur.e, tgt.e, k); cur.x = mix(cur.x, tgt.x, k); cur.y = mix(cur.y, tgt.y, k); cur.s = mix(cur.s, tgt.s, k);
    applyCss();
    draw(ms / 1000);
    requestAnimationFrame(frame);
  }
  draw(0);
  if (!reduced) {
    requestAnimationFrame(frame);
    document.addEventListener("visibilitychange", () => { last = performance.now(); });
  }
})();
