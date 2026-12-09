// Grades the finished tile canvas for the hour: sunlit pixels take the colour of the sun,
// shaded ones the colour of the sky, and after dark windows and street lamps glow.
// The tiles stay what they are (one baked sun); this pass only multiplies colours and
// adds light, so the palette-quantised look survives.
//
// Inputs: the tile canvas, and a second canvas drawn from the light tiles (public/lights):
//   R, G  windows of homes / of other buildings
//   B     street lamps
// At zoom 1:1 and closer the light tiles hold a random threshold per window; further out
// they hold coverage (see pipeline/lightmap.py), and the same shader reads both.

const VS = `
attribute vec2 p;
varying vec2 uv;
void main() { uv = p * 0.5 + 0.5; uv.y = 1.0 - uv.y; gl_Position = vec4(p, 0.0, 1.0); }`

const FS = `
precision highp float;
varying vec2 uv;
uniform sampler2D uBase;
uniform sampler2D uLight;
uniform vec2 uPx;        // one device pixel in uv
uniform vec3 uSun;
uniform vec3 uAmb;
uniform float uSat;      // colour saturation: the eye loses colour as the light fades
uniform float uMoon;     // lifts the deepest shadows a little at night
uniform float uLights;   // 0 day .. 1 night: lamps and windows
uniform float uHome;     // share of lit windows in homes
uniform float uWork;     // ... in offices, shops, factories
uniform float uThr;      // 1: window texels are thresholds, 0: coverage
uniform float uGain;     // brightness of coverage at far zooms
uniform float uStep;     // level-0 pixel in device pixels (bloom reach)

vec3 windowColour(float v) {
  float h = fract(v * 255.0 * 0.61803);
  if (h < 0.66) return vec3(1.0, 0.78, 0.42);
  if (h < 0.84) return vec3(1.0, 0.89, 0.64);
  if (h < 0.93) return vec3(0.76, 0.87, 1.0);
  return vec3(1.0, 0.62, 0.34);
}

float lit(float v, float f) {      // v: texel (threshold), f: share of lit windows
  if (v < 0.001) return 0.0;
  float t = (v * 255.0 - 1.0) / 254.0;
  return 1.0 - smoothstep(f - 0.035, f, t);
}

void main() {
  vec4 b = texture2D(uBase, uv);
  if (b.a < 0.002) { gl_FragColor = vec4(0.0); return; }
  vec3 c = b.rgb / b.a;
  float L = dot(c, vec3(0.299, 0.587, 0.114));
  float sunlit = smoothstep(0.3, 0.62, L);
  vec3 g = c * mix(uAmb, uSun, sunlit);
  g = mix(vec3(dot(g, vec3(0.299, 0.587, 0.114))), g, uSat);
  g += (1.0 - g) * vec3(0.016, 0.024, 0.048) * uMoon;

  if (uLights > 0.002) {
    vec4 m = texture2D(uLight, uv);
    vec3 add = vec3(0.0);
    float win = 0.0;
    vec3 wc = vec3(1.0, 0.78, 0.42);
    if (uThr > 0.5) {
      float a = lit(m.r, uHome), k = lit(m.g, uWork);
      win = max(a, k);
      wc = windowColour(a >= k ? m.r : m.g);
      if (uStep > 1.5) {         // a little spill onto the wall around a lit window
        vec2 d = uPx * uStep;
        float s = 0.0;
        vec4 n0 = texture2D(uLight, uv + vec2(d.x, 0.0));
        vec4 n1 = texture2D(uLight, uv - vec2(d.x, 0.0));
        vec4 n2 = texture2D(uLight, uv + vec2(0.0, d.y));
        vec4 n3 = texture2D(uLight, uv - vec2(0.0, d.y));
        s += max(lit(n0.r, uHome), lit(n0.g, uWork)) + max(lit(n1.r, uHome), lit(n1.g, uWork));
        s += max(lit(n2.r, uHome), lit(n2.g, uWork)) + max(lit(n3.r, uHome), lit(n3.g, uWork));
        add += vec3(1.0, 0.7, 0.4) * s * 0.07 * (1.0 - win);
      }
    } else {
      win = clamp((m.r * uHome + m.g * uWork) * uGain, 0.0, 1.0);
      wc = vec3(1.0, 0.8, 0.46);
    }
    g = mix(g, wc * (0.92 + 0.3 * L), win * uLights);
    // street lamps: head, pole, and a pool of light that only touches the ground
    float lamp = clamp(pow(m.b, 1.25) * (uThr > 0.5 ? 0.85 : uGain * 0.95), 0.0, 1.0);
    g *= 1.0 - 0.45 * lamp * uLights;            // warm light replaces some of the blue ambient
    add += vec3(1.0, 0.72, 0.34) * lamp * 1.1;
    g += add * uLights;
  }
  gl_FragColor = vec4(clamp(g, 0.0, 1.0) * b.a, b.a);
}`

// Sprites (trains, road vehicles): quads cut from an atlas, graded like the map around them. The colour
// atlas is premultiplied; the meta atlas marks window glass (R 255) or body paint (R 128), lamps (G) and
// the sunlit side (B).
const SVS = `
attribute vec2 pos;
attribute vec2 uv;
attribute vec2 aux;
attribute vec3 cov;
uniform vec2 uView;
uniform vec2 uAtlas;
uniform vec3 uPal[16];
varying vec2 vUv;
varying vec2 vAux;
varying vec3 vCov;
varying vec3 vTint;
void main() {
  vUv = uv / uAtlas;
  vAux = aux;
  vCov = cov;
  float ti = floor(mod(aux.x, 64.0) / 4.0);
  vTint = vec3(1.0);
  for (int i = 0; i < 16; i++) if (float(i) == ti) vTint = uPal[i];
  gl_Position = vec4(pos.x / uView.x * 2.0 - 1.0, 1.0 - pos.y / uView.y * 2.0, 0.0, 1.0);
}`

const SFS = `
precision highp float;
varying vec2 vUv;
varying vec2 vAux;
varying vec3 vCov;
varying vec3 vTint;
uniform sampler2D uCol;
uniform sampler2D uMeta;
uniform sampler2D uCov;
uniform float uCovH;
uniform vec3 uSun;
uniform vec3 uAmb;
uniform float uSat;
uniform float uMoon;
uniform float uLights;
void main() {
  vec4 c = texture2D(uCol, vUv);
  if (c.a < 0.02) discard;
  vec4 m = texture2D(uMeta, vUv);
  if (m.a > 0.0) {                                    // under a roof or behind a wall: the map is in front
    float s = max(vCov.y + vCov.z * (m.a * 255.0 - 1.0) / 254.0, 0.0);
    float i = floor(s);
    float r = floor(i / 4096.0);
    if (texture2D(uCov, vec2((i - r * 4096.0 + 0.5) / 4096.0, (vCov.x + r + 0.5) / uCovH)).r > 0.5) discard;
  }
  // aux.x = mode + 4 * colour + 512 * braking. Modes 0..2: train car (plain, head end, tail end); 3: road vehicle.
  // Christmas market and deer: 64 + 128 pool of lamp light + 256 lights on + 512 open (see market.js)
  if (vAux.x >= 64.0 && mod(floor(vAux.x / 64.0), 2.0) > 0.5) {
    float fl = floor(vAux.x / 128.0);
    if (mod(fl, 2.0) > 0.5) {                         // light on the ground, added to the map
      gl_FragColor = vec4(c.rgb * (0.42 * uLights * vAux.y), 0.0);
      return;
    }
    float on = mod(floor(fl / 2.0), 2.0), open = step(512.0, vAux.x);
    vec3 mb = c.rgb / c.a;
    vec3 mg = mb * mix(uAmb, uSun, m.b);
    mg = mix(vec3(dot(mg, vec3(0.299, 0.587, 0.114))), mg, uSat);
    mg += (1.0 - mg) * vec3(0.016, 0.024, 0.048) * uMoon;
    float counter = clamp(1.0 - abs(m.r - 0.502) * 4.0, 0.0, 1.0);
    mg = mix(mg, mg * vec3(0.42, 0.46, 0.44), counter * (1.0 - open));                 // shutters down
    mg = mix(mg, vec3(1.0, 0.8, 0.5) * (0.85 + 0.15 * mb.r), counter * open * uLights * 0.92);
    float bulb = smoothstep(0.7, 0.95, m.r) * on;
    mg = mix(mg, vec3(1.0, 0.9, 0.64), bulb * min(1.0, 0.18 + uLights));
    float ma = c.a * vAux.y;
    gl_FragColor = vec4(clamp(mg, 0.0, 1.0) * ma, ma);
    return;
  }
  float mode = mod(vAux.x, 4.0);
  bool road = mode > 2.5;
  vec3 base = c.rgb / c.a;
  float paint = road ? clamp(1.0 - abs(m.r - 0.502) * 4.0, 0.0, 1.0) : 0.0;
  base = mix(base, base * vTint, paint);
  vec3 g = base * mix(uAmb, uSun, m.b);
  g = mix(vec3(dot(g, vec3(0.299, 0.587, 0.114))), g, uSat);
  g += (1.0 - g) * vec3(0.016, 0.024, 0.048) * uMoon;
  float glow = road ? smoothstep(0.7, 0.95, m.r) : clamp(m.r * 1.2, 0.0, 1.0);
  glow *= 1.0 - step(1024.0, vAux.x);                                                   // + 1024: lights off (a moored ship)
  g = mix(g, vec3(1.0, 0.88, 0.62), glow * uLights * 0.94);                              // lit saloons, taxi signs
  if (road) {
    if (m.g > 0.75) g = mix(g, vec3(1.0, 0.97, 0.86), 0.8 + 0.2 * uLights);              // headlights
    else if (m.g > 0.3) g = mix(vec3(0.5, 0.07, 0.06), vec3(1.0, 0.13, 0.09), max(uLights, step(512.0, vAux.x)));
  } else if (m.g > 0.75) {
    if (mode > 0.5 && mode < 1.5) g = vec3(1.0, 0.97, 0.86);                             // headlights, always on
    else if (mode > 1.5) g = mix(vec3(0.78, 0.06, 0.05), vec3(1.0, 0.12, 0.08), uLights);
  }
  float a = c.a * vAux.y;
  gl_FragColor = vec4(clamp(g, 0.0, 1.0) * a, a);
}`

function compile(gl, type, src) {
  const s = gl.createShader(type)
  gl.shaderSource(s, src)
  gl.compileShader(s)
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s))
  return s
}

export class Light {
  // Returns null when WebGL is unavailable; the caller then paints the tile canvas as it is.
  static create(canvas) {
    try {
      const gl = canvas.getContext('webgl', { alpha: true, premultipliedAlpha: true, antialias: false, depth: false, stencil: false })
      return gl ? new Light(canvas, gl) : null
    } catch (e) {
      return null
    }
  }

  constructor(canvas, gl) {
    this.c = canvas
    this.gl = gl
    this.lost = false
    canvas.addEventListener('webglcontextlost', ev => { ev.preventDefault(); this.lost = true })
    canvas.addEventListener('webglcontextrestored', () => { this.setup(); this.lost = false; this.onRestore && this.onRestore() })
    this.setup()
  }

  setup() {
    const { gl } = this
    this.prog = this.link(VS, FS)
    gl.useProgram(this.prog)
    this.tri = gl.createBuffer()
    gl.bindBuffer(gl.ARRAY_BUFFER, this.tri)
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW)
    this.u = {}
    for (const n of ['uBase', 'uLight', 'uPx', 'uSun', 'uAmb', 'uSat', 'uMoon', 'uLights', 'uHome', 'uWork', 'uThr', 'uGain', 'uStep'])
      this.u[n] = gl.getUniformLocation(this.prog, n)
    this.tex = [0, 1, 2, 3, 4].map(i => {
      const t = gl.createTexture()
      gl.activeTexture(gl.TEXTURE0 + i)
      gl.bindTexture(gl.TEXTURE_2D, t)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
      return t
    })
    gl.uniform1i(this.u.uBase, 0)
    gl.uniform1i(this.u.uLight, 1)
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true)
    gl.disable(gl.BLEND)
    this.sprog = null
    if (this.atlas) this.uploadAtlas(this.atlas)
    if (this.cover) this.uploadCover(this.cover)
  }

  link(vs, fs) {
    const { gl } = this
    const prog = gl.createProgram()
    gl.attachShader(prog, compile(gl, gl.VERTEX_SHADER, vs))
    gl.attachShader(prog, compile(gl, gl.FRAGMENT_SHADER, fs))
    gl.linkProgram(prog)
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog))
    return prog
  }

  // Body colours of road vehicles: 16 RGB triples, 0..1 (index 0 is white: trains are not tinted).
  setPalette(rgb) { this.palette = new Float32Array(rgb) }

  // Train sprites: { width, height (powers of two), col, meta } as bytes, colour premultiplied.
  // Where a roof hides the track: { width, height, data } bytes, one per metre of route (see trains.js).
  uploadCover(c) {
    const { gl } = this
    this.cover = c
    gl.activeTexture(gl.TEXTURE0 + 4)
    gl.bindTexture(gl.TEXTURE_2D, this.tex[4])
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false)
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1)
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.LUMINANCE, c.width, c.height, 0, gl.LUMINANCE, gl.UNSIGNED_BYTE, c.data)
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4)
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true)
  }

  uploadAtlas(a) {
    const { gl } = this
    this.atlas = a
    if (!this.sprog) {
      const p = this.sprog = this.link(SVS, SFS)
      this.su = {}
      for (const n of ['uView', 'uAtlas', 'uCol', 'uMeta', 'uCov', 'uCovH', 'uSun', 'uAmb', 'uSat', 'uMoon', 'uLights', 'uPal']) this.su[n] = gl.getUniformLocation(p, n)
      this.sbuf = gl.createBuffer()
      this.sloc = ['pos', 'uv', 'aux', 'cov'].map(n => gl.getAttribLocation(p, n))
    }
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false)
    for (const [unit, data] of [[2, a.col], [3, a.meta]]) {
      gl.activeTexture(gl.TEXTURE0 + unit)
      gl.bindTexture(gl.TEXTURE_2D, this.tex[unit])
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, a.width, a.height, 0, gl.RGBA, gl.UNSIGNED_BYTE, data)
      gl.generateMipmap(gl.TEXTURE_2D)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST)
    }
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true)
  }

  upload(unit, canvas) {
    const { gl } = this
    gl.activeTexture(gl.TEXTURE0 + unit)
    gl.bindTexture(gl.TEXTURE_2D, this.tex[unit])
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, canvas)
  }

  // p: { sun, amb, sat, moon, lights, home, work, thr, gain, step }; sprites: { data, count } or null
  render(p, w, h, sprites) {
    if (this.lost) return
    const { gl, u } = this
    if (this.c.width !== w || this.c.height !== h) { this.c.width = w; this.c.height = h }
    gl.viewport(0, 0, w, h)
    gl.useProgram(this.prog)
    gl.disable(gl.BLEND)
    gl.bindBuffer(gl.ARRAY_BUFFER, this.tri)
    const loc = gl.getAttribLocation(this.prog, 'p')
    gl.enableVertexAttribArray(loc)
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0)
    gl.uniform2f(u.uPx, 1 / w, 1 / h)
    gl.uniform3fv(u.uSun, p.sun)
    gl.uniform3fv(u.uAmb, p.amb)
    gl.uniform1f(u.uSat, p.sat)
    gl.uniform1f(u.uMoon, p.moon)
    gl.uniform1f(u.uLights, p.lights)
    gl.uniform1f(u.uHome, p.home)
    gl.uniform1f(u.uWork, p.work)
    gl.uniform1f(u.uThr, p.thr)
    gl.uniform1f(u.uGain, p.gain)
    gl.uniform1f(u.uStep, p.step)
    gl.drawArrays(gl.TRIANGLES, 0, 3)
    gl.disableVertexAttribArray(loc)
    if (sprites && sprites.count && this.sprog) this.drawSprites(sprites, p, w, h)
  }

  drawSprites({ data, count }, p, w, h) {
    const { gl, su } = this
    gl.useProgram(this.sprog)
    gl.enable(gl.BLEND)
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA)
    gl.bindBuffer(gl.ARRAY_BUFFER, this.sbuf)
    gl.bufferData(gl.ARRAY_BUFFER, data.subarray(0, count * 9), gl.DYNAMIC_DRAW)
    const [lp, lu, la, lc] = this.sloc
    gl.enableVertexAttribArray(lp); gl.vertexAttribPointer(lp, 2, gl.FLOAT, false, 36, 0)
    gl.enableVertexAttribArray(lu); gl.vertexAttribPointer(lu, 2, gl.FLOAT, false, 36, 8)
    gl.enableVertexAttribArray(la); gl.vertexAttribPointer(la, 2, gl.FLOAT, false, 36, 16)
    gl.enableVertexAttribArray(lc); gl.vertexAttribPointer(lc, 3, gl.FLOAT, false, 36, 24)
    gl.uniform2f(su.uView, w, h)
    gl.uniform2f(su.uAtlas, this.atlas.width, this.atlas.height)
    gl.uniform1i(su.uCol, 2)
    gl.uniform1i(su.uMeta, 3)
    gl.uniform1i(su.uCov, 4)
    gl.uniform1f(su.uCovH, this.cover ? this.cover.height : 1)
    gl.uniform3fv(su.uSun, p.sun)
    gl.uniform3fv(su.uAmb, p.amb)
    gl.uniform1f(su.uSat, p.sat)
    gl.uniform1f(su.uMoon, p.moon)
    gl.uniform1f(su.uLights, p.lights)
    if (this.palette) gl.uniform3fv(su.uPal, this.palette)
    gl.drawArrays(gl.TRIANGLES, 0, count)
    gl.disableVertexAttribArray(lp); gl.disableVertexAttribArray(lu); gl.disableVertexAttribArray(la); gl.disableVertexAttribArray(lc)
    gl.disable(gl.BLEND)
  }
}
