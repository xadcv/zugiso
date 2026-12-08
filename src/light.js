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
    const prog = gl.createProgram()
    gl.attachShader(prog, compile(gl, gl.VERTEX_SHADER, VS))
    gl.attachShader(prog, compile(gl, gl.FRAGMENT_SHADER, FS))
    gl.linkProgram(prog)
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog))
    gl.useProgram(prog)
    this.prog = prog
    const buf = gl.createBuffer()
    gl.bindBuffer(gl.ARRAY_BUFFER, buf)
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW)
    const loc = gl.getAttribLocation(prog, 'p')
    gl.enableVertexAttribArray(loc)
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0)
    this.u = {}
    for (const n of ['uBase', 'uLight', 'uPx', 'uSun', 'uAmb', 'uSat', 'uMoon', 'uLights', 'uHome', 'uWork', 'uThr', 'uGain', 'uStep'])
      this.u[n] = gl.getUniformLocation(prog, n)
    this.tex = [0, 1].map(i => {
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
  }

  upload(unit, canvas) {
    const { gl } = this
    gl.activeTexture(gl.TEXTURE0 + unit)
    gl.bindTexture(gl.TEXTURE_2D, this.tex[unit])
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, canvas)
  }

  // p: { sun, amb, sat, moon, lights, home, work, thr, gain, step }
  render(p, w, h) {
    if (this.lost) return
    const { gl, u } = this
    if (this.c.width !== w || this.c.height !== h) { this.c.width = w; this.c.height = h }
    gl.viewport(0, 0, w, h)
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
  }
}
