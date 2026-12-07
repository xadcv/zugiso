import {
  Cartesian3, Cartesian4, CustomShader, LightingModel, Matrix4, PostProcessStage,
  PostProcessStageSampleMode, TextureUniform, UniformType,
} from 'cesium'
import { extent } from './municipalities'

const surface = /* glsl */ `
vec3 localPosition(FragmentInput fsInput) {
    vec3 position = fsInput.attributes.positionWC - u_origin;
    return vec3(dot(position, u_east), dot(position, u_north), dot(position, u_up));
}

vec3 localNormal(FragmentInput fsInput) {
    vec3 normal = normalize(cross(dFdx(fsInput.attributes.positionEC), dFdy(fsInput.attributes.positionEC)));
    vec3 world = czm_inverseViewRotation * normal;
    return vec3(dot(world, u_east), dot(world, u_north), dot(world, u_up));
}

bool insideCanton(vec3 world) {
    float radius = length(world.xy);
    float theta = atan(world.z * 1.00336409, radius);
    float s = sin(theta), c = cos(theta);
    vec2 position = vec2(atan(world.y, world.x),
                         atan(world.z + 42841.31 * s*s*s, radius - 42697.67 * c*c*c)) * 57.29577951;
    vec2 uv = (position - u_cantonBounds.xy) / u_cantonBounds.zw;
    return all(greaterThanEqual(uv, vec2(0.0))) && all(lessThanEqual(uv, vec2(1.0)))
           && texture(u_cantonMask, uv).a >= 0.5;
}

float grain(vec3 cell) {
    vec3 p = fract(cell * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

float sunlight(vec3 normal) {
    return max(0.0, dot(normalize(vec3(-0.66, -0.48, 0.68)), normal));
}

float shadeStep(float value, float steps) {
    return floor(value * steps + 0.5) / steps;
}
`

const building = /* glsl */ `
void fragmentMain(FragmentInput fsInput, inout czm_modelMaterial material) {
    vec3 p = localPosition(fsInput);
    vec3 n = localNormal(fsInput);
    if (!insideCanton(fsInput.attributes.positionWC)) discard;
    vec3 base = czm_linearToSrgb(material.diffuse);
    float detail = 1.0 - smoothstep(0.56, 1.65, u_scale);

    if (n.z > 0.36) {
        float steep = 1.0 - smoothstep(0.90, 0.99, n.z);
        float warm = smoothstep(0.08, 0.29, base.r - base.b);
        vec3 roof = mix(vec3(0.54, 0.54, 0.52), vec3(0.67, 0.39, 0.27), warm * mix(0.55, 1.0, steep));
        #ifdef HAS_IMAGERY
            // Cesium's drape samples an orthophoto in the actual model's map coordinates.
            vec4 observation = blendBaseColorWithImagery(vec4(0.0));
            vec3 photo = czm_linearToSrgb(observation.rgb);
            float foliage = smoothstep(0.035, 0.13, photo.g - max(photo.r, photo.b));
            float luminance = dot(photo, vec3(0.2126, 0.7152, 0.0722));
            // Pick ink and paper from the observed hue. Keep major value changes such as solar arrays.
            float clay = smoothstep(0.045, 0.20, photo.r - photo.b);
            float glass = smoothstep(0.044, 0.16, photo.b - photo.r);
            float value = shadeStep(smoothstep(0.12, 0.79, luminance), 6.0);
            vec3 cool = mix(vec3(0.29, 0.31, 0.35), vec3(0.79, 0.77, 0.70), value);
            vec3 warmPaper = mix(vec3(0.44, 0.24, 0.18), vec3(0.85, 0.56, 0.37), value);
            vec3 blueGlass = mix(vec3(0.23, 0.36, 0.43), vec3(0.61, 0.72, 0.72), value);
            vec3 paint = mix(mix(cool, warmPaper, clay), blueGlass, glass);
            roof = mix(roof, paint, observation.a * mix(0.94, 0.27, foliage));
        #endif
        vec2 axis = length(n.xy) > 0.08 ? normalize(n.xy) : vec2(1.0, 0.0);
        vec2 across = vec2(-axis.y, axis.x);
        vec3 tower = p - u_zytturm;
        if (length(tower.xy) < 6.2 && tower.z >= 0.0) {
            // The Zytturm's glazed tiles are blue and ivory in the reference photographs.
            float rib = abs(dot(tower.xy, across));
            float band = step(0.45, fract((rib + tower.z * 0.22) / 1.42));
            roof = mix(vec3(0.18, 0.35, 0.52), vec3(0.92, 0.88, 0.73), band);
        }
        float phase = dot(p.xy, axis) / mix(1.8, 0.76, steep);
        float bond = fract(dot(p.xy, across) / 1.25 + mod(floor(phase), 2.0) * 0.5);
        float fineDetail = 1.0 - smoothstep(0.40, 1.04, u_scale);
        float seams = (step(0.86, fract(phase)) + step(0.91, bond) * steep * 0.4) * fineDetail;
        float light = 0.64 + 0.48 * shadeStep(sunlight(n), 5.0);
        vec3 ink = vec3(0.27, 0.24, 0.26);
        material.diffuse = czm_srgbToLinear(clamp(mix(roof * light, ink, seams * 0.17), 0.0, 1.0));
    } else {
        vec3 plaster = vec3(0.82, 0.78, 0.67);
        vec3 sand = vec3(0.70, 0.63, 0.52);
        vec3 wall = mix(plaster, sand, smoothstep(0.08, 0.35, base.r - base.b));
        vec2 alongWall = normalize(vec2(-n.y, n.x) + vec2(0.00001, 0.0));
        vec2 grid = fract(vec2(dot(p.xy, alongWall) / 2.7, (p.z + 0.6) / 3.13));
        float sill = step(0.22, grid.x) * step(grid.x, 0.79) * step(0.22, grid.y) * step(grid.y, 0.30);
        float pane = step(0.31, grid.x) * step(grid.x, 0.69) * step(0.30, grid.y) * step(grid.y, 0.75);
        float mullion = step(0.46, grid.x) * step(grid.x, 0.55);
        wall += sill * detail * 0.13;
        wall = mix(wall, vec3(0.25, 0.29, 0.31), pane * (1.0 - mullion * 0.53) * detail * 0.61);
        vec3 castle = p - u_burgZug;
        if (length(castle.xy) < 12.0 && castle.z >= 0.0) {
            float beam = max(step(0.91, grid.x), step(0.94, grid.y));
            float brace = 1.0 - step(0.055, abs(grid.x - grid.y));
            wall = mix(vec3(0.91, 0.86, 0.71), vec3(0.56, 0.24, 0.20),
                        max(beam, brace * detail));
        }
        wall *= 0.64 + 0.47 * shadeStep(sunlight(n), 4.0);
        material.diffuse = czm_srgbToLinear(clamp(wall, 0.0, 1.0));
    }
}
`

const canopy = /* glsl */ `
float leafCluster(vec3 p, float size) {
    vec3 cell = floor(p / size);
    vec3 shift = vec3(grain(cell), grain(cell.zxy + 13.0), grain(cell.yzx + 28.0));
    vec3 lobe = fract(p / size) - mix(vec3(0.25), vec3(0.75), shift);
    return max(0.0, 1.0 - 1.45 * length(lobe));
}

void fragmentMain(FragmentInput fsInput, inout czm_modelMaterial material) {
    vec3 p = localPosition(fsInput);
    vec3 n = localNormal(fsInput);
    if (!insideCanton(fsInput.attributes.positionWC)) discard;
    vec3 base = czm_linearToSrgb(material.diffuse);
    float tip = smoothstep(-0.38, 0.96, n.z);
    float exposure = sunlight(n) * 0.74 + tip * 0.26;
    float lobes = leafCluster(p, 1.43) * 0.9 + leafCluster(p + 0.57, 0.7) * 0.32;
    float detail = 1.0 - smoothstep(0.68, 2.1, u_scale);
    float light = clamp(shadeStep(exposure + (lobes - 0.50) * detail * 0.67, 5.0), 0.0, 1.0);
    float tint = smoothstep(0.035, 0.31, base.g - base.b);
    vec3 dark = mix(vec3(0.09, 0.23, 0.19), vec3(0.19, 0.29, 0.12), tint);
    vec3 middle = mix(vec3(0.23, 0.40, 0.27), vec3(0.35, 0.46, 0.19), tint);
    vec3 sun = mix(vec3(0.49, 0.60, 0.34), vec3(0.65, 0.69, 0.30), tint);
    vec3 foliage = mix(mix(dark, middle, min(light * 2.0, 1.0)), sun, max(0.0, 2.0 * light - 1.0));
    float bark = smoothstep(0.04, 0.19, base.r - base.g);
    vec3 trunk = mix(vec3(0.25, 0.19, 0.13), vec3(0.49, 0.36, 0.23), light);
    material.diffuse = czm_srgbToLinear(mix(foliage, trunk, bark));
}
`

const illustration = /* glsl */ `
uniform sampler2D colorTexture;
uniform sampler2D depthTexture;
uniform float u_pixelSize;
uniform float u_groundScale;
in vec2 v_textureCoordinates;

vec2 depthEdges(vec2 uv, vec2 pixel, float center) {
    float left = czm_readDepth(depthTexture, uv - vec2(pixel.x, 0.0));
    float right = czm_readDepth(depthTexture, uv + vec2(pixel.x, 0.0));
    float below = czm_readDepth(depthTexture, uv - vec2(0.0, pixel.y));
    float above = czm_readDepth(depthTexture, uv + vec2(0.0, pixel.y));
    float span = czm_currentFrustum.y - czm_currentFrustum.x;
    float scale = max(0.24, u_groundScale);
    float crease = max(abs(2.0 * center - left - right), abs(2.0 * center - above - below)) * span;
    float contact = max(0.0, center - min(left, below)) * span;
    return vec2(smoothstep(1.9 * scale, 4.6 * scale, crease),
                smoothstep(2.4 * scale, 7.0 * scale, contact))
           * (1.0 - smoothstep(2.1, 4.9, scale));
}

void main() {
    vec2 resolution = vec2(textureSize(colorTexture, 0));
    vec2 cell = floor(v_textureCoordinates * resolution / u_pixelSize);
    vec2 uv = (cell + 0.5) * u_pixelSize / resolution;
    float depth = czm_readDepth(depthTexture, uv);
    vec3 rgb = texture(colorTexture, uv).rgb;
    float luminance = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
    float chroma = max(max(rgb.r, rgb.g), rgb.b) - min(min(rgb.r, rgb.g), rgb.b);
    float shadow = (1.0 - smoothstep(0.10, 0.42, luminance))
                   * (1.0 - smoothstep(0.025, 0.15, chroma));
    vec3 paint = rgb + vec3(0.015, 0.064, 0.075) * shadow;
    paint = mix(paint, floor(paint * 17.0 + 0.5) / 17.0, 0.46);
    vec2 edges = depthEdges(uv, vec2(u_pixelSize) / resolution, depth);
    paint = mix(paint, paint * vec3(0.54, 0.49, 0.58), max(edges.x * 0.38, edges.y * 0.68));
    paint = floor(clamp(paint, 0.0, 1.0) * 34.0 + 0.5) / 34.0;
    out_FragColor = vec4(paint, 1.0);
}
`

function cantonTexture(polygons) {
  const { west, south, east, north } = extent(polygons)
  const canvas = document.createElement('canvas')
  canvas.width = 3072
  canvas.height = 2048
  const context = canvas.getContext('2d')
  context.fillStyle = '#fff'
  context.beginPath()
  for (const polygon of polygons) for (const ring of polygon) {
    ring.forEach(([lon, lat], index) => {
      const x = (lon - west) / (east - west) * canvas.width
      // TextureUniform reads rows from south to north.
      const y = (lat - south) / (north - south) * canvas.height
      if (!index) context.moveTo(x, y)
      else context.lineTo(x, y)
    })
    context.closePath()
  }
  context.fill('evenodd')
  const { width, height } = canvas
  const data = context.getImageData(0, 0, width, height).data
  return {
    bounds: new Cartesian4(west, south, east - west, north - south),
    mask: new TextureUniform({ typedArray: new Uint8Array(data.buffer), width, height, repeat: false }),
  }
}

export function createPixelArt(scene, origin, frame) {
  const placeholder = new TextureUniform({ typedArray: new Uint8Array(4), width: 1, height: 1 })
  function axis(vector) {
    return Matrix4.multiplyByPointAsVector(frame, vector, new Cartesian3())
  }

  function localLandmark(longitude, latitude, height) {
    const world = Cartesian3.fromDegrees(longitude, latitude, height)
    return Matrix4.multiplyByPoint(Matrix4.inverseTransformation(frame, new Matrix4()), world, new Cartesian3())
  }

  function material(fragment, landmarkUniforms = {}) {
    return new CustomShader({
      lightingModel: LightingModel.UNLIT,
      uniforms: {
        u_origin: { type: UniformType.VEC3, value: origin },
        u_east: { type: UniformType.VEC3, value: axis(Cartesian3.UNIT_X) },
        u_north: { type: UniformType.VEC3, value: axis(Cartesian3.UNIT_Y) },
        u_up: { type: UniformType.VEC3, value: axis(Cartesian3.UNIT_Z) },
        u_scale: { type: UniformType.FLOAT, value: 1 },
        u_cantonBounds: { type: UniformType.VEC4, value: new Cartesian4(0, 0, 1, 1) },
        u_cantonMask: { type: UniformType.SAMPLER_2D, value: placeholder },
        ...landmarkUniforms,
      },
      fragmentShaderText: surface + fragment,
    })
  }

  const buildings = material(building, {
    u_zytturm: { type: UniformType.VEC3, value: localLandmark(8.51514466, 47.16611650, 444) },
    u_burgZug: { type: UniformType.VEC3, value: localLandmark(8.51674079, 47.16513562, 444) },
  })
  const trees = material(canopy)
  const pixels = scene.postProcessStages.add(new PostProcessStage({
    fragmentShader: illustration,
    sampleMode: PostProcessStageSampleMode.NEAREST,
    uniforms: { u_pixelSize: 1, u_groundScale: 1 },
  }))

  return {
    buildings,
    trees,
    setCanton(polygons) {
      const { mask, bounds } = cantonTexture(polygons)
      for (const shader of [buildings, trees]) {
        shader.setUniform('u_cantonMask', mask)
        shader.setUniform('u_cantonBounds', bounds)
      }
    },
    update(metresPerPixel, density) {
      buildings.setUniform('u_scale', metresPerPixel)
      trees.setUniform('u_scale', metresPerPixel)
      pixels.uniforms.u_pixelSize = Math.max(1, Math.round(density))
      pixels.uniforms.u_groundScale = metresPerPixel
    },
    destroy() {
      buildings.destroy()
      trees.destroy()
    },
  }
}
