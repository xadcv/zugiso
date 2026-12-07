import {
  Cartesian3, CustomShader, LightingModel, Matrix4, PostProcessStage,
  PostProcessStageSampleMode, UniformType,
} from 'cesium'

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
    vec3 base = czm_linearToSrgb(material.diffuse);
    float warm = smoothstep(0.055, 0.29, base.r - base.b);
    float detail = 1.0 - smoothstep(0.52, 1.75, u_scale);
    float fleck = grain(floor(p * 2.0)) - 0.5;

    if (n.z > 0.36) {
        float steep = 1.0 - smoothstep(0.90, 0.99, n.z);
        vec3 terracotta = mix(vec3(0.55, 0.29, 0.22), vec3(0.72, 0.42, 0.30), steep);
        vec3 slate = mix(vec3(0.61, 0.60, 0.55), vec3(0.51, 0.53, 0.52), steep);
        vec3 roof = mix(slate, terracotta, warm * mix(0.44, 1.0, steep));
        vec2 seamAxis = length(n.xy) > 0.08 ? normalize(n.xy) : vec2(1.0, 0.0);
        float course = fract(dot(p.xy, seamAxis) / mix(1.7, 0.72, steep));
        float seams = (step(0.83, course) - 0.16) * detail * mix(0.063, 0.13, steep);
        roof *= 0.66 + 0.49 * shadeStep(sunlight(n), 6.0);
        material.diffuse = czm_srgbToLinear(clamp(roof - seams + fleck * (0.035 + detail * 0.08), 0.0, 1.0));
    } else {
        vec3 plaster = vec3(0.80, 0.75, 0.64);
        vec3 masonry = vec3(0.74, 0.55, 0.43);
        vec3 wall = mix(plaster, masonry, warm * 0.42);
        vec2 alongWall = normalize(vec2(-n.y, n.x) + vec2(0.00001, 0.0));
        vec2 grid = fract(vec2(dot(p.xy, alongWall) / 2.64, (p.z + 0.6) / 3.12));
        float sill = step(0.20, grid.x) * step(grid.x, 0.81) * step(0.22, grid.y) * step(grid.y, 0.29);
        float pane = step(0.29, grid.x) * step(grid.x, 0.72) * step(0.29, grid.y) * step(grid.y, 0.76);
        float mullion = step(0.475, grid.x) * step(grid.x, 0.54);
        float stringcourse = step(0.95, grid.y) * 0.045;
        wall += (sill * 0.12 - stringcourse) * detail + fleck * (0.023 + detail * 0.035);
        wall = mix(wall, vec3(0.22, 0.29, 0.32), pane * (1.0 - mullion * 0.60) * detail * 0.74);
        wall *= 0.61 + 0.52 * shadeStep(sunlight(n), 4.0);
        material.diffuse = czm_srgbToLinear(clamp(wall, 0.0, 1.0));
    }
}
`

const canopy = /* glsl */ `
void fragmentMain(FragmentInput fsInput, inout czm_modelMaterial material) {
    vec3 p = localPosition(fsInput);
    vec3 n = localNormal(fsInput);
    vec3 base = czm_linearToSrgb(material.diffuse);
    float tip = smoothstep(-0.35, 0.9, n.z);
    float light = shadeStep(sunlight(n) * 0.70 + tip * 0.30, 5.0);
    float cluster = grain(floor(p * 0.96));
    float leaves = grain(floor(p * 2.7));
    float detail = 1.0 - smoothstep(0.45, 1.9, u_scale);
    float tint = smoothstep(0.0, 0.31, base.g - base.b);
    vec3 shade = mix(vec3(0.15, 0.30, 0.25), vec3(0.22, 0.34, 0.16), tint);
    vec3 lit = mix(vec3(0.37, 0.56, 0.34), vec3(0.57, 0.64, 0.29), tint);
    vec3 foliage = mix(shade, lit, clamp(light + (cluster - 0.5) * 0.24 + (leaves - 0.5) * detail * 0.22, 0.0, 1.0));
    float bark = smoothstep(0.04, 0.19, base.r - base.g);
    vec3 trunk = mix(vec3(0.30, 0.23, 0.16), vec3(0.57, 0.43, 0.29), light);
    material.diffuse = czm_srgbToLinear(mix(foliage, trunk, bark));
}
`

const plate = /* glsl */ `
uniform sampler2D colorTexture;
uniform sampler2D depthTexture;
uniform float u_pixelSize;
uniform float u_groundScale;
in vec2 v_textureCoordinates;

float bayer(vec2 cell) {
    vec2 a = mod(cell, 2.0);
    vec2 b = mod(floor(cell * 0.5), 2.0);
    return (4.0 * (2.0 * a.x + 3.0 * a.y - 4.0 * a.x * a.y)
          + 2.0 * b.x + 3.0 * b.y - 4.0 * b.x * b.y) / 16.0;
}

float contactShade(vec2 uv, vec2 pixel) {
    float scale = max(0.2, u_groundScale);
    float center = czm_readDepth(depthTexture, uv);
    float left = czm_readDepth(depthTexture, uv - pixel * vec2(1.0, 0.0));
    float lower = czm_readDepth(depthTexture, uv - pixel * vec2(0.0, 1.0));
    float difference = (center - min(left, lower)) * (czm_currentFrustum.y - czm_currentFrustum.x);
    return smoothstep(3.4 * scale, 9.0 * scale, difference) * (1.0 - smoothstep(1.9, 4.0, scale));
}

void main() {
    vec2 resolution = vec2(textureSize(colorTexture, 0));
    vec2 cell = floor(v_textureCoordinates * resolution / u_pixelSize);
    vec2 uv = (cell + 0.5) * u_pixelSize / resolution;
    vec4 sampleColor = texture(colorTexture, uv);
    vec3 rgb = sampleColor.rgb;
    float water = smoothstep(0.035, 0.105, rgb.b - rgb.r)
                * smoothstep(0.36, 0.56, rgb.g)
                * smoothstep(0.025, 0.085, rgb.g - rgb.r);
    vec3 lake = mix(vec3(0.18, 0.35, 0.41), vec3(0.43, 0.67, 0.70), rgb.g);
    vec3 ink = mix(rgb, lake, water * 0.76);
    ink *= 1.0 - contactShade(uv, vec2(u_pixelSize) / resolution) * 0.19;
    float threshold = mix(0.19, 0.81, bayer(cell));
    ink = floor(clamp(ink, 0.0, 1.0) * 30.0 + threshold) / 30.0;
    out_FragColor = vec4(ink, sampleColor.a);
}
`

export function createPixelArt(scene, origin, frame) {
  function axis(vector) {
    return Matrix4.multiplyByPointAsVector(frame, vector, new Cartesian3())
  }

  function material(fragment) {
    return new CustomShader({
      lightingModel: LightingModel.UNLIT,
      uniforms: {
        u_origin: { type: UniformType.VEC3, value: origin },
        u_east: { type: UniformType.VEC3, value: axis(Cartesian3.UNIT_X) },
        u_north: { type: UniformType.VEC3, value: axis(Cartesian3.UNIT_Y) },
        u_up: { type: UniformType.VEC3, value: axis(Cartesian3.UNIT_Z) },
        u_scale: { type: UniformType.FLOAT, value: 1 },
      },
      fragmentShaderText: surface + fragment,
    })
  }

  const buildings = material(building)
  const trees = material(canopy)
  const pixels = scene.postProcessStages.add(new PostProcessStage({
    fragmentShader: plate,
    sampleMode: PostProcessStageSampleMode.NEAREST,
    uniforms: { u_pixelSize: 2, u_groundScale: 1 },
  }))

  return {
    buildings,
    trees,
    update(metresPerPixel, density, enabled) {
      buildings.setUniform('u_scale', metresPerPixel)
      trees.setUniform('u_scale', metresPerPixel)
      pixels.enabled = enabled
      pixels.uniforms.u_pixelSize = Math.max(2, Math.round(density * 1.75))
      pixels.uniforms.u_groundScale = metresPerPixel
    },
    destroy() {
      buildings.destroy()
      trees.destroy()
    },
  }
}
