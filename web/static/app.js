/* ATOM // P1S — Raw WebGPU Compute & Shader Mobile Telemetry HUD */
(() => {
  'use strict';

  const FX_NAMES = ['OPTICAL', 'THERMAL', 'NVG', 'LIDAR', 'DELTA', 'ACID'];
  const ARC_LEN = 226.2; // 270deg of r=48 circle
  const FEAT_COLORS = [
    '#4deaff', // 0 Outer wall
    '#9d75ff', // 1 Inner wall
    '#ffb84d', // 2 Infill
    '#5ff5ad', // 3 Top / bottom
    '#ff4aa8', // 4 Support
    '#6d8db0', // 5 Skirt / brim
    '#ff6d4a', // 6 Bridge
    '#9cc8f5', // 7 Other
  ];

  const state = {
    readOnly: false,
    telemetry: null,
    camera: null,
    job: null,
    loadedGeomFile: '',
    history: [],
    events: [],
    lanUrls: [],
    httpsUrl: null,
    activeTab: 'live',
    fxMode: 0,
    hudClean: false,
    zoom: 1.0,
    panX: 0.0,
    panY: 0.0,
    lastFrameId: 0,
    lastFrameMs: 0,
    framePulse: 0.0,
    gpuReady: false,
    gpuDevice: null,
    gpuFormat: null,
    // Timelapse reel
    reelFrames: [],
    reelIdx: 0,
    reelPlaying: false,
    reelFps: 4,
    reelLoopMode: 'loop', // 'loop' | 'boomerang'
    reelDir: 1,
    reelTimer: null,
    // Gyro + 3D orbit + Model Hologram
    orbitYaw: 0.65,
    orbitPitch: 0.42,
    holoZoom: 1.0,
    gyroEnabled: false,
    gyroYaw: 0,
    gyroPitch: 0,
    holoColorMode: 0, // 0=FEATURES, 1=PLASMA, 2=XRAY
    holoGhost: true,
    holoFit: true,
    holoLiveLock: true,
    holoInspectLayer: 1,
    // Snapshot hook
    wantSnapshot: false,
  };

  const $ = (id) => document.getElementById(id);
  const isMultiPane = () => window.matchMedia('(min-width: 900px)').matches;

  // ==================== HAPTICS & TOAST ====================
  function haptic(ms = 12) {
    try {
      if (navigator.vibrate) navigator.vibrate(ms);
    } catch (_) {}
  }

  let toastTimer = null;
  function showToast(msg) {
    const el = $('toast');
    if (!el) return;
    el.textContent = msg;
    el.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove('show'), 2400);
  }

  // ==================== QUANTUM WEB AUDIO SYNTH ====================
  const synth = {
    ctx: null,
    master: null,
    filter: null,
    oscs: [],
    active: false,

    toggle() {
      if (this.active) {
        this.stop();
      } else {
        this.start();
      }
      this.syncUI();
    },

    start() {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) {
        showToast('Web Audio unavailable');
        return;
      }
      if (!this.ctx) {
        this.ctx = new AudioCtx();
      }
      if (this.ctx.state === 'suspended') {
        this.ctx.resume();
      }
      const now = this.ctx.currentTime;
      this.master = this.ctx.createGain();
      this.master.gain.setValueAtTime(0.0001, now);
      this.master.gain.exponentialRampToValueAtTime(0.11, now + 1.2);

      this.filter = this.ctx.createBiquadFilter();
      this.filter.type = 'lowpass';
      this.filter.frequency.setValueAtTime(420, now);
      this.filter.Q.setValueAtTime(3.2, now);

      this.filter.connect(this.master);
      this.master.connect(this.ctx.destination);

      // Ethereal suspended harmonic chord (D2, A2, E3, F#3)
      const freqs = [73.42, 110.0, 164.81, 185.0];
      const types = ['sine', 'triangle', 'sine', 'triangle'];
      this.oscs = freqs.map((f, i) => {
        const o = this.ctx.createOscillator();
        const g = this.ctx.createGain();
        o.type = types[i];
        o.frequency.setValueAtTime(f, now);
        o.detune.setValueAtTime((i - 1.5) * 6, now);
        g.gain.setValueAtTime(i === 0 ? 0.45 : 0.18, now);
        o.connect(g);
        g.connect(this.filter);
        o.start(now);
        return o;
      });

      this.active = true;
      this.modulate();
      showToast('QUANTUM SYNTH ONLINE');
    },

    stop() {
      if (!this.ctx || !this.active) return;
      const now = this.ctx.currentTime;
      try {
        this.master.gain.cancelScheduledValues(now);
        this.master.gain.setValueAtTime(Math.max(this.master.gain.value, 0.0001), now);
        this.master.gain.exponentialRampToValueAtTime(0.0001, now + 0.35);
        const old = this.oscs;
        setTimeout(() => old.forEach((o) => { try { o.stop(); } catch (_) {} }), 420);
      } catch (_) {}
      this.oscs = [];
      this.active = false;
      showToast('SYNTH MUTED');
    },

    modulate() {
      if (!this.active || !this.filter || !this.ctx) return;
      const t = state.telemetry;
      const noz = t?.nozzle_temp ?? 30;
      const pct = t?.percent ?? 0;
      const cutoff = 260 + Math.min(noz / 260, 1) * 900 + (state.fxMode === 5 ? 450 : 0);
      const detuneShift = (pct / 100) * 14;
      const now = this.ctx.currentTime;
      this.filter.frequency.setTargetAtTime(cutoff, now, 0.4);
      this.oscs.forEach((o, i) => {
        o.detune.setTargetAtTime((i - 1.5) * (6 + detuneShift * 0.4), now, 0.5);
      });
    },

    click(freq = 680) {
      if (!this.active || !this.ctx) return;
      try {
        const now = this.ctx.currentTime;
        const o = this.ctx.createOscillator();
        const g = this.ctx.createGain();
        o.type = 'sine';
        o.frequency.setValueAtTime(freq, now);
        o.frequency.exponentialRampToValueAtTime(freq * 1.45, now + 0.045);
        g.gain.setValueAtTime(0.06, now);
        g.gain.exponentialRampToValueAtTime(0.0001, now + 0.06);
        o.connect(g);
        g.connect(this.ctx.destination);
        o.start(now);
        o.stop(now + 0.065);
      } catch (_) {}
    },

    syncUI() {
      $('btn-audio')?.classList.toggle('active', this.active);
      const tile = $('deck-synth-btn');
      if (tile) tile.classList.toggle('active-cyan', this.active);
      const st = $('deck-synth-state');
      if (st) st.textContent = this.active ? 'DRONE ACTIVE' : 'MUTED';
    },
  };

  // ==================== RAW WEBGPU CAMERA ENGINE (COMPUTE + RENDER) ====================
  const MOTION_COMPUTE_WGSL = /* wgsl */ `
    struct ComputeParams {
      decay: f32,
      newFrame: f32,
      width: u32,
      height: u32,
    };

    @group(0) @binding(0) var currTex: texture_2d<f32>;
    @group(0) @binding(1) var prevTex: texture_2d<f32>;
    @group(0) @binding(2) var trailIn: texture_2d<f32>;
    @group(0) @binding(3) var trailOut: texture_storage_2d<rgba8unorm, write>;
    @group(0) @binding(4) var<uniform> params: ComputeParams;

    @compute @workgroup_size(16, 16)
    fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
      if (gid.x >= params.width || gid.y >= params.height) {
        return;
      }
      let coord = vec2<i32>(i32(gid.x), i32(gid.y));
      let oldTrail = textureLoad(trailIn, coord, 0);
      var energy = oldTrail.r * params.decay;
      var hueDir = oldTrail.g;
      var flash = oldTrail.b * 0.90;

      if (params.newFrame > 0.5) {
        let c = textureLoad(currTex, coord, 0).rgb;
        let p = textureLoad(prevTex, coord, 0).rgb;
        let d = abs(c - p);
        let mag = dot(d, vec3<f32>(0.34, 0.48, 0.18));
        // Suppress JPEG compression micro-noise, amplify real toolhead motion
        let motion = smoothstep(0.055, 0.28, mag);
        energy = clamp(max(energy, motion * 1.35), 0.0, 1.0);
        if (motion > 0.08) {
          hueDir = clamp(0.5 + (c.r - p.r) * 2.5, 0.0, 1.0);
          flash = max(flash, motion);
        }
      }

      textureStore(trailOut, coord, vec4<f32>(energy, hueDir, flash, 1.0));
    }
  `;

  const VIDEO_RENDER_WGSL = /* wgsl */ `
    struct Uniforms {
      time: f32,
      fxMode: f32,
      zoom: f32,
      aspectRatio: f32,
      panX: f32,
      panY: f32,
      nozzleHeat: f32,
      bedHeat: f32,
      progress: f32,
      framePulse: f32,
      texW: f32,
      texH: f32,
    };

    @group(0) @binding(0) var<uniform> u: Uniforms;
    @group(0) @binding(1) var videoSampler: sampler;
    @group(0) @binding(2) var currTex: texture_2d<f32>;
    @group(0) @binding(3) var trailTex: texture_2d<f32>;

    struct VsOut {
      @builtin(position) pos: vec4<f32>,
      @location(0) uv: vec2<f32>,
    };

    @vertex
    fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
      var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>( 3.0,  1.0),
        vec2<f32>(-1.0,  1.0)
      );
      let p = positions[idx];
      var out: VsOut;
      out.pos = vec4<f32>(p, 0.0, 1.0);
      out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
      return out;
    }

    fn luma(c: vec3<f32>) -> f32 {
      return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    }

    fn hash21(p: vec2<f32>) -> f32 {
      var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
      p3 += dot(p3, p3.yzx + 33.33);
      return fract((p3.x + p3.y) * p3.z);
    }

    fn hsv2rgb(c: vec3<f32>) -> vec3<f32> {
      let K = vec4<f32>(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
      let p = abs(fract(c.xxx + K.xyz) * 6.0 - K.www);
      return c.z * mix(K.xxx, clamp(p - K.xxx, vec3<f32>(0.0), vec3<f32>(1.0)), c.y);
    }

    fn ironbow(t: f32) -> vec3<f32> {
      let x = clamp(t, 0.0, 1.0);
      let c0 = vec3<f32>(0.02, 0.02, 0.12);
      let c1 = vec3<f32>(0.28, 0.04, 0.52);
      let c2 = vec3<f32>(0.82, 0.11, 0.36);
      let c3 = vec3<f32>(0.99, 0.47, 0.08);
      let c4 = vec3<f32>(1.00, 0.90, 0.34);
      let c5 = vec3<f32>(1.00, 1.00, 0.96);
      if (x < 0.22) { return mix(c0, c1, x / 0.22); }
      if (x < 0.45) { return mix(c1, c2, (x - 0.22) / 0.23); }
      if (x < 0.70) { return mix(c2, c3, (x - 0.45) / 0.25); }
      if (x < 0.88) { return mix(c3, c4, (x - 0.70) / 0.18); }
      return mix(c4, c5, (x - 0.88) / 0.12);
    }

    fn cover_uv(uv: vec2<f32>) -> vec2<f32> {
      var centered = uv - vec2<f32>(0.5, 0.5);
      // aspectRatio = canvasAspect / videoAspect
      if (u.aspectRatio > 1.0) {
        centered.y /= u.aspectRatio;
      } else {
        centered.x *= u.aspectRatio;
      }
      centered = centered / max(u.zoom, 1.0) - vec2<f32>(u.panX, u.panY);
      return centered + vec2<f32>(0.5, 0.5);
    }

    @fragment
    fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
      let mode = i32(round(u.fxMode));
      var uv = cover_uv(in.uv);

      // Subtle liquid domain warp in ACID mode
      if (mode == 5) {
        let waveX = sin(uv.y * 14.0 + u.time * 2.4) * 0.008 + cos((uv.x + uv.y) * 9.0 - u.time * 1.7) * 0.006;
        let waveY = cos(uv.x * 13.0 - u.time * 2.1) * 0.008 + sin((uv.x - uv.y) * 8.0 + u.time * 1.9) * 0.006;
        uv += vec2<f32>(waveX, waveY) * (0.65 + 0.35 * sin(u.time * 0.9));
      }

      let clampedUv = clamp(uv, vec2<f32>(0.001), vec2<f32>(0.999));
      let texel = vec2<f32>(1.0 / max(u.texW, 1.0), 1.0 / max(u.texH, 1.0));
      let base = textureSample(currTex, videoSampler, clampedUv).rgb;
      let trail = textureSample(trailTex, videoSampler, clampedUv);
      let vig = 1.0 - smoothstep(0.45, 0.98, length((in.uv - vec2<f32>(0.5)) * vec2<f32>(1.15, 1.0)));

      var col = base;

      if (mode == 0) {
        // OPTICAL: Crisp unsharp clarity + subtle telemetry frame shimmer
        let n = textureSample(currTex, videoSampler, clampedUv + vec2<f32>(0.0, -texel.y)).rgb;
        let s = textureSample(currTex, videoSampler, clampedUv + vec2<f32>(0.0,  texel.y)).rgb;
        let e = textureSample(currTex, videoSampler, clampedUv + vec2<f32>( texel.x, 0.0)).rgb;
        let w = textureSample(currTex, videoSampler, clampedUv + vec2<f32>(-texel.x, 0.0)).rgb;
        let blur = (n + s + e + w) * 0.25;
        col = clamp(base + (base - blur) * 0.55, vec3<f32>(0.0), vec3<f32>(1.0));
        col = pow(col, vec3<f32>(0.96)) * (0.86 + 0.16 * vig);
        let scanY = 1.0 - u.framePulse;
        let scanGlow = exp(-abs(in.uv.y - scanY) * 28.0) * u.framePulse * 0.28;
        col += vec3<f32>(0.35, 0.88, 1.0) * scanGlow;
      } else if (mode == 1) {
        // THERMAL: Predator / FLIR Ironbow modulated by live MQTT nozzle & bed heat
        let lum = luma(base);
        let bedBand = smoothstep(0.35, 0.95, in.uv.y) * u.bedHeat * 0.22;
        let hotBoost = pow(lum, 0.85) * (0.72 + u.nozzleHeat * 0.42) + bedBand + trail.r * 0.35;
        col = ironbow(hotBoost);
        // Subtle glowing isotherm contour lines
        let iso = abs(fract(hotBoost * 9.0) - 0.5);
        let contour = 1.0 - smoothstep(0.0, 0.035, iso);
        col += vec3<f32>(1.0, 0.95, 0.78) * contour * 0.16;
        col *= (0.78 + 0.24 * vig);
      } else if (mode == 2) {
        // NVG: Military phosphor night-vision with shadow boost + scanlines + grain
        let lum = pow(clamp(luma(base) * 2.15 + 0.04, 0.0, 1.0), 0.78);
        let scan = 0.88 + 0.12 * sin(in.uv.y * 420.0 + u.time * 10.0);
        let noise = (hash21(in.uv * 512.0 + vec2<f32>(u.time * 47.0, u.time * 31.0)) - 0.5) * 0.14;
        let gVal = clamp(lum * scan + noise + trail.r * 0.25, 0.0, 1.2);
        col = vec3<f32>(gVal * 0.16, gVal * 1.05, gVal * 0.34);
        // Ocular phosphor bloom
        let tube = smoothstep(0.95, 0.48, length((in.uv - vec2<f32>(0.5)) * vec2<f32>(1.2, 1.05)));
        col *= (0.35 + 0.75 * tube);
      } else if (mode == 3) {
        // LIDAR: 3x3 Sobel neon wireframe + sweeping volumetric laser beam
        let tl = luma(textureSample(currTex, videoSampler, clampedUv + vec2<f32>(-texel.x, -texel.y)).rgb);
        let tc = luma(textureSample(currTex, videoSampler, clampedUv + vec2<f32>( 0.0,     -texel.y)).rgb);
        let tr = luma(textureSample(currTex, videoSampler, clampedUv + vec2<f32>( texel.x, -texel.y)).rgb);
        let ml = luma(textureSample(currTex, videoSampler, clampedUv + vec2<f32>(-texel.x,  0.0)).rgb);
        let mr = luma(textureSample(currTex, videoSampler, clampedUv + vec2<f32>( texel.x,  0.0)).rgb);
        let bl = luma(textureSample(currTex, videoSampler, clampedUv + vec2<f32>(-texel.x,  texel.y)).rgb);
        let bc = luma(textureSample(currTex, videoSampler, clampedUv + vec2<f32>( 0.0,      texel.y)).rgb);
        let br = luma(textureSample(currTex, videoSampler, clampedUv + vec2<f32>( texel.x,  texel.y)).rgb);

        let gx = -tl - 2.0 * ml - bl + tr + 2.0 * mr + br;
        let gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
        let edge = clamp(sqrt(gx * gx + gy * gy) * 2.8, 0.0, 1.0);

        let sweepPos = fract(u.time * 0.26);
        let beam = exp(-abs(in.uv.x - sweepPos) * 24.0);
        let grid = (smoothstep(0.96, 1.0, abs(sin(in.uv.x * 90.0))) + smoothstep(0.96, 1.0, abs(sin(in.uv.y * 55.0)))) * 0.08;

        let bgTint = base * vec3<f32>(0.08, 0.17, 0.24);
        let edgeCol = mix(vec3<f32>(0.25, 0.90, 1.0), vec3<f32>(0.88, 0.35, 1.0), beam + trail.r);
        col = bgTint + edgeCol * edge * (0.95 + beam * 1.2) + vec3<f32>(0.3, 0.95, 1.0) * (beam * 0.26 + grid);
      } else if (mode == 4) {
        // DELTA: Compute-shader persistent optical motion trails!
        let lum = luma(base);
        let blueprint = vec3<f32>(lum * 0.18, lum * 0.34, lum * 0.48);
        let energy = trail.r;
        let plasma = mix(
          vec3<f32>(0.20, 0.92, 1.0),
          mix(vec3<f32>(1.0, 0.32, 0.70), vec3<f32>(1.0, 0.92, 0.35), energy),
          clamp(energy * 1.35, 0.0, 1.0)
        );
        col = blueprint + plasma * pow(energy, 0.72) * 1.45 + vec3<f32>(1.0, 0.95, 0.85) * trail.b * 0.5;
        col *= (0.8 + 0.25 * vig);
      } else {
        // ACID: Psychedelic RGB prism dispersion + iridescent plasma + motion aura
        let shift = vec2<f32>(cos(u.time * 1.7), sin(u.time * 1.3)) * (0.008 + 0.006 * u.nozzleHeat + trail.r * 0.012);
        let rC = textureSample(currTex, videoSampler, clamp(clampedUv + shift, vec2<f32>(0.001), vec2<f32>(0.999))).r;
        let gC = base.g;
        let bC = textureSample(currTex, videoSampler, clamp(clampedUv - shift, vec2<f32>(0.001), vec2<f32>(0.999))).b;
        let chroma = vec3<f32>(rC, gC, bC);

        let lum = luma(chroma);
        let swirl = sin(clampedUv.x * 10.0 + u.time * 1.4) * cos(clampedUv.y * 8.0 - u.time * 1.1);
        let hue = fract(lum * 1.35 + u.time * 0.14 + swirl * 0.18 + trail.r * 0.45);
        let rainbow = hsv2rgb(vec3<f32>(hue, 0.86, clamp(0.22 + lum * 1.08, 0.0, 1.0)));

        // Edge neon highlight
        let dx = abs(luma(textureSample(currTex, videoSampler, clampedUv + vec2<f32>(texel.x * 2.0, 0.0)).rgb) - lum);
        let dy = abs(luma(textureSample(currTex, videoSampler, clampedUv + vec2<f32>(0.0, texel.y * 2.0)).rgb) - lum);
        let neonEdge = clamp((dx + dy) * 6.5, 0.0, 1.0);
        let edgeRainbow = hsv2rgb(vec3<f32>(fract(hue + 0.35), 1.0, 1.0));

        col = mix(chroma, rainbow, 0.72) + edgeRainbow * (neonEdge * 0.65 + trail.r * 0.9);
        col *= (0.82 + 0.22 * vig);
      }

      return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }
  `;

  const gpuCam = {
    canvas: null,
    ctx: null,
    device: null,
    format: null,
    sampler: null,
    renderPipeline: null,
    computePipeline: null,
    uniformBuf: null,
    computeUniformBuf: null,
    currTex: null,
    prevTex: null,
    trailTexA: null,
    trailTexB: null,
    trailPing: 0,
    texW: 0,
    texH: 0,
    hasFrame: false,
    renderBindGroupA: null,
    renderBindGroupB: null,
    computeBindGroupA: null,
    computeBindGroupB: null,
    // 2D fallback if insecure HTTP hides navigator.gpu
    fallback2d: null,
    lastBitmap: null,

    async init() {
      this.canvas = $('cam-canvas');
      const gpuChip = $('cam-gpu-chip');

      if (!navigator.gpu) {
        this.enableFallback(window.isSecureContext ? 'NO WGPU' : 'HTTP 2D');
        return false;
      }

      try {
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
        if (!adapter) {
          this.enableFallback('2D MODE');
          return false;
        }
        const device = await adapter.requestDevice();
        device.addEventListener('uncapturederror', (e) => {
          console.error('WebGPU uncaptured error:', e.error?.message || e.error);
        });
        device.lost.then((info) => {
          console.warn('WebGPU device lost:', info.message);
          state.gpuReady = false;
          state.gpuDevice = null;
          this.device = null;
          const fresh = this.canvas.cloneNode(false);
          this.canvas.replaceWith(fresh);
          this.canvas = fresh;
          this.enableFallback('2D RECOVER');
          if (gpuHolo.canvas) {
            const freshHolo = gpuHolo.canvas.cloneNode(false);
            gpuHolo.canvas.replaceWith(freshHolo);
            gpuHolo.canvas = freshHolo;
            gpuHolo.ctx = null;
            gpuHolo.fallback2d = freshHolo.getContext('2d');
            state.loadedGeomFile = '';
            if (state.job?.status === 'ready') fetchJobGeometryIfNeeded(state.job);
          }
        });

        const ctx = this.canvas.getContext('webgpu');
        const format = navigator.gpu.getPreferredCanvasFormat();
        ctx.configure({ device, format, alphaMode: 'opaque' });

        this.device = device;
        this.ctx = ctx;
        this.format = format;
        state.gpuDevice = device;
        state.gpuFormat = format;
        state.gpuReady = true;

        this.sampler = device.createSampler({
          magFilter: 'linear',
          minFilter: 'linear',
          addressModeU: 'clamp-to-edge',
          addressModeV: 'clamp-to-edge',
        });

        this.uniformBuf = device.createBuffer({
          size: 48, // 12 x f32
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        this.computeUniformBuf = device.createBuffer({
          size: 16, // 2 f32 + 2 u32
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });

        const computeModule = device.createShaderModule({ code: MOTION_COMPUTE_WGSL });
        this.computePipeline = device.createComputePipeline({
          layout: 'auto',
          compute: { module: computeModule, entryPoint: 'main' },
        });

        const renderModule = device.createShaderModule({ code: VIDEO_RENDER_WGSL });
        this.renderPipeline = device.createRenderPipeline({
          layout: 'auto',
          vertex: { module: renderModule, entryPoint: 'vs_main' },
          fragment: {
            module: renderModule,
            entryPoint: 'fs_main',
            targets: [{ format }],
          },
          primitive: { topology: 'triangle-list' },
        });

        if (gpuChip) {
          gpuChip.textContent = 'WGPU';
          gpuChip.classList.remove('fallback');
        }
        return true;
      } catch (err) {
        console.warn('WebGPU init failed:', err);
        this.enableFallback('2D MODE');
        return false;
      }
    },

    enableFallback(label) {
      this.fallback2d = this.canvas.getContext('2d');
      const gpuChip = $('cam-gpu-chip');
      if (gpuChip) {
        gpuChip.textContent = label;
        gpuChip.classList.add('fallback');
      }
      if (!window.isSecureContext && state.httpsUrl) {
        const banner = $('https-banner');
        if (banner) {
          banner.href = state.httpsUrl;
          banner.hidden = false;
        }
      }
    },

    ensureTextures(w, h) {
      if (this.texW === w && this.texH === h && this.currTex) return;
      this.currTex?.destroy();
      this.prevTex?.destroy();
      this.trailTexA?.destroy();
      this.trailTexB?.destroy();

      this.texW = w;
      this.texH = h;
      const d = this.device;

      this.currTex = d.createTexture({
        size: [w, h],
        format: 'rgba8unorm',
        usage:
          GPUTextureUsage.TEXTURE_BINDING |
          GPUTextureUsage.COPY_DST |
          GPUTextureUsage.COPY_SRC |
          GPUTextureUsage.RENDER_ATTACHMENT,
      });
      this.prevTex = d.createTexture({
        size: [w, h],
        format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      const trailDesc = {
        size: [w, h],
        format: 'rgba8unorm',
        usage:
          GPUTextureUsage.TEXTURE_BINDING |
          GPUTextureUsage.STORAGE_BINDING |
          GPUTextureUsage.COPY_DST,
      };
      this.trailTexA = d.createTexture(trailDesc);
      this.trailTexB = d.createTexture(trailDesc);
      this.trailPing = 0;

      const cLayout = this.computePipeline.getBindGroupLayout(0);
      this.computeBindGroupA = d.createBindGroup({
        layout: cLayout,
        entries: [
          { binding: 0, resource: this.currTex.createView() },
          { binding: 1, resource: this.prevTex.createView() },
          { binding: 2, resource: this.trailTexA.createView() },
          { binding: 3, resource: this.trailTexB.createView() },
          { binding: 4, resource: { buffer: this.computeUniformBuf } },
        ],
      });
      this.computeBindGroupB = d.createBindGroup({
        layout: cLayout,
        entries: [
          { binding: 0, resource: this.currTex.createView() },
          { binding: 1, resource: this.prevTex.createView() },
          { binding: 2, resource: this.trailTexB.createView() },
          { binding: 3, resource: this.trailTexA.createView() },
          { binding: 4, resource: { buffer: this.computeUniformBuf } },
        ],
      });

      const rLayout = this.renderPipeline.getBindGroupLayout(0);
      this.renderBindGroupA = d.createBindGroup({
        layout: rLayout,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf } },
          { binding: 1, resource: this.sampler },
          { binding: 2, resource: this.currTex.createView() },
          { binding: 3, resource: this.trailTexA.createView() },
        ],
      });
      this.renderBindGroupB = d.createBindGroup({
        layout: rLayout,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf } },
          { binding: 1, resource: this.sampler },
          { binding: 2, resource: this.currTex.createView() },
          { binding: 3, resource: this.trailTexB.createView() },
        ],
      });
    },

    uploadBitmap(bitmap) {
      if (this.lastBitmap) {
        try { this.lastBitmap.close(); } catch (_) {}
      }
      this.lastBitmap = bitmap;
      state.framePulse = 1.0;

      if (state.gpuReady && this.device) {
        const hadPrev = this.hasFrame && this.texW === bitmap.width && this.texH === bitmap.height;
        this.ensureTextures(bitmap.width, bitmap.height);

        const encoder = this.device.createCommandEncoder();
        if (hadPrev) {
          encoder.copyTextureToTexture(
            { texture: this.currTex },
            { texture: this.prevTex },
            [this.texW, this.texH, 1]
          );
        }
        this.device.queue.submit([encoder.finish()]);

        this.device.queue.copyExternalImageToTexture(
          { source: bitmap },
          { texture: this.currTex },
          [bitmap.width, bitmap.height]
        );

        if (!hadPrev) {
          const enc2 = this.device.createCommandEncoder();
          enc2.copyTextureToTexture(
            { texture: this.currTex },
            { texture: this.prevTex },
            [this.texW, this.texH, 1]
          );
          this.device.queue.submit([enc2.finish()]);
        } else {
          this.runMotionCompute(0.84, true);
        }
      }

      this.hasFrame = true;
      $('cam-loader')?.classList.add('hidden');
    },

    runMotionCompute(decay, isNewFrame) {
      if (!state.gpuReady || !this.device || !this.texW) return;
      const buf = new ArrayBuffer(16);
      const fv = new Float32Array(buf);
      const uv = new Uint32Array(buf);
      fv[0] = decay;
      fv[1] = isNewFrame ? 1.0 : 0.0;
      uv[2] = this.texW;
      uv[3] = this.texH;
      this.device.queue.writeBuffer(this.computeUniformBuf, 0, buf);

      const enc = this.device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(this.computePipeline);
      pass.setBindGroup(0, this.trailPing === 0 ? this.computeBindGroupA : this.computeBindGroupB);
      pass.dispatchWorkgroups(Math.ceil(this.texW / 16), Math.ceil(this.texH / 16));
      pass.end();
      this.device.queue.submit([enc.finish()]);
      this.trailPing = 1 - this.trailPing;
    },

    resizeIfNeeded() {
      const rect = this.canvas.getBoundingClientRect();
      if (rect.width < 2 || rect.height < 2) return false;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.round(rect.width * dpr);
      const h = Math.round(rect.height * dpr);
      if (this.canvas.width !== w || this.canvas.height !== h) {
        this.canvas.width = w;
        this.canvas.height = h;
      }
      return true;
    },

    render(nowSec) {
      if (!this.hasFrame || (state.activeTab !== 'live' && !isMultiPane())) return;
      if (!this.resizeIfNeeded()) return;

      state.framePulse = Math.max(0, state.framePulse - 0.025);

      if (state.gpuReady && this.device && this.currTex) {
        // Gentle motion-trail decay between P1S frames so trails breathe smoothly at 60fps
        if (state.fxMode === 4 || state.fxMode === 5) {
          this.runMotionCompute(0.988, false);
        }

        const t = state.telemetry;
        const canvasAspect = this.canvas.width / Math.max(1, this.canvas.height);
        const videoAspect = this.texW / Math.max(1, this.texH);
        const uniforms = new Float32Array([
          nowSec,
          state.fxMode,
          state.zoom,
          canvasAspect / videoAspect,
          state.panX,
          state.panY,
          Math.min((t?.nozzle_temp ?? 25) / 260, 1.2),
          Math.min((t?.bed_temp ?? 25) / 100, 1.2),
          (t?.percent ?? 0) / 100,
          state.framePulse,
          this.texW,
          this.texH,
        ]);
        this.device.queue.writeBuffer(this.uniformBuf, 0, uniforms);

        const encoder = this.device.createCommandEncoder();
        const view = this.ctx.getCurrentTexture().createView();
        const pass = encoder.beginRenderPass({
          colorAttachments: [{
            view,
            clearValue: { r: 0.015, g: 0.027, b: 0.047, a: 1.0 },
            loadOp: 'clear',
            storeOp: 'store',
          }],
        });
        pass.setPipeline(this.renderPipeline);
        pass.setBindGroup(0, this.trailPing === 0 ? this.renderBindGroupA : this.renderBindGroupB);
        pass.draw(3);
        pass.end();
        this.device.queue.submit([encoder.finish()]);
      } else if (this.fallback2d && this.lastBitmap) {
        const ctx = this.fallback2d;
        const cw = this.canvas.width;
        const ch = this.canvas.height;
        const bw = this.lastBitmap.width;
        const bh = this.lastBitmap.height;
        const scale = Math.max(cw / bw, ch / bh) * state.zoom;
        const dw = bw * scale;
        const dh = bh * scale;
        const dx = (cw - dw) * 0.5 + state.panX * cw;
        const dy = (ch - dh) * 0.5 + state.panY * ch;
        ctx.save();
        ctx.clearRect(0, 0, cw, ch);
        const filters = [
          'contrast(1.06) saturate(1.08)',
          'hue-rotate(180deg) saturate(3.2) contrast(1.3)',
          'sepia(1) hue-rotate(75deg) saturate(4) brightness(1.5)',
          'contrast(1.8) saturate(0.2) hue-rotate(160deg)',
          'contrast(1.3) saturate(1.8)',
          `hue-rotate(${Math.round(nowSec * 90) % 360}deg) saturate(3.4) contrast(1.25)`,
        ];
        ctx.filter = filters[state.fxMode] || 'none';
        ctx.drawImage(this.lastBitmap, dx, dy, dw, dh);
        ctx.restore();
      }

      if (state.wantSnapshot) {
        state.wantSnapshot = false;
        this.exportSnapshot();
      }
    },

    exportSnapshot() {
      try {
        const out = document.createElement('canvas');
        out.width = this.canvas.width;
        out.height = this.canvas.height;
        const c = out.getContext('2d');
        c.drawImage(this.canvas, 0, 0);

        // Watermark telemetry ribbon
        const t = state.telemetry;
        const pad = Math.round(out.width * 0.025);
        c.fillStyle = 'rgba(4, 8, 16, 0.72)';
        c.fillRect(0, out.height - 46, out.width, 46);
        c.fillStyle = '#66e6fc';
        c.font = 'bold 16px ui-monospace, monospace';
        const job = cleanJobName(t?.job || 'P1S');
        const info = `⚛ ATOM // ${job}  ${t?.percent ?? 0}%  L${t?.layer ?? '--'}/${t?.layers ?? '--'}  NOZ ${fmtTemp(t?.nozzle_temp)}  BED ${fmtTemp(t?.bed_temp)}  [${FX_NAMES[state.fxMode]}]`;
        c.fillText(info, pad, out.height - 17);

        const url = out.toDataURL('image/png');
        const a = document.createElement('a');
        a.href = url;
        a.download = `atom-p1s-${FX_NAMES[state.fxMode].toLowerCase()}-${Date.now()}.png`;
        a.click();
        showToast('HUD SNAPSHOT SAVED');
      } catch (e) {
        showToast('Snapshot failed');
      }
    },
  };

  // ==================== RAW WEBGPU 3D GYRO CHAMBER & REAL TOOLPATH HOLOGRAM ====================
  const HOLO_WGSL = /* wgsl */ `
    struct HoloUniforms {
      mvp: mat4x4<f32>,
      time: f32,
      zFrac: f32,
      heat: f32,
      speed: f32,
      activeLayer: f32,
      totalLayers: f32,
      colorMode: f32,
      showGhost: f32,
    };

    @group(0) @binding(0) var<uniform> u: HoloUniforms;

    struct VsIn {
      @location(0) pos: vec3<f32>,
      @location(1) col: vec4<f32>,
    };

    struct ModelIn {
      @location(0) pos: vec3<f32>,
      @location(1) packed: f32,
    };

    struct VsOut {
      @builtin(position) pos: vec4<f32>,
      @location(0) col: vec4<f32>,
    };

    @vertex
    fn vs_line(in: VsIn) -> VsOut {
      var out: VsOut;
      out.pos = u.mvp * vec4<f32>(in.pos, 1.0);
      out.col = in.col;
      return out;
    }

    @fragment
    fn fs_line(in: VsOut) -> @location(0) vec4<f32> {
      return in.col;
    }

    fn feature_color(fid: i32) -> vec3<f32> {
      if (fid == 0) { return vec3<f32>(0.30, 0.92, 1.00); } // Outer wall
      if (fid == 1) { return vec3<f32>(0.62, 0.46, 1.00); } // Inner wall
      if (fid == 2) { return vec3<f32>(1.00, 0.72, 0.28); } // Infill
      if (fid == 3) { return vec3<f32>(0.37, 0.96, 0.68); } // Top/bottom
      if (fid == 4) { return vec3<f32>(1.00, 0.29, 0.66); } // Support
      if (fid == 5) { return vec3<f32>(0.42, 0.56, 0.70); } // Skirt/brim
      if (fid == 6) { return vec3<f32>(1.00, 0.43, 0.29); } // Bridge
      return vec3<f32>(0.62, 0.80, 0.96);
    }

    fn plasma_grad(t: f32) -> vec3<f32> {
      let x = clamp(t, 0.0, 1.0);
      let c0 = vec3<f32>(0.24, 0.88, 1.00);
      let c1 = vec3<f32>(0.72, 0.38, 1.00);
      let c2 = vec3<f32>(1.00, 0.36, 0.55);
      let c3 = vec3<f32>(1.00, 0.86, 0.36);
      if (x < 0.35) { return mix(c0, c1, x / 0.35); }
      if (x < 0.72) { return mix(c1, c2, (x - 0.35) / 0.37); }
      return mix(c2, c3, (x - 0.72) / 0.28);
    }

    @vertex
    fn vs_model(in: ModelIn) -> VsOut {
      let layer = floor(in.packed / 16.0);
      let fid = i32(round(in.packed - layer * 16.0));
      let act = max(u.activeLayer, 1.0);
      let tot = max(u.totalLayers, 1.0);
      let mode = i32(round(u.colorMode));

      var out: VsOut;
      if (layer > act + 0.5 && u.showGhost < 0.5) {
        out.pos = vec4<f32>(2.5, 2.5, 2.5, 1.0);
        out.col = vec4<f32>(0.0);
        return out;
      }

      out.pos = u.mvp * vec4<f32>(in.pos, 1.0);

      if (abs(layer - act) <= 0.65) {
        // Active currently-printing layer: blazing incandescent laser highlight!
        let pulse = 0.82 + 0.18 * sin(u.time * 7.0);
        out.col = vec4<f32>(1.0, 0.86 * pulse, 0.48 * pulse, 1.0);
      } else if (layer > act + 0.5) {
        // Future unprinted layers: ghostly holographic wireframe blueprint
        let ghostFade = mix(0.11, 0.045, clamp((layer - act) / tot, 0.0, 1.0));
        let outerBoost = select(1.0, 1.7, fid == 0);
        out.col = vec4<f32>(0.36, 0.84, 1.0, ghostFade * outerBoost);
      } else {
        // Already printed layers!
        let recency = clamp(1.0 - (act - layer) / max(act, 8.0), 0.0, 1.0);
        if (mode == 1) {
          let pCol = plasma_grad(layer / tot);
          out.col = vec4<f32>(pCol, 0.34 + recency * 0.42);
        } else if (mode == 2) {
          let outerAlpha = select(0.16, 0.56, fid == 0 || fid == 6);
          out.col = vec4<f32>(0.35, 0.92, 1.0, outerAlpha + recency * 0.25);
        } else {
          let fCol = feature_color(fid);
          let alpha = select(0.32, 0.62, fid == 0 || fid == 6 || fid == 3);
          out.col = vec4<f32>(fCol, alpha + recency * 0.26);
        }
      }
      return out;
    }

    // Instanced quantum particles orbiting around active Z slice
    @vertex
    fn vs_particle(
      @builtin(vertex_index) vid: u32,
      @builtin(instance_index) iid: u32
    ) -> VsOut {
      let fi = f32(iid);
      let angle = fi * 2.39996 + u.time * (0.35 + 0.3 * u.speed) * (0.6 + fract(fi * 0.13));
      let radius = 0.28 + fract(fi * 0.37) * 0.68;
      let yBase = -0.85 + u.zFrac * 1.7 + sin(u.time * 1.4 + fi) * 0.10;
      let center = vec3<f32>(cos(angle) * radius, yBase, sin(angle) * radius);

      var quad = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0, -1.0), vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0,  1.0), vec2<f32>(-1.0,  1.0)
      );
      let q = quad[vid];
      let clip = u.mvp * vec4<f32>(center, 1.0);
      let size = (0.013 + fract(fi * 0.71) * 0.010) * clip.w;

      var out: VsOut;
      out.pos = vec4<f32>(clip.x + q.x * size * 0.65, clip.y + q.y * size, clip.z, clip.w);
      let cCyan = vec3<f32>(0.40, 0.90, 1.0);
      let cHot = vec3<f32>(1.0, 0.45, 0.30);
      let cVio = vec3<f32>(0.76, 0.42, 1.0);
      let tint = mix(mix(cCyan, cVio, fract(fi * 0.29)), cHot, u.heat * 0.65);
      out.col = vec4<f32>(tint, 0.58);
      return out;
    }

    @fragment
    fn fs_particle(in: VsOut) -> @location(0) vec4<f32> {
      return in.col;
    }
  `;

  const gpuHolo = {
    canvas: null,
    ctx: null,
    linePipeline: null,
    triPipeline: null,
    modelPipeline: null,
    particlePipeline: null,
    uniformBuf: null,
    staticLineBuf: null,
    staticLineCount: 0,
    dynLineBuf: null,
    dynTriBuf: null,
    modelBuf: null,
    modelVertexCount: 0,
    modelCpuFloats: null, // kept only for 2D HTTP fallback
    bindGroup: null,
    fallback2d: null,

    init() {
      this.canvas = $('holo-canvas');
      if (!state.gpuReady || !state.gpuDevice) {
        this.fallback2d = this.canvas.getContext('2d');
        return;
      }
      const d = state.gpuDevice;
      const format = state.gpuFormat;
      this.ctx = this.canvas.getContext('webgpu');
      this.ctx.configure({ device: d, format, alphaMode: 'premultiplied' });

      this.uniformBuf = d.createBuffer({
        size: 96, // mat4 (64) + 8 f32 (32)
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });

      const mod = d.createShaderModule({ code: HOLO_WGSL });
      const holoBindLayout = d.createBindGroupLayout({
        entries: [{
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform' },
        }],
      });
      const holoPipelineLayout = d.createPipelineLayout({
        bindGroupLayouts: [holoBindLayout],
      });
      const vLayout = [{
        arrayStride: 28,
        attributes: [
          { shaderLocation: 0, offset: 0, format: 'float32x3' },
          { shaderLocation: 1, offset: 12, format: 'float32x4' },
        ],
      }];
      const modelLayout = [{
        arrayStride: 16,
        attributes: [
          { shaderLocation: 0, offset: 0, format: 'float32x3' },
          { shaderLocation: 1, offset: 12, format: 'float32' },
        ],
      }];
      const additiveBlend = {
        color: { srcFactor: 'src-alpha', dstFactor: 'one', operation: 'add' },
        alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      };
      const alphaBlend = {
        color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
        alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      };

      this.linePipeline = d.createRenderPipeline({
        layout: holoPipelineLayout,
        vertex: { module: mod, entryPoint: 'vs_line', buffers: vLayout },
        fragment: {
          module: mod,
          entryPoint: 'fs_line',
          targets: [{ format, blend: additiveBlend }],
        },
        primitive: { topology: 'line-list' },
      });

      this.modelPipeline = d.createRenderPipeline({
        layout: holoPipelineLayout,
        vertex: { module: mod, entryPoint: 'vs_model', buffers: modelLayout },
        fragment: {
          module: mod,
          entryPoint: 'fs_line',
          targets: [{ format, blend: alphaBlend }],
        },
        primitive: { topology: 'line-list' },
      });

      this.triPipeline = d.createRenderPipeline({
        layout: holoPipelineLayout,
        vertex: { module: mod, entryPoint: 'vs_line', buffers: vLayout },
        fragment: {
          module: mod,
          entryPoint: 'fs_line',
          targets: [{ format, blend: additiveBlend }],
        },
        primitive: { topology: 'triangle-list' },
      });

      this.particlePipeline = d.createRenderPipeline({
        layout: holoPipelineLayout,
        vertex: { module: mod, entryPoint: 'vs_particle' },
        fragment: {
          module: mod,
          entryPoint: 'fs_particle',
          targets: [{ format, blend: additiveBlend }],
        },
        primitive: { topology: 'triangle-list' },
      });

      this.bindGroup = d.createBindGroup({
        layout: holoBindLayout,
        entries: [{ binding: 0, resource: { buffer: this.uniformBuf } }],
      });

      // Build static 256mm P1S cube wireframe + bed grid
      const verts = [];
      const pushLine = (a, b, c) => {
        verts.push(a[0], a[1], a[2], c[0], c[1], c[2], c[3]);
        verts.push(b[0], b[1], b[2], c[0], c[1], c[2], c[3]);
      };
      const s = 0.85;
      const cageCol = [0.35, 0.85, 1.0, 0.28];
      const corners = [
        [-s, -s, -s], [s, -s, -s], [s, -s, s], [-s, -s, s],
        [-s,  s, -s], [s,  s, -s], [s,  s, s], [-s,  s, s],
      ];
      const edges = [
        [0,1],[1,2],[2,3],[3,0],
        [4,5],[5,6],[6,7],[7,4],
        [0,4],[1,5],[2,6],[3,7],
      ];
      edges.forEach(([i, j]) => pushLine(corners[i], corners[j], cageCol));

      const gridCol = [0.32, 0.72, 0.95, 0.18];
      for (let i = -3; i <= 3; i++) {
        const g = (i / 4) * s;
        pushLine([g, -s, -s], [g, -s, s], gridCol);
        pushLine([-s, -s, g], [s, -s, g], gridCol);
      }

      const arr = new Float32Array(verts);
      this.staticLineCount = verts.length / 7;
      this.staticLineBuf = d.createBuffer({
        size: arr.byteLength,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
      d.queue.writeBuffer(this.staticLineBuf, 0, arr);

      this.dynLineBuf = d.createBuffer({
        size: 64 * 28,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
      this.dynTriBuf = d.createBuffer({
        size: 96 * 28,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
    },

    uploadGeometryBinary(arrayBuf) {
      if (!arrayBuf || arrayBuf.byteLength < 32) return;
      const view = new DataView(arrayBuf);
      const magic = view.getUint32(0, true);
      if (magic !== 0x4d4f5441) return;
      const segCount = view.getUint32(4, true);
      const vertexBytes = segCount * 32;
      if (arrayBuf.byteLength < 32 + vertexBytes || segCount === 0) return;

      this.modelVertexCount = segCount * 2;
      if (state.gpuReady && state.gpuDevice) {
        this.modelBuf?.destroy();
        this.modelBuf = state.gpuDevice.createBuffer({
          size: vertexBytes,
          usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
        });
        // Zero-copy upload straight into WebGPU VRAM!
        state.gpuDevice.queue.writeBuffer(this.modelBuf, 0, arrayBuf, 32, vertexBytes);
        this.modelCpuFloats = null;
      } else {
        this.modelCpuFloats = new Float32Array(arrayBuf, 32, segCount * 8);
      }
    },

    activeLayerNum() {
      const total = state.job?.layer_count || state.telemetry?.layers || 1;
      if (!state.holoLiveLock) {
        return Math.max(1, Math.min(total, state.holoInspectLayer));
      }
      return Math.max(1, Math.min(total, state.telemetry?.layer || 1));
    },

    render(nowSec) {
      if (state.activeTab !== 'core' && !isMultiPane()) return;
      const rect = this.canvas.getBoundingClientRect();
      if (rect.width < 2 || rect.height < 2) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.round(rect.width * dpr);
      const h = Math.round(rect.height * dpr);
      if (this.canvas.width !== w || this.canvas.height !== h) {
        this.canvas.width = w;
        this.canvas.height = h;
      }

      const t = state.telemetry;
      const job = state.job;
      const hasModel = this.modelVertexCount > 0 && job?.status === 'ready';
      const activeLayer = this.activeLayerNum();
      const totalLayers = Math.max(1, job?.layer_count || t?.layers || 1);

      let zMm = 0;
      if (hasModel && job.layers?.length) {
        const entry = job.layers[Math.min(activeLayer - 1, job.layers.length - 1)];
        zMm = entry ? entry.z_mm : (activeLayer / totalLayers) * (job.bounds_max?.[2] || 50);
      } else {
        zMm = (activeLayer / totalLayers) * 256;
      }
      const zFrac = Math.min(Math.max(zMm / 256.0, 0.002), 1.0);
      const heat = Math.min((t?.nozzle_temp ?? 30) / 260, 1.0);
      const speed = (t?.speed_mag ?? 100) / 100;
      const yaw = state.orbitYaw + nowSec * 0.16 + state.gyroYaw;
      const pitch = Math.max(-0.9, Math.min(1.15, state.orbitPitch + state.gyroPitch));

      // Compute camera target + zoom distance (FIT tightly onto real model vs full 256mm chamber)
      let target = [0, -0.35, 0];
      let dist = 3.65;
      if (hasModel && state.holoFit) {
        const s = 0.85;
        const inv = (2 * s) / 256.0;
        const cx = job.center_mm[0] * inv - s;
        const cy = job.center_mm[2] * inv - s;
        const cz = (256.0 - job.center_mm[1]) * inv - s;
        target = [cx, cy, cz];
        const maxExtent = Math.max(job.size_mm[0], job.size_mm[1], job.size_mm[2], 32) * inv;
        dist = Math.max(1.15, Math.min(3.55, maxExtent * 1.95));
      }
      dist = Math.max(0.65, Math.min(5.5, dist / Math.max(0.4, state.holoZoom)));

      const mvp = buildMvpTarget(w / h, yaw, pitch, dist, target);

      if (state.gpuReady && this.ctx && state.gpuDevice) {
        const d = state.gpuDevice;
        const uBuf = new Float32Array(24);
        uBuf.set(mvp, 0);
        uBuf[16] = nowSec;
        uBuf[17] = zFrac;
        uBuf[18] = heat;
        uBuf[19] = speed;
        uBuf[20] = activeLayer;
        uBuf[21] = totalLayers;
        uBuf[22] = state.holoColorMode;
        uBuf[23] = state.holoGhost ? 1.0 : 0.0;
        d.queue.writeBuffer(this.uniformBuf, 0, uBuf);

        const s = 0.85;
        const y = -s + zFrac * (2 * s);
        const dLines = [];
        const addL = (a, b, c) => {
          dLines.push(a[0], a[1], a[2], c[0], c[1], c[2], c[3]);
          dLines.push(b[0], b[1], b[2], c[0], c[1], c[2], c[3]);
        };
        const zCol = [0.40, 0.96, 1.0, 0.75];
        addL([-s, y, -s], [s, y, -s], zCol);
        addL([s, y, -s], [s, y, s], zCol);
        addL([s, y, s], [-s, y, s], zCol);
        addL([-s, y, s], [-s, y, -s], zCol);

        // If no model yet, draw fallback coreXY crosshair
        if (!hasModel) {
          const hx = Math.cos(nowSec * 1.9 * speed) * 0.42 * Math.sin(nowSec * 0.7);
          const hz = Math.sin(nowSec * 2.3 * speed) * 0.42;
          const gCol = [1.0, 0.55, 0.35, 0.85];
          addL([-s, y, hz], [s, y, hz], gCol);
          addL([hx, y, -s], [hx, y, s], gCol);
        }
        d.queue.writeBuffer(this.dynLineBuf, 0, new Float32Array(dLines));

        const tVerts = [];
        const addTri = (a, b, c, col) => {
          tVerts.push(a[0], a[1], a[2], col[0], col[1], col[2], col[3]);
          tVerts.push(b[0], b[1], b[2], col[0], col[1], col[2], col[3]);
          tVerts.push(c[0], c[1], c[2], col[0], col[1], col[2], col[3]);
        };
        const planeCol = [0.35, 0.90, 1.0, hasModel ? 0.06 : 0.14];
        addTri([-s, y, -s], [s, y, -s], [s, y, s], planeCol);
        addTri([-s, y, -s], [s, y, s], [-s, y, s], planeCol);
        d.queue.writeBuffer(this.dynTriBuf, 0, new Float32Array(tVerts));

        const enc = d.createCommandEncoder();
        const view = this.ctx.getCurrentTexture().createView();
        const pass = enc.beginRenderPass({
          colorAttachments: [{
            view,
            clearValue: { r: 0, g: 0, b: 0, a: 0 },
            loadOp: 'clear',
            storeOp: 'store',
          }],
        });

        // 1. Static P1S chamber wireframe & bed grid
        pass.setPipeline(this.linePipeline);
        pass.setBindGroup(0, this.bindGroup);
        pass.setVertexBuffer(0, this.staticLineBuf);
        pass.draw(this.staticLineCount);

        // 2. Active Z-slice laser boundary
        pass.setVertexBuffer(0, this.dynLineBuf);
        pass.draw(dLines.length / 7);

        // 3. REAL 3D MODEL TOOLPATHS!
        if (hasModel && this.modelBuf && this.modelVertexCount > 0) {
          pass.setPipeline(this.modelPipeline);
          pass.setBindGroup(0, this.bindGroup);
          pass.setVertexBuffer(0, this.modelBuf);
          pass.draw(this.modelVertexCount);
        }

        // 4. Translucent Z-slice laser sheet
        pass.setPipeline(this.triPipeline);
        pass.setBindGroup(0, this.bindGroup);
        pass.setVertexBuffer(0, this.dynTriBuf);
        pass.draw(tVerts.length / 7);

        // 5. Orbiting GPU quantum particles
        pass.setPipeline(this.particlePipeline);
        pass.setBindGroup(0, this.bindGroup);
        pass.draw(6, 110);

        pass.end();
        d.queue.submit([enc.finish()]);
      } else if (this.fallback2d) {
        const ctx = this.fallback2d;
        ctx.clearRect(0, 0, w, h);
        const proj = (px, py, pz) => {
          const x = mvp[0]*px + mvp[4]*py + mvp[8]*pz + mvp[12];
          const y = mvp[1]*px + mvp[5]*py + mvp[9]*pz + mvp[13];
          const ww = mvp[3]*px + mvp[7]*py + mvp[11]*pz + mvp[15];
          if (ww <= 0.05) return null;
          return [(x / ww * 0.5 + 0.5) * w, (0.5 - y / ww * 0.5) * h];
        };
        const s = 0.85;
        const y = -s + zFrac * (2 * s);
        const cs = [
          [-s,-s,-s],[s,-s,-s],[s,-s,s],[-s,-s,s],
          [-s, s,-s],[s, s,-s],[s, s,s],[-s, s,s],
        ].map((p) => proj(p[0], p[1], p[2]));
        ctx.strokeStyle = 'rgba(102,230,252,0.22)';
        ctx.lineWidth = 1;
        [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]].forEach(([a,b]) => {
          if (cs[a] && cs[b]) {
            ctx.beginPath(); ctx.moveTo(cs[a][0], cs[a][1]); ctx.lineTo(cs[b][0], cs[b][1]); ctx.stroke();
          }
        });

        // Draw real 3D model toolpaths in 2D fallback (decimated to ~6000 segments for 60fps)
        if (this.modelCpuFloats && this.modelVertexCount > 0) {
          const f = this.modelCpuFloats;
          const totalSegs = this.modelVertexCount / 2;
          const stride = Math.max(1, Math.floor(totalSegs / 6500));
          ctx.lineWidth = 1.1;
          for (let i = 0; i < totalSegs; i += stride) {
            const off = i * 8;
            const meta = f[off + 3];
            const layer = Math.floor(meta / 16);
            if (layer > activeLayer && !state.holoGhost) continue;
            const p0 = proj(f[off], f[off + 1], f[off + 2]);
            const p1 = proj(f[off + 4], f[off + 5], f[off + 6]);
            if (!p0 || !p1) continue;
            if (Math.abs(layer - activeLayer) <= 0.6) {
              ctx.strokeStyle = '#ffdf78';
            } else if (layer > activeLayer) {
              ctx.strokeStyle = 'rgba(102,230,252,0.12)';
            } else {
              const fid = Math.round(meta - layer * 16);
              ctx.strokeStyle = FEAT_COLORS[fid] || '#66e6fc';
            }
            ctx.beginPath();
            ctx.moveTo(p0[0], p0[1]);
            ctx.lineTo(p1[0], p1[1]);
            ctx.stroke();
          }
        }

        const zp = [[-s,y,-s],[s,y,-s],[s,y,s],[-s,y,s]].map((p) => proj(p[0], p[1], p[2]));
        if (zp.every(Boolean)) {
          ctx.strokeStyle = 'rgba(102,230,252,0.65)';
          ctx.beginPath();
          ctx.moveTo(zp[0][0], zp[0][1]);
          zp.slice(1).forEach((p) => ctx.lineTo(p[0], p[1]));
          ctx.closePath();
          ctx.stroke();
        }
      }
    },
  };

  function buildMvpTarget(aspect, yaw, pitch, dist, target) {
    const fov = 0.85;
    const f = 1.0 / Math.tan(fov / 2);
    const near = 0.05, far = 25.0;
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);

    const r00 = cy,      r01 = 0,  r02 = -sy;
    const r10 = sp * sy, r11 = cp, r12 = sp * cy;
    const r20 = cp * sy, r21 = -sp, r22 = cp * cy;

    // Translate world by -target, then rotate, then translate by (0, 0, -dist)
    const tx = -target[0], ty = -target[1], tz = -target[2];
    const m03 = r00 * tx + r01 * ty + r02 * tz;
    const m13 = r10 * tx + r11 * ty + r12 * tz;
    const m23 = r20 * tx + r21 * ty + r22 * tz - dist;

    const px = f / aspect;
    const py = f;
    const pz = far / (near - far);
    const pw = (far * near) / (near - far);

    return new Float32Array([
      px * r00, py * r10, pz * r20, -r20,
      px * r01, py * r11, pz * r21, -r21,
      px * r02, py * r12, pz * r22, -r22,
      px * m03, py * m13, pz * m23 + pw, -m23,
    ]);
  }

  // ==================== AMBIENT COSMIC AURA BACKGROUND ====================
  const aura = {
    canvas: null,
    ctx: null,
    init() {
      this.canvas = $('aura-canvas');
      this.ctx = this.canvas.getContext('2d');
      this.resize();
      window.addEventListener('resize', () => this.resize());
    },
    resize() {
      this.canvas.width = Math.max(1, Math.round(window.innerWidth * 0.35));
      this.canvas.height = Math.max(1, Math.round(window.innerHeight * 0.35));
    },
    render(t) {
      const c = this.ctx;
      if (!c) return;
      const w = this.canvas.width, h = this.canvas.height;
      c.clearRect(0, 0, w, h);

      const st = state.telemetry?.state || 'IDLE';
      const heat = Math.min((state.telemetry?.nozzle_temp ?? 30) / 260, 1);

      const blobs = [
        {
          x: w * (0.25 + 0.18 * Math.sin(t * 0.25)),
          y: h * (0.18 + 0.12 * Math.cos(t * 0.21)),
          r: Math.max(w, h) * 0.55,
          col: st === 'FAILED' ? 'rgba(255,77,109,0.22)' :
               st === 'FINISH' ? 'rgba(115,236,178,0.20)' :
               'rgba(102,230,252,0.16)',
        },
        {
          x: w * (0.78 + 0.16 * Math.cos(t * 0.19)),
          y: h * (0.45 + 0.15 * Math.sin(t * 0.23)),
          r: Math.max(w, h) * 0.5,
          col: state.fxMode === 5
            ? `hsla(${(t * 45) % 360}, 90%, 55%, 0.22)`
            : `rgba(192,108,255,${0.12 + heat * 0.08})`,
        },
        {
          x: w * (0.5 + 0.2 * Math.sin(t * 0.15 + 2)),
          y: h * (0.85 + 0.08 * Math.cos(t * 0.28)),
          r: Math.max(w, h) * 0.45,
          col: `rgba(255,112,72,${0.05 + heat * 0.16})`,
        },
      ];

      blobs.forEach((b) => {
        const g = c.createRadialGradient(b.x, b.y, 0, b.x, b.y, b.r);
        g.addColorStop(0, b.col);
        g.addColorStop(1, 'rgba(4,7,12,0)');
        c.fillStyle = g;
        c.fillRect(0, 0, w, h);
      });
    },
  };

  // ==================== THERMAL OSCILLOSCOPE ====================
  function drawScope() {
    if (state.activeTab !== 'core' && !isMultiPane()) return;
    const canvas = $('scope-canvas');
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 10) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.round(rect.width * dpr);
    const h = Math.round(rect.height * dpr);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, w, h);

    const pts = state.history;
    const padL = 34 * dpr, padR = 12 * dpr, padT = 14 * dpr, padB = 18 * dpr;
    const gw = w - padL - padR;
    const gh = h - padT - padB;

    // Grid lines
    const maxTemp = Math.max(
      260,
      ...pts.map((p) => Math.max(p.nozzle || 0, p.nozzle_target || 0) + 15)
    );
    ctx.strokeStyle = 'rgba(130, 180, 220, 0.10)';
    ctx.lineWidth = 1;
    ctx.font = `${9 * dpr}px ui-monospace, monospace`;
    ctx.fillStyle = 'rgba(142, 165, 190, 0.72)';

    [0, 60, 120, 180, 240].forEach((deg) => {
      if (deg > maxTemp) return;
      const y = padT + gh - (deg / maxTemp) * gh;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();
      ctx.fillText(`${deg}°`, 4 * dpr, y + 3 * dpr);
    });

    if (pts.length < 2) {
      ctx.fillStyle = 'rgba(102, 230, 252, 0.6)';
      ctx.fillText('SAMPLING THERMAL TRACE...', padL + 12 * dpr, padT + gh * 0.5);
      return;
    }

    const toX = (i) => padL + (i / (pts.length - 1)) * gw;
    const toY = (v) => padT + gh - (Math.max(0, Math.min(v, maxTemp)) / maxTemp) * gh;

    const trace = (key, color, dashed, glow) => {
      ctx.save();
      ctx.beginPath();
      pts.forEach((p, i) => {
        const x = toX(i), y = toY(p[key] || 0);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = color;
      ctx.lineWidth = (dashed ? 1.2 : 2.2) * dpr;
      if (dashed) ctx.setLineDash([4 * dpr, 4 * dpr]);
      if (glow) {
        ctx.shadowColor = color;
        ctx.shadowBlur = 10 * dpr;
      }
      ctx.stroke();

      if (!dashed) {
        const last = pts[pts.length - 1];
        const lx = toX(pts.length - 1), ly = toY(last[key] || 0);
        ctx.beginPath();
        ctx.arc(lx, ly, 3.6 * dpr, 0, Math.PI * 2);
        ctx.fillStyle = '#fff';
        ctx.fill();
      }
      ctx.restore();
    };

    trace('nozzle_target', 'rgba(255, 122, 89, 0.45)', true, false);
    trace('bed_target', 'rgba(255, 208, 119, 0.45)', true, false);
    trace('bed', '#ffd077', false, true);
    trace('nozzle', '#ff7a59', false, true);
  }

  // ==================== CAMERA FRAME FETCHER ====================
  let fetchingFrame = false;
  let queuedFrameId = 0;

  async function fetchCameraFrame(frameId) {
    if (fetchingFrame) {
      queuedFrameId = Math.max(queuedFrameId, frameId || 0);
      return;
    }
    fetchingFrame = true;
    try {
      const res = await fetch(`/api/camera/frame?id=${frameId || Date.now()}`, { cache: 'no-store' });
      if (!res.ok) return;
      const fid = Number(res.headers.get('x-frame-id') || frameId || 0);
      const capMs = Number(res.headers.get('x-captured-ms') || Date.now());
      const blob = await res.blob();
      const bitmap = await createImageBitmap(blob);
      state.lastFrameId = fid;
      state.lastFrameMs = capMs;
      gpuCam.uploadBitmap(bitmap);
    } catch (_) {
    } finally {
      fetchingFrame = false;
      if (queuedFrameId > state.lastFrameId) {
        const next = queuedFrameId;
        queuedFrameId = 0;
        fetchCameraFrame(next);
      }
    }
  }

  // ==================== TELEMETRY UI RENDERING ====================
  function cleanJobName(name) {
    if (!name) return 'STANDBY';
    return name.replace(/\.gcode\.3mf$/i, '').replace(/\.3mf$/i, '').replace(/\.gcode$/i, '');
  }

  function fmtTemp(v) {
    return v == null ? '--°' : `${Math.round(v)}°`;
  }

  function fmtRemaining(mins) {
    if (mins == null || mins === 0) return '--';
    const h = Math.floor(mins / 60);
    const m = mins % 60;
    return h > 0 ? `${h}h ${String(m).padStart(2, '0')}m` : `${m}m`;
  }

  function heatColor(temp, isBed) {
    if (temp == null) return '#66e6fc';
    const ratio = isBed ? temp / 95 : temp / 245;
    if (ratio < 0.22) return '#66e6fc';
    if (ratio < 0.55) return '#ffd077';
    if (ratio < 0.85) return '#ff8a5b';
    return '#ff4d6d';
  }

  function setArc(elId, value, maxVal) {
    const el = $(elId);
    if (!el) return;
    const ratio = Math.max(0, Math.min((value || 0) / maxVal, 1));
    el.style.strokeDashoffset = (ARC_LEN * (1 - ratio)).toFixed(1);
  }

  function updateTurbine(cellId, valId, pct) {
    const cell = $(cellId);
    const val = $(valId);
    if (!cell || !val) return;
    const p = pct ?? 0;
    val.textContent = pct == null ? '--%' : `${p}%`;
    if (p > 2) {
      cell.classList.add('spinning');
      const dur = Math.max(0.22, 2.2 - (p / 100) * 1.95);
      cell.style.setProperty('--spin-dur', `${dur.toFixed(2)}s`);
    } else {
      cell.classList.remove('spinning');
    }
  }

  function renderTelemetry() {
    const t = state.telemetry;
    if (!t) return;

    const displayState = !t.online ? 'OFFLINE' : (t.state || 'IDLE');
    document.body.dataset.state = displayState;
    $('state-text').textContent = displayState;
    $('stage-line').textContent = !t.online
      ? (t.connection_error || 'RECONNECTING TO P1S...')
      : `${t.stage_name || displayState} · ${t.speed_name || 'STANDARD'} ${t.speed_mag ?? 100}%`;

    // Wi-Fi meter
    const dbm = t.wifi_dbm;
    $('wifi-dbm').textContent = dbm != null ? `${dbm}` : '--';
    const bars = dbm == null ? 0 : dbm >= -52 ? 4 : dbm >= -64 ? 3 : dbm >= -75 ? 2 : 1;
    document.querySelectorAll('#wifi-meter .wbar').forEach((b, i) => {
      b.classList.toggle('lit', i < bars);
    });

    // Chamber light buttons
    const lightOn = t.chamber_light === true;
    $('btn-light-quick')?.classList.toggle('lit', lightOn);
    const deckLight = $('deck-light-btn');
    if (deckLight) {
      deckLight.classList.toggle('on', lightOn);
      $('deck-light-state').textContent = t.chamber_light == null ? 'UNKNOWN' : (lightOn ? 'ILLUMINATED' : 'DARK');
    }

    // Hero progress (mobile + desktop topbar mission strip)
    const pct = t.percent ?? 0;
    const jobClean = cleanJobName(t.job);
    $('job-name').textContent = jobClean;
    $('hero-pct').textContent = t.percent != null ? String(pct) : '--';
    $('plasma-fill').style.width = `${pct}%`;
    $('cam-laser-fill').style.width = `${pct}%`;

    const dtJob = $('dt-job-name');
    if (dtJob) dtJob.textContent = jobClean;
    const dtFill = $('dt-progress-fill');
    if (dtFill) dtFill.style.width = `${pct}%`;
    const dtPct = $('dt-pct');
    if (dtPct) dtPct.textContent = t.percent != null ? `${pct}%` : '--%';

    // Layer, remaining, ETA
    const layerText = (t.layer != null && t.layers != null && t.layers > 0)
      ? `${t.layer}/${t.layers}`
      : (t.layer != null ? `${t.layer}` : '--');
    $('stat-layer').textContent = layerText;
    const dtLayer = $('dt-layer');
    if (dtLayer) dtLayer.textContent = `L${layerText}`;

    if (t.avg_layer_secs) {
      $('stat-pace').textContent = `${Math.round(t.avg_layer_secs)}s / layer`;
    } else if (t.last_layer_secs) {
      $('stat-pace').textContent = `${Math.round(t.last_layer_secs)}s / layer`;
    } else {
      $('stat-pace').textContent = t.stage_name || 'tracking';
    }

    const remText = fmtRemaining(t.remaining_min);
    $('stat-remaining').textContent = remText;
    $('stat-speed-sub').textContent = `${t.speed_mag ?? 100}% ${t.speed_name || 'STD'}`;
    const dtRem = $('dt-rem');
    if (dtRem) dtRem.textContent = remText === '--' ? '--' : `${remText} left`;

    if (t.eta_unix_ms && t.remaining_min > 0) {
      const d = new Date(t.eta_unix_ms);
      const etaStr = d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', hour12: false });
      $('stat-eta').textContent = etaStr;
      const today = new Date();
      $('stat-eta-day').textContent = d.getDate() === today.getDate() ? 'today' : 'tomorrow';
      const dtEta = $('dt-eta');
      if (dtEta) dtEta.textContent = `ETA ${etaStr}`;
    } else {
      $('stat-eta').textContent = '--:--';
      $('stat-eta-day').textContent = t.state === 'FINISH' ? 'completed' : 'standby';
      const dtEta = $('dt-eta');
      if (dtEta) dtEta.textContent = t.state === 'FINISH' ? 'DONE' : 'STANDBY';
    }

    // Dual thermal reactor arcs (mobile) + inline Bay 1 readouts (desktop)
    const nozTxt = t.nozzle_temp != null ? `${t.nozzle_temp.toFixed(1)}°` : '--°';
    const bedTxt = t.bed_temp != null ? `${t.bed_temp.toFixed(1)}°` : '--°';
    $('temp-nozzle').textContent = nozTxt;
    $('temp-nozzle-tgt').textContent = `TGT ${fmtTemp(t.nozzle_target)}`;
    $('nozzle-spec').textContent = t.nozzle_diameter ? `${t.nozzle_diameter}mm` : 'HOTEND';
    $('card-nozzle').style.setProperty('--heat-color', heatColor(t.nozzle_temp, false));
    setArc('arc-nozzle-val', t.nozzle_temp, 300);
    setArc('arc-nozzle-target', t.nozzle_target, 300);

    $('temp-bed').textContent = bedTxt;
    $('temp-bed-tgt').textContent = `TGT ${fmtTemp(t.bed_target)}`;
    const bedDiff = (t.bed_temp != null && t.bed_target != null) ? (t.bed_temp - t.bed_target) : null;
    $('bed-delta').textContent = bedDiff != null ? `Δ ${bedDiff >= 0 ? '+' : ''}${bedDiff.toFixed(1)}°` : 'PLATE';
    $('card-bed').style.setProperty('--heat-color', heatColor(t.bed_temp, true));
    setArc('arc-bed-val', t.bed_temp, 115);
    setArc('arc-bed-target', t.bed_target, 115);

    const dtNoz = $('dt-temp-noz');
    if (dtNoz) dtNoz.textContent = nozTxt;
    const dtNozTgt = $('dt-tgt-noz');
    if (dtNozTgt) dtNozTgt.textContent = `/ ${fmtTemp(t.nozzle_target)}`;
    const dtBed = $('dt-temp-bed');
    if (dtBed) dtBed.textContent = bedTxt;
    const dtBedTgt = $('dt-tgt-bed');
    if (dtBedTgt) dtBedTgt.textContent = `/ ${fmtTemp(t.bed_target)}`;

    // Gear pills (Mobile + Desktop topbar)
    const lvl = t.speed_level;
    $('quick-gear-label').textContent = `${t.speed_name || 'STANDARD'} · ${t.speed_mag ?? 100}%`;
    document.querySelectorAll('.gear-pill, .dt-seg-btn').forEach((btn) => {
      btn.classList.toggle('active', Number(btn.dataset.speed) === lvl);
    });

    // Pause / Resume (Mobile Deck + Desktop Bay 4)
    const isPaused = t.state === 'PAUSE';
    $('deck-pause-icon').textContent = isPaused ? '▶' : '⏸';
    $('deck-pause-label').textContent = isPaused ? 'RESUME PRINT' : 'PAUSE PRINT';
    $('deck-pause-state').textContent = t.state || 'STANDBY';
    $('deck-pause-btn').classList.toggle('active-cyan', isPaused);
    const dtPause = $('dt-pause-btn');
    if (dtPause) {
      dtPause.textContent = isPaused ? '▶ RESUME' : '⏸ PAUSE';
      dtPause.classList.toggle('active', isPaused);
    }

    // Hologram HUD readouts
    syncHoloReadouts();

    // Turbines
    updateTurbine('turb-part', 'fan-part-val', t.part_fan);
    updateTurbine('turb-aux', 'fan-aux-val', t.aux_fan);
    updateTurbine('turb-chamber', 'fan-chamber-val', t.chamber_fan);
    updateTurbine('turb-hotend', 'fan-hotend-val', t.heatbreak_fan);

    // Filament / AMS bay
    renderSpoolBay(t);

    // Diagnostics & HMS alerts
    const hasErr = (t.print_error && t.print_error !== 0) || (t.hms && t.hms.length > 0);
    const alertCard = $('alert-card');
    if (hasErr) {
      const lines = [];
      if (t.print_error && t.print_error !== 0) {
        lines.push(`PRINT_ERR 0x${t.print_error.toString(16).toUpperCase().padStart(8, '0')}`);
      }
      (t.hms || []).forEach((h) => lines.push(h.label));
      $('alert-body').textContent = lines.join(' · ');
      alertCard.hidden = false;
      $('diag-hms').textContent = `${lines.length} FAULT(S)`;
      $('diag-hms').classList.remove('accent-mint');
      $('diag-hms').classList.add('danger-text');
    } else {
      alertCard.hidden = true;
      $('diag-hms').textContent = 'NOMINAL // 0 FAULTS';
      $('diag-hms').classList.add('accent-mint');
      $('diag-hms').classList.remove('danger-text');
    }

    $('diag-sd').textContent = t.sdcard == null ? '--' : (t.sdcard ? 'MOUNTED' : 'ABSENT');
    $('diag-source').textContent = (t.print_type || '--').toUpperCase();
    $('diag-nozzle-hw').textContent = `${t.nozzle_diameter || '0.4'}mm ${(t.nozzle_type || '').replace(/_/g, ' ').toUpperCase()}`;
    $('hardware-spec').textContent = `P1S · ${t.nozzle_diameter || '0.4'}MM`;

    drawScope();
    renderJobIntelligence();
    synth.modulate();
  }

  // ==================== DEEP MODEL INTELLIGENCE & LAYER PROFILE ====================
  let fetchingGeom = false;

  async function fetchJobGeometryIfNeeded(job) {
    if (!job || job.status !== 'ready' || !job.file) return;
    if (state.loadedGeomFile === job.file && gpuHolo.modelVertexCount > 0) return;
    if (fetchingGeom) return;
    fetchingGeom = true;
    try {
      const res = await fetch(`/api/job/geometry?file=${encodeURIComponent(job.file)}`, { cache: 'no-store' });
      if (!res.ok) return;
      const buf = await res.arrayBuffer();
      gpuHolo.uploadGeometryBinary(buf);
      state.loadedGeomFile = job.file;
      syncHoloReadouts();
    } catch (_) {
    } finally {
      fetchingGeom = false;
    }
  }

  function syncHoloReadouts() {
    const t = state.telemetry;
    const job = state.job;
    const total = job?.layer_count || t?.layers || 1;
    const liveLayer = Math.max(1, Math.min(total, t?.layer || 1));
    const activeLayer = state.holoLiveLock ? liveLayer : Math.max(1, Math.min(total, state.holoInspectLayer));

    const slider = $('holo-layer-slider');
    if (slider) {
      slider.max = String(Math.max(1, total));
      slider.value = String(activeLayer);
    }
    $('holo-slice-val').textContent = `L${activeLayer}`;
    $('btn-holo-live')?.classList.toggle('active', state.holoLiveLock);

    const badge = $('holo-model-badge');
    if (badge) {
      if (!job || job.status === 'idle') {
        badge.textContent = 'AWAITING JOB';
      } else if (job.status === 'downloading') {
        badge.textContent = job.download_pct != null
          ? `FETCHING 3MF · ${job.download_pct}%`
          : 'FETCHING 3MF FROM P1S SD...';
      } else if (job.status === 'analyzing') {
        badge.textContent = 'PARSING G-CODE LAYERS...';
      } else if (job.status === 'error') {
        badge.textContent = '3MF FETCH FAILED';
      } else {
        badge.textContent = `${job.gpu_segments.toLocaleString()} SEGMENTS · REAL 3MF`;
      }
    }

    const layerEntry = job?.layers?.[activeLayer - 1];
    const maxZ = job?.bounds_max?.[2] || 0;
    if (layerEntry) {
      $('holo-z-readout').textContent = `Z: ${layerEntry.z_mm.toFixed(2)} / ${maxZ.toFixed(1)}mm`;
    } else {
      const zPct = total > 0 ? ((activeLayer / total) * 100).toFixed(1) : '0.0';
      $('holo-z-readout').textContent = `Z: ${zPct}%`;
    }
    $('holo-k-readout').textContent = `PA K: ${t?.k_factor || '--'}`;
    $('holo-box-readout').textContent = job?.status === 'ready'
      ? `${Math.round(job.size_mm[0])}×${Math.round(job.size_mm[1])}×${Math.round(job.size_mm[2])}mm`
      : 'DRAG TO ORBIT';
    $('holo-title').textContent = state.holoLiveLock
      ? `LIVE LAYER ${activeLayer} OF ${total}`
      : `INSPECTING LAYER ${activeLayer} OF ${total}`;

    drawLayerProfile();
  }

  function renderJobIntelligence() {
    const job = state.job;
    const t = state.telemetry;
    const chip = $('intel-status-chip');
    if (!job || job.status === 'idle') {
      if (chip) chip.textContent = 'IDLE';
      return;
    }
    if (job.status === 'downloading') {
      if (chip) chip.textContent = 'FTPS FETCH';
      $('intel-title').textContent = cleanJobName(job.file);
      return;
    }
    if (job.status === 'analyzing') {
      if (chip) chip.textContent = 'ANALYZING';
      return;
    }
    if (job.status === 'error') {
      if (chip) chip.textContent = 'UNAVAILABLE';
      $('intel-title').textContent = job.error || 'Analysis failed';
      return;
    }

    if (chip) chip.textContent = '3MF LOCKED';
    $('intel-title').textContent = cleanJobName(job.file);

    const [sx, sy, sz] = job.size_mm;
    $('intel-dims').textContent = `${sx.toFixed(0)}×${sy.toFixed(0)}×${sz.toFixed(0)}mm`;
    $('intel-fit').textContent = job.fits_p1s
      ? `center (${Math.round(job.center_mm[0])}, ${Math.round(job.center_mm[1])})`
      : 'EXCEEDS P1S PLATE';

    // Exact mass deposited up to current layer based on cumulative layer extrusion!
    const activeLayer = gpuHolo.activeLayerNum();
    const lEntry = job.layers?.[Math.min(activeLayer - 1, (job.layers?.length || 1) - 1)];
    const frac = (lEntry && job.total_extrusion_mm > 0)
      ? Math.min(1, lEntry.cumulative_mm / job.total_extrusion_mm)
      : ((t?.percent ?? 0) / 100);
    const usedG = job.filament_g * frac;
    const leftG = Math.max(0, job.filament_g - usedG);
    const leftM = Math.max(0, job.filament_m * (1 - frac));
    $('intel-mass').textContent = `${usedG.toFixed(1)} / ${job.filament_g.toFixed(1)}g`;
    $('intel-mass-sub').textContent = `${leftG.toFixed(1)}g · ${leftM.toFixed(1)}m left`;

    $('intel-lh').textContent = job.layer_height_mm ? `${job.layer_height_mm.toFixed(2)}mm` : `${job.layer_count} lyrs`;
    $('intel-segs').textContent = `${job.extrusion_segments.toLocaleString()} extrusions`;

    $('intel-speed').textContent = `${Math.round(job.min_speed_mms)}–${Math.round(job.max_speed_mms)} mm/s`;
    $('intel-retracts').textContent = `${job.retractions.toLocaleString()} retracts`;

    const mb = (job.file_bytes / (1024 * 1024)).toFixed(1);
    $('intel-file-size').textContent = `${mb} MiB · ${(job.line_count / 1000).toFixed(0)}k lines`;

    // Stacked feature composition bar
    const bar = $('feat-bar');
    const leg = $('feat-legend');
    if (bar && leg && job.features?.length) {
      bar.innerHTML = job.features
        .filter((f) => f.pct >= 0.4)
        .map((f) => `<div class="feat-seg" style="width:${f.pct}%;background:${FEAT_COLORS[f.id] || '#66e6fc'}"></div>`)
        .join('');
      leg.innerHTML = job.features
        .slice(0, 6)
        .map((f) => `<span class="feat-item"><span class="feat-swatch" style="background:${FEAT_COLORS[f.id] || '#66e6fc'}"></span>${escapeHtml(f.label)} ${f.pct.toFixed(0)}%</span>`)
        .join('');
    }

    syncHoloReadouts();
    fetchJobGeometryIfNeeded(job);
  }

  function drawLayerProfile() {
    if (state.activeTab !== 'core' && !isMultiPane()) return;
    const canvas = $('profile-canvas');
    const job = state.job;
    if (!canvas || !job || !job.layers?.length) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 10) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.round(rect.width * dpr);
    const h = Math.round(rect.height * dpr);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }

    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, w, h);

    const layers = job.layers;
    const maxExt = Math.max(1, ...layers.map((l) => l.extrusion_mm));
    const padX = 6 * dpr, padT = 10 * dpr, padB = 6 * dpr;
    const gw = w - padX * 2;
    const gh = h - padT - padB;
    const activeLayer = gpuHolo.activeLayerNum();
    const liveLayer = state.telemetry?.layer || 1;
    const barW = Math.max(1, gw / layers.length);

    for (let i = 0; i < layers.length; i++) {
      const l = layers[i];
      const bh = Math.max(2 * dpr, (l.extrusion_mm / maxExt) * gh);
      const x = padX + (i / layers.length) * gw;
      const y = padT + gh - bh;
      const num = i + 1;
      if (num === activeLayer) {
        ctx.fillStyle = '#ffdf78';
      } else if (num <= liveLayer) {
        ctx.fillStyle = 'rgba(102, 230, 252, 0.78)';
      } else {
        ctx.fillStyle = 'rgba(130, 100, 220, 0.42)';
      }
      ctx.fillRect(x, y, Math.max(1, barW - (barW > 3 ? 1 : 0)), bh);
    }

    // Glowing active layer vertical needle
    const ax = padX + ((activeLayer - 0.5) / layers.length) * gw;
    ctx.strokeStyle = '#ff6d4a';
    ctx.lineWidth = 1.5 * dpr;
    ctx.beginPath();
    ctx.moveTo(ax, 2 * dpr);
    ctx.lineTo(ax, h - 2 * dpr);
    ctx.stroke();

    const cur = layers[Math.min(activeLayer - 1, layers.length - 1)];
    if (cur) {
      const m = $('profile-layer-meta');
      if (m) {
        m.textContent = `L${cur.layer} · ${cur.z_mm.toFixed(2)}mm · ${(cur.extrusion_mm / 1000).toFixed(2)}m path · ~${Math.round(cur.est_secs)}s`;
      }
    }
  }

  function renderSpoolBay(t) {
    const bay = $('spool-bay');
    if (!bay) return;
    const slots = [];
    if (t.ams_units && t.ams_units.length > 0) {
      $('spool-title').textContent = `AMS MATRIX (${t.ams_units.length} UNIT${t.ams_units.length > 1 ? 'S' : ''})`;
      t.ams_units.forEach((u) => {
        u.trays.forEach((tr) => {
          slots.push({
            label: `AMS ${Number(tr.id) + 1}`,
            material: tr.material || 'EMPTY',
            color: tr.color || '#54697f',
            sub: tr.remain != null && tr.remain >= 0 ? `${tr.remain}% LEFT` : (tr.active ? 'LOADED' : 'READY'),
            active: tr.active,
          });
        });
      });
    } else if (t.external_spool) {
      $('spool-title').textContent = 'EXTERNAL SPOOL FEED';
      slots.push({
        label: 'EXTERNAL',
        material: t.external_spool.material || 'FILAMENT',
        color: t.external_spool.color || '#e8f1fa',
        sub: t.external_spool.active ? 'ACTIVE FEED' : 'STANDBY',
        active: t.external_spool.active,
      });
    } else {
      $('spool-title').textContent = 'FILAMENT BAY';
      slots.push({
        label: 'FEED',
        material: 'NO SPOOL DATA',
        color: '#54697f',
        sub: 'WAITING FOR REPORT',
        active: false,
      });
    }

    bay.innerHTML = slots.map((s) => `
      <div class="spool-slot ${s.active ? 'active' : ''}">
        <div class="spool-disc" style="--spool-color:${s.color}"></div>
        <div class="spool-meta">
          <div class="spool-mat">${escapeHtml(s.material)}</div>
          <div class="spool-sub">${escapeHtml(s.label)} · ${escapeHtml(s.sub)}</div>
        </div>
      </div>
    `).join('');
  }

  function renderConsole() {
    const el = $('console-log');
    if (!el) return;
    $('console-count').textContent = `${state.events.length} EVENTS`;
    const rows = state.events.slice(-50).reverse();
    el.innerHTML = rows.map((ev) => {
      const ts = new Date(ev.ts).toLocaleTimeString([], { hour12: false });
      return `<div class="log-row"><span class="log-ts">${ts}</span><span class="log-tag ${ev.level}">${ev.level.toUpperCase()}</span><span class="log-msg">${escapeHtml(ev.message)}</span></div>`;
    }).join('');
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }

  function updateCameraStatsUI(cam) {
    if (!cam) return;
    const badge = $('cam-rec-badge');
    const lbl = $('cam-status-label');
    if (cam.online) {
      badge?.classList.add('live');
      if (lbl) lbl.textContent = 'LIVE P1S';
    } else {
      badge?.classList.remove('live');
      if (lbl) lbl.textContent = 'LINKING';
    }
    if (cam.fps != null) {
      $('cam-fps-chip').textContent = `${cam.fps.toFixed(1)} FPS`;
    }
    if (cam.timelapse_count != null) {
      const b = $('reel-badge');
      if (b) {
        b.textContent = String(cam.timelapse_count);
        b.hidden = cam.timelapse_count === 0;
      }
      const dtRc = $('dt-reel-count');
      if (dtRc) dtRc.textContent = String(cam.timelapse_count);
    }
  }

  // ==================== TIMELAPSE REEL ====================
  async function syncReel() {
    try {
      const res = await fetch('/api/camera/timelapse', { cache: 'no-store' });
      if (!res.ok) return;
      const data = await res.json();
      state.reelFrames = data.frames || [];
      const slider = $('reel-slider');
      slider.max = String(Math.max(0, state.reelFrames.length - 1));
      if (state.reelFrames.length > 0) {
        state.reelIdx = Math.min(state.reelIdx, state.reelFrames.length - 1);
        if (!state.reelPlaying) state.reelIdx = state.reelFrames.length - 1;
        slider.value = String(state.reelIdx);
        $('reel-empty').classList.add('hidden');
        showReelFrame(state.reelIdx);
      } else {
        $('reel-empty').classList.remove('hidden');
      }
    } catch (_) {}
  }

  function showReelFrame(idx) {
    const f = state.reelFrames[idx];
    if (!f) return;
    state.reelIdx = idx;
    $('reel-slider').value = String(idx);
    $('reel-img').src = `/api/camera/timelapse/${f.id}`;
    $('reel-counter').textContent = `${idx + 1} / ${state.reelFrames.length}`;
    const meta = [];
    if (f.layer != null) meta.push(`L${f.layer}`);
    if (f.percent != null) meta.push(`${f.percent}%`);
    $('reel-meta-chip').textContent = meta.length ? meta.join(' · ') : `FRAME #${f.id}`;
    $('reel-time-chip').textContent = new Date(f.captured_ms).toLocaleTimeString([], { hour12: false });
  }

  function toggleReelPlay() {
    if (state.reelFrames.length < 2) {
      showToast('Need at least 2 frames to play');
      return;
    }
    state.reelPlaying = !state.reelPlaying;
    $('btn-reel-play').textContent = state.reelPlaying ? '⏸ PAUSE REEL' : '▶ PLAY REEL';
    clearInterval(state.reelTimer);
    if (state.reelPlaying) {
      state.reelTimer = setInterval(() => {
        if (!state.reelFrames.length) return;
        let next = state.reelIdx + state.reelDir;
        if (state.reelLoopMode === 'boomerang') {
          if (next >= state.reelFrames.length) {
            state.reelDir = -1;
            next = Math.max(0, state.reelFrames.length - 2);
          } else if (next < 0) {
            state.reelDir = 1;
            next = Math.min(state.reelFrames.length - 1, 1);
          }
        } else {
          state.reelDir = 1;
          next = next % state.reelFrames.length;
        }
        showReelFrame(next);
      }, Math.round(1000 / state.reelFps));
    }
  }

  // ==================== PRINTER CONTROL API ====================
  async function sendControl(payload) {
    if (state.readOnly) {
      haptic(8);
      showToast('PUBLIC FEED · CONTROLS ARE LAN-ONLY');
      return;
    }
    haptic(18);
    synth.click(540);
    try {
      const res = await fetch('/api/control', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (data.ok) {
        showToast(data.message || 'COMMAND SENT');
      } else {
        showToast(`ERR: ${data.error || 'FAILED'}`);
      }
    } catch (e) {
      showToast('NETWORK ERROR');
    }
  }

  // ==================== SSE REAL-TIME STREAM ====================
  function connectEvents() {
    const es = new EventSource('/api/events');

    es.addEventListener('init', (ev) => {
      try {
        const data = JSON.parse(ev.data);
        state.readOnly = Boolean(data.read_only);
        document.body.dataset.readonly = state.readOnly ? 'true' : 'false';
        const roBanner = $('ro-banner');
        if (roBanner) roBanner.hidden = !state.readOnly;
        const topRo = $('top-ro-pill');
        if (topRo) topRo.hidden = !state.readOnly;
        const deckLbl = $('dock-deck-label');
        if (deckLbl) deckLbl.textContent = state.readOnly ? 'FEED' : 'DECK';

        state.telemetry = data.telemetry;
        state.camera = data.camera;
        state.job = data.job || null;
        state.history = data.history || [];
        state.events = data.events || [];
        state.lanUrls = data.lan_urls || [];
        state.httpsUrl = data.https_url || null;

        renderTelemetry();
        renderJobIntelligence();
        renderConsole();
        updateCameraStatsUI(data.camera);
        renderDesktopBeacon();

        if (!state.gpuReady && !window.isSecureContext && state.httpsUrl) {
          const banner = $('https-banner');
          if (banner) {
            banner.href = state.httpsUrl;
            banner.hidden = false;
          }
        }
        if (data.camera?.frame_id) {
          fetchCameraFrame(data.camera.frame_id);
        }
      } catch (e) {
        console.error('SSE init parse error', e);
      }
    });

    es.addEventListener('telemetry', (ev) => {
      try {
        const data = JSON.parse(ev.data);
        state.telemetry = data.telemetry;
        if (data.new_events?.length) {
          state.events.push(...data.new_events);
          if (state.events.length > 80) state.events = state.events.slice(-80);
          renderConsole();
        }
        // Append local history point smoothly if 5s elapsed
        const last = state.history[state.history.length - 1];
        const t = data.telemetry;
        if (t.nozzle_temp != null && t.bed_temp != null && (!last || data.server_ms - last.ts >= 4800)) {
          state.history.push({
            ts: data.server_ms,
            nozzle: t.nozzle_temp,
            nozzle_target: t.nozzle_target || 0,
            bed: t.bed_temp,
            bed_target: t.bed_target || 0,
            percent: t.percent,
            layer: t.layer,
          });
          if (state.history.length > 360) state.history.shift();
        }
        renderTelemetry();
      } catch (_) {}
    });

    es.addEventListener('camera', (ev) => {
      try {
        const pulse = JSON.parse(ev.data);
        const prevCount = state.camera?.timelapse_count ?? 0;
        state.camera = { ...(state.camera || {}), ...pulse };
        updateCameraStatsUI(pulse);
        if (pulse.id > state.lastFrameId) {
          fetchCameraFrame(pulse.id);
        }
        if (isMultiPane() && !state.reelPlaying && pulse.timelapse_count > prevCount) {
          syncReel();
        }
      } catch (_) {}
    });

    es.addEventListener('job', (ev) => {
      try {
        const job = JSON.parse(ev.data);
        state.job = job;
        renderJobIntelligence();
        if (job.status === 'ready') {
          showToast(`3MF ANALYZED: ${job.layer_count} LAYERS`);
        }
      } catch (_) {}
    });

    es.onerror = () => {
      // EventSource automatically reconnects
    };
  }

  // ==================== GESTURES & INTERACTIONS ====================
  function wireInteractions() {
    // Bottom Dock tabs
    document.querySelectorAll('.dock-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const tab = btn.dataset.tab;
        if (tab === state.activeTab) return;
        haptic(10);
        synth.click(760);
        state.activeTab = tab;
        document.querySelectorAll('.dock-btn').forEach((b) => b.classList.toggle('active', b === btn));
        document.querySelectorAll('.view').forEach((v) => v.classList.toggle('active', v.dataset.view === tab));
        $('views-wrap').scrollTop = 0;
        if (tab === 'core') {
          setTimeout(() => { drawScope(); drawLayerProfile(); }, 30);
        } else if (tab === 'reel') {
          syncReel();
        }
      });
    });

    // FX shader pills (synced across desktop overlay & mobile bar)
    document.querySelectorAll('.fx-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const mode = Number(btn.dataset.fx);
        state.fxMode = mode;
        haptic(14);
        synth.click(mode === 5 ? 920 : 640);
        document.querySelectorAll('.fx-btn').forEach((b) => b.classList.toggle('active', Number(b.dataset.fx) === mode));
        $('cam-fx-chip').textContent = FX_NAMES[mode];
        synth.modulate();
        if (mode === 5) showToast('ACID SHADER ENGAGED ⚛');
      });
    });

    // Desktop Left-Cinema LIVE | REEL switcher
    document.querySelectorAll('[data-cinema]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const mode = btn.dataset.cinema;
        $('views-wrap').dataset.dtCinema = mode;
        document.querySelectorAll('[data-cinema]').forEach((b) => {
          b.classList.toggle('active', b.dataset.cinema === mode);
        });
        if (mode === 'reel') syncReel();
      });
    });

    // Quick camera HUD buttons
    $('btn-hud-toggle').addEventListener('click', () => {
      haptic(8);
      state.hudClean = !state.hudClean;
      $('cam-hud').classList.toggle('clean', state.hudClean);
    });
    $('btn-cam-expand').addEventListener('click', () => {
      haptic(10);
      const stage = $('cam-stage');
      const exp = stage.classList.toggle('expanded');
      $('btn-cam-expand').textContent = exp ? 'COMPACT' : 'EXPAND';
    });
    $('btn-zoom-reset').addEventListener('click', () => {
      state.zoom = 1.0;
      state.panX = 0.0;
      state.panY = 0.0;
      $('btn-zoom-reset').hidden = true;
    });
    $('btn-snap').addEventListener('click', () => {
      haptic(20);
      synth.click(1100);
      state.wantSnapshot = true;
    });

    // Pinch-to-zoom & pan on live camera stage
    const camStage = $('cam-stage');
    const pointers = new Map();
    let lastPinchDist = 0;
    let lastTap = 0;

    camStage.addEventListener('pointerdown', (e) => {
      if (e.target.closest('button')) return;
      camStage.setPointerCapture(e.pointerId);
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (pointers.size === 1) {
        const now = performance.now();
        if (now - lastTap < 280) {
          state.zoom = state.zoom > 1.2 ? 1.0 : 2.2;
          state.panX = 0;
          state.panY = 0;
          syncZoomChip();
        }
        lastTap = now;
      }
    });
    camStage.addEventListener('pointermove', (e) => {
      if (!pointers.has(e.pointerId)) return;
      const prev = pointers.get(e.pointerId);
      const curr = { x: e.clientX, y: e.clientY };
      pointers.set(e.pointerId, curr);

      if (pointers.size === 2) {
        const pts = [...pointers.values()];
        const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        if (lastPinchDist > 0) {
          state.zoom = Math.max(1.0, Math.min(4.0, state.zoom * (dist / lastPinchDist)));
          clampPan();
          syncZoomChip();
        }
        lastPinchDist = dist;
      } else if (pointers.size === 1 && state.zoom > 1.02) {
        const rect = camStage.getBoundingClientRect();
        state.panX += (curr.x - prev.x) / (rect.width * state.zoom);
        state.panY += (curr.y - prev.y) / (rect.height * state.zoom);
        clampPan();
      }
    });
    const endPtr = (e) => {
      pointers.delete(e.pointerId);
      if (pointers.size < 2) lastPinchDist = 0;
    };
    camStage.addEventListener('pointerup', endPtr);
    camStage.addEventListener('pointercancel', endPtr);

    function clampPan() {
      const maxP = Math.max(0, (state.zoom - 1) / (2 * state.zoom));
      state.panX = Math.max(-maxP, Math.min(maxP, state.panX));
      state.panY = Math.max(-maxP, Math.min(maxP, state.panY));
    }
    function syncZoomChip() {
      const btn = $('btn-zoom-reset');
      btn.hidden = state.zoom <= 1.04;
      btn.textContent = `${state.zoom.toFixed(1)}×`;
    }

    // Desktop QR Modal controls
    const openQr = () => {
      const m = $('qr-modal');
      if (m) {
        renderDesktopBeacon();
        m.hidden = false;
      }
    };
    const closeQr = () => {
      const m = $('qr-modal');
      if (m) m.hidden = true;
    };
    $('btn-qr-open')?.addEventListener('click', openQr);
    $('btn-qr-close')?.addEventListener('click', closeQr);
    $('qr-modal-backdrop')?.addEventListener('click', closeQr);
    window.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') closeQr();
    });

    // Mouse-wheel zoom on Live Camera (desktop)
    camStage.addEventListener('wheel', (e) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.12 : 0.89;
      state.zoom = Math.max(1.0, Math.min(4.0, state.zoom * factor));
      clampPan();
      syncZoomChip();
    }, { passive: false });

    // 3D Hologram drag orbit + mouse-wheel zoom + Gyro toggle
    const holoStage = document.querySelector('.holo-stage');
    holoStage.addEventListener('wheel', (e) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.12 : 0.89;
      state.holoZoom = Math.max(0.45, Math.min(3.5, state.holoZoom * factor));
    }, { passive: false });
    holoStage.addEventListener('dblclick', () => {
      state.holoZoom = 1.0;
      state.orbitYaw = 0.65;
      state.orbitPitch = 0.42;
    });
    let draggingHolo = false, hx0 = 0, hy0 = 0;
    holoStage.addEventListener('pointerdown', (e) => {
      draggingHolo = true;
      hx0 = e.clientX; hy0 = e.clientY;
      holoStage.setPointerCapture(e.pointerId);
    });
    holoStage.addEventListener('pointermove', (e) => {
      if (!draggingHolo) return;
      state.orbitYaw += (e.clientX - hx0) * 0.01;
      state.orbitPitch = Math.max(-0.8, Math.min(1.0, state.orbitPitch + (e.clientY - hy0) * 0.008));
      hx0 = e.clientX; hy0 = e.clientY;
    });
    holoStage.addEventListener('pointerup', () => { draggingHolo = false; });
    holoStage.addEventListener('pointercancel', () => { draggingHolo = false; });

    // Hologram controls: color mode, ghost, fit, layer scrubber, live lock, profile scrub
    document.querySelectorAll('[data-hmode]').forEach((btn) => {
      btn.addEventListener('click', () => {
        haptic(10);
        synth.click(720);
        const m = Number(btn.dataset.hmode);
        state.holoColorMode = m;
        document.querySelectorAll('[data-hmode]').forEach((b) => b.classList.toggle('active', Number(b.dataset.hmode) === m));
      });
    });
    const toggleGhost = () => {
      haptic(10);
      state.holoGhost = !state.holoGhost;
      $('btn-holo-ghost')?.classList.toggle('active', state.holoGhost);
      document.querySelectorAll('[data-ghost-sync]').forEach((b) => b.classList.toggle('active', state.holoGhost));
    };
    $('btn-holo-ghost')?.addEventListener('click', toggleGhost);
    document.querySelectorAll('[data-ghost-sync]').forEach((b) => b.addEventListener('click', toggleGhost));

    const toggleFit = () => {
      haptic(10);
      state.holoFit = !state.holoFit;
      const lbl = state.holoFit ? 'FIT' : '256³';
      const mb = $('btn-holo-fit');
      if (mb) { mb.classList.toggle('active', state.holoFit); mb.textContent = lbl; }
      document.querySelectorAll('[data-fit-sync]').forEach((b) => {
        b.classList.toggle('active', state.holoFit);
        b.textContent = lbl;
      });
    };
    $('btn-holo-fit')?.addEventListener('click', toggleFit);
    document.querySelectorAll('[data-fit-sync]').forEach((b) => b.addEventListener('click', toggleFit));
    $('btn-holo-live').addEventListener('click', () => {
      haptic(10);
      state.holoLiveLock = true;
      syncHoloReadouts();
      renderJobIntelligence();
    });
    $('holo-layer-slider').addEventListener('input', (e) => {
      state.holoLiveLock = false;
      state.holoInspectLayer = Number(e.target.value);
      syncHoloReadouts();
      renderJobIntelligence();
    });

    // Touch-scrub directly on the Per-Layer Mass Profile histogram!
    const profCanvas = $('profile-canvas');
    let scrubbingProfile = false;
    const scrubAt = (clientX) => {
      const count = state.job?.layers?.length || 0;
      if (!count) return;
      const rect = profCanvas.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
      state.holoLiveLock = false;
      state.holoInspectLayer = Math.max(1, Math.min(count, Math.round(frac * (count - 1)) + 1));
      syncHoloReadouts();
      renderJobIntelligence();
    };
    profCanvas.addEventListener('pointerdown', (e) => {
      scrubbingProfile = true;
      profCanvas.setPointerCapture(e.pointerId);
      scrubAt(e.clientX);
    });
    profCanvas.addEventListener('pointermove', (e) => {
      if (scrubbingProfile) scrubAt(e.clientX);
    });
    profCanvas.addEventListener('pointerup', () => { scrubbingProfile = false; });
    profCanvas.addEventListener('pointercancel', () => { scrubbingProfile = false; });

    $('btn-gyro').addEventListener('click', async () => {
      haptic(12);
      if (state.gyroEnabled) {
        state.gyroEnabled = false;
        state.gyroYaw = 0;
        state.gyroPitch = 0;
        $('btn-gyro').textContent = 'GYRO';
        $('btn-gyro').classList.remove('active');
        return;
      }
      try {
        if (typeof DeviceOrientationEvent !== 'undefined' && typeof DeviceOrientationEvent.requestPermission === 'function') {
          const perm = await DeviceOrientationEvent.requestPermission();
          if (perm !== 'granted') {
            showToast('Gyro permission denied');
            return;
          }
        }
        state.gyroEnabled = true;
        $('btn-gyro').textContent = 'GYRO ON';
        $('btn-gyro').classList.add('active');
        showToast('GYRO PARALLAX ACTIVE');
      } catch (_) {
        showToast('Gyro requires HTTPS on mobile');
      }
    });

    window.addEventListener('deviceorientation', (e) => {
      if (!state.gyroEnabled) return;
      if (e.gamma != null) state.gyroYaw = (e.gamma / 45) * 0.65;
      if (e.beta != null) state.gyroPitch = ((e.beta - 45) / 45) * 0.45;
    });

    // Header Quick Light + Audio
    $('btn-audio').addEventListener('click', () => { haptic(12); synth.toggle(); });
    $('deck-synth-btn').addEventListener('click', () => { haptic(12); synth.toggle(); });

    const toggleLight = () => {
      const next = !(state.telemetry?.chamber_light === true);
      sendControl({ action: 'light', on: next });
    };
    $('btn-light-quick').addEventListener('click', toggleLight);
    $('deck-light-btn').addEventListener('click', toggleLight);

    // Speed gear pills (mobile + desktop header segmented control)
    document.querySelectorAll('.gear-pill, .dt-seg-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        sendControl({ action: 'speed', level: Number(btn.dataset.speed) });
      });
    });

    // Pause / Resume + Force Resync + Desktop click-to-arm Abort
    const doPauseResume = () => {
      const isPaused = state.telemetry?.state === 'PAUSE';
      sendControl({ action: isPaused ? 'resume' : 'pause' });
    };
    const doResync = () => sendControl({ action: 'refresh' });
    $('deck-pause-btn')?.addEventListener('click', doPauseResume);
    $('dt-pause-btn')?.addEventListener('click', doPauseResume);
    $('deck-resync-btn')?.addEventListener('click', doResync);
    $('dt-resync-btn')?.addEventListener('click', doResync);

    let abortArmed = false;
    let abortArmTimer = null;
    const dtAbort = $('dt-abort-btn');
    dtAbort?.addEventListener('click', () => {
      if (state.readOnly) {
        showToast('PUBLIC FEED · CONTROLS ARE LAN-ONLY');
        return;
      }
      if (!abortArmed) {
        abortArmed = true;
        dtAbort.classList.add('armed');
        dtAbort.textContent = 'CONFIRM?';
        showToast('CLICK ABORT AGAIN WITHIN 4S TO STOP PRINT');
        clearTimeout(abortArmTimer);
        abortArmTimer = setTimeout(() => {
          abortArmed = false;
          dtAbort.classList.remove('armed');
          dtAbort.textContent = '✕ ABORT';
        }, 4000);
      } else {
        clearTimeout(abortArmTimer);
        abortArmed = false;
        dtAbort.classList.remove('armed');
        dtAbort.textContent = '✕ ABORT';
        sendControl({ action: 'stop' });
      }
    });

    // Timelapse Reel controls
    $('btn-reel-refresh').addEventListener('click', () => { haptic(10); syncReel(); showToast('REEL SYNCED'); });
    $('reel-slider').addEventListener('input', (e) => {
      if (state.reelPlaying) toggleReelPlay();
      showReelFrame(Number(e.target.value));
    });
    $('btn-reel-play').addEventListener('click', () => { haptic(12); toggleReelPlay(); });
    $('btn-reel-speed').addEventListener('click', () => {
      const speeds = [2, 4, 8, 12];
      const next = speeds[(speeds.indexOf(state.reelFps) + 1) % speeds.length];
      state.reelFps = next;
      $('btn-reel-speed').textContent = `${next}× FPS`;
      if (state.reelPlaying) {
        toggleReelPlay();
        toggleReelPlay();
      }
    });
    $('btn-reel-loop').addEventListener('click', () => {
      state.reelLoopMode = state.reelLoopMode === 'loop' ? 'boomerang' : 'loop';
      $('btn-reel-loop').textContent = state.reelLoopMode === 'loop' ? 'LOOP' : 'PING-PONG';
    });
    $('btn-reel-save').addEventListener('click', () => {
      const f = state.reelFrames[state.reelIdx];
      if (!f) return;
      const a = document.createElement('a');
      a.href = `/api/camera/timelapse/${f.id}`;
      a.download = `atom-p1s-frame-${f.id}.jpg`;
      a.click();
      showToast('TIMELAPSE FRAME SAVED');
    });

    // Slide-to-Abort Safety Rail
    wireSlideAbort();
  }

  function wireSlideAbort() {
    const rail = $('abort-rail');
    const knob = $('abort-knob');
    const fill = $('abort-fill');
    const label = $('abort-label');
    let sliding = false, startX = 0, maxDx = 1;

    const reset = () => {
      sliding = false;
      knob.style.transition = 'transform 0.25s ease';
      fill.style.transition = 'width 0.25s ease';
      knob.style.transform = 'translateX(0px)';
      fill.style.width = '0px';
      label.textContent = 'SLIDE TO ABORT PRINT ▸▸▸';
    };

    knob.addEventListener('pointerdown', (e) => {
      sliding = true;
      startX = e.clientX;
      maxDx = Math.max(1, rail.clientWidth - knob.clientWidth - 10);
      knob.style.transition = 'none';
      fill.style.transition = 'none';
      knob.setPointerCapture(e.pointerId);
      haptic(15);
    });
    knob.addEventListener('pointermove', (e) => {
      if (!sliding) return;
      const dx = Math.max(0, Math.min(maxDx, e.clientX - startX));
      knob.style.transform = `translateX(${dx}px)`;
      fill.style.width = `${dx + 46}px`;
      if (dx / maxDx > 0.85) {
        label.textContent = 'RELEASE TO TERMINATE!';
      } else {
        label.textContent = 'SLIDE TO ABORT PRINT ▸▸▸';
      }
    });
    const finish = (e) => {
      if (!sliding) return;
      const dx = Math.max(0, Math.min(maxDx, e.clientX - startX));
      if (dx / maxDx >= 0.9) {
        haptic(60);
        sendControl({ action: 'stop' });
      }
      reset();
    };
    knob.addEventListener('pointerup', finish);
    knob.addEventListener('pointercancel', reset);
  }

  // ==================== DESKTOP BEACON + PURE-JS QR GENERATOR ====================
  function renderDesktopBeacon() {
    const container = $('beacon-urls');
    if (!container) return;
    const urls = state.lanUrls.length ? state.lanUrls : [window.location.origin];
    container.innerHTML = urls
      .map((u) => `<a href="${u}">${escapeHtml(u)}</a>`)
      .join('');
    const targetUrl = state.httpsUrl || urls[0];
    drawQrCode($('qr-canvas'), targetUrl);
  }

  // Compact Byte-mode QR Code encoder (Versions 1..6, ECC Level L) — zero dependencies!
  function drawQrCode(canvas, text) {
    if (!canvas || !text) return;
    const bytes = new TextEncoder().encode(text);
    // Version capacities (Byte mode, ECC-L): [version, totalCodewords, ecPerBlock, dataCap]
    const specs = [
      [1, 26, 7, 17],
      [2, 44, 10, 32],
      [3, 70, 15, 53],
      [4, 100, 20, 78],
      [5, 134, 26, 106],
      [6, 172, 36, 134],
    ];
    const spec = specs.find((s) => bytes.length <= s[3]);
    if (!spec) return;
    const [ver, totalCw, ecCount] = spec;
    const dataCw = totalCw - ecCount;
    const size = 17 + ver * 4;

    // Build data bit stream: 0100 (byte mode) + 8-bit len + bytes + terminator + pad
    const bits = [];
    const pushBits = (val, len) => {
      for (let i = len - 1; i >= 0; i--) bits.push((val >> i) & 1);
    };
    pushBits(0b0100, 4);
    pushBits(bytes.length, 8);
    for (const b of bytes) pushBits(b, 8);
    pushBits(0, Math.min(4, dataCw * 8 - bits.length));
    while (bits.length % 8 !== 0) bits.push(0);
    const data = [];
    for (let i = 0; i < bits.length; i += 8) {
      let b = 0;
      for (let j = 0; j < 8; j++) b = (b << 1) | bits[i + j];
      data.push(b);
    }
    const pads = [0xec, 0x11];
    for (let i = 0; data.length < dataCw; i++) data.push(pads[i % 2]);

    // Reed-Solomon GF(256) poly 0x11D
    const gfExp = new Uint8Array(512);
    const gfLog = new Uint8Array(256);
    let x = 1;
    for (let i = 0; i < 255; i++) {
      gfExp[i] = x;
      gfLog[x] = i;
      x <<= 1;
      if (x & 0x100) x ^= 0x11d;
    }
    for (let i = 255; i < 512; i++) gfExp[i] = gfExp[i - 255];
    const gfMul = (a, b) => (a && b ? gfExp[gfLog[a] + gfLog[b]] : 0);

    let gen = [1];
    for (let i = 0; i < ecCount; i++) {
      const next = new Array(gen.length + 1).fill(0);
      for (let j = 0; j < gen.length; j++) {
        next[j] ^= gen[j];
        next[j + 1] ^= gfMul(gen[j], gfExp[i]);
      }
      gen = next;
    }

    // For Ver 1..5 ECC-L: 1 block; Ver 6 ECC-L: 2 blocks (each 68 data + 18 ec)
    let codewords = [];
    const rsEncode = (blk, ecLen) => {
      let g = [1];
      for (let i = 0; i < ecLen; i++) {
        const nx = new Array(g.length + 1).fill(0);
        for (let j = 0; j < g.length; j++) {
          nx[j] ^= g[j];
          nx[j + 1] ^= gfMul(g[j], gfExp[i]);
        }
        g = nx;
      }
      const rem = new Array(ecLen).fill(0);
      for (const b of blk) {
        const factor = b ^ rem.shift();
        rem.push(0);
        for (let i = 0; i < ecLen; i++) rem[i] ^= gfMul(g[i + 1], factor);
      }
      return rem;
    };

    if (ver === 6) {
      const b1 = data.slice(0, 68), b2 = data.slice(68);
      const e1 = rsEncode(b1, 18), e2 = rsEncode(b2, 18);
      for (let i = 0; i < 68; i++) { codewords.push(b1[i], b2[i]); }
      for (let i = 0; i < 18; i++) { codewords.push(e1[i], e2[i]); }
    } else {
      codewords = [...data, ...rsEncode(data, ecCount)];
    }

    const mod = Array.from({ length: size }, () => new Int8Array(size));
    const func = Array.from({ length: size }, () => new Uint8Array(size));
    const setF = (r, c, v) => {
      if (r >= 0 && r < size && c >= 0 && c < size) {
        mod[r][c] = v ? 1 : 0;
        func[r][c] = 1;
      }
    };

    // Finder patterns
    const finder = (r0, c0) => {
      for (let dr = -1; dr <= 7; dr++) {
        for (let dc = -1; dc <= 7; dc++) {
          const on =
            dr >= 0 && dr <= 6 && dc >= 0 && dc <= 6 &&
            (dr === 0 || dr === 6 || dc === 0 || dc === 6 || (dr >= 2 && dr <= 4 && dc >= 2 && dc <= 4));
          setF(r0 + dr, c0 + dc, on);
        }
      }
    };
    finder(0, 0);
    finder(0, size - 7);
    finder(size - 7, 0);

    // Alignment pattern for ver >= 2
    const alignPos = [0, 0, 18, 22, 26, 30, 34][ver];
    if (alignPos) {
      for (let dr = -2; dr <= 2; dr++) {
        for (let dc = -2; dc <= 2; dc++) {
          const on = Math.max(Math.abs(dr), Math.abs(dc)) !== 1;
          setF(alignPos + dr, alignPos + dc, on);
        }
      }
    }

    // Timing patterns + dark module + reserve format info
    for (let i = 8; i < size - 8; i++) {
      setF(6, i, i % 2 === 0);
      setF(i, 6, i % 2 === 0);
    }
    setF(size - 8, 8, 1);
    for (let i = 0; i <= 8; i++) {
      if (i !== 6) {
        func[8][i] = 1;
        func[i][8] = 1;
      }
    }
    for (let i = 0; i < 8; i++) {
      func[8][size - 1 - i] = 1;
      func[size - 1 - i][8] = 1;
    }

    // Place data bits with mask 0 ((r + c) % 2 == 0)
    const allBits = [];
    for (const cw of codewords) {
      for (let i = 7; i >= 0; i--) allBits.push((cw >> i) & 1);
    }
    let bi = 0;
    let upward = true;
    for (let right = size - 1; right >= 1; right -= 2) {
      if (right === 6) right = 5;
      for (let i = 0; i < size; i++) {
        const r = upward ? size - 1 - i : i;
        for (let j = 0; j < 2; j++) {
          const c = right - j;
          if (!func[r][c]) {
            const bit = bi < allBits.length ? allBits[bi++] : 0;
            mod[r][c] = bit ^ (((r + c) & 1) === 0 ? 1 : 0);
          }
        }
      }
      upward = !upward;
    }

    // Format string for ECC-L (01) + Mask 0 (000) -> 01000 -> BCH = 0x77C4
    const fmt = 0x77c4;
    for (let i = 0; i < 6; i++) setF(8, i, (fmt >> (14 - i)) & 1);
    setF(8, 7, (fmt >> 8) & 1);
    setF(8, 8, (fmt >> 7) & 1);
    setF(7, 8, (fmt >> 6) & 1);
    for (let i = 9; i < 15; i++) setF(14 - i, 8, (fmt >> (14 - i)) & 1);
    for (let i = 0; i < 8; i++) setF(8, size - 1 - i, (fmt >> i) & 1);
    for (let i = 0; i < 7; i++) setF(size - 1 - i, 8, (fmt >> (14 - i)) & 1);

    const ctx = canvas.getContext('2d');
    const quiet = 2;
    const dim = size + quiet * 2;
    const scale = Math.floor(canvas.width / dim);
    const offset = Math.floor((canvas.width - dim * scale) / 2);
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = '#04070c';
    for (let r = 0; r < size; r++) {
      for (let c = 0; c < size; c++) {
        if (mod[r][c]) {
          ctx.fillRect(offset + (c + quiet) * scale, offset + (r + quiet) * scale, scale, scale);
        }
      }
    }
  }

  // ==================== MAIN ANIMATION & AGE LOOP ====================
  function startRenderLoop() {
    let lastAgeUpdate = 0;
    const frame = (ts) => {
      const sec = ts * 0.001;
      aura.render(sec);
      gpuCam.render(sec);
      gpuHolo.render(sec);

      if (ts - lastAgeUpdate > 250) {
        lastAgeUpdate = ts;
        if (state.lastFrameMs > 0) {
          const age = Math.max(0, (Date.now() - state.lastFrameMs) / 1000);
          $('cam-age-chip').textContent = age < 10 ? `${age.toFixed(1)}s` : `${Math.round(age)}s`;
        }
      }
      requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
  }

  // ==================== BOOTSTRAP ====================
  async function boot() {
    aura.init();
    await gpuCam.init();
    gpuHolo.init();
    wireInteractions();
    connectEvents();
    startRenderLoop();

    // Kick initial camera frame fetch right away
    fetchCameraFrame(0);
    if (isMultiPane()) {
      syncReel();
    }
    window.addEventListener('resize', () => {
      drawScope();
      drawLayerProfile();
    });
    // Periodic safety poll in case SSE missed a frame on mobile resume
    setInterval(() => {
      if (document.visibilityState === 'visible' && (state.activeTab === 'live' || isMultiPane())) {
        if (Date.now() - state.lastFrameMs > 6000) {
          fetchCameraFrame(0);
        }
      }
    }, 5000);
  }

  boot();
})();
