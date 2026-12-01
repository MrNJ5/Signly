// WebGL2 hardware GPU probing & mobile frame-sizing helpers for MediaPipe.

export function isSafariBefore17(ua = typeof navigator !== 'undefined' ? navigator.userAgent : '') {
  if (!ua || !ua.includes('Safari') || /Chrome|CriOS|FxiOS|EdgiOS|OPiOS/.test(ua)) return false;
  const match = ua.match(/Version\/(\d+)/);
  return !match || Number(match[1]) < 17;
}

export function checkMediaPipeWebGL2Support(gl) {
  if (!gl) return { supported: false, reason: 'WebGL2 context unavailable' };
  const hasHalfFloat = Boolean(gl.getExtension('EXT_color_buffer_half_float'));
  const hasFloat = Boolean(
    gl.getExtension('EXT_color_buffer_float') &&
    gl.getExtension('OES_texture_float_linear') &&
    gl.getExtension('EXT_float_blend')
  );
  if (!hasHalfFloat && !hasFloat) {
    return {
      supported: false,
      reason: 'GPU lacks required float16/float32 render target extensions',
    };
  }
  return { supported: true, reason: '' };
}

export function readWebGLRenderer(gl) {
  if (!gl) return '';
  try {
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    if (ext) {
      const name = gl.getParameter(ext.UNMASKED_RENDERER_WEBGL);
      if (name) return String(name);
    }
    return String(gl.getParameter(gl.RENDERER) || '');
  } catch {
    return '';
  }
}

function tryGetWebGL2(canvas, { alpha = true, desynchronized = true } = {}) {
  if (!canvas || typeof canvas.getContext !== 'function') return null;
  const base = {
    powerPreference: 'high-performance',
    antialias: false,
    alpha,
    depth: false,
    stencil: false,
    preserveDrawingBuffer: false,
  };
  if (desynchronized) {
    try {
      const gl = canvas.getContext('webgl2', { ...base, desynchronized: true });
      if (gl) return gl;
    } catch {}
  }
  try {
    return canvas.getContext('webgl2', base) || null;
  } catch {
    return null;
  }
}

export function probeWebGL2Gpu({
  preferOffscreen = true,
  alpha = true,
  desynchronized = true,
  createOffscreen = typeof OffscreenCanvas !== 'undefined' && !isSafariBefore17()
    ? () => new OffscreenCanvas(1, 1)
    : null,
  createElement = typeof document !== 'undefined'
    ? () => document.createElement('canvas')
    : null,
} = {}) {
  let canvas = null;
  let gl = null;

  if (preferOffscreen && createOffscreen) {
    try {
      const offscreen = createOffscreen();
      const ctx = tryGetWebGL2(offscreen, { alpha, desynchronized });
      if (ctx) {
        canvas = offscreen;
        gl = ctx;
      }
    } catch {}
  }

  if (!gl && createElement) {
    try {
      const domCanvas = createElement();
      const ctx = tryGetWebGL2(domCanvas, { alpha, desynchronized });
      if (ctx) {
        canvas = domCanvas;
        gl = ctx;
      }
    } catch {}
  }

  if (!gl) {
    return {
      canvas: null,
      gl: null,
      webgl2: false,
      supported: false,
      renderer: '',
      reason: 'WebGL2 context unavailable',
    };
  }

  const extCheck = checkMediaPipeWebGL2Support(gl);
  return {
    canvas,
    gl,
    webgl2: true,
    supported: extCheck.supported,
    renderer: readWebGLRenderer(gl),
    reason: extCheck.reason,
  };
}

export function shouldDownscaleForGpu(video, isMobile) {
  if (!isMobile || !video) return false;
  const w = video.videoWidth || 0;
  const h = video.videoHeight || 0;
  return w * h > 1280 * 720;
}

export function getOverlayDpr(devicePixelRatio = 1, isMobile = false) {
  const dpr = Number.isFinite(devicePixelRatio) && devicePixelRatio > 0 ? devicePixelRatio : 1;
  return Math.min(isMobile ? 1.5 : 2, dpr);
}

// Device performance tiers. Capture size only applies when the camera starts;
// the rest can drop at runtime when measured detect time shows the device is struggling.
export const PERF_PROFILES = {
  low: { captureWidth: 480, captureHeight: 360, maxFps: 24, detectorMax: 256, poseEvery: 8, overlayDpr: 1 },
  mid: { captureWidth: 640, captureHeight: 480, maxFps: 30, detectorMax: 384, poseEvery: 5, overlayDpr: 1.5 },
  high: { captureWidth: 1280, captureHeight: 720, maxFps: 60, detectorMax: 640, poseEvery: 2, overlayDpr: 2 },
};

export function initialPerfTier({ mobile = false, cores = 8 } = {}) {
  const c = Number.isFinite(cores) && cores > 0 ? cores : 4;
  if (mobile && c <= 4) return 'low';
  if (mobile || c <= 4) return 'mid';
  return 'high';
}

// Downgrade only, never upgrade, so the tier cannot flap while the user signs.
export function nextPerfTier(tier, avgFrameMs) {
  if (!Number.isFinite(avgFrameMs)) return tier;
  if (tier === 'high' && avgFrameMs > 32) return 'mid';
  if (tier === 'mid' && avgFrameMs > 48) return 'low';
  return tier;
}
