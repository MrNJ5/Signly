import test from 'node:test';
import assert from 'node:assert/strict';
import {
  probeWebGL2Gpu,
  shouldDownscaleForGpu,
  getOverlayDpr,
  isSafariBefore17,
} from '../www/lib/gpu.js';

function makeMockGl({
  extensions = ['EXT_color_buffer_half_float'],
  renderer = 'Apple GPU',
  unmaskedRenderer = 'Apple M2 GPU',
} = {}) {
  const extSet = new Set(extensions);
  return {
    RENDERER: 0x1f01,
    getExtension(name) {
      if (name === 'WEBGL_debug_renderer_info') {
        return unmaskedRenderer ? { UNMASKED_RENDERER_WEBGL: 0x9246 } : null;
      }
      return extSet.has(name) ? {} : null;
    },
    getParameter(param) {
      if (param === 0x9246) return unmaskedRenderer;
      if (param === 0x1f01) return renderer;
      return null;
    },
  };
}

test('probeWebGL2Gpu requests high-performance WebGL2 and reports supported GPU', () => {
  let capturedOpts = null;
  const gl = makeMockGl();
  const canvas = {
    getContext(type, opts) {
      assert.equal(type, 'webgl2');
      capturedOpts = opts;
      return gl;
    },
  };
  const res = probeWebGL2Gpu({
    createOffscreen: () => canvas,
    createElement: null,
  });
  assert.equal(res.webgl2, true);
  assert.equal(res.supported, true);
  assert.equal(res.canvas, canvas);
  assert.equal(res.renderer, 'Apple M2 GPU');
  assert.equal(capturedOpts.powerPreference, 'high-performance');
  assert.equal(capturedOpts.antialias, false);
  assert.equal(capturedOpts.depth, false);
  assert.equal(capturedOpts.stencil, false);
  assert.equal(capturedOpts.desynchronized, true);
});

test('probeWebGL2Gpu retries without desynchronized and falls back to DOM canvas', () => {
  const gl = makeMockGl({ extensions: ['EXT_color_buffer_float', 'OES_texture_float_linear', 'EXT_float_blend'], unmaskedRenderer: '' });
  const domCanvas = {
    calls: 0,
    getContext(type, opts) {
      this.calls++;
      if (opts.desynchronized) return null;
      return gl;
    },
  };
  const res = probeWebGL2Gpu({
    createOffscreen: () => ({ getContext: () => null }),
    createElement: () => domCanvas,
  });
  assert.equal(res.webgl2, true);
  assert.equal(res.supported, true);
  assert.equal(res.canvas, domCanvas);
  assert.equal(domCanvas.calls, 2);
  assert.equal(res.renderer, 'Apple GPU');
});

test('probeWebGL2Gpu rejects WebGL2 without float16/float32 render target extensions', () => {
  const gl = makeMockGl({ extensions: [] });
  const res = probeWebGL2Gpu({
    createOffscreen: () => ({ getContext: () => gl }),
    createElement: null,
  });
  assert.equal(res.webgl2, true);
  assert.equal(res.supported, false);
  assert.match(res.reason, /float16\/float32/);
});

test('probeWebGL2Gpu handles missing WebGL2 cleanly', () => {
  const res = probeWebGL2Gpu({
    createOffscreen: () => ({ getContext: () => null }),
    createElement: () => ({ getContext: () => null }),
  });
  assert.equal(res.webgl2, false);
  assert.equal(res.supported, false);
  assert.equal(res.canvas, null);
});

test('shouldDownscaleForGpu downscales only >720p mobile video frames', () => {
  assert.equal(shouldDownscaleForGpu({ videoWidth: 1920, videoHeight: 1080 }, false), false);
  assert.equal(shouldDownscaleForGpu({ videoWidth: 640, videoHeight: 480 }, true), false);
  assert.equal(shouldDownscaleForGpu({ videoWidth: 1280, videoHeight: 720 }, true), false);
  assert.equal(shouldDownscaleForGpu({ videoWidth: 720, videoHeight: 1280 }, true), false);
  assert.equal(shouldDownscaleForGpu({ videoWidth: 1920, videoHeight: 1080 }, true), true);
  assert.equal(shouldDownscaleForGpu({ videoWidth: 1080, videoHeight: 1920 }, true), true);
  assert.equal(shouldDownscaleForGpu(null, true), false);
});

test('getOverlayDpr caps mobile at 1.5 and desktop at 2', () => {
  assert.equal(getOverlayDpr(3, true), 1.5);
  assert.equal(getOverlayDpr(1, true), 1);
  assert.equal(getOverlayDpr(3, false), 2);
  assert.equal(getOverlayDpr(0, true), 1);
  assert.equal(getOverlayDpr(NaN, false), 1);
});

test('isSafariBefore17 detects Safari <17 only', () => {
  assert.equal(isSafariBefore17('Mozilla/5.0 (iPhone; CPU iPhone OS 16_5 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/16.5 Mobile/15E148 Safari/604.1'), true);
  assert.equal(isSafariBefore17('Mozilla/5.0 (iPhone; CPU iPhone OS 17_4 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4 Mobile/15E148 Safari/604.1'), false);
  assert.equal(isSafariBefore17('Mozilla/5.0 (iPhone; CPU iPhone OS 17_4 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) CriOS/124.0.6367.88 Mobile/15E148 Safari/604.1'), false);
  assert.equal(isSafariBefore17('Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Mobile Safari/537.36'), false);
});

test('initialPerfTier picks low for small mobiles, mid for mobiles or weak desktops, high otherwise', async () => {
  const { initialPerfTier } = await import('../www/lib/gpu.js');
  assert.equal(initialPerfTier({ mobile: true, cores: 4 }), 'low');
  assert.equal(initialPerfTier({ mobile: true, cores: 8 }), 'mid');
  assert.equal(initialPerfTier({ mobile: false, cores: 2 }), 'mid');
  assert.equal(initialPerfTier({ mobile: false, cores: 12 }), 'high');
  assert.equal(initialPerfTier({ mobile: true, cores: undefined }), 'mid');
  assert.equal(initialPerfTier({ mobile: true, cores: 0 }), 'low');
});

test('nextPerfTier only downgrades when average frame cost is too high', async () => {
  const { nextPerfTier, PERF_PROFILES } = await import('../www/lib/gpu.js');
  assert.equal(nextPerfTier('high', 20), 'high');
  assert.equal(nextPerfTier('high', 40), 'mid');
  assert.equal(nextPerfTier('mid', 40), 'mid');
  assert.equal(nextPerfTier('mid', 60), 'low');
  assert.equal(nextPerfTier('low', 200), 'low');
  assert.equal(nextPerfTier('mid', NaN), 'mid');
  for (const p of Object.values(PERF_PROFILES)) assert.ok(p.detectorMax > 0 && p.poseEvery >= 1);
});
