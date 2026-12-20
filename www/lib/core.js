// Pure recognition + sentence logic. No DOM, so it can be unit tested with node.

export function normalizeOneHand(points) {
  if (!points || points.length !== 21) return null;
  const wrist = points[0];
  const scale = Math.max(0.0001, Math.hypot(points[9].x - wrist.x, points[9].y - wrist.y, points[9].z - wrist.z));
  const out = [];
  for (const p of points) out.push((p.x - wrist.x) / scale, (p.y - wrist.y) / scale, (p.z - wrist.z) / scale);
  return out;
}

export function normalizeLandmarks(handPoints) {
  if (!handPoints || !handPoints.length) return null;
  const slots = [new Array(63).fill(0), new Array(63).fill(0)];
  handPoints.forEach((points, index) => {
    if (points) {
      const normalized = normalizeOneHand(points);
      if (normalized) slots[index] = normalized;
    }
  });
  if (!slots[0].some(Boolean) && !slots[1].some(Boolean)) return null;
  return slots[0].concat(slots[1]);
}

// Frame-centred wrist positions keep the signing location without pose tracking.
export function handPositions(hands) {
  const out = [0, 0, 0, 0];
  for (let i = 0; i < 2; i++) {
    const p = hands?.[i]?.[0];
    if (p) { out[i * 2] = (p.x - 0.5) * 2; out[i * 2 + 1] = (p.y - 0.5) * 2; }
  }
  return out;
}

export function distance(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    sum += d * d;
  }
  return Math.sqrt(sum / a.length);
}

// Nearest-frame match over the recorded library. Returns null when nothing is
// close enough, so the UI can say "not recognised" instead of guessing.
export function predict(samples, features, threshold = 0.82) {
  if (!features || !samples || !samples.length) return null;
  const nearest = [];
  const perSample = Math.max(1, Math.floor(1200 / samples.length));
  for (const sample of samples) {
    const frames = sample.frames || [];
    const stride = Math.max(1, Math.ceil(frames.length / perSample));
    for (let i = 0; i < frames.length; i += stride) {
      const frame = frames[i];
      if (frame?.length === features.length) nearest.push({ label: sample.label, dist: distance(features, frame) });
      else if (frame?.length === 63) {
        const left = features.slice(0, 63);
        const right = features.slice(63, 126);
        nearest.push({ label: sample.label, dist: Math.min(distance(left, frame), distance(right, frame)) });
      }
    }
  }
  if (!nearest.length) return null;
  nearest.sort((a, b) => a.dist - b.dist);
  const top = nearest.slice(0, 5);
  if (top[0].dist > threshold) return null;
  const scores = {};
  for (const item of top) scores[item.label] = (scores[item.label] || 0) + 1 / (item.dist + 0.08);
  const winner = Object.entries(scores).sort((a, b) => b[1] - a[1])[0];
  return {
    label: winner[0],
    quality: Math.max(0, Math.min(100, Math.round(100 * (1 - top[0].dist / threshold)))),
    candidates: top.map((item) => ({ label: item.label, distance: Number(item.dist.toFixed(3)) })),
  };
}

// The trained INCLUDE word model is stored as plain JSON weights so it runs in
// the browser with no ML runtime. Prepare once at load time to use typed arrays.
export function prepareModel(json) {
  const dims = json?.dims || (json?.window ? json.mean?.length / json.window : 0);
  if (!json?.layers?.length || !dims || json.mean?.length !== json.window * dims) return null;
  return {
    window: json.window,
    dims,
    labels: json.labels,
    accuracy: json.accuracy ?? null,
    mean: Float32Array.from(json.mean),
    std: Float32Array.from(json.std),
    // sklearn stores coefs as [input][output]; the forward pass wants [output][input].
    layers: json.layers.map((l) => ({
      w: Array.from({ length: l.w[0].length }, (_, out) => Float32Array.from(l.w.map((row) => row[out]))),
      b: Float32Array.from(l.b),
      activation: l.activation,
    })),
  };
}

// Classify the latest hand frames. Frames are 126-dim features from
// normalizeLandmarks; short buffers are padded with their first frame.
export function predictModel(model, frames, minConfidence = 0) {
  if (!model || !frames?.length) return null;
  const recent = frames.slice(-model.window);
  while (recent.length < model.window) recent.unshift(recent[0]);
  const size = model.window * model.dims;
  let v = new Float32Array(size);
  for (let t = 0; t < model.window; t++) {
    const frame = recent[t];
    if (!frame || frame.length !== model.dims) return null;
    for (let j = 0; j < model.dims; j++) {
      const k = t * model.dims + j;
      const value = Number.isFinite(frame[j]) ? frame[j] : 0;
      v[k] = Math.max(-8, Math.min(8, (value - model.mean[k]) / model.std[k]));
    }
  }
  for (const layer of model.layers) {
    const out = new Float32Array(layer.b.length);
    for (let i = 0; i < out.length; i++) {
      let sum = layer.b[i];
      const row = layer.w[i];
      for (let j = 0; j < v.length; j++) sum += row[j] * v[j];
      out[i] = layer.activation === 'relu' ? Math.max(0, sum) : sum;
    }
    v = out;
  }
  let max = -Infinity;
  for (const p of v) if (p > max) max = p;
  let total = 0;
  for (let i = 0; i < v.length; i++) { v[i] = Math.exp(v[i] - max); total += v[i]; }
  for (let i = 0; i < v.length; i++) v[i] /= total;
  const order = Array.from(v.keys()).sort((a, b) => v[b] - v[a]);
  if (v[order[0]] < minConfidence) return null;
  return {
    label: model.labels[order[0]],
    quality: Math.round(100 * v[order[0]]),
    candidates: order.slice(0, 3).map((i) => ({ label: model.labels[i], probability: Number(v[i].toFixed(3)) })),
  };
}

// 1D CNN exported by training/train_cnn.py: two same-padded conv layers with
// batch norm, global average pooling and a softmax head. Typed arrays are built
// once at load time; inference is pure JS.
export function prepareConvModel(json) {
  if (!json?.conv1 || !json.conv2 || !json.fc || json.mean?.length !== json.dims) return null;
  const conv = (c) => ({
    w: c.w.map((rows) => rows.map((row) => Float32Array.from(row))),
    b: Float32Array.from(c.b),
    bn: {
      mean: Float32Array.from(c.bn.mean), var: Float32Array.from(c.bn.var),
      gamma: Float32Array.from(c.bn.gamma), beta: Float32Array.from(c.bn.beta),
    },
  });
  return {
    window: json.window, dims: json.dims, pool: json.pool || 1, labels: json.labels, accuracy: json.accuracy ?? null,
    mean: Float32Array.from(json.mean), std: Float32Array.from(json.std),
    conv1: conv(json.conv1), conv2: conv(json.conv2),
    fc: { w: json.fc.w.map((row) => Float32Array.from(row)), b: Float32Array.from(json.fc.b) },
  };
}

export function predictConvModel(model, frames, minConfidence = 0) {
  if (!model || !frames?.length) return null;
  const recent = frames.slice(-model.window);
  while (recent.length < model.window) recent.unshift(recent[0]);
  const T = model.window, D = model.dims;
  let input = [];
  for (let t = 0; t < T; t++) {
    const frame = recent[t];
    if (!frame || frame.length !== D) return null;
    const row = new Float32Array(D);
    for (let j = 0; j < D; j++) {
      const value = Number.isFinite(frame[j]) ? frame[j] : 0;
      row[j] = Math.max(-10, Math.min(10, (value - model.mean[j]) / model.std[j]));
    }
    input.push(row);
  }
  const conv = (x, layer) => {
    const outC = layer.b.length, inC = layer.convIn;
    const out = Array.from({ length: T }, () => new Float32Array(outC));
    for (let t = 0; t < T; t++) {
      for (let c = 0; c < outC; c++) {
        const kw = layer.w[c];
        let sum = layer.b[c];
        for (let k = 0; k < 5; k++) {
          const src = x[t + k - 2];
          if (!src) continue;
          for (let j = 0; j < inC; j++) sum += kw[j * 5 + k] * src[j];
        }
        const bn = layer.bn;
        const norm = (sum - bn.mean[c]) / Math.sqrt(bn.var[c] + 1e-5) * bn.gamma[c] + bn.beta[c];
        out[t][c] = Math.max(0, norm);
      }
    }
    return out;
  };
  // PyTorch stores conv weights as [out, in, kernel]; flatten to [out][in*5+k].
  const flatten = (c) => ({ ...c,
    w: c.w.map((rows) => {
      const flat = new Float32Array(rows.length * 5);
      for (let i = 0; i < rows.length; i++) for (let k = 0; k < 5; k++) flat[i * 5 + k] = rows[i][k];
      return flat;
    }) });
  const c1 = flatten(model.conv1), c2 = flatten(model.conv2);
  c1.convIn = D; c2.convIn = c1.b.length;
  const h1 = conv(input, c1);
  const h2 = conv(h1, c2);
  const C = c2.b.length, P = model.pool;
  const pooled = new Float32Array(C * P);
  for (let b = 0; b < P; b++) {
    const start = Math.floor(b * T / P), end = Math.ceil((b + 1) * T / P);
    const count = Math.max(1, end - start);
    for (let t = start; t < end; t++) for (let c = 0; c < C; c++) pooled[c * P + b] += h2[t][c] / count;
  }
  const logits = new Float32Array(model.fc.b.length);
  for (let c = 0; c < logits.length; c++) {
    let sum = model.fc.b[c];
    const row = model.fc.w[c];
    for (let j = 0; j < pooled.length; j++) sum += row[j] * pooled[j];
    logits[c] = sum;
  }
  let max = -Infinity;
  for (const p of logits) if (p > max) max = p;
  let total = 0;
  for (let i = 0; i < logits.length; i++) { logits[i] = Math.exp(logits[i] - max); total += logits[i]; }
  for (let i = 0; i < logits.length; i++) logits[i] /= total;
  const order = Array.from(logits.keys()).sort((a, b) => logits[b] - logits[a]);
  if (logits[order[0]] < minConfidence) return null;
  return {
    label: model.labels[order[0]],
    quality: Math.round(100 * logits[order[0]]),
    candidates: order.slice(0, 3).map((i) => ({ label: model.labels[i], probability: Number(logits[i].toFixed(3)) })),
  };
}

// A sign is appended to the sentence only when it is stable and the cooldown
// since the previous word has passed, so one held sign does not repeat.
export function createSentenceStore({ limit = 20, cooldownMs = 900 } = {}) {
  let words = [];
  let lastAddAt = -Infinity;
  return {
    add(word, now = Date.now()) {
      const clean = String(word || '').trim();
      if (!clean) return false;
      if (now - lastAddAt < cooldownMs) return false;
      if (words[words.length - 1] === clean) return false;
      words.push(clean);
      if (words.length > limit) words = words.slice(-limit);
      lastAddAt = now;
      return true;
    },
    // Swap the last word for a fuller one (compound signs); falls back to add() if it is no longer last.
    replaceLast(previous, word, now = Date.now()) {
      const clean = String(word || '').trim();
      if (!clean || words[words.length - 1] !== previous) return this.add(word, now);
      words[words.length - 1] = clean;
      lastAddAt = now;
      return true;
    },
    undo() {
      return words.pop() ?? null;
    },
    clear() {
      words = [];
      lastAddAt = -Infinity;
    },
    get words() {
      return words.slice();
    },
    get text() {
      return words.join(' ');
    },
  };
}

// --- Holistic v4 Feature Extraction & Signly Sequence Inference ---
export const HOLISTIC_STATIC_DIM = 196;
const DEFAULT_ASPECT = 1.0;
const FINGER_TRIPLETS = [[1, 2, 4], [5, 6, 8], [9, 10, 12], [13, 14, 16], [17, 18, 20]];
const TIP_INDICES = [4, 8, 12, 16, 20];
const NON_THUMB_TIPS = [8, 12, 16, 20];
const ADJ_TIPS = [[4, 8], [8, 12], [12, 16], [16, 20]];

function clampVal(v, lo = -6, hi = 6) {
  return v > hi ? hi : (v < lo ? lo : v);
}

function validPt2(p) {
  return Boolean(p && Number.isFinite(p.x) && Number.isFinite(p.y));
}

function extractSingleHandHolistic(points, aspect) {
  if (!points || points.length !== 21) return null;
  const isoX = new Float64Array(21);
  const isoY = new Float64Array(21);
  const isoZ = new Float64Array(21);
  for (let i = 0; i < 21; i++) {
    const p = points[i];
    if (!p || !Number.isFinite(p.x) || !Number.isFinite(p.y)) return null;
    isoX[i] = p.x * aspect;
    isoY[i] = p.y;
    isoZ[i] = (Number.isFinite(p.z) ? p.z : 0) * aspect;
  }
  const wx = isoX[0], wy = isoY[0], wz = isoZ[0];
  const scale = Math.max(0.01, Math.hypot(isoX[9] - wx, isoY[9] - wy, isoZ[9] - wz));
  const shape = new Float32Array(63);
  for (let i = 0; i < 21; i++) {
    shape[i * 3] = clampVal((isoX[i] - wx) / scale);
    shape[i * 3 + 1] = clampVal((isoY[i] - wy) / scale);
    shape[i * 3 + 2] = clampVal((isoZ[i] - wz) / scale);
  }
  const geom = new Float32Array(18);
  let gi = 0;
  for (const idx of TIP_INDICES) {
    geom[gi++] = clampVal(Math.hypot(shape[idx * 3], shape[idx * 3 + 1], shape[idx * 3 + 2]), 0, 6);
  }
  const tx = shape[12], ty = shape[13], tz = shape[14];
  for (const idx of NON_THUMB_TIPS) {
    geom[gi++] = clampVal(Math.hypot(shape[idx * 3] - tx, shape[idx * 3 + 1] - ty, shape[idx * 3 + 2] - tz), 0, 6);
  }
  for (const [a, b] of ADJ_TIPS) {
    geom[gi++] = clampVal(Math.hypot(shape[a * 3] - shape[b * 3], shape[a * 3 + 1] - shape[b * 3 + 1], shape[a * 3 + 2] - shape[b * 3 + 2]), 0, 6);
  }
  for (const [a, b, c] of FINGER_TRIPLETS) {
    const v1x = shape[b * 3] - shape[a * 3], v1y = shape[b * 3 + 1] - shape[a * 3 + 1], v1z = shape[b * 3 + 2] - shape[a * 3 + 2];
    const v2x = shape[c * 3] - shape[b * 3], v2y = shape[c * 3 + 1] - shape[b * 3 + 1], v2z = shape[c * 3 + 2] - shape[b * 3 + 2];
    const n1 = Math.hypot(v1x, v1y, v1z), n2 = Math.hypot(v2x, v2y, v2z);
    geom[gi++] = (n1 > 1e-6 && n2 > 1e-6) ? clampVal((v1x * v2x + v1y * v2y + v1z * v2z) / (n1 * n2), -1, 1) : 0;
  }
  const dx = isoX[9] - wx, dy = isoY[9] - wy;
  const dn = Math.hypot(dx, dy);
  const palmDir = dn > 1e-6 ? [dx / dn, dy / dn] : [0, 0];
  return { shape, geom, palmDir, wx, wy, palmScale: scale };
}

// Canonical 196-dim frame vector aligned identically with training/features.py.
// hands: [leftHand, rightHand] in anatomical signer order; pose: 33 MediaPipe pose landmarks or null.
export function extractHolisticFrameFeatures(hands, pose = null, aspect = DEFAULT_ASPECT) {
  const lh = extractSingleHandHolistic(hands?.[0], aspect);
  const rh = extractSingleHandHolistic(hands?.[1], aspect);
  if (!lh && !rh) return null;

  const out = new Float32Array(HOLISTIC_STATIC_DIM);
  if (lh) {
    out.set(lh.shape, 0);
    out.set(lh.geom, 126);
    out[162] = lh.palmDir[0];
    out[163] = lh.palmDir[1];
  }
  if (rh) {
    out.set(rh.shape, 63);
    out.set(rh.geom, 144);
    out[164] = rh.palmDir[0];
    out[165] = rh.palmDir[1];
  }

  let hasPose = false;
  if (pose && pose.length >= 17 && validPt2(pose[11]) && validPt2(pose[12])) {
    const px = (i) => pose[i].x * aspect;
    const py = (i) => pose[i].y;
    const lshX = px(11), lshY = py(11), rshX = px(12), rshY = py(12);
    const bodyScale = Math.hypot(lshX - rshX, lshY - rshY);
    if (bodyScale >= 0.05) {
      hasPose = true;
      const cx = 0.5 * (lshX + rshX), cy = 0.5 * (lshY + rshY);
      const noseX = validPt2(pose[0]) ? px(0) : cx;
      const noseY = validPt2(pose[0]) ? py(0) : (cy - 0.75 * bodyScale);
      const mouthX = (validPt2(pose[9]) && validPt2(pose[10])) ? 0.5 * (px(9) + px(10)) : noseX;
      const mouthY = (validPt2(pose[9]) && validPt2(pose[10])) ? 0.5 * (py(9) + py(10)) : (noseY + 0.14 * bodyScale);
      const leX = validPt2(pose[13]) ? px(13) : lshX, leY = validPt2(pose[13]) ? py(13) : lshY;
      const reX = validPt2(pose[14]) ? px(14) : rshX, reY = validPt2(pose[14]) ? py(14) : rshY;
      const lpwX = validPt2(pose[15]) ? px(15) : leX, lpwY = validPt2(pose[15]) ? py(15) : leY;
      const rpwX = validPt2(pose[16]) ? px(16) : reX, rpwY = validPt2(pose[16]) ? py(16) : reY;

      const joints = [
        [noseX, noseY], [mouthX, mouthY],
        [lshX, lshY], [rshX, rshY],
        [leX, leY], [reX, reY],
        [lpwX, lpwY], [rpwX, rpwY],
      ];
      let pi = 166;
      for (const [jx, jy] of joints) {
        out[pi++] = clampVal((jx - cx) / bodyScale, -4, 4);
        out[pi++] = clampVal((jy - cy) / bodyScale, -4, 4);
      }

      const lw = lh ? [lh.wx, lh.wy] : (validPt2(pose[15]) ? [px(15), py(15)] : null);
      const rw = rh ? [rh.wx, rh.wy] : (validPt2(pose[16]) ? [px(16), py(16)] : null);
      if (lw) {
        out[182] = clampVal((lw[0] - cx) / bodyScale, -4, 4);
        out[183] = clampVal((lw[1] - cy) / bodyScale, -4, 4);
        out[184] = clampVal((lw[0] - noseX) / bodyScale, -4, 4);
        out[185] = clampVal((lw[1] - noseY) / bodyScale, -4, 4);
      }
      if (rw) {
        out[186] = clampVal((rw[0] - cx) / bodyScale, -4, 4);
        out[187] = clampVal((rw[1] - cy) / bodyScale, -4, 4);
        out[188] = clampVal((rw[0] - noseX) / bodyScale, -4, 4);
        out[189] = clampVal((rw[1] - noseY) / bodyScale, -4, 4);
      }
      if (lw && rw) {
        const dx = (lw[0] - rw[0]) / bodyScale;
        const dy = (lw[1] - rw[1]) / bodyScale;
        out[190] = clampVal(dx, -4, 4);
        out[191] = clampVal(dy, -4, 4);
        out[192] = clampVal(Math.hypot(dx, dy), 0, 5);
      }
    }
  }

  if (!hasPose && lh && rh) {
    const ref = Math.max(0.08, 2 * (lh.palmScale + rh.palmScale));
    const dx = (lh.wx - rh.wx) / ref;
    const dy = (lh.wy - rh.wy) / ref;
    out[190] = clampVal(dx, -4, 4);
    out[191] = clampVal(dy, -4, 4);
    out[192] = clampVal(Math.hypot(dx, dy), 0, 5);
  }

  out[193] = lh ? 1 : 0;
  out[194] = rh ? 1 : 0;
  out[195] = hasPose ? 1 : 0;
  return out;
}

// Live landmark pipeline: pose EMA, anatomical hand slots, hand EMA, timed sampling into the model window.
// training/replay.py mirrors this function line for line; test/replay_fixture.json keeps them equal.
export const POSE_EMA_PREV = 0.25;
export const HAND_EMA_PREV = 0.16;
export function createLandmarkPipeline({ sampleMs = 62, window = 32 } = {}) {
  let pose = null;
  let hands = [null, null];
  let frames = [];
  let lastSampleAt = -Infinity;
  const ema = (prev, raw, a) => raw.map((p, j) => ({
    x: prev[j].x * a + p.x * (1 - a),
    y: prev[j].y * a + p.y * (1 - a),
    z: prev[j].z * a + p.z * (1 - a),
  }));

  function updatePose(poseLandmarks, hasHands) {
    if (poseLandmarks?.length) {
      const raw = poseLandmarks[0];
      pose = pose ? ema(pose, raw, POSE_EMA_PREV) : raw.map((p) => ({ x: p.x, y: p.y, z: p.z }));
    } else if (!hasHands) {
      pose = null;
    }
  }

  function assignHands(rawHands, handedness, aspect) {
    const next = [null, null];
    if (!rawHands.length) return next;
    const smoothSlot = (slot, raw) => {
      const prev = hands[slot];
      next[slot] = prev ? ema(prev, raw, HAND_EMA_PREV) : raw.map((p) => ({ x: p.x, y: p.y, z: p.z }));
    };
    const hasPoseWrists = pose && pose.length >= 17 && Number.isFinite(pose[15]?.x) && Number.isFinite(pose[16]?.x);
    if (hasPoseWrists) {
      const d2 = (h, pi) => Math.hypot((h[0].x - pose[pi].x) * aspect, h[0].y - pose[pi].y);
      if (rawHands.length === 1) {
        const dL = d2(rawHands[0], 15), dR = d2(rawHands[0], 16);
        if (Math.min(dL, dR) < 0.38) {
          smoothSlot(dL <= dR ? 0 : 1, rawHands[0]);
          return next;
        }
      } else {
        const h0 = rawHands[0], h1 = rawHands[1];
        const cost01 = d2(h0, 15) + d2(h1, 16);
        const cost10 = d2(h0, 16) + d2(h1, 15);
        if (Math.min(cost01, cost10) < 0.75) {
          if (cost01 <= cost10) { smoothSlot(0, h0); smoothSlot(1, h1); }
          else { smoothSlot(0, h1); smoothSlot(1, h0); }
          return next;
        }
      }
    }
    // Without pose wrists, keep temporal slot continuity by wrist proximity so 1-frame MediaPipe handedness flips don't swap Left/Right.
    const wd = (a, b) => Math.hypot((a[0].x - b[0].x) * aspect, a[0].y - b[0].y);
    if (rawHands.length === 1 && (hands[0] || hands[1])) {
      const d0 = hands[0] ? wd(rawHands[0], hands[0]) : Infinity;
      const d1 = hands[1] ? wd(rawHands[0], hands[1]) : Infinity;
      const bestSlot = d0 <= d1 ? 0 : 1;
      const bestDist = Math.min(d0, d1);
      if (bestDist < 0.22) {
        smoothSlot(bestSlot, rawHands[0]);
        return next;
      }
    } else if (rawHands.length >= 2 && hands[0] && hands[1]) {
      const h0 = rawHands[0], h1 = rawHands[1];
      const cost01 = wd(h0, hands[0]) + wd(h1, hands[1]);
      const cost10 = wd(h0, hands[1]) + wd(h1, hands[0]);
      if (Math.min(cost01, cost10) < 0.45) {
        if (cost01 <= cost10) { smoothSlot(0, h0); smoothSlot(1, h1); }
        else { smoothSlot(0, h1); smoothSlot(1, h0); }
        return next;
      }
    }
    // Fresh entry fallback: Left hand -> slot 0 (white, matches pose[15]), Right hand -> slot 1 (blue, matches pose[16]).
    rawHands.slice(0, 2).forEach((raw, i) => {
      const c = handedness?.[i]?.[0];
      const category = c?.categoryName || c?.displayName || c?.category_name || '';
      let slot = /left/i.test(category) ? 0 : /right/i.test(category) ? 1 : (i === 0 ? 1 : 0);
      if (next[slot] !== null) slot = slot === 0 ? 1 : 0;
      smoothSlot(slot, raw);
    });
    return next;
  }

  return {
    updatePose,
    step(rawHands, handedness, poseLandmarks, aspect, nowMs) {
      const raw = rawHands || [];
      updatePose(poseLandmarks, raw.length > 0);
      hands = assignHands(raw, handedness, aspect);
      const feature = extractHolisticFrameFeatures(hands, pose, aspect);
      let pushed = false;
      if (feature && nowMs - lastSampleAt >= sampleMs) {
        lastSampleAt = nowMs;
        frames.push(feature);
        if (frames.length > window) frames.shift();
        pushed = true;
      }
      return { hands, pose, feature, pushed };
    },
    get hands() { return hands; },
    get pose() { return pose; },
    window() { return frames; },
    clearWindow() { frames = []; },
    reset() { pose = null; hands = [null, null]; frames = []; lastSampleAt = -Infinity; },
  };
}

export function sequenceToTensor(frames, window = 36) {
  const n = frames?.length || 0;
  const out = Array.from({ length: window }, () => new Float32Array(HOLISTIC_STATIC_DIM * 2));
  if (!n) return out;
  const sampled = new Array(window);
  if (n > window) {
    for (let t = 0; t < window; t++) {
      const idx = Math.round((t * (n - 1)) / (window - 1));
      sampled[t] = frames[idx];
    }
  } else if (n < window) {
    const padCount = window - n;
    for (let t = 0; t < padCount; t++) sampled[t] = frames[0];
    for (let t = 0; t < n; t++) sampled[padCount + t] = frames[t];
  } else {
    for (let t = 0; t < window; t++) sampled[t] = frames[t];
  }
  for (let t = 0; t < window; t++) {
    const cur = sampled[t];
    const dst = out[t];
    for (let j = 0; j < HOLISTIC_STATIC_DIM; j++) dst[j] = cur[j];
    if (t > 0) {
      const prev = sampled[t - 1];
      for (let j = 0; j < HOLISTIC_STATIC_DIM; j++) dst[HOLISTIC_STATIC_DIM + j] = cur[j] - prev[j];
      const lChanged = Math.abs(dst[HOLISTIC_STATIC_DIM + 193]) > 0.5;
      const rChanged = Math.abs(dst[HOLISTIC_STATIC_DIM + 194]) > 0.5;
      const pChanged = Math.abs(dst[HOLISTIC_STATIC_DIM + 195]) > 0.5;
      if (lChanged) {
        for (let j = 0; j < 63; j++) dst[HOLISTIC_STATIC_DIM + j] = 0;
        for (let j = 126; j < 144; j++) dst[HOLISTIC_STATIC_DIM + j] = 0;
        dst[HOLISTIC_STATIC_DIM + 162] = 0; dst[HOLISTIC_STATIC_DIM + 163] = 0;
        for (let j = 182; j < 186; j++) dst[HOLISTIC_STATIC_DIM + j] = 0;
      }
      if (rChanged) {
        for (let j = 63; j < 126; j++) dst[HOLISTIC_STATIC_DIM + j] = 0;
        for (let j = 144; j < 162; j++) dst[HOLISTIC_STATIC_DIM + j] = 0;
        dst[HOLISTIC_STATIC_DIM + 164] = 0; dst[HOLISTIC_STATIC_DIM + 165] = 0;
        for (let j = 186; j < 190; j++) dst[HOLISTIC_STATIC_DIM + j] = 0;
      }
      if (lChanged || rChanged) {
        for (let j = 190; j < 193; j++) dst[HOLISTIC_STATIC_DIM + j] = 0;
      }
      if (pChanged) {
        for (let j = 166; j < 193; j++) dst[HOLISTIC_STATIC_DIM + j] = 0;
      }
    }
  }
  return out;
}

export function prepareSequenceModel(json, binBuffer) {
  if (!json || json.version !== 4 || !binBuffer) return null;
  const bin = binBuffer instanceof Uint8Array ? binBuffer : new Uint8Array(binBuffer);

  const unpackQ = (qDesc) => {
    const [outDim, inDim] = qDesc.shape;
    const q = new Int8Array(bin.buffer, bin.byteOffset + qDesc.offset, qDesc.length);
    const scales = Float32Array.from(qDesc.scales);
    const w = new Float32Array(outDim * inDim);
    for (let r = 0; r < outDim; r++) {
      const s = scales[r];
      const base = r * inDim;
      for (let c = 0; c < inDim; c++) w[base + c] = q[base + c] * s;
    }
    return { outDim, inDim, w };
  };
  const unpackLin = (l) => ({ ...unpackQ(l.w), b: Float32Array.from(l.b) });
  const unpackLn = (ln) => ({ w: Float32Array.from(ln.w), b: Float32Array.from(ln.b) });

  const unpackConv = (blk) => ({
    dilation: blk.dilation,
    kernel: blk.kernel,
    norm: unpackLn(blk.norm),
    dw: { w: Float32Array.from(blk.dw.w), b: Float32Array.from(blk.dw.b) },
    pw1: unpackLin(blk.pw1),
    pw2: unpackLin(blk.pw2),
  });

  return {
    version: json.version,
    window: json.window,
    poolStride: json.poolStride || 2,
    staticDims: json.staticDims,
    dims: json.dims,
    hiddenDim: json.hiddenDim,
    numHeads: json.numHeads,
    labels: json.labels,
    displayNames: json.displayNames || {},
    categories: json.categories || {},
    backgroundLabel: json.backgroundLabel || '__background__',
    metrics: json.metrics || null,
    prefixWords: json.prefixWords || {},
    mean: Float32Array.from(json.mean),
    std: Float32Array.from(json.std),
    stem: { fc: unpackLin(json.stem.fc), norm: unpackLn(json.stem.norm) },
    convPre: json.convPre ? unpackConv(json.convPre) : null,
    convBlocks: json.convBlocks.map(unpackConv),
    posEmb: Float32Array.from(json.posEmb),
    txBlocks: json.txBlocks.map((blk) => ({
      norm1: unpackLn(blk.norm1),
      qkv: unpackLin(blk.qkv),
      proj: unpackLin(blk.proj),
      norm2: unpackLn(blk.norm2),
      fc1: unpackLin(blk.fc1),
      fc2: unpackLin(blk.fc2),
    })),
    pool: {
      fc1: unpackLin(json.pool.fc1),
      fc2: unpackLin(json.pool.fc2),
      norm: unpackLn(json.pool.norm),
    },
    head: { ...unpackQ(json.head.w), b: Float32Array.from(json.head.b), l2Normalize: Boolean(json.head.l2Normalize) },
  };
}

function layerNormRow(src, off, dim, ln, dst, dstOff = 0) {
  let sum = 0;
  for (let i = 0; i < dim; i++) sum += src[off + i];
  const mean = sum / dim;
  let vsum = 0;
  for (let i = 0; i < dim; i++) {
    const d = src[off + i] - mean;
    vsum += d * d;
  }
  const inv = 1 / Math.sqrt(vsum / dim + 1e-5);
  for (let i = 0; i < dim; i++) dst[dstOff + i] = ((src[off + i] - mean) * inv) * ln.w[i] + ln.b[i];
}

function linearRow(src, off, lin, dst, dstOff = 0) {
  const { outDim, inDim, w, b } = lin;
  for (let r = 0; r < outDim; r++) {
    let s0 = b[r], s1 = 0, s2 = 0, s3 = 0;
    const wBase = r * inDim;
    let c = 0;
    for (; c + 3 < inDim; c += 4) {
      s0 += w[wBase + c] * src[off + c];
      s1 += w[wBase + c + 1] * src[off + c + 1];
      s2 += w[wBase + c + 2] * src[off + c + 2];
      s3 += w[wBase + c + 3] * src[off + c + 3];
    }
    for (; c < inDim; c++) s0 += w[wBase + c] * src[off + c];
    dst[dstOff + r] = s0 + s1 + s2 + s3;
  }
}

function runConvNextBlock(h, len, C, blk, normSeq, dwSeq, midC, outC) {
  for (let t = 0; t < len; t++) layerNormRow(h, t * C, C, blk.norm, normSeq, t * C);
  const d = blk.dilation;
  const K = blk.kernel;
  const half = (K - 1) >> 1;
  for (let t = 0; t < len; t++) {
    const dstBase = t * C;
    for (let c = 0; c < C; c++) {
      let sum = blk.dw.b[c];
      const wOff = c * K;
      for (let k = 0; k < K; k++) {
        const st = t + (k - half) * d;
        if (st >= 0 && st < len) sum += blk.dw.w[wOff + k] * normSeq[st * C + c];
      }
      dwSeq[dstBase + c] = sum;
    }
  }
  for (let t = 0; t < len; t++) {
    linearRow(dwSeq, t * C, blk.pw1, midC, 0);
    for (let i = 0; i < midC.length; i++) {
      const v = midC[i];
      midC[i] = v / (1 + Math.exp(-v));
    }
    linearRow(midC, 0, blk.pw2, outC, 0);
    const base = t * C;
    for (let c = 0; c < C; c++) h[base + c] += outC[c];
  }
}

export function predictSequenceModel(model, frames, options = {}) {
  if (!model || !frames?.length) return null;
  const {
    minConfidence = 0,
    minMargin = 0,
    maxEntropy = Infinity,
    returnProbs = false,
    returnEmbedding = false,
  } = options;

  const T0 = model.window;
  const D = model.dims;
  const C = model.hiddenDim;
  const seq = frames[0]?.length === D ? frames.slice(-T0) : sequenceToTensor(frames, T0);
  while (seq.length < T0) seq.unshift(seq[0]);

  const xStd = new Float32Array(T0 * D);
  for (let t = 0; t < T0; t++) {
    const row = seq[t];
    if (!row || row.length !== D) return null;
    const base = t * D;
    for (let j = 0; j < D; j++) {
      const val = Number.isFinite(row[j]) ? row[j] : 0;
      const z = (val - model.mean[j]) / model.std[j];
      xStd[base + j] = z > 10 ? 10 : (z < -10 ? -10 : z);
    }
  }

  let h = new Float32Array(T0 * C);
  const tmpC = new Float32Array(C);
  for (let t = 0; t < T0; t++) {
    linearRow(xStd, t * D, model.stem.fc, tmpC, 0);
    layerNormRow(tmpC, 0, C, model.stem.norm, h, t * C);
    const base = t * C;
    for (let c = 0; c < C; c++) {
      const v = h[base + c];
      h[base + c] = v / (1 + Math.exp(-v));
    }
  }

  const normSeq = new Float32Array(T0 * C);
  const dwSeq = new Float32Array(T0 * C);
  const midC = new Float32Array(C * 2);
  const outC = new Float32Array(C);

  let T = T0;
  if (model.convPre) {
    runConvNextBlock(h, T0, C, model.convPre, normSeq, dwSeq, midC, outC);
    const stride = model.poolStride || 2;
    T = Math.floor(T0 / stride);
    const pooledH = new Float32Array(T * C);
    for (let t = 0; t < T; t++) {
      const dst = t * C;
      const src0 = (t * stride) * C;
      const src1 = (t * stride + 1) * C;
      for (let c = 0; c < C; c++) pooledH[dst + c] = 0.5 * (h[src0 + c] + h[src1 + c]);
    }
    h = pooledH;
  }

  for (const blk of model.convBlocks) {
    runConvNextBlock(h, T, C, blk, normSeq, dwSeq, midC, outC);
  }

  for (let i = 0; i < T * C; i++) h[i] += model.posEmb[i];

  const H = model.numHeads;
  const Hd = C / H;
  const attnScale = 1 / Math.sqrt(Hd);
  const qkvAll = new Float32Array(T * C * 3);
  const attnScores = new Float32Array(T);
  const attnCtx = new Float32Array(T * C);

  for (const blk of model.txBlocks) {
    for (let t = 0; t < T; t++) {
      layerNormRow(h, t * C, C, blk.norm1, normSeq, t * C);
      linearRow(normSeq, t * C, blk.qkv, qkvAll, t * C * 3);
    }
    attnCtx.fill(0);
    for (let head = 0; head < H; head++) {
      const hOff = head * Hd;
      for (let qi = 0; qi < T; qi++) {
        const qBase = qi * C * 3 + hOff;
        let maxScore = -Infinity;
        for (let ki = 0; ki < T; ki++) {
          const kBase = ki * C * 3 + C + hOff;
          let dot = 0;
          for (let d = 0; d < Hd; d++) dot += qkvAll[qBase + d] * qkvAll[kBase + d];
          const s = dot * attnScale;
          attnScores[ki] = s;
          if (s > maxScore) maxScore = s;
        }
        let sumExp = 0;
        for (let ki = 0; ki < T; ki++) {
          const e = Math.exp(attnScores[ki] - maxScore);
          attnScores[ki] = e;
          sumExp += e;
        }
        const outBase = qi * C + hOff;
        for (let ki = 0; ki < T; ki++) {
          const w = attnScores[ki] / sumExp;
          const vBase = ki * C * 3 + C * 2 + hOff;
          for (let d = 0; d < Hd; d++) attnCtx[outBase + d] += w * qkvAll[vBase + d];
        }
      }
    }
    for (let t = 0; t < T; t++) {
      linearRow(attnCtx, t * C, blk.proj, outC, 0);
      const base = t * C;
      for (let c = 0; c < C; c++) h[base + c] += outC[c];
    }
    for (let t = 0; t < T; t++) {
      layerNormRow(h, t * C, C, blk.norm2, normSeq, t * C);
      linearRow(normSeq, t * C, blk.fc1, midC, 0);
      for (let i = 0; i < midC.length; i++) {
        const v = midC[i];
        midC[i] = v / (1 + Math.exp(-v));
      }
      linearRow(midC, 0, blk.fc2, outC, 0);
      const base = t * C;
      for (let c = 0; c < C; c++) h[base + c] += outC[c];
    }
  }

  // Attentive stats pooling
  const pMid = new Float32Array(model.pool.fc1.outDim);
  const pOut = new Float32Array(1);
  const pWeights = new Float32Array(T);
  let pMax = -Infinity;
  for (let t = 0; t < T; t++) {
    linearRow(h, t * C, model.pool.fc1, pMid, 0);
    for (let i = 0; i < pMid.length; i++) pMid[i] = Math.tanh(pMid[i]);
    linearRow(pMid, 0, model.pool.fc2, pOut, 0);
    pWeights[t] = pOut[0];
    if (pOut[0] > pMax) pMax = pOut[0];
  }
  let pSum = 0;
  for (let t = 0; t < T; t++) { pWeights[t] = Math.exp(pWeights[t] - pMax); pSum += pWeights[t]; }
  for (let t = 0; t < T; t++) pWeights[t] /= pSum;

  const stats = new Float32Array(C * 2);
  for (let t = 0; t < T; t++) {
    const w = pWeights[t];
    const base = t * C;
    for (let c = 0; c < C; c++) stats[c] += w * h[base + c];
  }
  for (let t = 0; t < T; t++) {
    const w = pWeights[t];
    const base = t * C;
    for (let c = 0; c < C; c++) {
      const diff = h[base + c] - stats[c];
      stats[C + c] += w * diff * diff;
    }
  }
  for (let c = 0; c < C; c++) stats[C + c] = Math.sqrt(Math.max(1e-5, stats[C + c]));

  const featNorm = new Float32Array(C * 2);
  layerNormRow(stats, 0, C * 2, model.pool.norm, featNorm, 0);
  if (model.head.l2Normalize) {
    let sq = 0;
    for (let i = 0; i < featNorm.length; i++) sq += featNorm[i] * featNorm[i];
    const inv = 1 / Math.max(1e-12, Math.sqrt(sq));
    for (let i = 0; i < featNorm.length; i++) featNorm[i] *= inv;
  }

  const logits = new Float32Array(model.head.outDim);
  linearRow(featNorm, 0, model.head, logits, 0);

  let lMax = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > lMax) lMax = logits[i];
  let lSum = 0;
  for (let i = 0; i < logits.length; i++) { logits[i] = Math.exp(logits[i] - lMax); lSum += logits[i]; }
  for (let i = 0; i < logits.length; i++) logits[i] /= lSum;

  let top1 = 0, top2 = 1;
  if (logits[1] > logits[0]) { top1 = 1; top2 = 0; }
  for (let i = 2; i < logits.length; i++) {
    if (logits[i] > logits[top1]) { top2 = top1; top1 = i; }
    else if (logits[i] > logits[top2]) { top2 = i; }
  }
  let top3 = -1;
  for (let i = 0; i < logits.length; i++) {
    if (i !== top1 && i !== top2 && (top3 < 0 || logits[i] > logits[top3])) top3 = i;
  }

  let entropy = 0;
  for (let i = 0; i < logits.length; i++) {
    const p = logits[i];
    if (p > 1e-8) entropy -= p * Math.log(p);
  }

  const label1 = model.labels[top1];
  const p1 = logits[top1];
  const p2 = logits[top2];
  const margin = p1 - p2;

  const isBg = label1 === model.backgroundLabel;
  const accepted = !isBg && p1 >= minConfidence && margin >= minMargin && entropy <= maxEntropy;
  const result = {
    accepted,
    isBackground: isBg,
    label: label1,
    displayLabel: model.displayNames?.[label1] || label1,
    quality: Math.round(100 * p1),
    probability: p1,
    margin,
    entropy,
    candidates: [top1, top2, top3].filter((i) => i >= 0).map((i) => ({
      label: model.labels[i],
      displayLabel: model.displayNames?.[model.labels[i]] || model.labels[i],
      probability: Number(logits[i].toFixed(4)),
    })),
  };
  if (returnProbs) result.probs = logits;
  if (returnEmbedding) result.embedding = featNorm;
  return result;
}

// Temporal EMA + transition/margin/refractory stabilizer to prevent false intermediate word mixing.
// Top-k non-background labels by probability, for the "did you mean" chips.
export function topWordCandidates(probs, labels, backgroundLabel = '__background__', k = 3) {
  const order = [];
  for (let i = 0; i < probs.length; i++) if (labels[i] !== backgroundLabel) order.push(i);
  order.sort((a, b) => probs[b] - probs[a]);
  return order.slice(0, k).map((i) => ({ label: labels[i], probability: probs[i] }));
}

// Calibration samples carry holistic frames (196 values each); older hand-only samples are skipped.
export function isHolisticSample(sample) {
  return Array.isArray(sample?.frames) && sample.frames.length >= 8 && sample.frames[0]?.length === HOLISTIC_STATIC_DIM;
}

export function embedSamples(model, samples) {
  if (!model || !Array.isArray(samples)) return [];
  const known = new Set(model.labels);
  const out = [];
  for (const s of samples) {
    if (!isHolisticSample(s) || !known.has(s.label)) continue;
    const frames = s.frames.slice(-model.window).map((f) => Float32Array.from(f));
    const pred = predictSequenceModel(model, frames, { returnEmbedding: true });
    if (pred?.embedding) out.push({ label: s.label, embedding: pred.embedding });
  }
  return out;
}

// Calibration: re-rank model probabilities with recorded example embeddings (cosine similarity).
// Leaves confident predictions untouched; only close prototype matches move probability mass.
export function blendPrototypes(probs, embedding, prototypes, labels, {
  minSim = 0.8, weight = 0.5, confidentProb = 0.6, confidentMargin = 0.2, temperature = 0.05,
} = {}) {
  if (!probs || !embedding || !prototypes?.length) return probs;
  let top1 = 0, top2 = -1;
  for (let i = 1; i < probs.length; i++) {
    if (probs[i] > probs[top1]) { top2 = top1; top1 = i; }
    else if (top2 < 0 || probs[i] > probs[top2]) top2 = i;
  }
  if (probs[top1] >= confidentProb && probs[top1] - (top2 >= 0 ? probs[top2] : 0) >= confidentMargin) return probs;
  const norm = (v) => { let s = 0; for (let i = 0; i < v.length; i++) s += v[i] * v[i]; return Math.sqrt(s) || 1; };
  const en = norm(embedding);
  const bestByLabel = new Map();
  for (const proto of prototypes) {
    const e = proto.embedding;
    if (!e || e.length !== embedding.length) continue;
    let dot = 0;
    for (let i = 0; i < e.length; i++) dot += e[i] * embedding[i];
    const sim = dot / (en * norm(e));
    if (sim >= minSim && sim > (bestByLabel.get(proto.label) ?? -1)) bestByLabel.set(proto.label, sim);
  }
  if (!bestByLabel.size) return probs;
  const index = new Map(labels.map((l, i) => [l, i]));
  const proto = new Float32Array(probs.length);
  let z = 0;
  for (const [label, sim] of bestByLabel) {
    const i = index.get(label);
    if (i === undefined) continue;
    proto[i] = Math.exp((sim - 1) / temperature);
    z += proto[i];
  }
  if (!z) return probs;
  const out = new Float32Array(probs.length);
  for (let i = 0; i < probs.length; i++) out[i] = (1 - weight) * probs[i] + weight * (proto[i] / z);
  return out;
}

export function createSignStabilizer({
  emaAlpha = 0.45,
  minConfidence = 0.58,
  minMargin = 0.18,
  maxEntropy = 2.2,
  lockMs = 380,
  sameWordRearmMs = 2600,
  prefixWords = {},
  replaceMs = 2000,
  // A quick sign can end before it is held for lockMs: when the sign ends with nothing locked, its
  // strongest candidate (top word in >= flushHits steps, peak >= flushConfidence) is committed.
  flushConfidence = 0.35,
  flushMargin = 0.08,
  flushHits = 2,
  refStepMs = 95,
} = {}) {
  let ema = null;
  let lastStepAt = 0;
  let pendingLabel = '';
  let pendingSince = 0;
  let lastLockedLabel = '';
  let lastLockedAt = -Infinity;
  let sawTransitionSinceLock = false;
  let segment = new Map();
  let segmentCommitted = false;

  const commit = (label, now) => {
    // Compound signs start like a shorter word (grandfather starts as father): the full word replaces it.
    const replaces = now - lastLockedAt <= replaceMs && prefixWords[label]?.includes(lastLockedLabel) ? lastLockedLabel : '';
    lastLockedLabel = label;
    lastLockedAt = now;
    sawTransitionSinceLock = false;
    segment = new Map();
    segmentCommitted = true;
    return replaces;
  };
  // Ends the current sign; returns the flushed label or ''.
  const endSegment = (now) => {
    let best = '', peak = 0, hits = 0;
    if (!segmentCommitted) for (const [label, s] of segment) if (s.peak > peak) { best = label; peak = s.peak; hits = s.hits; }
    const ok = best && hits >= flushHits && peak >= flushConfidence
      && (best !== lastLockedLabel || sawTransitionSinceLock || now - lastLockedAt > sameWordRearmMs);
    segment = new Map();
    segmentCommitted = false;
    return ok ? { label: best, quality: Math.round(100 * peak) } : null;
  };

  return {
    reset() {
      ema = null;
      pendingLabel = '';
      pendingSince = 0;
      sawTransitionSinceLock = true;
      segment = new Map();
      segmentCommitted = false;
    },
    // Hands left the camera: commit the sign if it ended before locking, then reset.
    end(now = Date.now()) {
      const best = endSegment(now);
      const replaces = best ? commit(best.label, now) : '';
      this.reset();
      return best ? { state: 'locked', label: best.label, quality: best.quality, progress: 1, commit: true, replaces } : null;
    },
    step(probs, labels, backgroundLabel = '__background__', now = Date.now(), overrides = {}) {
      const confReq = overrides.minConfidence ?? minConfidence;
      const margReq = overrides.minMargin ?? minMargin;
      const entReq = overrides.maxEntropy ?? maxEntropy;
      const lockReq = overrides.lockMs ?? lockMs;

      if (!probs || !labels || probs.length !== labels.length) {
        this.reset();
        return { state: 'idle', label: '', quality: 0, progress: 0, commit: false };
      }

      if (!ema || ema.length !== probs.length) ema = new Float32Array(probs);
      else {
        // Same time constant at any prediction rate, so a slow device does not smear a fast sign away.
        const dt = Math.max(30, Math.min(400, now - lastStepAt || refStepMs));
        const a = 1 - Math.pow(1 - emaAlpha, dt / refStepMs);
        for (let i = 0; i < probs.length; i++) ema[i] = (1 - a) * ema[i] + a * probs[i];
      }
      lastStepAt = now;

      let top1 = 0, top2 = 1;
      if (ema[1] > ema[0]) { top1 = 1; top2 = 0; }
      for (let i = 2; i < ema.length; i++) {
        if (ema[i] > ema[top1]) { top2 = top1; top1 = i; }
        else if (ema[i] > ema[top2]) { top2 = i; }
      }

      let entropy = 0;
      for (let i = 0; i < ema.length; i++) {
        const p = ema[i];
        if (p > 1e-8) entropy -= p * Math.log(p);
      }

      const label1 = labels[top1];
      const p1 = ema[top1];
      const margin = p1 - ema[top2];
      const quality = Math.round(100 * p1);
      const candidates = topWordCandidates(ema, labels, backgroundLabel, 3);

      if (label1 === backgroundLabel) {
        const best = endSegment(now);
        pendingLabel = '';
        pendingSince = 0;
        sawTransitionSinceLock = true;
        if (best) {
          const replaces = commit(best.label, now);
          sawTransitionSinceLock = true;
          segmentCommitted = false; // the flushed sign is over: the next one starts fresh
          return { state: 'locked', label: best.label, quality: best.quality, margin, progress: 1, commit: true, replaces };
        }
        return { state: 'transition', label: '', quality, margin, progress: 0, commit: false, candidates };
      }
      if (margin >= flushMargin) {
        const s = segment.get(label1);
        if (s) { s.hits++; s.peak = Math.max(s.peak, p1); } else segment.set(label1, { peak: p1, hits: 1 });
      }

      if (p1 < confReq || margin < margReq || entropy > entReq) {
        pendingLabel = '';
        pendingSince = 0;
        sawTransitionSinceLock = true;
        return {
          state: 'uncertain',
          label: label1,
          quality,
          margin,
          progress: 0,
          commit: false,
          candidates,
        };
      }

      if (label1 !== pendingLabel) {
        pendingLabel = label1;
        pendingSince = now;
        return { state: 'holding', label: label1, quality, margin, progress: 0.08, commit: false };
      }

      const elapsed = now - pendingSince;
      const progress = Math.min(1, elapsed / lockReq);
      if (elapsed < lockReq) {
        return { state: 'holding', label: label1, quality, margin, progress, commit: false };
      }

      const canRepeatSame = label1 !== lastLockedLabel || sawTransitionSinceLock || (now - lastLockedAt > sameWordRearmMs);
      if (!canRepeatSame) {
        return { state: 'locked', label: label1, quality, margin, progress: 1, commit: false };
      }

      const replaces = commit(label1, now);
      return { state: 'locked', label: label1, quality, margin, progress: 1, commit: true, replaces };
    },
  };
}
