import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { normalizeOneHand, normalizeLandmarks, handPositions, distance, predict, prepareModel, predictModel, prepareConvModel, predictConvModel, extractHolisticFrameFeatures, sequenceToTensor, prepareSequenceModel, predictSequenceModel, createSignStabilizer, createSentenceStore, createLandmarkPipeline, blendPrototypes, topWordCandidates } from '../www/lib/core.js';

const here = new URL('./', import.meta.url);

function hand(radius = 1) {
  return Array.from({ length: 21 }, (_, i) => ({
    x: 0.5 + 0.1 * radius * Math.cos(i),
    y: 0.5 + 0.1 * radius * Math.sin(i),
    z: 0
  }));
}

test('normalizeOneHand returns 63 wrist-relative values', () => {
  const out = normalizeOneHand(hand());
  assert.equal(out.length, 63);
  assert.equal(out[0], 0);
  assert.equal(out[1], 0);
  assert.equal(normalizeOneHand([{ x: 0, y: 0, z: 0 }]), null);
});

test('normalization ignores hand size and position', () => {
  const a = normalizeOneHand(hand());
  const b = normalizeOneHand(hand(2).map((p) => ({ x: p.x * 3, y: p.y * 3, z: p.z * 3 })));
  for (let i = 0; i < 63; i++) assert.ok(Math.abs(a[i] - b[i]) < 1e-9, `value ${i} differs`);
});

test('normalizeLandmarks keeps left/right slots and rejects empty input', () => {
  assert.equal(normalizeLandmarks([]), null);
  assert.equal(normalizeLandmarks([null, null]), null);
  const both = normalizeLandmarks([hand(), hand(1)]);
  assert.equal(both.length, 126);
  assert.ok(both.slice(63).some((v) => v !== 0));
});

test('handPositions keeps frame-centred wrist locations and empty slots', () => {
  const h = hand();
  assert.deepEqual(handPositions([h]), [(h[0].x - 0.5) * 2, (h[0].y - 0.5) * 2, 0, 0]);
  assert.deepEqual(handPositions([]), [0, 0, 0, 0]);
});

test('distance is zero for equal frames', () => {
  assert.equal(distance([1, 2, 3], [1, 2, 3]), 0);
  assert.ok(distance([0, 0], [1, 1]) > 0);
});

test('predict returns the nearest label and confidence', () => {
  const features = normalizeLandmarks([hand()]);
  const samples = [
    { id: 'a', label: 'Hello', frames: [features] },
    { id: 'b', label: 'Thanks', frames: [normalizeLandmarks([hand(3)])] }
  ];
  const result = predict(samples, features, 0.82);
  assert.equal(result.label, 'Hello');
  assert.equal(result.quality, 100);
});

test('predict rejects anything past the threshold and empty libraries', () => {
  const features = normalizeLandmarks([hand()]);
  const farAway = new Array(126).fill(5);
  const samples = [{ id: 'a', label: 'Hello', frames: [farAway] }];
  assert.equal(predict(samples, features, 0.5), null);
  assert.equal(predict([], features), null);
  assert.equal(predict(samples, null), null);
});

test('predict understands legacy one-hand frames', () => {
  const features = normalizeLandmarks([hand()]);
  const legacy = features.slice(0, 63);
  const result = predict([{ id: 'legacy', label: 'Old', frames: [legacy] }], features, 0.82);
  assert.equal(result.label, 'Old');
});

test('sentence store appends, dedupes and clears', () => {
  const store = createSentenceStore({ cooldownMs: 100 });
  assert.equal(store.add('Hello', 1000), true);
  assert.equal(store.add('Hello', 1200), false, 'consecutive duplicate ignored');
  assert.equal(store.add('Name', 1050), false, 'cooldown enforced');
  assert.equal(store.add('Name', 2000), true);
  assert.equal(store.text, 'Hello Name');
  assert.equal(store.undo(), 'Name');
  store.clear();
  assert.equal(store.text, '');
  assert.deepEqual(store.words, []);
});

test('extractHolisticFrameFeatures builds 196-dim vector and handles missing pose or hands', () => {
  assert.equal(extractHolisticFrameFeatures([null, null], null), null);
  const fNoPose = extractHolisticFrameFeatures([hand(), null], null, 16 / 9);
  assert.equal(fNoPose.length, 196);
  assert.equal(fNoPose[193], 1);
  assert.equal(fNoPose[194], 0);
  assert.equal(fNoPose[195], 0);

  const pose = Array.from({ length: 33 }, (_, i) => ({ x: 0.5, y: 0.3 + i * 0.01, z: 0 }));
  pose[11] = { x: 0.6, y: 0.4, z: 0 };
  pose[12] = { x: 0.4, y: 0.4, z: 0 };
  pose[0] = { x: 0.5, y: 0.2, z: 0 };
  const fPose = extractHolisticFrameFeatures([hand(), hand(1.2)], pose, 16 / 9);
  assert.equal(fPose[193], 1);
  assert.equal(fPose[194], 1);
  assert.equal(fPose[195], 1);
  assert.ok(fPose.every((v) => Number.isFinite(v)));
});

test('sequenceToTensor masks velocity spikes when hand enters mid-sequence', () => {
  const f1 = extractHolisticFrameFeatures([null, hand()], null, 16 / 9);
  const f2 = extractHolisticFrameFeatures([hand(), hand()], null, 16 / 9);
  const tensor = sequenceToTensor([f1, f2], 4);
  assert.equal(tensor.length, 4);
  assert.equal(tensor[0].length, 392);
  // On transition frame 3 where left hand appeared, left-hand shape velocity must be zeroed
  for (let i = 0; i < 63; i++) assert.equal(tensor[3][196 + i], 0);
});

test('sign stabilizer prevents intermediate word mixing during transitions and ambiguity', () => {
  const labels = ['hello', 'thankyou', '__background__'];
  const stab = createSignStabilizer({ emaAlpha: 0.6, minConfidence: 0.5, minMargin: 0.18, maxEntropy: 2.2, lockMs: 300 });

  // Ambiguous mid-transition must not hold or commit
  const ambig = stab.step(Float32Array.from([0.44, 0.42, 0.14]), labels, '__background__', 1000);
  assert.equal(ambig.commit, false);
  assert.notEqual(ambig.state, 'locked');

  // Background class resets without false word
  const bg = stab.step(Float32Array.from([0.1, 0.1, 0.8]), labels, '__background__', 1100);
  assert.equal(bg.state, 'transition');
  assert.equal(bg.commit, false);

  // Clean stable hello holds then commits after lockMs
  const h1 = stab.step(Float32Array.from([0.9, 0.05, 0.05]), labels, '__background__', 1200);
  assert.equal(h1.state, 'holding');
  assert.equal(h1.commit, false);
  const h2 = stab.step(Float32Array.from([0.92, 0.04, 0.04]), labels, '__background__', 1550);
  assert.equal(h2.state, 'locked');
  assert.equal(h2.label, 'hello');
  assert.equal(h2.commit, true);

  // Repeated hold does not double-commit same word
  const h3 = stab.step(Float32Array.from([0.92, 0.04, 0.04]), labels, '__background__', 1700);
  assert.equal(h3.commit, false);

  // Transition resets cleanly, then allows next sign without mixing
  stab.step(Float32Array.from([0.05, 0.05, 0.9]), labels, '__background__', 1900);
  stab.step(Float32Array.from([0.05, 0.05, 0.9]), labels, '__background__', 2000);
  stab.step(Float32Array.from([0.04, 0.92, 0.04]), labels, '__background__', 2100);
  const t2 = stab.step(Float32Array.from([0.04, 0.92, 0.04]), labels, '__background__', 2450);
  assert.equal(t2.label, 'thankyou');
  assert.equal(t2.commit, true);
});

test('trained word model reproduces the Python forward pass', () => {
  const modelPath = new URL('../www/lib/model.json', here);
  const binPath = new URL('../www/lib/model.bin', here);
  const fixturePath = new URL('./model_fixture.json', here);
  assert.ok(existsSync(modelPath), 'model.json must exist');
  assert.ok(existsSync(binPath), 'model.bin must exist');
  assert.ok(existsSync(fixturePath), 'model_fixture.json must exist');
  const json = JSON.parse(readFileSync(modelPath, 'utf8'));
  const model = prepareSequenceModel(json, readFileSync(binPath));
  const { samples } = JSON.parse(readFileSync(fixturePath, 'utf8'));
  assert.ok(model && samples.length);
  for (const sample of samples) {
    const got = predictSequenceModel(model, sample.frames, { returnProbs: true });
    assert.equal(got.label, sample.predicted);
    const maxP = Math.max(...sample.probs);
    assert.ok(Math.abs(got.probability - maxP) < 0.02, `probability mismatch: JS=${got.probability} Py=${maxP}`);
  }
});

test('sign guide covers every trained word', () => {
  const guidePath = new URL('../www/lib/signs.json', here);
  const modelPath = new URL('../www/lib/model.json', here);
  assert.ok(existsSync(guidePath), 'signs.json must exist');
  assert.ok(existsSync(modelPath), 'model.json must exist');
  const guide = JSON.parse(readFileSync(guidePath, 'utf8'));
  const model = JSON.parse(readFileSync(modelPath, 'utf8'));
  const trainedWords = model.labels.filter((l) => l !== (model.backgroundLabel || '__background__'));
  assert.ok(trainedWords.length >= 250, `only ${trainedWords.length} trained words`);
  assert.deepEqual(Object.keys(guide.signs).sort(), [...trainedWords].sort());
  for (const entry of Object.values(guide.signs)) {
    assert.ok(entry.display && entry.category && entry.handedness, 'metadata present');
    assert.ok(Array.isArray(entry.steps) && entry.steps.length === 3, 'three instruction steps');
    assert.ok(entry.durationMs >= 1000, 'positive duration');
    assert.equal(entry.frames, undefined, 'keyframes live in lib/signs/<word>.json, not the index');
  }
  for (const word of trainedWords) {
    const { frames } = JSON.parse(readFileSync(new URL(`../www/lib/signs/${word}.json`, here), 'utf8'));
    assert.ok(Array.isArray(frames) && frames.length >= 10, 'smooth keyframes');
    for (const f of frames) {
      assert.equal(f.p.length, 20, '10 upper-body pose joints (with eyes)');
      assert.ok(f.l !== null || f.r !== null, 'at least one hand visible');
      if (f.l) assert.equal(f.l.length, 42);
      if (f.r) assert.equal(f.r.length, 42);
    }
  }
});

test('continuous held-out stream recognizes all words in order without mixing false intermediates', () => {
  const modelPath = new URL('../www/lib/model.json', here);
  const binPath = new URL('../www/lib/model.bin', here);
  const streamPath = new URL('./stream_fixture.json', here);
  assert.ok(existsSync(streamPath), 'stream_fixture.json must exist');
  const json = JSON.parse(readFileSync(modelPath, 'utf8'));
  const model = prepareSequenceModel(json, readFileSync(binPath));
  const stream = JSON.parse(readFileSync(streamPath, 'utf8'));
  const stab = createSignStabilizer({ minConfidence: 0.49, minMargin: 0.17, maxEntropy: 2.3, lockMs: 250 });

  const buf = [];
  const committed = [];
  for (let i = 0; i < stream.frames.length; i++) {
    buf.push(Float32Array.from(stream.frames[i]));
    if (buf.length > model.window) buf.shift();
    if (buf.length < 14) continue;
    const now = 1000 + i * 65;
    const pred = predictSequenceModel(model, buf, { returnProbs: true });
    const res = stab.step(pred.probs, model.labels, model.backgroundLabel, now);
    if (res.commit) committed.push(res.label);
  }
  assert.deepEqual(committed, stream.expectedWords);
});

test('compound sign replaces the shorter word its start looks like', () => {
  const labels = ['father', 'grandfather', 'hello', '__background__'];
  const stab = createSignStabilizer({ emaAlpha: 1, minConfidence: 0.5, minMargin: 0.1, maxEntropy: 2.2, lockMs: 200,
    prefixWords: { grandfather: ['father'] } });
  const sentence = createSentenceStore({ cooldownMs: 0 });
  const feed = (p, t) => {
    const r = stab.step(Float32Array.from(p), labels, '__background__', t);
    if (r.commit) r.replaces ? sentence.replaceLast(r.replaces, r.label, t) : sentence.add(r.label, t);
    return r;
  };
  // father locks, a short dip, then grandfather locks within replaceMs: it replaces father
  [0, 100, 250].forEach((t) => feed([0.9, 0.05, 0.03, 0.02], 1000 + t));
  feed([0.4, 0.4, 0.1, 0.1], 1350);
  [0, 100, 250].forEach((t) => feed([0.05, 0.9, 0.03, 0.02], 1450 + t));
  assert.deepEqual(sentence.words, ['grandfather']);
  // a word outside the map, then grandfather long after: both stay
  feed([0.02, 0.02, 0.06, 0.9], 2000);
  [0, 100, 250].forEach((t) => feed([0.05, 0.05, 0.88, 0.02], 2100 + t));
  feed([0.02, 0.02, 0.06, 0.9], 2500);
  [0, 100, 250].forEach((t) => feed([0.05, 0.9, 0.03, 0.02], 2600 + t));
  assert.deepEqual(sentence.words, ['grandfather', 'hello', 'grandfather']);
  // father then grandfather after replaceMs: no replacement
  feed([0.02, 0.02, 0.06, 0.9], 3000);
  [0, 100, 250].forEach((t) => feed([0.9, 0.05, 0.03, 0.02], 3100 + t));
  feed([0.02, 0.02, 0.06, 0.9], 3500);
  [0, 100, 250].forEach((t) => feed([0.05, 0.9, 0.03, 0.02], 5500 + t));
  assert.deepEqual(sentence.words, ['grandfather', 'hello', 'grandfather', 'father', 'grandfather']);
});

test('sentence store caps its length', () => {
  const store = createSentenceStore({ limit: 3, cooldownMs: 0 });
  ['a', 'b', 'c', 'd'].forEach((word, i) => store.add(word, i * 10));
  assert.deepEqual(store.words, ['b', 'c', 'd']);
});

test('landmark pipeline matches training/replay.py on real clips', () => {
  const fixture = JSON.parse(readFileSync(new URL('replay_fixture.json', here), 'utf8'));
  assert.ok(fixture.cases.length >= 3);
  for (const c of fixture.cases) {
    const pipe = createLandmarkPipeline();
    let pushed = 0;
    for (const [i, f] of c.frames.entries()) {
      const r = pipe.step(f.hands, f.handedness, f.pose, f.aspect, f.t);
      assert.equal(r.pushed, f.feature !== null, `${c.file} frame ${i} push mismatch`);
      if (!r.pushed) continue;
      pushed++;
      for (let k = 0; k < f.feature.length; k++) {
        assert.ok(Math.abs(r.feature[k] - f.feature[k]) <= 1e-4, `${c.file} frame ${i} dim ${k}: ${r.feature[k]} vs ${f.feature[k]}`);
      }
    }
    assert.ok(pushed >= 10, `${c.file} pushed only ${pushed}`);
  }
});

test('topWordCandidates skips background and orders by probability', () => {
  const labels = ['a', 'b', '__background__', 'c'];
  const got = topWordCandidates(Float32Array.from([0.1, 0.3, 0.5, 0.1]), labels);
  assert.deepEqual(got.map((c) => c.label), ['b', 'a', 'c']);
});

test('blendPrototypes leaves a confident prediction unchanged even with one close prototype', () => {
  const labels = ['hello', 'doctor', '__background__'];
  const probs = Float32Array.from([0.8, 0.1, 0.1]);
  const emb = Float32Array.from([1, 0, 0]);
  const out = blendPrototypes(probs, emb, [{ label: 'doctor', embedding: Float32Array.from([1, 0, 0]) }], labels);
  assert.equal(out, probs);
});

test('blendPrototypes lifts the label of a close prototype when the model is unsure', () => {
  const labels = ['hello', 'doctor', '__background__'];
  const probs = Float32Array.from([0.4, 0.35, 0.25]);
  const emb = Float32Array.from([0.9, 0.1, 0]);
  const out = blendPrototypes(probs, emb, [
    { label: 'doctor', embedding: Float32Array.from([0.88, 0.12, 0]) },
    { label: 'hello', embedding: Float32Array.from([0, 1, 0]) },
  ], labels);
  assert.ok(out[1] > out[0], `doctor ${out[1]} should beat hello ${out[0]}`);
  assert.ok(Math.abs(out.reduce((a, b) => a + b, 0) - 1) < 1e-5);
});

test('blendPrototypes ignores far prototypes and wrong-size embeddings', () => {
  const labels = ['hello', 'doctor', '__background__'];
  const probs = Float32Array.from([0.4, 0.35, 0.25]);
  const emb = Float32Array.from([1, 0, 0]);
  assert.equal(blendPrototypes(probs, emb, [{ label: 'doctor', embedding: Float32Array.from([0, 1, 0]) }], labels), probs);
  assert.equal(blendPrototypes(probs, emb, [{ label: 'doctor', embedding: Float32Array.from([1, 0]) }], labels), probs);
});

test('a quick sign that ends before locking still commits its strongest candidate', () => {
  const labels = ['hello', 'thanks', '__background__'];
  const stab = createSignStabilizer({ emaAlpha: 1, minConfidence: 0.6, minMargin: 0.2, maxEntropy: 2.2, lockMs: 400 });
  const feed = (p, t) => stab.step(Float32Array.from(p), labels, '__background__', t);
  // 'hello' leads but stays under minConfidence: shown as a guess, never held long enough to lock
  assert.equal(feed([0.5, 0.3, 0.2], 1000).state, 'uncertain');
  assert.equal(feed([0.55, 0.25, 0.2], 1100).commit, false);
  // the sign ends in a transition: hello is committed
  const r = feed([0.1, 0.1, 0.8], 1200);
  assert.equal(r.commit, true);
  assert.equal(r.label, 'hello');
  // one stray step is not enough, and hands leaving the camera ends the sign too
  feed([0.2, 0.6, 0.2], 1300);
  assert.equal(stab.end(1400), null);
  feed([0.2, 0.6, 0.2], 1500);
  feed([0.2, 0.55, 0.25], 1600);
  assert.equal(stab.end(1700)?.label, 'thanks');
  // a locked word is not committed a second time when the sign ends
  [1800, 1900, 2000, 2300].forEach((t) => feed([0.9, 0.05, 0.05], t));
  assert.equal(stab.end(2400), null);
});

test('after a flush at a transition the next quick sign can be flushed too', () => {
  const labels = ['hello', 'thanks', '__background__'];
  const stab = createSignStabilizer({ emaAlpha: 1, minConfidence: 0.6, minMargin: 0.2, maxEntropy: 2.2, lockMs: 400 });
  const feed = (p, t) => stab.step(Float32Array.from(p), labels, '__background__', t);
  feed([0.5, 0.3, 0.2], 1000);
  feed([0.55, 0.25, 0.2], 1100);
  assert.equal(feed([0.1, 0.1, 0.8], 1200).label, 'hello');
  feed([0.2, 0.55, 0.25], 1300);
  feed([0.2, 0.55, 0.25], 1400);
  assert.equal(stab.end(1500)?.label, 'thanks');
});

test('assignHands keeps left/right slot continuity when MediaPipe handedness flickers without pose', () => {
  const pipe = createLandmarkPipeline();
  const makeAt = (cx) => hand().map((p) => ({ x: p.x - 0.5 + cx, y: p.y, z: p.z }));
  const hLeft = makeAt(0.7);  // unmirrored MediaPipe "Right" -> slot 0
  const hRight = makeAt(0.3); // unmirrored MediaPipe "Left" -> slot 1
  const r1 = pipe.step([hLeft, hRight], [[{ categoryName: 'Right' }], [{ categoryName: 'Left' }]], null, 1, 100);
  assert.ok(r1.hands[0] && r1.hands[1]);
  // Flip MediaPipe labels on next frame while wrists stay near same positions
  const r2 = pipe.step([hLeft, hRight], [[{ categoryName: 'Left' }], [{ categoryName: 'Right' }]], null, 1, 165);
  assert.ok(Math.abs(r2.hands[0][0].x - r1.hands[0][0].x) < 0.05);
  assert.ok(Math.abs(r2.hands[1][0].x - r1.hands[1][0].x) < 0.05);
  // Single-hand flicker also stays in the same slot
  const pipe1 = createLandmarkPipeline();
  const s1 = pipe1.step([hLeft], [[{ categoryName: 'Right' }]], null, 1, 100);
  assert.ok(s1.hands[0] && !s1.hands[1]);
  const s2 = pipe1.step([hLeft], [[{ categoryName: 'Left' }]], null, 1, 165);
  assert.ok(s2.hands[0] && !s2.hands[1]);
});
