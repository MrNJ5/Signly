import { prepareSequenceModel, predictSequenceModel } from './core.js';

let model = null;

self.addEventListener('message', (event) => {
  const msg = event.data;
  if (!msg || typeof msg !== 'object') return;

  if (msg.type === 'init') {
    try {
      model = prepareSequenceModel(msg.modelJson, msg.modelBin);
      self.postMessage({ type: 'ready', ok: Boolean(model) });
    } catch (err) {
      self.postMessage({ type: 'ready', ok: false, error: err?.message || 'Model init failed' });
    }
    return;
  }

  if (msg.type === 'predict') {
    if (!model) {
      self.postMessage({ type: 'result', id: msg.id, pred: null });
      return;
    }
    try {
      const pred = predictSequenceModel(model, msg.frames, { returnProbs: true });
      if (pred?.probs instanceof Float32Array) {
        self.postMessage({ type: 'result', id: msg.id, pred }, [pred.probs.buffer]);
      } else {
        self.postMessage({ type: 'result', id: msg.id, pred });
      }
    } catch (err) {
      self.postMessage({ type: 'result', id: msg.id, pred: null, error: err?.message || 'Predict failed' });
    }
  }
});
