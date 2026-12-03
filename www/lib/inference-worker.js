import { prepareSequenceModel, predictSequenceModel, embedSamples, blendPrototypes } from './core.js?v=34';

let model = null;
let prototypes = [];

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

  if (msg.type === 'samples') {
    try {
      prototypes = embedSamples(model, msg.samples);
    } catch {
      prototypes = [];
    }
    self.postMessage({ type: 'prototypes', count: prototypes.length });
    return;
  }

  if (msg.type === 'predict') {
    if (!model) {
      self.postMessage({ type: 'result', id: msg.id, pred: null });
      return;
    }
    try {
      const pred = predictSequenceModel(model, msg.frames, { returnProbs: true, returnEmbedding: prototypes.length > 0 });
      if (pred?.embedding) {
        pred.probs = blendPrototypes(pred.probs, pred.embedding, prototypes, model.labels);
        delete pred.embedding;
      }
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
