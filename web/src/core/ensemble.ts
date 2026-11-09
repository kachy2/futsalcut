/**
 * Multi-algorithm layer — twin of python/src/futsalcut/ensemble.py (inference side only; the
 * parameters are fitted offline in Python and shipped as JSON).
 */
export interface CalibratorParams { scale: number; a: number; b: number }

export interface EnsembleModel {
  names: string[];
  calibrators: Record<string, CalibratorParams>;
  weights: number[];
  bias: number;
}

const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

export function transform(c: CalibratorParams, s: number): number {
  return Math.log1p(Math.max(s, 0) / c.scale);
}

export function calibrate(c: CalibratorParams, s: number): number {
  return sigmoid(c.a * transform(c, s) + c.b);
}

export function ensembleProb(m: EnsembleModel, scores: Record<string, ArrayLike<number>>): Float64Array {
  const n = scores[m.names[0]].length;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let z = m.bias;
    for (let k = 0; k < m.names.length; k++) {
      const name = m.names[k];
      z += m.weights[k] * transform(m.calibrators[name], scores[name][i]);
    }
    out[i] = sigmoid(z);
  }
  return out;
}

const logit = (p: number) => {
  const q = Math.min(1 - 1e-12, Math.max(1e-12, p));
  return Math.log(q / (1 - q));
};

/** Samples to ask the user about, at least minGapS apart so each question is a different scene.
 * 'spread' (default): for k evenly spaced quantiles of the ensemble's logit (probs.ensemble, else the first scorer) the sample whose
 * logit is nearest to that quantile's value, so the answers cover the video's own score range and bracket the keep/drop boundary
 * wherever the model's scale sits (twin of python pick_questions). 'disagree': where the calibrated scorers disagree most. */
export function pickQuestions(probs: Record<string, ArrayLike<number>>, t: ArrayLike<number>, k = 10,
  minGapS = 20, exclude?: ArrayLike<boolean>, strategy: 'spread' | 'disagree' = 'spread'): number[] {
  const names = Object.keys(probs);
  const n = t.length;
  if (strategy === 'spread') {
    const p = probs.ensemble ?? probs[names[0]];
    const z = Float64Array.from({ length: n }, (_, i) => logit(p[i]));
    const cand: number[] = [];
    for (let i = 0; i < n; i++) if (!exclude?.[i]) cand.push(i);
    if (!cand.length) return [];
    const order = cand.slice().sort((a, b) => z[a] - z[b] || a - b);
    const chosen: number[] = [];
    for (let j = 0; j < k; j++) {
      const target = z[order[Math.floor(((j + 0.5) / k) * (order.length - 1))]];
      const near = cand.slice().sort((a, b) => Math.abs(z[a] - target) - Math.abs(z[b] - target) || a - b); // nearest logit first, ties by index
      for (const i of near) {
        if (chosen.every((c) => Math.abs(t[i] - t[c]) >= minGapS)) { chosen.push(i); break; }
      }
    }
    return chosen.sort((a, b) => a - b);
  }
  const spread = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    if (exclude?.[i]) { spread[i] = -Infinity; continue; }
    let mean = 0;
    for (const nm of names) mean += probs[nm][i];
    mean /= names.length;
    let v = 0;
    for (const nm of names) v += (probs[nm][i] - mean) ** 2;
    spread[i] = Math.sqrt(v / names.length) + 0.5 * (0.5 - Math.abs(mean - 0.5));
  }
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => spread[b] - spread[a] || a - b);
  const chosen: number[] = [];
  for (const i of order) {
    if (!Number.isFinite(spread[i])) break;
    if (chosen.every((j) => Math.abs(t[i] - t[j]) >= minGapS)) chosen.push(i);
    if (chosen.length === k) break;
  }
  return chosen.sort((a, b) => a - b);
}

/** (agreements, logit threshold) maximizing agreement; ties -> closest to priorZ. Thresholds are midpoints between answered logits. */
function bestThreshold(z: number[], ans: boolean[], priorZ: number): [number, number] {
  const vals = Array.from(new Set(z)).sort((a, b) => a - b);
  const cands = [priorZ];
  for (let i = 0; i + 1 < vals.length; i++) cands.push((vals[i] + vals[i + 1]) / 2);
  let best: [number, number, number] | null = null; // agree, -distance, threshold
  for (const c of cands) {
    let agree = 0;
    for (let i = 0; i < z.length; i++) if ((z[i] >= c) === ans[i]) agree++;
    const key: [number, number, number] = [agree, -Math.abs(c - priorZ), c];
    if (!best || key[0] > best[0] || (key[0] === best[0] && key[1] > best[1])) best = key;
  }
  return [best![0], best![2]];
}

/** Tune the default scorer's threshold with the user's answers (on the logit scale: the ensemble probability saturates near 1 on a video
 * the model was not fitted on); switch scorer only with a clear margin. `prior` is the probability threshold kept when the answers do not
 * decide (the model's default). `threshold` is a probability; `agree` of `total` answers are reproduced by the chosen scorer and threshold. */
export function quickCalibrate(probs: Record<string, ArrayLike<number>>, answers: Map<number, boolean>,
  defaultName = 'ensemble', switchMargin = 2, prior = 0.3): { name: string; threshold: number; agree: number; total: number } {
  const idx = [...answers.keys()].sort((a, b) => a - b);
  const ans = idx.map((i) => answers.get(i)!);
  const priorZ = logit(prior);
  const pick = (name: string) => bestThreshold(idx.map((i) => logit(probs[name][i])), ans, priorZ);
  const [dAgree, dThr] = pick(defaultName);
  let best = { name: defaultName, threshold: dThr, agree: dAgree };
  for (const name of Object.keys(probs)) {
    if (name === defaultName) continue;
    const [agree, thr] = pick(name);
    if (agree >= dAgree + switchMargin && agree > best.agree) best = { name, threshold: thr, agree };
  }
  return { name: best.name, threshold: sigmoid(best.threshold), agree: best.agree, total: idx.length };
}
