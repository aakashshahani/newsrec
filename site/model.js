// The two-tower's user encoder and ranking, with no DOM, so the page and the CI parity test
// (tests/site_parity.mjs) run the same code. Mirrors models/two_tower_scorer.py:
// a_i = q . tanh(Wp h_i + bp); w = softmax(a); user = sum_i w_i h_i; score = item . user.
// An empty history uses the service's cold-start query, the mean item vector.

export function makeModel(model, V) {
  const D = model.dim;
  const N = V.length / D;

  function userVector(rows) {
    if (!rows.length) return { u: Float32Array.from(model.mean), w: [] };
    const a = rows.map((r) => {
      let s = 0;
      for (let j = 0; j < D; j++) {
        let p = model.bp[j];
        for (let k = 0; k < D; k++) p += V[r * D + k] * model.Wp[j * D + k];
        s += Math.tanh(p) * model.q[j];
      }
      return s;
    });
    const m = Math.max(...a);
    const e = a.map((x) => Math.exp(x - m));
    const z = e.reduce((x, y) => x + y, 0);
    const w = e.map((x) => x / z);
    const u = new Float32Array(D);
    rows.forEach((r, i) => { for (let k = 0; k < D; k++) u[k] += w[i] * V[r * D + k]; });
    return { u, w };
  }

  // Top k unread articles. Equal scores go to the lower index; the catalog is sorted by id,
  // so ties break by id, the same as the exporter's check.
  function recommend(rows, k = 10) {
    const { u, w } = userVector(rows);
    const read = new Set(rows);
    const scores = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      let s = 0;
      for (let j = 0; j < D; j++) s += V[i * D + j] * u[j];
      scores[i] = s;
    }
    const order = Array.from({ length: N }, (_, i) => i).sort((x, y) => scores[y] - scores[x] || x - y);
    const top = [];
    for (const i of order) {
      if (read.has(i)) continue;
      top.push(i);
      if (top.length === k) break;
    }
    return { top, scores, w };
  }

  return { D, N, userVector, recommend };
}
