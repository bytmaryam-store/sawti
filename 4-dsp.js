// dsp.js — audio processing chain for صوت نضيف
// Everything runs mono at 48 kHz. No reverb anywhere.

export const SR = 48000;
export const FRAME = 480; // RNNoise frame size at 48 kHz (10 ms)

export const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
export const dbToLin = (db) => Math.pow(10, db / 20);
export const linToDb = (v) => 20 * Math.log10(Math.max(v, 1e-12));

/* ---------------- biquads (used as EQ design, applied zero-phase) ---------------- */

export function biquad(type, f0, Q, gainDb = 0, sr = SR) {
  const w0 = (2 * Math.PI * f0) / sr;
  const cw = Math.cos(w0);
  const sw = Math.sin(w0);
  const alpha = sw / (2 * Q);
  const A = Math.pow(10, gainDb / 40);
  let b0, b1, b2, a0, a1, a2;
  switch (type) {
    case "lowpass":
      b0 = (1 - cw) / 2; b1 = 1 - cw; b2 = (1 - cw) / 2;
      a0 = 1 + alpha; a1 = -2 * cw; a2 = 1 - alpha;
      break;
    case "highpass":
      b0 = (1 + cw) / 2; b1 = -(1 + cw); b2 = (1 + cw) / 2;
      a0 = 1 + alpha; a1 = -2 * cw; a2 = 1 - alpha;
      break;
    case "peaking":
      b0 = 1 + alpha * A; b1 = -2 * cw; b2 = 1 - alpha * A;
      a0 = 1 + alpha / A; a1 = -2 * cw; a2 = 1 - alpha / A;
      break;
    case "highshelf": {
      const s = 2 * Math.sqrt(A) * alpha;
      b0 = A * (A + 1 + (A - 1) * cw + s);
      b1 = -2 * A * (A - 1 + (A + 1) * cw);
      b2 = A * (A + 1 + (A - 1) * cw - s);
      a0 = A + 1 - (A - 1) * cw + s;
      a1 = 2 * (A - 1 - (A + 1) * cw);
      a2 = A + 1 - (A - 1) * cw - s;
      break;
    }
    default:
      throw new Error("unknown filter " + type);
  }
  return { b0: b0 / a0, b1: b1 / a0, b2: b2 / a0, a1: a1 / a0, a2: a2 / a0 };
}

export function applyBiquad(x, c) {
  const { b0, b1, b2, a1, a2 } = c;
  let z1 = 0, z2 = 0;
  for (let i = 0; i < x.length; i++) {
    const v = x[i];
    const y = b0 * v + z1;
    z1 = b1 * v - a1 * y + z2;
    z2 = b2 * v - a2 * y;
    x[i] = y;
  }
}

function biquadMag(c, f, sr = SR) {
  const w = (2 * Math.PI * f) / sr;
  const cw = Math.cos(w), sw = Math.sin(w);
  const c2 = Math.cos(2 * w), s2 = Math.sin(2 * w);
  const nr = c.b0 + c.b1 * cw + c.b2 * c2;
  const ni = -(c.b1 * sw + c.b2 * s2);
  const dr = 1 + c.a1 * cw + c.a2 * c2;
  const di = -(c.a1 * sw + c.a2 * s2);
  return Math.hypot(nr, ni) / Math.max(1e-12, Math.hypot(dr, di));
}

/* ---------------- FFT (radix-2, in place) ---------------- */

function fft(re, im, inverse) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (inverse ? 2 : -2) * Math.PI / len;
    const wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const ur = re[i + k], ui = im[i + k];
        const vr = re[i + k + len / 2] * cr - im[i + k + len / 2] * ci;
        const vi = re[i + k + len / 2] * ci + im[i + k + len / 2] * cr;
        re[i + k] = ur + vr; im[i + k] = ui + vi;
        re[i + k + len / 2] = ur - vr; im[i + k + len / 2] = ui - vi;
        const ncr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = ncr;
      }
    }
  }
  if (inverse) {
    for (let i = 0; i < n; i++) { re[i] /= n; im[i] /= n; }
  }
}

/* ---------------- zero-phase EQ (magnitude only, no phase distortion) ---------------- */

export function zeroPhaseEQ(x, filters, fftSize = 8192) {
  const N = fftSize;
  const hop = N >> 1;
  const win = new Float64Array(N);
  for (let i = 0; i < N; i++) win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N);

  const half = N / 2 + 1;
  const mag = new Float64Array(half);
  for (let k = 0; k < half; k++) {
    const f = (k * SR) / N;
    let m = 1;
    for (const flt of filters) m *= biquadMag(flt, f);
    mag[k] = m;
  }

  const pad = N;
  const total = x.length + 2 * pad;
  const acc = new Float64Array(total);
  const re = new Float64Array(N);
  const im = new Float64Array(N);

  for (let start = 0; start + N <= total; start += hop) {
    for (let i = 0; i < N; i++) {
      const idx = start + i - pad;
      re[i] = idx >= 0 && idx < x.length ? x[idx] * win[i] : 0;
      im[i] = 0;
    }
    fft(re, im, false);
    for (let k = 0; k < half; k++) {
      const m = mag[k];
      re[k] *= m; im[k] *= m;
      if (k > 0 && k < N / 2) {
        const j = N - k;
        re[j] *= m; im[j] *= m;
      }
    }
    fft(re, im, true);
    for (let i = 0; i < N; i++) acc[start + i] += re[i];
  }

  const out = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) out[i] = acc[i + pad];
  return out;
}

export function eqResponseDb(filters, freqs) {
  return freqs.map((f) => {
    let m = 1;
    for (const flt of filters) m *= biquadMag(flt, f);
    return 20 * Math.log10(Math.max(1e-12, m));
  });
}

/* ---------------- K-weighting (ITU-R BS.1770-4, 48 kHz) ---------------- */
const KW_SHELF = { b0: 1.53512485958697, b1: -2.69169618940638, b2: 1.19839281085285, a1: -1.69065929318241, a2: 0.73248077421585 };
const KW_HP = { b0: 1.0, b1: -2.0, b2: 1.0, a1: -1.99004745483398, a2: 0.99007225036621 };

/* ---------------- loudness ---------------- */

export function integratedLoudness(x) {
  const y = Float32Array.from(x);
  applyBiquad(y, KW_SHELF);
  applyBiquad(y, KW_HP);
  const blockLen = Math.round(0.4 * SR);
  const step = Math.round(0.1 * SR);
  if (y.length < blockLen) return -Infinity;
  const powers = [];
  for (let start = 0; start + blockLen <= y.length; start += step) {
    let s = 0;
    for (let i = start; i < start + blockLen; i++) s += y[i] * y[i];
    powers.push(s / blockLen);
  }
  const toLufs = (p) => -0.691 + 10 * Math.log10(Math.max(p, 1e-12));
  let gated = powers.filter((p) => toLufs(p) > -70);
  if (!gated.length) return -Infinity;
  const meanGated = gated.reduce((a, b) => a + b, 0) / gated.length;
  const relThresh = toLufs(meanGated) - 10;
  gated = gated.filter((p) => toLufs(p) > relThresh);
  if (!gated.length) return -Infinity;
  const finalMean = gated.reduce((a, b) => a + b, 0) / gated.length;
  return toLufs(finalMean);
}

/* ---------------- noise floor ---------------- */

// 10th percentile of short-term RMS in dBFS: how loud the background is
// during the quiet parts of the take.
export function noiseFloor(x, frameMs = 50, hopMs = 25) {
  const n = Math.max(1, Math.round((frameMs / 1000) * SR));
  const hop = Math.max(1, Math.round((hopMs / 1000) * SR));
  if (x.length < n) return -Infinity;
  const vals = [];
  for (let s = 0; s + n <= x.length; s += hop) {
    let acc = 0;
    for (let i = s; i < s + n; i++) acc += x[i] * x[i];
    vals.push(linToDb(Math.sqrt(acc / n)));
  }
  vals.sort((a, b) => a - b);
  const idx = Math.floor(vals.length * 0.1);
  return vals[Math.min(idx, vals.length - 1)];
}

export function peakDb(x) {
  let p = 0;
  for (let i = 0; i < x.length; i++) {
    const v = Math.abs(x[i]);
    if (v > p) p = v;
  }
  return linToDb(p);
}

/* ---------------- true peak (4x oversampled) ---------------- */

const TP_TAPS = 12;
const TP_PHASES = 4;
let tpCoeffs = null;
function tpKernel() {
  if (tpCoeffs) return tpCoeffs;
  tpCoeffs = [];
  for (let p = 0; p < TP_PHASES; p++) {
    const h = new Float64Array(TP_TAPS);
    let sum = 0;
    for (let k = 0; k < TP_TAPS; k++) {
      const t = p / TP_PHASES - k;
      const s = t === 0 ? 1 : Math.sin(Math.PI * t) / (Math.PI * t);
      const w = 0.5 - 0.5 * Math.cos((2 * Math.PI * (k + 0.5)) / TP_TAPS);
      const v = s * w;
      h[k] = v;
      sum += v;
    }
    for (let k = 0; k < TP_TAPS; k++) h[k] /= sum;
    tpCoeffs.push(h);
  }
  return tpCoeffs;
}

export function truePeakDb(x, gateLin = 0.05) {
  const h = tpKernel();
  let peak = 0;
  for (let i = 0; i < x.length; i++) {
    const a = Math.abs(x[i]);
    if (a > peak) peak = a;
    if (a < gateLin) continue;
    for (let p = 0; p < TP_PHASES; p++) {
      const hp = h[p];
      let acc = 0;
      for (let k = 0; k < TP_TAPS; k++) {
        const j = i - k;
        if (j < 0) break;
        acc += hp[k] * x[j];
      }
      const v = Math.abs(acc);
      if (v > peak) peak = v;
    }
  }
  return linToDb(peak);
}

/* ---------------- dynamics ---------------- */

export function compress(x, { threshold = -20, ratio = 2.5, knee = 8, attackMs = 8, releaseMs = 150 } = {}) {
  const att = Math.exp(-1 / ((attackMs / 1000) * SR));
  const rel = Math.exp(-1 / ((releaseMs / 1000) * SR));
  const slope = 1 / ratio - 1;
  let env = 0;
  for (let i = 0; i < x.length; i++) {
    const rect = Math.abs(x[i]);
    env = rect > env ? att * env + (1 - att) * rect : rel * env + (1 - rel) * rect;
    const over = linToDb(env) - threshold;
    let gr = 0;
    if (over > knee / 2) gr = slope * over;
    else if (over > -knee / 2) gr = (slope * (over + knee / 2) * (over + knee / 2)) / (2 * knee);
    x[i] *= dbToLin(gr);
  }
}

// sliding minimum over a forward window [i, i+L-1], O(n)
function forwardMin(arr, L) {
  const n = arr.length;
  const back = new Float32Array(n);
  const dq = new Int32Array(n);
  let head = 0, tail = 0;
  for (let i = 0; i < n; i++) {
    while (head < tail && dq[head] < i - L + 1) head++;
    while (head < tail && arr[dq[tail - 1]] >= arr[i]) tail--;
    dq[tail++] = i;
    back[i] = arr[dq[head]];
  }
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const j = i + L - 1;
    out[i] = j < n ? back[j] : 1;
  }
  return out;
}

function boxSmooth(a, L) {
  const n = a.length;
  const out = new Float32Array(n);
  let sum = 0;
  const half = Math.floor(L / 2);
  for (let i = 0; i < n + half; i++) {
    const add = i < n ? a[i] : a[n - 1];
    sum += add;
    if (i >= L) sum -= a[i - L];
    const idx = i - half;
    if (idx >= 0 && idx < n) out[idx] = sum / Math.min(L, i + 1);
  }
  return out;
}

// One limiter pass: brings the sample peak down to `ceilLin`, smoothly.
function limiterPass(x, ceilLin, L) {
  const desired = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) {
    const a = Math.abs(x[i]);
    desired[i] = a > ceilLin ? ceilLin / a : 1;
  }
  const mins = forwardMin(desired, L);
  let g = boxSmooth(mins, L);
  g = boxSmooth(g, L);
  for (let i = 0; i < x.length; i++) x[i] *= Math.min(1, g[i]);
}

// True-peak limiter: iterates until the measured true peak sits under the ceiling.
export function limitTruePeak(x, ceilingDb = -1.5, lookaheadMs = 5, maxIter = 6) {
  const L = Math.max(16, Math.round((lookaheadMs / 1000) * SR));
  for (let iter = 0; iter < maxIter; iter++) {
    const tpDb = truePeakDb(x);
    if (tpDb <= ceilingDb + 0.02) break;
    const samplePeakDb = peakDb(x);
    const overshoot = Math.max(0.2, tpDb - samplePeakDb); // how far TP sits above the sample peak
    const target = ceilingDb - overshoot;
    limiterPass(x, dbToLin(target), L);
  }
  return x;
}

function applyGainDb(x, db) {
  const g = dbToLin(db);
  for (let i = 0; i < x.length; i++) x[i] *= g;
}

// Normalise to `targetLufs` while holding the true peak under `ceilingDb`.
export function normalizeLoudness(x, targetLufs = -14, ceilingDb = -1.5, passes = 4) {
  const l0 = integratedLoudness(x);
  if (isFinite(l0)) applyGainDb(x, targetLufs - l0);
  limitTruePeak(x, ceilingDb);
  for (let i = 0; i < passes; i++) {
    const l = integratedLoudness(x);
    if (!isFinite(l)) break;
    const diff = targetLufs - l;
    if (Math.abs(diff) < 0.15) break;
    applyGainDb(x, Math.min(diff, 2.0));
    limitTruePeak(x, ceilingDb);
  }
  return x;
}

/* ---------------- silence trim ---------------- */

export function trimSilence(x, thrDb = -45, marginMs = 120, frameMs = 20) {
  const n = Math.round((frameMs / 1000) * SR);
  const margin = Math.round((marginMs / 1000) * SR);
  let first = -1, last = -1;
  for (let s = 0; s + n <= x.length; s += n) {
    let acc = 0;
    for (let i = s; i < s + n; i++) acc += x[i] * x[i];
    if (linToDb(Math.sqrt(acc / n)) > thrDb) {
      if (first < 0) first = s;
      last = s + n;
    }
  }
  if (first < 0) return x;
  const start = Math.max(0, first - margin);
  const end = Math.min(x.length, last + margin);
  return x.subarray(start, end);
}

/* ---------------- WAV / helpers ---------------- */

export function encodeWav(samples, sampleRate = SR, bitDepth = 16) {
  const bytesPerSample = bitDepth / 8;
  const dataSize = samples.length * bytesPerSample;
  const buf = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buf);
  const str = (off, s) => {
    for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
  };
  str(0, "RIFF");
  view.setUint32(4, 36 + dataSize, true);
  str(8, "WAVE");
  str(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * bytesPerSample, true);
  view.setUint16(32, bytesPerSample, true);
  view.setUint16(34, bitDepth, true);
  str(36, "data");
  view.setUint32(40, dataSize, true);
  let off = 44;
  for (let i = 0; i < samples.length; i++) {
    const s = clamp(samples[i], -1, 1);
    if (bitDepth === 16) {
      view.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      off += 2;
    } else {
      const v = Math.round(s * 8388607);
      view.setUint8(off, v & 0xff);
      view.setUint8(off + 1, (v >> 8) & 0xff);
      view.setUint8(off + 2, (v >> 16) & 0xff);
      off += 3;
    }
  }
  return new Blob([buf], { type: "audio/wav" });
}

export function toInt16(x) {
  const out = new Int16Array(x.length);
  for (let i = 0; i < x.length; i++) {
    const s = clamp(x[i], -1, 1);
    out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  return out;
}

/* ---------------- spectral gate: second suppression stage ---------------- */

// Magnitude spectrogram of a signal, plus the per-frame minimum-statistics
// noise estimate built from it. Call it on the raw input, where the pauses
// still contain the real background, so the estimate knows what the noise
// actually looks like.
export function noiseFloorSpectrum(x, N = 1024) {
  const hop = N >> 2;
  const half = (N >> 1) + 1;
  const win = new Float64Array(N);
  for (let i = 0; i < N; i++) win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N);
  const pad = N;
  const total = x.length + 2 * pad;
  const nFrames = Math.max(1, Math.floor((total - N) / hop) + 1);
  const re = new Float64Array(N), im = new Float64Array(N);
  const mag = new Float32Array(nFrames * half);
  for (let f = 0; f < nFrames; f++) {
    const start = f * hop;
    for (let i = 0; i < N; i++) {
      const idx = start + i - pad;
      re[i] = idx >= 0 && idx < x.length ? x[idx] * win[i] : 0;
      im[i] = 0;
    }
    fft(re, im, false);
    const base = f * half;
    for (let k = 0; k < half; k++) mag[base + k] = Math.hypot(re[k], im[k]);
  }
  // Per-bin minimum over the last 1.2 s, times a bias: the smallest magnitude a
  // bin reached recently is the background in that bin, and a bias puts the
  // estimate back on the mean level instead of far below it. Speech keeps
  // moving between bins and over time, so a bin's recent minimum is its noise.
  const W = Math.max(8, Math.round((1.2 * SR) / hop));
  const BIAS = 26;
  const noise = new Float32Array(nFrames * half);
  const dq = new Int32Array(nFrames);
  const col = new Float32Array(nFrames);
  for (let k = 0; k < half; k++) {
    for (let f = 0; f < nFrames; f++) col[f] = mag[f * half + k];
    let head = 0, tail = 0;
    for (let f = 0; f < nFrames; f++) {
      while (head < tail && dq[head] <= f - W) head++;
      while (head < tail && col[dq[tail - 1]] >= col[f]) tail--;
      dq[tail++] = f;
      noise[f * half + k] = col[dq[head]] * BIAS;
    }
  }
  return { noise, nFrames, half, hop };
}

// Spectral suppression of what the first stage leaves behind. The noise
// estimate can come from the raw input (`est`), which is the useful case: the
// neural denoiser has already pulled the background down, so the residual is
// that same noise, quieter. `strength` 0..100 moves the over-subtraction and
// how deep the gain floor sits.
export function spectralGate(x, strength = 60, est = null, N = 1024) {
  const hop = N >> 2;
  const half = (N >> 1) + 1;
  const win = new Float64Array(N);
  for (let i = 0; i < N; i++) win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N);
  const pad = N;
  const total = x.length + 2 * pad;
  const nFrames = Math.max(1, Math.floor((total - N) / hop) + 1);
  const re = new Float64Array(N), im = new Float64Array(N);

  let noise = null, eHalf = half;
  if (est && est.noise) { noise = est.noise; eHalf = est.half; }
  else est = noiseFloorSpectrum(x, N);
  if (est && est.noise && !noise) { noise = est.noise; eHalf = est.half; }

  const s = clamp(strength, 0, 100) / 100;
  // the first stage already took part of the noise out, so only a share of the
  // input estimate is left to subtract; strength widens how much we take
  const beta = 0.25 + 0.45 * s;       // share of the input noise still present
  const alpha = 1.1 + 2.2 * s;        // over-subtraction
  const floorLin = dbToLin(-(8 + 14 * s)); // deepest gain in a gap

  const acc = new Float64Array(total);
  const gPrev = new Float32Array(half).fill(1);
  const gRaw = new Float32Array(half);
  const gSm = new Float32Array(half);
  for (let f = 0; f < nFrames; f++) {
    const start = f * hop;
    for (let i = 0; i < N; i++) {
      const idx = start + i - pad;
      re[i] = idx >= 0 && idx < x.length ? x[idx] * win[i] : 0;
      im[i] = 0;
    }
    fft(re, im, false);
    const nBase = Math.min(f, Math.max(0, Math.floor(noise ? noise.length / eHalf : 1) - 1)) * eHalf;
    for (let k = 0; k < half; k++) {
      const p = re[k] * re[k] + im[k] * im[k];
      let nz;
      if (noise) {
        const kk = Math.min(k, eHalf - 1);
        nz = noise[nBase + kk] * beta;
      } else {
        nz = 0;
      }
      const snr = nz > 0 ? p / (alpha * nz * nz + 1e-20) : 1e6;
      gRaw[k] = snr / (1 + snr);
    }
    for (let k = 0; k < half; k++) {
      const a = gRaw[k > 0 ? k - 1 : 0], c = gRaw[k < half - 1 ? k + 1 : half - 1];
      gSm[k] = 0.25 * a + 0.5 * gRaw[k] + 0.25 * c;
    }
    for (let k = 0; k < half; k++) {
      const target = Math.max(floorLin, gSm[k]);
      const prev = gPrev[k];
      // open quickly so consonants stay, close a little slower so tails don't chop
      const g = target > prev ? 0.55 * prev + 0.45 * target : 0.35 * prev + 0.65 * target;
      gPrev[k] = g;
      re[k] *= g; im[k] *= g;
      if (k > 0 && k < N / 2) { const j = N - k; re[j] *= g; im[j] *= g; }
    }
    fft(re, im, true);
    for (let i = 0; i < N; i++) acc[start + i] += re[i] * win[i];
  }
  const out = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) out[i] = acc[i + pad] / 1.5; // hann² at 75% overlap sums to 1.5
  return out;
}
