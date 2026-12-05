// app.js — واجهة واستوديو "صوت نضيف"
import { Rnnoise } from "./11-rnnoise.js";
import {
  SR, FRAME, integratedLoudness, noiseFloor, peakDb, truePeakDb,
  biquad, zeroPhaseEQ, compress, normalizeLoudness, limitTruePeak, trimSilence,
  spectralGate, noiseFloorSpectrum, dbToLin, encodeWav, toInt16,
} from "./4-dsp.js";

const TARGET_LUFS = -16;
const TP_CEILING = -1.5;

const $ = (id) => document.getElementById(id);
const yieldUI = () => new Promise((r) => setTimeout(r, 0));

const state = {
  before: null,      // Float32Array mono 48k (as decoded)
  after: null,       // Float32Array final
  beforeStats: null,
  afterStats: null,
  baseName: "sawt-nadeef",
  recorder: null,
  stream: null,
  recStart: 0,
  recTimer: null,
  chunks: [],
  busy: false,
  rnOut: null,       // RNNoise output kept so strength changes don't re-run it
};

/* ---------- screen switching ---------- */
function show(section) {
  for (const id of ["pick", "recording", "working", "result"]) {
    $(id).hidden = id !== section;
  }
  window.scrollTo({ top: 0, behavior: "smooth" });
}

/* ---------- audio decode + resample ---------- */
async function decodeToMono48(buf) {
  const AC = window.AudioContext || window.webkitAudioContext;
  const ctx = new AC();
  let audio;
  try {
    audio = await ctx.decodeAudioData(buf.slice(0));
  } finally {
    ctx.close && ctx.close();
  }
  const frames = Math.max(1, Math.ceil(audio.duration * SR));
  const off = new OfflineAudioContext(1, frames, SR);
  const src = off.createBufferSource();
  src.buffer = audio;
  src.connect(off.destination);
  src.start();
  const rendered = await off.startRendering();
  return rendered.getChannelData(0);
}

/* ---------- denoise ---------- */
let rnPromise = null;
function getRnnoise() {
  if (!rnPromise) rnPromise = Rnnoise.load();
  return rnPromise;
}

async function denoise(x, onProgress) {
  const rn = await getRnnoise();
  const st = rn.createDenoiseState();
  const out = new Float32Array(x.length);
  const frame = new Float32Array(FRAME);
  const nFrames = Math.ceil(x.length / FRAME);
  for (let f = 0; f < nFrames; f++) {
    const start = f * FRAME;
    const len = Math.min(FRAME, x.length - start);
    frame.fill(0);
    for (let i = 0; i < len; i++) frame[i] = x[start + i] * 32768;
    st.processFrame(frame);
    for (let i = 0; i < len; i++) out[start + i] = frame[i] / 32768;
    if ((f & 127) === 0) {
      onProgress(f / nFrames);
      await yieldUI();
    }
  }
  st.destroy();
  return out;
}

/* ---------- the chain ---------- */
// RNNoise's frame pipeline adds 20 ms of latency; drop it so the exported
// file lines up with what was recorded.
const RN_DELAY = 960;
const BED_DB = -26;   // how much of the untouched take sits under the result

const HP_FILTERS = () => [
  biquad("highpass", 75, 0.707),
  biquad("highpass", 75, 0.707),   // 24 dB/octave under 75 Hz: rumble and car noise
];
const EQ_COLOR = () => [
  ...HP_FILTERS(),
  biquad("peaking", 260, 1.0, -2.0), // take out the boxy part
  biquad("peaking", 3200, 0.8, 1.6), // presence: letter clarity (kept gentle)
];

/* ---------- denoise settings (strength is the user's to move) ---------- */
const DN_KEY = "sawti.denoise.v2";
const DN_DEFAULT = { strength: 60, color: true, double: false };
const DN_PRESETS = {
  dnPreset1: { strength: 60, color: true, double: false },   // متوازن
  dnPreset2: { strength: 85, color: false, double: false },  // قوي
  dnPreset3: { strength: 100, color: false, double: true },  // أقصى
};

function loadDn() {
  try {
    const j = JSON.parse(localStorage.getItem(DN_KEY) || "null");
    return j && typeof j === "object" ? { ...DN_DEFAULT, ...j } : { ...DN_DEFAULT };
  } catch (e) { return { ...DN_DEFAULT }; }
}
function saveDn() {
  try { localStorage.setItem(DN_KEY, JSON.stringify(dn)); } catch (e) {}
}
let dn = loadDn();

async function clean(x, onStage, opts = dn, rnOut = null) {
  const before = { noise: noiseFloor(x), lufs: integratedLoudness(x), peak: peakDb(x) };

  let den = rnOut;
  if (!den) {
    onStage("بشيل الدوشة بمحرك عزل حقيقي…", 0.04);
    den = await denoise(x, (p) => onStage("بشيل الدوشة بمحرك عزل حقيقي…", 0.04 + p * 0.38));
  }
  state.rnOut = den;

  // line the neural pass up with the original: its frame pipeline adds 20 ms
  const n = Math.max(0, Math.min(den.length - RN_DELAY, x.length));
  const dry = x.subarray(0, n);
  let y = Float32Array.from(den.subarray(RN_DELAY, RN_DELAY + n));

  if (opts.double) {
    onStage("بمرر محرك العزل مرة تانية…", 0.42);
    await yieldUI();
    const d2 = await denoise(y, (p) => onStage("بمرر محرك العزل مرة تانية…", 0.42 + p * 0.12));
    y = Float32Array.from(d2.subarray(RN_DELAY, RN_DELAY + n));
  }

  if (opts.strength > 0) {
    onStage("بشيل الدوشة اللي فاضلة جوه الكلام…", 0.56);
    await yieldUI();
    const est = noiseFloorSpectrum(dry);
    y = spectralGate(y, opts.strength, est);
  }

  // a whisper of the untouched take under everything: without it the pauses go
  // dead silent and the voice sounds like it is being switched on and off
  const bed = dbToLin(BED_DB);
  for (let i = 0; i < y.length; i++) y[i] += dry[i] * bed;

  onStage("بقص الصمت الزايد…", 0.68);
  await yieldUI();
  y = Float32Array.from(trimSilence(y, -45, 130));

  onStage("بشيل الهدير والترددات الواطية…", 0.72);
  await yieldUI();
  y = zeroPhaseEQ(y, opts.color ? EQ_COLOR() : HP_FILTERS());

  if (opts.color) {
    onStage("بضغط المستوى عشان الكلام يبان متساوي…", 0.8);
    await yieldUI();
    compress(y, { threshold: -20, ratio: 2.0, knee: 8, attackMs: 8, releaseMs: 150 });
  }

  const target = TARGET_LUFS;
  onStage("بوحّد الجهارة وأقفل القمة…", 0.88);
  await yieldUI();
  normalizeLoudness(y, target, TP_CEILING);

  const after = { noise: noiseFloor(y), lufs: integratedLoudness(y), peak: truePeakDb(y) };
  return { y, before, after };
}

/* ---------- reverb (user controlled, off by default) ---------- */
const RV_KEY = "sawti.reverb.v1";
const RV_DEFAULT = { on: false, size: 35, mix: 25, tone: 60 };

function loadRv() {
  try {
    const j = JSON.parse(localStorage.getItem(RV_KEY) || "null");
    return j && typeof j === "object" ? { ...RV_DEFAULT, ...j } : { ...RV_DEFAULT };
  } catch (e) { return { ...RV_DEFAULT }; }
}
function saveRv() {
  try { localStorage.setItem(RV_KEY, JSON.stringify(rv)); } catch (e) {}
}
let rv = loadRv();

const decaySeconds = (size) => 0.35 + (size / 100) * 3.15;
const toneCutoff = (tone) => 1100 * Math.pow(10, (tone / 100) * 1.04);

function sizeWords(size) {
  const d = decaySeconds(size);
  if (d < 0.7) return "أوضة صغيرة";
  if (d < 1.5) return "أوضة";
  if (d < 2.4) return "قاعة متوسطة";
  return "قاعة كبيرة";
}

function makeIR(ctx, seconds, tone) {
  const sr = ctx.sampleRate;
  const len = Math.max(1, Math.round(seconds * sr));
  const buf = ctx.createBuffer(1, len, sr);
  const d = buf.getChannelData(0);
  const preDelay = Math.round(0.012 * sr);
  const fc = toneCutoff(tone);
  const a = 1 - Math.exp((-2 * Math.PI * fc) / sr);
  const decay = seconds / 3.2;
  let lp = 0;
  for (let i = 0; i < len; i++) {
    lp += a * ((Math.random() * 2 - 1) - lp);
    const t = i / sr;
    const env = Math.exp(-t / decay);
    const fade = i < preDelay ? 0 : Math.min(1, (i - preDelay) / (0.01 * sr));
    d[i] = lp * env * fade;
  }
  let e = 0;
  for (let i = 0; i < len; i++) e += d[i] * d[i];
  const g = 1 / Math.sqrt(e + 1e-9);
  for (let i = 0; i < len; i++) d[i] *= g;
  return buf;
}

async function renderReverb(dry, s) {
  const irSec = decaySeconds(s.size);
  const tail = Math.round(irSec * SR) + 480;
  const ctx = new OfflineAudioContext(1, dry.length + tail, SR);
  const src = ctx.createBufferSource();
  const dbuf = ctx.createBuffer(1, dry.length, SR);
  dbuf.copyToChannel(dry, 0);
  src.buffer = dbuf;

  const dryGain = ctx.createGain();
  const wetGain = ctx.createGain();
  const lp = ctx.createBiquadFilter();
  lp.type = "lowpass";
  lp.frequency.value = toneCutoff(s.tone);
  lp.Q.value = 0.5;

  const conv = ctx.createConvolver();
  conv.normalize = false;
  conv.buffer = makeIR(ctx, irSec, s.tone);

  const m = s.mix / 100;
  dryGain.gain.value = Math.cos((m * Math.PI) / 2);
  wetGain.gain.value = Math.sin((m * Math.PI) / 2) * 0.75;

  src.connect(dryGain).connect(ctx.destination);
  src.connect(conv).connect(lp).connect(wetGain).connect(ctx.destination);
  src.start();

  const rendered = await ctx.startRendering();
  const y = Float32Array.from(rendered.getChannelData(0));
  limitTruePeak(y, TP_CEILING);
  return y;
}

/* ---------- waveform (RMS envelope on a fixed dB scale) ---------- */
const WAVE_FLOOR_DB = -55;

function drawWave(canvas, data) {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = canvas.clientWidth || 320;
  const h = canvas.clientHeight || 58;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "rgba(255,255,255,0.05)";
  ctx.fillRect(0, 0, w, h);
  if (!data || !data.length) return;

  const step = data.length / w;
  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, "#f3dda0");
  grad.addColorStop(1, "#c9a355");

  for (let px = 0; px < w; px++) {
    const s = Math.floor(px * step);
    const e = Math.min(data.length, Math.floor((px + 1) * step));
    if (s >= e) continue;
    let acc = 0;
    for (let i = s; i < e; i++) acc += data[i] * data[i];
    const db = 10 * Math.log10(acc / (e - s) + 1e-12);
    const f = Math.pow(Math.max(0, Math.min(1, (db - WAVE_FLOOR_DB) / -WAVE_FLOOR_DB)), 1.7);
    const ff = Math.max(0.015, f);
    const bh = ff * (h - 4);
    ctx.fillStyle = grad;
    ctx.fillRect(px, (h - bh) / 2, 1, bh);
  }
}

/* ---------- processing driver ---------- */
async function runClean(arrayBuffer, baseName) {
  if (state.busy) return;
  state.busy = true;
  state.baseName = baseName;
  show("working");
  setProgress(0.01, "بقرا الملف…");
  try {
    const mono = await decodeToMono48(arrayBuffer);
    if (mono.length < SR * 0.3) throw new Error("short");
    state.before = mono;
    const { y, before, after } = await clean(mono, (label, p) => setProgress(p, label));
    state.after = y;
    state.beforeStats = before;
    state.afterStats = after;
    renderResult();
    show("result");
  } catch (err) {
    console.error(err);
    const msg = err && err.message === "short"
      ? "التسجيل قصير جداً (أقل من ثانية)."
      : "مش عارف أقرا الملف ده. جرب تسجيل من التطبيق أو ملف WAV أو MP3.";
    show("pick");
    toast(msg);
  } finally {
    state.busy = false;
  }
}

function setProgress(p, label) {
  const bar = $("bar");
  bar.style.width = Math.max(2, Math.min(100, p * 100)) + "%";
  if (label) $("stage").textContent = label;
}

/* ---------- result screen ---------- */
function fmt(v, digits = 0) {
  if (!isFinite(v)) return "—";
  return v.toFixed(digits);
}

function renderResult() {
  const b = state.beforeStats, a = state.afterStats;
  $("noiseBefore").textContent = fmt(b.noise) + " dB";
  $("noiseAfter").textContent = fmt(a.noise) + " dB";
  const drop = b.noise - a.noise;
  $("noiseDrop").textContent = drop > 0 ? "−" + fmt(drop) + " dB" : "—";
  $("noiseDropLabel").textContent = drop > 0 ? "دوشة أقل" : "مفيش تغيير واضح";
  $("lufsAfter").textContent = fmt(a.lufs, 1) + " LUFS";
  $("peakAfter").textContent = fmt(a.peak, 1) + " dBTP";

  setPlayer("playerBefore", encodeWav(state.before, SR, 16), "audio/wav");
  drawWave($("waveBefore"), state.before);

  state.dry = state.after;
  syncReverbUI();
  rebuildOutput();
}

let rvTimer = null;
let outToken = 0;

async function rebuildOutput() {
  const token = ++outToken;
  if (!state.dry) return;
  if (!rv.on) {
    state.current = state.dry;
    $("rvBusy").hidden = true;
  } else {
    $("rvBusy").hidden = false;
    await yieldUI();
    const y = await renderReverb(state.dry, rv);
    if (token !== outToken) return;
    state.current = y;
    $("rvBusy").hidden = true;
  }
  state.wavBlob = encodeWav(state.current, SR, 16);
  state.mp3Blob = null;
  setPlayer("playerAfter", state.wavBlob, "audio/wav");
  drawWave($("waveAfter"), state.current);
  $("durText").textContent = (state.current.length / SR).toFixed(1) + " ثانية";
  const btn = $("dlMp3");
  btn.textContent = "نزّل MP3";
  btn.disabled = false;
}

function syncReverbUI() {
  $("rvOn").checked = !!rv.on;
  $("rvSize").value = rv.size;
  $("rvMix").value = rv.mix;
  $("rvTone").value = rv.tone;
  $("rvState").textContent = rv.on ? "مفتوح" : "مقفول";
  $("rvBody").classList.toggle("on", !!rv.on);
  $("rvSizeVal").textContent = sizeWords(rv.size) + " · " + decaySeconds(rv.size).toFixed(1) + " ث";
  $("rvMixVal").textContent = rv.mix + "%";
  $("rvToneVal").textContent = rv.tone + "%";
  $("rvNote").textContent = rv.on
    ? "الصدى بيطوّل الملف شوية وبيكرر أي دوشة فاضلة، فخليه خفيف."
    : "الصدى مقفول: اللي بتنزّله هو التنضيف بس، من غير أي صدى.";
}

function onReverbChange() {
  rv = {
    on: $("rvOn").checked,
    size: Number($("rvSize").value),
    mix: Number($("rvMix").value),
    tone: Number($("rvTone").value),
  };
  saveRv();
  syncReverbUI();
  clearTimeout(rvTimer);
  rvTimer = setTimeout(() => { rebuildOutput(); }, 220);
}

/* ---------- denoise controls ---------- */
function syncDnUI() {
  $("dnStrength").value = dn.strength;
  $("dnStrengthVal").textContent = dn.strength <= 0 ? "مقفول" : dn.strength + "%";
  $("dnColor").checked = !!dn.color;
  $("dnDouble").checked = !!dn.double;
  $("dnColorState").textContent = dn.color ? "شغال" : "مقفول";
  $("dnDoubleState").textContent = dn.double ? "شغال" : "مقفول";
  $("dnBody").classList.toggle("dim", dn.strength <= 0);
  for (const [id, p] of Object.entries(DN_PRESETS)) {
    const on = p.strength === dn.strength && p.color === dn.color && p.double === dn.double;
    $(id).classList.toggle("sel", on);
  }
  $("dnNote").textContent = dn.strength <= 0
    ? "التنضيف التاني مقفول: هتسمع ناتج محرك العزل بس."
    : dn.double
      ? "مرورين عزل: أقوى في الدوشة، وممكن يبان صناعي شوية في الأصوات الهامسة."
      : "كل ما ترفع القوة، الدوشة تقل، بس ممكن الكلام يبان أنضف وأقل طبيعية.";
}

let dnTimer = null;
let dnToken = 0;

async function rebuildDenoise() {
  if (!state.rnOut || state.busy) return;
  const token = ++dnToken;
  $("dnBusy").hidden = false;
  try {
    const { y, after } = await clean(state.before, () => {}, dn, state.rnOut);
    if (token !== dnToken) return;
    state.after = y;
    state.afterStats = after;
    renderResult();
  } catch (e) {
    console.error(e);
  } finally {
    if (token === dnToken) $("dnBusy").hidden = true;
  }
}

function applyDn(next) {
  dn = { ...dn, ...next };
  saveDn();
  syncDnUI();
  clearTimeout(dnTimer);
  dnTimer = setTimeout(rebuildDenoise, 260);
}

function onDnChange() {
  applyDn({
    strength: Number($("dnStrength").value),
    color: $("dnColor").checked,
    double: $("dnDouble").checked,
  });
}

function setPlayer(id, blob, mime) {
  const el = $(id);
  if (el.dataset.url) URL.revokeObjectURL(el.dataset.url);
  const url = URL.createObjectURL(blob);
  el.dataset.url = url;
  el.src = url;
}

/* ---------- mp3 ---------- */
function encodeMp3(samples) {
  const enc = new lamejs.Mp3Encoder(1, SR, 192);
  const pcm = toInt16(samples);
  const block = 1152;
  const parts = [];
  for (let i = 0; i < pcm.length; i += block) {
    const chunk = pcm.subarray(i, i + block);
    const buf = enc.encodeBuffer(chunk);
    if (buf.length) parts.push(new Uint8Array(buf));
  }
  const tail = enc.flush();
  if (tail.length) parts.push(new Uint8Array(tail));
  return new Blob(parts, { type: "audio/mpeg" });
}

/* ---------- download ---------- */
function download(blob, ext) {
  const stamp = new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-");
  const name = `${state.baseName}-${stamp}.${ext}`;
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
  toast("اتنزّل: " + name);
}

/* ---------- recording ---------- */
async function startRecording() {
  if (state.busy) return;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
      },
    });
    state.stream = stream;
    const prefer = [
      "audio/webm;codecs=opus",
      "audio/ogg;codecs=opus",
      "audio/webm",
      "audio/mp4",
    ];
    const mime = prefer.find((m) => window.MediaRecorder && MediaRecorder.isTypeSupported(m));
    const rec = new MediaRecorder(stream, mime ? { mimeType: mime, audioBitsPerSecond: 128000 } : undefined);
    state.chunks = [];
    rec.ondataavailable = (e) => { if (e.data && e.data.size) state.chunks.push(e.data); };
    rec.onstop = async () => {
      const blob = new Blob(state.chunks, { type: mime || "audio/webm" });
      stopStream();
      const buf = await blob.arrayBuffer();
      runClean(buf, "tasgeel");
    };
    state.recorder = rec;
    rec.start(250);
    state.recStart = Date.now();
    $("recTime").textContent = "0:00";
    state.recTimer = setInterval(() => {
      const s = Math.floor((Date.now() - state.recStart) / 1000);
      $("recTime").textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
      drawRecBars();
    }, 200);
    show("recording");
    initRecBars();
  } catch (e) {
    console.error(e);
    toast("الميكروفون مش متاح. لازم تسمح للمتصفح يستخدم المايك.");
  }
}

function stopRecording() {
  if (state.recorder && state.recorder.state !== "inactive") {
    state.recorder.stop();
  }
  clearInterval(state.recTimer);
  state.recTimer = null;
}

function stopStream() {
  if (state.stream) {
    state.stream.getTracks().forEach((t) => t.stop());
    state.stream = null;
  }
}

/* recording level bars */
let recAnalyser = null, recRaf = null, recData = null;
function initRecBars() {
  try {
    const AC = window.AudioContext || window.webkitAudioContext;
    const ctx = new AC();
    const src = ctx.createMediaStreamSource(state.stream);
    recAnalyser = ctx.createAnalyser();
    recAnalyser.fftSize = 128;
    src.connect(recAnalyser);
    recData = new Uint8Array(recAnalyser.frequencyBinCount);
    state.recCtx = ctx;
  } catch (e) { recAnalyser = null; }
}
function drawRecBars() {
  const c = $("recWave");
  if (!c) return;
  const ctx = c.getContext("2d");
  const w = c.width, h = c.height;
  ctx.clearRect(0, 0, w, h);
  if (!recAnalyser) return;
  recAnalyser.getByteFrequencyData(recData);
  const bars = 28;
  const bw = w / bars;
  for (let i = 0; i < bars; i++) {
    const v = recData[Math.floor((i / bars) * recData.length)] / 255;
    const bh = Math.max(3, v * h);
    ctx.fillStyle = `rgba(232,200,119,${0.35 + v * 0.65})`;
    ctx.fillRect(i * bw + bw * 0.2, (h - bh) / 2, bw * 0.6, bh);
  }
}

/* ---------- toast ---------- */
let toastTimer = null;
function toast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, 4200);
}

/* ---------- wiring ---------- */
function wire() {
  $("recBtn").addEventListener("click", startRecording);
  $("stopBtn").addEventListener("click", stopRecording);
  $("cancelRec").addEventListener("click", () => { stopRecording(); show("pick"); });

  $("fileInput").addEventListener("change", async (e) => {
    const f = e.target.files && e.target.files[0];
    if (!f) return;
    const buf = await f.arrayBuffer();
    const name = (f.name || "file").replace(/\.[^.]+$/, "").replace(/[^\w\u0600-\u06FF-]+/g, "-").slice(0, 40) || "file";
    runClean(buf, name);
    e.target.value = "";
  });

  $("dlWav").addEventListener("click", () => {
    if (state.wavBlob) download(state.wavBlob, "wav");
  });
  $("dlMp3").addEventListener("click", async () => {
    if (!state.current) return;
    const btn = $("dlMp3");
    if (state.mp3Blob) return download(state.mp3Blob, "mp3");
    btn.disabled = true;
    btn.textContent = "بجهز MP3…";
    await yieldUI();
    try {
      state.mp3Blob = encodeMp3(state.current);
      btn.textContent = "نزّل MP3";
      btn.disabled = false;
      download(state.mp3Blob, "mp3");
    } catch (e) {
      console.error(e);
      btn.textContent = "MP3 مش متاح";
      toast("تحويل MP3 مشتغلش على المتصفح ده، استخدم WAV.");
    }
  });
  for (const id of ["rvOn", "rvSize", "rvMix", "rvTone"]) {
    $(id).addEventListener("input", onReverbChange);
    $(id).addEventListener("change", onReverbChange);
  }

  for (const id of ["dnStrength", "dnColor", "dnDouble"]) {
    $(id).addEventListener("input", onDnChange);
    $(id).addEventListener("change", onDnChange);
  }
  for (const [id, p] of Object.entries(DN_PRESETS)) {
    $(id).addEventListener("click", () => applyDn(p));
  }
  syncDnUI();

  $("againBtn").addEventListener("click", () => {
    state.before = state.after = state.dry = state.current = null;
    state.rnOut = null;
    state.wavBlob = state.mp3Blob = null;
    show("pick");
  });

  // PWA install
  let deferred = null;
  window.addEventListener("beforeinstallprompt", (e) => {
    e.preventDefault();
    deferred = e;
    $("installWrap").hidden = false;
  });
  $("installBtn").addEventListener("click", async () => {
    if (!deferred) return;
    deferred.prompt();
    await deferred.userChoice;
    deferred = null;
    $("installWrap").hidden = true;
  });
  window.addEventListener("appinstalled", () => { $("installWrap").hidden = true; });
}

window.addEventListener("resize", () => {
  if (state.before) drawWave($("waveBefore"), state.before);
  if (state.after) drawWave($("waveAfter"), state.after);
});

wire();

if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("./7-sw.js").catch(() => {});
  });
}

// exposed for automated checks
window.__sawti = {
  runClean, clean, state, decodeToMono48,
  getDn: () => ({ ...dn }),
  setDn: async (o) => { dn = { ...dn, ...o }; saveDn(); syncDnUI(); await rebuildDenoise(); return { ...dn }; },
};
