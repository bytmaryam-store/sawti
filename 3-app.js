// app.js — واجهة واستوديو "صوت نضيف"
import { Rnnoise } from "./11-rnnoise.js";
import {
  SR, FRAME, integratedLoudness, noiseFloor, peakDb, truePeakDb,
  biquad, zeroPhaseEQ, compress, normalizeLoudness, trimSilence,
  encodeWav, toInt16,
} from "./4-dsp.js";

const TARGET_LUFS = -14;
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

const EQ_FILTERS = [
  biquad("highpass", 75, 0.707),
  biquad("highpass", 75, 0.707),   // 24 dB/octave under 75 Hz: rumble and car noise
  biquad("peaking", 260, 1.0, -2.0), // take out the boxy part
  biquad("peaking", 3200, 0.8, 2.6), // presence: letter clarity
];

async function clean(x, onStage) {
  const before = { noise: noiseFloor(x), lufs: integratedLoudness(x), peak: peakDb(x) };

  onStage("بشيل الدوشة بمحرك عزل حقيقي…", 0.04);
  const den = await denoise(x, (p) => onStage("بشيل الدوشة بمحرك عزل حقيقي…", 0.04 + p * 0.5));

  onStage("بقص الصمت الزايد…", 0.56);
  await yieldUI();
  const shifted = den.subarray(Math.min(RN_DELAY, den.length));
  let y = Float32Array.from(trimSilence(shifted, -45, 130));

  onStage("بشيل الهدير والترددات الواطية…", 0.6);
  await yieldUI();
  y = zeroPhaseEQ(y, EQ_FILTERS);

  onStage("بضغط المستوى عشان الكلام يبان متساوي…", 0.78);
  await yieldUI();
  compress(y, { threshold: -20, ratio: 2.5, knee: 8, attackMs: 8, releaseMs: 150 });

  onStage("بوحّد الجهارة على −14 LUFS وأقفل القمة…", 0.86);
  await yieldUI();
  normalizeLoudness(y, TARGET_LUFS, TP_CEILING);

  const after = { noise: noiseFloor(y), lufs: integratedLoudness(y), peak: truePeakDb(y) };
  return { y, before, after };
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

  const wavBlob = encodeWav(state.after, SR, 16);
  setPlayer("playerAfter", wavBlob, "audio/wav");
  const beforeBlob = encodeWav(state.before, SR, 16);
  setPlayer("playerBefore", beforeBlob, "audio/wav");

  drawWave($("waveBefore"), state.before);
  drawWave($("waveAfter"), state.after);

  $("durText").textContent = (state.after.length / SR).toFixed(1) + " ثانية";
  state.wavBlob = wavBlob;

  const mp3btn = $("dlMp3");
  mp3btn.disabled = false;
  mp3btn.textContent = "نزّل MP3";
  state.mp3Blob = null;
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
    if (!state.after) return;
    const btn = $("dlMp3");
    if (state.mp3Blob) return download(state.mp3Blob, "mp3");
    btn.disabled = true;
    btn.textContent = "بجهز MP3…";
    await yieldUI();
    try {
      state.mp3Blob = encodeMp3(state.after);
      btn.textContent = "نزّل MP3";
      btn.disabled = false;
      download(state.mp3Blob, "mp3");
    } catch (e) {
      console.error(e);
      btn.textContent = "MP3 مش متاح";
      toast("تحويل MP3 مشتغلش على المتصفح ده، استخدم WAV.");
    }
  });
  $("againBtn").addEventListener("click", () => {
    state.before = state.after = null;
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
window.__sawti = { runClean, clean, state, decodeToMono48 };
