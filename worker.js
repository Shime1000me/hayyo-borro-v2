import { pipeline, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.0';

env.allowRemoteModels = true;
env.allowLocalModels = false;

const HF_REPO = "Shime1000me/hayyo-borro-onnx-v2";
const REVISION = "4c5ceb1";

let transcriber = null;

function trimSilence(audio, sr = 16000) {
  if (!audio || audio.length < sr * 0.2) return audio;

  const frame = Math.floor(sr * 0.02);
  const totalFrames = Math.floor(audio.length / frame);
  if (totalFrames < 5) return audio;

  const rms = (f) => {
    let sum = 0;
    const s = f * frame;
    for (let i = 0; i < frame && s + i < audio.length; i++) {
      const v = audio[s + i];
      sum += v * v;
    }
    return Math.sqrt(sum / frame);
  };

  let startFrame = 0;
  let endFrame = totalFrames - 1;

  while (startFrame < endFrame && rms(startFrame) < 0.005) startFrame++;
  while (endFrame > startFrame && rms(endFrame) < 0.005) endFrame--;

  const pad = Math.floor(sr * 0.1);
  const start = Math.max(0, startFrame * frame - pad);
  const end = Math.min(audio.length, (endFrame + 1) * frame + pad);
  const trimmed = audio.slice(start, end);

  // Safety: if trim removed almost everything, keep original
  if (trimmed.length < sr * 0.2) return audio;
  return trimmed;
}

function cleanTranscript(raw) {
  const s = (raw || "").trim();
  if (!s) return "";

  const tokens = s.split(/\s+/).filter(Boolean);
  const hasCtcArtifacts =
    /\[(PAD|SID|UNK)\]|<pad>/i.test(s) || s.includes("|");
  const isCharSpaced = tokens.length > 1 && tokens.every((t) => t.length === 1);

  if (!hasCtcArtifacts && !isCharSpaced) {
    return tokens.join(" ");
  }

  let out = "";
  let prev = null;

  for (const tok of tokens) {
    const key = tok.toUpperCase();

    if (
      key === "[PAD]" ||
      key === "<PAD>" ||
      key === "[SID]" ||
      key === "[UNK]" ||
      key === "<UNK>"
    ) {
      prev = null;
      continue;
    }

    if (tok === "|") {
      if (out && !out.endsWith(" ")) out += " ";
      prev = null;
      continue;
    }

    if (tok !== prev) {
      out += tok;
      prev = tok;
    }
  }

  return out.replace(/\s+/g, " ").trim();
}

async function loadPipeline() {
  // Force WASM first for v2 INT4 test; WebGPU fallback after
  const devices = ["wasm", "webgpu"];
  let lastErr = null;

  for (const device of devices) {
    try {
      const p = await pipeline(
        "automatic-speech-recognition",
        HF_REPO,
        {
          device,
          dtype: "fp32",
          subfolder: "",
          model_file_name: "model",
          revision: REVISION
        }
      );
      return { pipeline: p, device };
    } catch (err) {
      lastErr = err;
      console.warn("Failed device:", device, err);
    }
  }
  throw lastErr || new Error("Failed to load pipeline");
}

self.onmessage = async (e) => {
  const { type, audio } = e.data;

  try {
    if (type === "load") {
      const { pipeline: p, device } = await loadPipeline();
      transcriber = p;
      self.postMessage({ type: "ready", device });
    }

    if (type === "transcribe" && transcriber) {
      const trimmed = trimSilence(audio, 16000);

      const out = await transcriber(trimmed, {
        chunk_length_s: 20,
        stride_length_s: 3
      });

      const raw = out.text || "";
      const text = cleanTranscript(raw);

      self.postMessage({ type: "result", text, raw, audioLen: trimmed.length });
    }
  } catch (err) {
    self.postMessage({ type: "error", error: err?.message || String(err) });
  }
};
