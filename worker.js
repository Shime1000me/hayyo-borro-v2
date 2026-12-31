import { pipeline, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.0';

env.allowRemoteModels = true;
env.allowLocalModels = false;

const HF_REPO = "Shime1000me/hayyo-borro-onnx";
const REVISION = "77eb67811760aebfd56c1734bd1dc3feb520ac64";

let transcriber = null;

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

self.onmessage = async (e) => {
  const { type, audio } = e.data;

  try {
    if (type === "load") {
      transcriber = await pipeline(
        "automatic-speech-recognition",
        HF_REPO,
        {
          device: "wasm",
          dtype: "fp32",
          subfolder: "",
          model_file_name: "model",
          revision: REVISION
        }
      );
      self.postMessage({ type: "ready" });
    }

    if (type === "transcribe" && transcriber) {
      const out = await transcriber(audio, {
        chunk_length_s: 20,
        stride_length_s: 3
      });

      const raw = out.text || "";
      const text = cleanTranscript(raw);

      self.postMessage({ type: "result", text, raw });
    }
  } catch (err) {
    self.postMessage({ type: "error", error: err?.message || String(err) });
  }
};
