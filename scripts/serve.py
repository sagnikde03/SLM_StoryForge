#!/usr/bin/env python3
"""Zero-dependency interactive Web UI for StoryForge-SLM (streaming + token probability inspector).

Uses Python's built-in `http.server` with Server-Sent Events (SSE) for real-time
token streaming, sampling controls, Stage-2 SFT control tags, KV-cache toggle,
and live top-5 next-token probability + Shannon entropy visualization.
"""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from storyforge.data import format_control_prompt  # noqa: E402
from storyforge.inference import stream_generate  # noqa: E402
from storyforge.tokenizer import load_tokenizer  # noqa: E402
from storyforge.utils import count_parameters, load_checkpoint, resolve_device  # noqa: E402

HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>StoryForge-SLM Studio</title>
<style>
  :root {
    --bg: #0f172a; --panel: #1e293b; --border: #334155;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8;
    --accent2: #818cf8; --ok: #34d399;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); min-height: 100vh;
  }
  header {
    padding: 18px 28px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between;
    background: rgba(15,23,42,0.92); position: sticky; top: 0;
  }
  header h1 { margin: 0; font-size: 1.25rem; letter-spacing: -0.02em; }
  header .badge {
    font-size: 0.78rem; color: var(--accent); background: rgba(56,189,248,0.12);
    border: 1px solid rgba(56,189,248,0.35); padding: 4px 10px; border-radius: 999px;
  }
  main {
    max-width: 1180px; margin: 24px auto; padding: 0 20px;
    display: grid; grid-template-columns: 330px 1fr; gap: 20px;
  }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 18px;
  }
  label { display: block; font-size: 0.8rem; color: var(--muted); margin: 12px 0 4px; }
  input[type=text], select, textarea {
    width: 100%; background: #0f172a; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 9px 10px; font-size: 0.92rem;
  }
  textarea { min-height: 74px; resize: vertical; }
  input[type=range] { width: 100%; accent-color: var(--accent); }
  .row2 { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .slider-head { display: flex; justify-content: space-between; font-size: 0.8rem; color: var(--muted); margin-top: 10px; }
  .slider-head span:last-child { color: var(--text); font-variant-numeric: tabular-nums; }
  button {
    width: 100%; margin-top: 16px; padding: 11px 14px; border: 0; border-radius: 8px;
    background: linear-gradient(90deg, var(--accent), var(--accent2)); color: #0f172a;
    font-weight: 700; font-size: 0.95rem; cursor: pointer;
  }
  button:disabled { opacity: 0.55; cursor: not-allowed; }
  .stats {
    display: flex; gap: 16px; flex-wrap: wrap; font-size: 0.82rem; color: var(--muted);
    margin-bottom: 12px; padding-bottom: 10px; border-bottom: 1px solid var(--border);
  }
  .stats strong { color: var(--ok); font-variant-numeric: tabular-nums; }
  #output {
    min-height: 220px; background: #0b1220; border: 1px solid var(--border);
    border-radius: 8px; padding: 16px; line-height: 1.65; font-size: 1rem; white-space: pre-wrap;
  }
  .prompt-span { color: var(--accent); font-weight: 600; }
  .inspector { margin-top: 16px; }
  .inspector h3 { margin: 0 0 8px; font-size: 0.9rem; color: var(--muted); }
  .cand { display: grid; grid-template-columns: 120px 1fr 54px; gap: 8px; align-items: center; margin: 6px 0; font-size: 0.84rem; }
  .tok { background: #0f172a; padding: 3px 6px; border-radius: 4px; font-family: ui-monospace, monospace; overflow: hidden; text-overflow: ellipsis; white-space: pre; }
  .bar-bg { height: 10px; background: #0f172a; border-radius: 5px; overflow: hidden; }
  .bar-fill { height: 100%; background: linear-gradient(90deg, var(--accent), var(--accent2)); }
  .toggle { display: flex; align-items: center; gap: 8px; margin-top: 12px; font-size: 0.85rem; }
  @media (max-width: 820px) { main { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<header>
  <h1>StoryForge-SLM Studio</h1>
  <span class="badge" id="modelBadge">Loading model...</span>
</header>
<main>
  <section class="card">
    <label for="mode">Generation Mode</label>
    <select id="mode">
      <option value="prompt">Freeform Story Prompt</option>
      <option value="ctrl">Stage-2 Controlled SFT Tags</option>
    </select>

    <div id="promptBox">
      <label for="prompt">Story Prompt</label>
      <textarea id="prompt">Once upon a time, there was a little</textarea>
    </div>

    <div id="ctrlBox" style="display:none">
      <div class="row2">
        <div>
          <label for="theme">Theme</label>
          <select id="theme">
            <option value="forest">forest</option>
            <option value="ocean">ocean</option>
            <option value="magic">magic</option>
            <option value="space">space</option>
            <option value="animals">animals</option>
            <option value="adventure">adventure</option>
            <option value="home">home</option>
          </select>
        </div>
        <div>
          <label for="mood">Mood</label>
          <select id="mood">
            <option value="happy">happy</option>
            <option value="kind">kind</option>
            <option value="brave">brave</option>
            <option value="curious">curious</option>
          </select>
        </div>
      </div>
      <div class="row2">
        <div>
          <label for="length">Length</label>
          <select id="length">
            <option value="short">short</option>
            <option value="medium" selected>medium</option>
            <option value="long">long</option>
          </select>
        </div>
        <div>
          <label for="dialogue">Dialogue</label>
          <select id="dialogue">
            <option value="yes">yes</option>
            <option value="no">no</option>
          </select>
        </div>
      </div>
    </div>

    <div class="slider-head"><span>Max New Tokens</span><span id="maxTokVal">140</span></div>
    <input type="range" id="maxTok" min="16" max="256" value="140"/>

    <div class="slider-head"><span>Temperature</span><span id="tempVal">0.80</span></div>
    <input type="range" id="temp" min="0" max="1.6" step="0.05" value="0.8"/>

    <div class="slider-head"><span>Top-p (Nucleus)</span><span id="topPVal">0.92</span></div>
    <input type="range" id="topP" min="0.1" max="1.0" step="0.02" value="0.92"/>

    <div class="slider-head"><span>Top-k</span><span id="topKVal">40</span></div>
    <input type="range" id="topK" min="1" max="100" value="40"/>

    <div class="slider-head"><span>Repetition Penalty</span><span id="repVal">1.05</span></div>
    <input type="range" id="rep" min="1.0" max="1.4" step="0.01" value="1.05"/>

    <div class="toggle">
      <input type="checkbox" id="kvCache" checked/>
      <label for="kvCache" style="margin:0">Enable KV-Cache (O(T) decode)</label>
    </div>

    <button id="genBtn">Generate Story</button>
  </section>

  <section class="card">
    <div class="stats">
      <div>Tokens: <strong id="stTok">0</strong></div>
      <div>Prefill: <strong id="stPrefill">—</strong></div>
      <div>Speed: <strong id="stSpeed">—</strong></div>
      <div>Entropy: <strong id="stEnt">—</strong></div>
      <div>EOS: <strong id="stEos">—</strong></div>
    </div>
    <div id="output">Click "Generate Story" to stream tokens from the SLM.</div>
    <div class="inspector">
      <h3>Live Top-5 Next-Token Probability Inspector (Last Step)</h3>
      <div id="cands"><span style="color:var(--muted);font-size:0.84rem">Waiting for generation...</span></div>
    </div>
  </section>
</main>
<script>
const $ = id => document.getElementById(id);
$("mode").onchange = () => {
  const c = $("mode").value === "ctrl";
  $("promptBox").style.display = c ? "none" : "block";
  $("ctrlBox").style.display = c ? "block" : "none";
};
[["maxTok","maxTokVal",0],["temp","tempVal",2],["topP","topPVal",2],["topK","topKVal",0],["rep","repVal",2]].forEach(([a,b,d])=>{
  $(a).oninput = () => $(b).textContent = Number($(a).value).toFixed(d);
});

fetch("/api/info").then(r=>r.json()).then(d=>{
  $("modelBadge").textContent = `${d.arch.toUpperCase()} · ${d.total_params.toLocaleString()} params · vocab ${d.vocab_size} · ${d.device}`;
});

let es = null;
$("genBtn").onclick = () => {
  if (es) es.close();
  $("genBtn").disabled = true;
  $("genBtn").textContent = "Streaming...";
  $("stTok").textContent = "0";
  $("stPrefill").textContent = "—";
  $("stSpeed").textContent = "—";
  $("stEnt").textContent = "—";
  $("stEos").textContent = "—";

  const params = new URLSearchParams({
    mode: $("mode").value,
    prompt: $("prompt").value,
    theme: $("theme").value,
    mood: $("mood").value,
    length: $("length").value,
    dialogue: $("dialogue").value,
    max_new_tokens: $("maxTok").value,
    temperature: $("temp").value,
    top_p: $("topP").value,
    top_k: $("topK").value,
    rep_penalty: $("rep").value,
    kv_cache: $("kvCache").checked ? "1" : "0",
  });

  $("output").innerHTML = "";
  const promptSpan = document.createElement("span");
  promptSpan.className = "prompt-span";
  const genNode = document.createTextNode("");
  $("output").appendChild(promptSpan);
  $("output").appendChild(genNode);

  es = new EventSource("/api/stream?" + params.toString());
  es.onmessage = (e) => {
    const ev = JSON.parse(e.data);
    if (ev.type === "meta") {
      promptSpan.textContent = ev.prompt;
      return;
    }
    if (ev.type === "done") {
      es.close();
      $("genBtn").disabled = false;
      $("genBtn").textContent = "Generate Story";
      return;
    }
    genNode.textContent += ev.token_text;
    $("stTok").textContent = ev.step;
    $("stPrefill").textContent = ev.prefill_ms + " ms";
    $("stSpeed").textContent = ev.tokens_per_sec + " tok/s";
    $("stEnt").textContent = ev.entropy_bits + " bits";
    $("stEos").textContent = ev.is_eos ? "yes" : "no";
    if (ev.top_candidates) {
      $("cands").innerHTML = ev.top_candidates.map(c => {
        const pct = (c.prob * 100).toFixed(1);
        const safe = c.token.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/\n/g,"\\n");
        return `<div class="cand"><span class="tok">${safe || "∅"}</span><div class="bar-bg"><div class="bar-fill" style="width:${pct}%"></div></div><span>${pct}%</span></div>`;
      }).join("");
    }
  };
  es.onerror = () => {
    if (es) es.close();
    $("genBtn").disabled = false;
    $("genBtn").textContent = "Generate Story";
  };
};
</script>
</body>
</html>
"""


def make_handler(model, model_cfg, tokenizer, device):
    pstats = count_parameters(model)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            from urllib.parse import parse_qs, urlparse

            parsed = urlparse(self.path)
            if parsed.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/info":
                payload = json.dumps(
                    {
                        "arch": model_cfg.arch,
                        "total_params": pstats["total"],
                        "vocab_size": model_cfg.vocab_size,
                        "block_size": model_cfg.block_size,
                        "device": str(device),
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if parsed.path == "/api/stream":
                qs = parse_qs(parsed.query)
                mode = qs.get("mode", ["prompt"])[0]
                if mode == "ctrl":
                    prompt = format_control_prompt(
                        {
                            "length": qs.get("length", ["medium"])[0],
                            "dialogue": qs.get("dialogue", ["yes"])[0],
                            "theme": qs.get("theme", ["forest"])[0],
                            "mood": qs.get("mood", ["happy"])[0],
                        }
                    )
                else:
                    prompt = qs.get("prompt", ["Once upon a time"])[0]

                max_new = min(int(qs.get("max_new_tokens", ["120"])[0]), 256)
                temp = float(qs.get("temperature", ["0.8"])[0])
                top_p = float(qs.get("top_p", ["0.92"])[0])
                top_k = int(qs.get("top_k", ["40"])[0])
                rep = float(qs.get("rep_penalty", ["1.05"])[0])
                use_kv = qs.get("kv_cache", ["1"])[0] == "1"

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                def send_ev(obj):
                    self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                try:
                    send_ev({"type": "meta", "prompt": prompt})
                    for ev in stream_generate(
                        model,
                        tokenizer,
                        prompt,
                        max_new_tokens=max_new,
                        temperature=temp,
                        top_k=top_k,
                        top_p=top_p,
                        repetition_penalty=rep,
                        use_kv_cache=use_kv,
                        inspect_top_k=5,
                    ):
                        send_ev(ev)
                    send_ev({"type": "done"})
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return

            self.send_response(404)
            self.end_headers()

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch StoryForge-SLM interactive Web UI.")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    model, model_cfg, ckpt = load_checkpoint(args.ckpt, device=device)
    tok_path = args.tokenizer or ckpt.get("tokenizer_path")
    tokenizer = load_tokenizer(tok_path)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(model, model_cfg, tokenizer, device))
    print(f"[serve] StoryForge-SLM Studio running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[serve] Shutting down.")
        server.server_close()


if __name__ == "__main__":
    main()
