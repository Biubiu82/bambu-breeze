"""Claude or ChatGPT answers, Bambu speaks each sentence as soon as the model has written it.

    pip install anthropic            # Claude:  ant auth login   (or set ANTHROPIC_API_KEY)
    pip install openai               # OpenAI:  set OPENAI_API_KEY
    pip install sounddevice          # optional, to play the audio live instead of only saving it

    python code/llm_voice.py --provider claude "Giải thích ngắn gọn vì sao bầu trời màu xanh."
    python code/llm_voice.py --provider openai --model gpt-4o-mini "Kể một câu chuyện cười ngắn."

Bambu runs locally (GPU). Text streams from the LLM; SentenceBuffer cuts it into finished sentences; each sentence
goes to BambuServer.stream and its audio is played (or appended to out.wav) while the LLM keeps writing.
"""
import argparse, os, queue, sys, threading, time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bambu_server import SR, BambuServer
from text_tools import SentenceBuffer

ROOT = Path(__file__).resolve().parent.parent
SYSTEM = ("Bạn là trợ lý nói chuyện bằng giọng nói. Trả lời bằng tiếng Việt, câu ngắn, tự nhiên như nói chuyện; "
          "không dùng markdown, danh sách, ký hiệu hay emoji, vì câu trả lời sẽ được đọc thành tiếng.")


def claude_text(prompt, model):
    import anthropic
    client = anthropic.Anthropic()
    with client.messages.stream(
        model=model,
        max_tokens=64000,
        output_config={"effort": "low"},        # spoken chat: short answers, low latency
        system=SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        yield from stream.text_stream


def openai_text(prompt, model):
    from openai import OpenAI
    client = OpenAI()
    for chunk in client.chat.completions.create(
            model=model, stream=True,
            messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]):
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


def fake_text(prompt, model):
    """No API key needed: replays a fixed answer in small pieces (for testing the pipeline)."""
    s = ("Bầu trời có màu xanh vì ánh nắng bị tán xạ trong không khí. Ánh sáng xanh có bước sóng ngắn nên bị tán xạ "
         "mạnh hơn ánh sáng đỏ. Vì vậy, nhìn lên đâu ta cũng thấy màu xanh. Lúc hoàng hôn, ánh nắng đi qua lớp khí dày "
         "hơn, nên trời ngả sang cam đỏ.")
    for k in range(0, len(s), 6):
        time.sleep(0.02); yield s[k:k + 6]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--provider", choices=["claude", "openai", "fake"], default="claude")
    ap.add_argument("--model", default=None, help="claude: claude-opus-5-5 (default); openai: e.g. gpt-4o-mini")
    ap.add_argument("--voice", default="vi_nu2_bac")
    ap.add_argument("--out", default="out.wav")
    ap.add_argument("--play", action="store_true", help="play through sounddevice while generating")
    a = ap.parse_args()
    if a.provider == "openai" and not a.model:
        ap.error("--model is required for --provider openai")
    text = {"claude": claude_text, "openai": openai_text, "fake": fake_text}[a.provider]
    model = a.model or "claude-opus-5-5"

    os.chdir(ROOT)
    tts = BambuServer("weights/bambu-breeze-v1-fp16.safetensors", "config.yml", "voices", compile=False)
    sentences, audio = queue.Queue(), queue.Queue()
    t0 = time.time(); log = []

    def speaker():                                   # TTS runs beside the LLM stream
        while (s := sentences.get()) is not None:
            for r in tts.stream(s, a.voice):
                audio.put(r.audio); log.append((time.time() - t0, s))
        audio.put(None)
    threading.Thread(target=speaker, daemon=True).start()

    parts = []

    def player():                                    # plays each sentence as soon as its audio exists
        out = None
        if a.play:
            import sounddevice as sd
            out = sd.OutputStream(samplerate=SR, channels=1, dtype="float32"); out.start()
        while (x := audio.get()) is not None:
            parts.append(x)
            if out: out.write(x[:, None])
    pl = threading.Thread(target=player); pl.start()

    buf = SentenceBuffer()
    for delta in text(a.prompt, model):
        print(delta, end="", flush=True)
        for s in buf.feed(delta):
            sentences.put(s)
    for s in buf.flush():
        sentences.put(s)
    sentences.put(None); print()

    pl.join()
    sf.write(a.out, np.concatenate(parts), SR)
    for t, s in log:
        print(f"[{t:5.2f}s] audio ready: {s}")
    print("saved", a.out)


if __name__ == "__main__":
    main()
