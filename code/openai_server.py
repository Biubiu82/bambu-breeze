"""OpenAI-compatible speech server for Bambu Breeze.

    pip install fastapi uvicorn                       # + ffmpeg on PATH for mp3 / opus / aac / flac
    python code/openai_server.py                      # http://127.0.0.1:8880/v1

Any OpenAI client works by changing base_url:

    from openai import OpenAI
    client = OpenAI(base_url="http://127.0.0.1:8880/v1", api_key="not-needed")
    with client.audio.speech.with_streaming_response.create(
            model="bambu", voice="vi_nu2_bac", input="Xin chào, mình là Bambu.", response_format="mp3") as r:
        r.stream_to_file("out.mp3")

POST /v1/audio/speech       {model, input, voice, response_format, speed} as OpenAI, plus {lang, stream, sample_rate}.
                            Sound is sent sentence by sentence. response_format: mp3 opus aac flac wav pcm,
                            and ulaw / alaw (G.711, 8 kHz, no header) for telephone lines.
POST /v1/audio/timestamps   same body; one JSON line per sentence: {"text", "audio" (base64 wav), "start", "words": [{word, start, end}]}
GET  /v1/audio/voices       GET /v1/models       GET /health
Set BAMBU_API_KEY to require "Authorization: Bearer <key>"; do so before listening on a public address.
"""
import argparse, asyncio, base64, itertools, json, multiprocessing as mp, os, struct, sys, threading, time
from concurrent.futures import Future
from pathlib import Path

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bambu_server import SR, BambuServer, encode_text, fit, result
from text_tools import split_sentences

ROOT = Path(__file__).resolve().parent.parent
MODELS = ["bambu", "tts-1", "tts-1-hd", "gpt-4o-mini-tts", "kokoro"]
# OpenAI's own voice names, so that stock clients work unchanged
ALIASES = {"alloy": "vi_nu2_bac", "nova": "vi_nu1_bac", "coral": "vi_nu4_bac", "shimmer": "vi_nu6_nam", "echo": "vi_nam1_bac",
           "onyx": "vi_nam10_bac", "ash": "vi_nam2_bac", "ballad": "vi_nam4_bac", "fable": "vi_nam7_nam", "verse": "vi_nam8_nam"}
MEDIA = {"mp3": "audio/mpeg", "opus": "audio/ogg", "aac": "audio/aac", "flac": "audio/flac", "wav": "audio/wav", "pcm": "audio/pcm",
         "ulaw": "audio/basic", "alaw": "audio/x-alaw-basic"}
FFMPEG = {"mp3": ["-f", "mp3", "-b:a", "128k"], "opus": ["-f", "ogg", "-c:a", "libopus", "-b:a", "48k"],
          "aac": ["-f", "adts", "-c:a", "aac", "-b:a", "128k"], "flac": ["-f", "flac"]}
RATES = (24000, 16000, 8000)
app = FastAPI(title="Bambu Breeze, OpenAI-compatible")


def _engine(conn, ck, fast, max_batch):
    """The model lives in its own process, so that requests and the GPU loop do not wait for each other's Python."""
    import torch
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    os.chdir(ROOT); tts = BambuServer(ck, "config.yml", "voices", compile=fast, device=device)
    if fast: tts.warm_up()
    tts.batcher.max_batch = max_batch
    for _ in tts.stream("Xin chào, mình là Bambu. Chúc bạn một ngày vui vẻ nhé!", "vi_nu2_bac"): pass
    lock = threading.Lock(); conn.send({v: (tts.lang[v], tts.pack[v]) for v in sorted(tts.voices)})

    def back(rid, f):
        e = f.exception(); y = None
        if e is None: a, pd, hop = f.result(); y = (np.asarray(a), np.asarray(pd), hop)
        with lock: conn.send((rid, y, e and repr(e)))
    while True:
        try: rid, ids, voice, speed, due = conn.recv()
        except (EOFError, KeyboardInterrupt): os._exit(0)                # the server has stopped
        tts.batcher.submit(ids, voice, speed, due).add_done_callback(lambda f, rid=rid: back(rid, f))


class Engine:
    def __init__(self, ck, fast, max_batch):
        ctx = mp.get_context("spawn"); self.conn, far = ctx.Pipe(); self.jobs, self.n, self.lock = {}, itertools.count(), threading.Lock()
        self.proc = ctx.Process(target=_engine, args=(far, ck, fast, max_batch), daemon=True); self.proc.start(); far.close()
        self.voices = self.conn.recv(); threading.Thread(target=self._recv, daemon=True).start()

    def submit(self, ids, voice, speed, due):      # time.monotonic() is the same clock in both processes
        f = Future()
        with self.lock: rid = next(self.n); self.jobs[rid] = f; self.conn.send((rid, ids, voice, speed, due))
        return f

    def _recv(self):
        try:
            while True:
                rid, y, e = self.conn.recv(); f = self.jobs.pop(rid)
                if not f.cancelled(): f.set_exception(RuntimeError(e)) if e else f.set_result(y)
        except (EOFError, OSError):
            print("Bambu: the model process ended", flush=True); os._exit(1)


tts: Engine = None


def ulaw(x):                                       # G.711 mu-law of int16 samples
    x = x.astype(np.int32); s = (x < 0) * 0x80; m = np.minimum(np.abs(x), 32635) + 132
    e = np.floor(np.log2(m)).astype(np.int32) - 7
    return (~(s | (e << 4) | ((m >> (e + 3)) & 15)) & 255).astype(np.uint8).tobytes()


def alaw(x):                                       # G.711 A-law of int16 samples
    x = x.astype(np.int32); s = (x >= 0) * 0x80; m = np.minimum(np.where(x >= 0, x, -x - 1), 32767)
    e = np.maximum(np.floor(np.log2(np.maximum(m, 1))).astype(np.int32) - 7, 0)
    v = np.where(e > 0, (e << 4) | ((m >> (e + 3)) & 15), m >> 4)
    return ((s | v) ^ 0x55).astype(np.uint8).tobytes()


def samples(a, rate):                              # float 24 kHz -> int16 at `rate`
    if rate != SR:
        from scipy.signal import resample_poly
        a = resample_poly(a, rate // 8000, SR // 8000)
    return (fit(np.asarray(a)) * 32767).astype("<i2")


def wav_header(rate, n=0xFFFFFFFF - 36):           # unknown length while streaming: the largest value
    return b"RIFF" + struct.pack("<I", n + 36) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16) + b"data" + struct.pack("<I", n)


class SpeechRequest(BaseModel):
    model: str = "bambu"
    input: str
    voice: str = "vi_nu2_bac"
    response_format: str = "mp3"
    speed: float = 1.0
    lang: str | None = None                       # default: the language of the voice
    stream: bool = True
    sample_rate: int = SR                          # wav and pcm: 24000, 16000 or 8000


def key(authorization: str = Header("")):
    k = os.environ.get("BAMBU_API_KEY")
    if k and authorization != f"Bearer {k}": raise HTTPException(401, "wrong or missing API key")


def check(q):
    v = ALIASES.get(q.voice, q.voice)
    if v not in tts.voices: raise HTTPException(400, f"unknown voice {q.voice!r}, see GET /v1/audio/voices")
    lang, pack = tts.voices[v]; q.lang = q.lang or lang
    if pack == "en12" and q.lang != "en": raise HTTPException(400, f"{v} is an English voice: it reads lang 'en' only")
    if q.response_format not in MEDIA: raise HTTPException(400, f"response_format: one of {list(MEDIA)}")
    if not 0.5 <= q.speed <= 2: raise HTTPException(400, "speed: 0.5 to 2")
    if q.sample_rate not in RATES: raise HTTPException(400, f"sample_rate: one of {RATES}")
    if not q.input.strip() or len(q.input) > 20000: raise HTTPException(400, "input: 1 to 20000 characters")
    return v


async def prepare(q, voice):
    """Encode the first sentence and put it in the queue, so that bad input is a 400 and not a broken stream."""
    pieces = split_sentences(q.input, q.lang); t = time.monotonic()
    while pieces:
        try: enc = await asyncio.to_thread(encode_text, pieces[0], q.lang)
        except Exception as e: raise HTTPException(400, f"cannot read this text: {e}")
        if enc[0]: return pieces, enc, tts.submit(enc[0], voice, q.speed, t + .3)
        pieces.pop(0)
    raise HTTPException(400, "nothing readable in input")


async def results(q, voice, first):
    """One Result per sentence; the next sentence is already in the queue while this one is being sent."""
    pieces, enc, job = first; at, end = 0.0, None
    for k, piece in enumerate(pieces):
        if job is None: continue
        out = await asyncio.wrap_future(job); cur = enc; res = result(piece, cur, out, at)
        d = len(res.audio) / SR; end = (end or time.monotonic()) + d; at += d; job = None
        for j in range(k + 1, len(pieces)):
            enc = await asyncio.to_thread(encode_text, pieces[j], q.lang)
            if enc[0]: job = tts.submit(enc[0], voice, q.speed, end - .2)
            else: continue
            break
        yield res


async def encoded(chunks, fmt):
    """s16le 24 kHz chunks through ffmpeg"""
    P = asyncio.subprocess.PIPE
    p = await asyncio.create_subprocess_exec("ffmpeg", "-loglevel", "error", "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0", *FFMPEG[fmt],
                                             "-flush_packets", "1", "pipe:1", stdin=P, stdout=P)

    async def feed():
        try:
            async for c in chunks: p.stdin.write(c); await p.stdin.drain()
        finally: p.stdin.close()
    f = asyncio.create_task(feed())
    try:
        while b := await p.stdout.read(16384): yield b
        await f
    finally:
        f.cancel()
        if p.returncode is None:
            try: p.kill()
            except ProcessLookupError: pass
        await p.wait()


@app.post("/v1/audio/speech", dependencies=[Depends(key)])
async def speech(q: SpeechRequest):
    v = check(q); fmt = q.response_format; first = await prepare(q, v)
    rate = 8000 if fmt in ("ulaw", "alaw") else q.sample_rate if fmt in ("wav", "pcm") else SR

    async def raw():
        async for r in results(q, v, first):
            x = samples(r.audio, rate); yield ulaw(x) if fmt == "ulaw" else alaw(x) if fmt == "alaw" else x.tobytes()

    async def body():
        if fmt == "wav": yield wav_header(rate)
        async for b in (encoded(raw(), fmt) if fmt in FFMPEG else raw()): yield b
    head = {"X-Accel-Buffering": "no", "X-Sample-Rate": str(rate)}
    if q.stream: return StreamingResponse(body(), media_type=MEDIA[fmt], headers=head)
    data = b"".join([b async for b in body()])
    if fmt == "wav": data = wav_header(rate, len(data) - 44) + data[44:]
    from fastapi.responses import Response
    return Response(data, media_type=MEDIA[fmt], headers=head)


@app.post("/v1/audio/timestamps", dependencies=[Depends(key)])
async def timestamps(q: SpeechRequest):
    v = check(q); first = await prepare(q, v)

    async def lines():
        async for r in results(q, v, first):
            x = samples(r.audio, q.sample_rate).tobytes()
            yield json.dumps(dict(text=r.text, start=r.offset, audio=base64.b64encode(wav_header(q.sample_rate, len(x)) + x).decode(),
                                  words=[dict(word=w.text, start=round(r.offset + w.start, 3), end=round(r.offset + w.end, 3)) for w in r.words]), ensure_ascii=False) + "\n"
    return StreamingResponse(lines(), media_type="application/x-ndjson")


@app.get("/v1/audio/voices")
def voices(): return {"voices": [v for v in json.load(open(ROOT / "voices" / "voices.json", encoding="utf8")) if v["id"] in tts.voices], "openai_names": ALIASES}


@app.get("/v1/models")
def models(): return {"object": "list", "data": [{"id": m, "object": "model", "owned_by": "bambu"} for m in MODELS]}


@app.get("/health")
def health(): return {"status": "ok", "reading": len(tts.jobs)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=8880)
    ap.add_argument("--max-batch", type=int, default=8); ap.add_argument("--fast", action="store_true", help="torch.compile: several minutes to start, more callers")
    a = ap.parse_args(); os.chdir(ROOT)
    ck = "weights/bambu-breeze-v1-fp16.safetensors"
    encode_text("Xin chào.", "vi")                 # load the text front end
    tts = Engine(ck if Path(ck).exists() else "weights/bambu.pth", a.fast, a.max_batch)
    import uvicorn
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
