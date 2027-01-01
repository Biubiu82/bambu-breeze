<p align="center"><img src="assets/bambu-icon.png" width="112" alt="Bambu logo"></p>

<h1 align="center">Bambu Breeze</h1>

**Bambu Breeze** is an open-weight Vietnamese text-to-speech model with 82 million parameters, fine-tuned from [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M). It reads Vietnamese with full tones, handles numbers, dates, units and formulas, and can read English words and sentences inside Vietnamese text. It runs faster than real time on a CPU.

- 🚀 **Demo:** [Bambu demo](https://huggingface.co/spaces/Achilles822/bambu-demo)
- 📓 **Colab:** [Open the notebook](https://colab.research.google.com/github/Biubiu82/bambu-breeze/blob/main/bambu_breeze.ipynb)
- 🤗 **Model and weights:** [Achilles822/bambu-breeze](https://huggingface.co/Achilles822/bambu-breeze)
- 🎧 **Listen:** [voices](https://huggingface.co/Achilles822/bambu-breeze/blob/main/VOICES.md), [other languages](https://huggingface.co/Achilles822/bambu-breeze/blob/main/SAMPLES.md)

<p align="center"><a href="https://huggingface.co/Achilles822/bambu-breeze/resolve/main/assets/bambu-breeze-film.mp4"><img src="assets/film.jpg" width="720" alt="Watch the Bambu Breeze film, one minute"></a></p>

### What makes it Breeze

- **Small.** 82M parameters. Runs on a laptop CPU, faster than real time.
- **Vietnamese first.** Full tones, with voices from the North, Central Vietnam and the South.
- **Reads what you write.** Numbers, dates, prices, units and formulas, as people say them.
- **Nine languages.** Vietnamese, English, Chinese, Japanese, Spanish, French, Italian, Portuguese and Hindi.
- **Mixes languages.** English words inside a Vietnamese sentence, no switching.
- **Serves many.** 128 real-time streams on one RTX 3060.
- **Open.** Apache-2.0, with an OpenAI-compatible server included.

Good for assistants, news, reading apps and phone lines. For English with emotion, see [Bambu Gale](https://huggingface.co/Achilles822/bambu-gale).

### Download

| You have | Files | Size |
| -------- | ----- | ---- |
| **an NVIDIA GPU** | [`bambu-breeze-v1-fp16.safetensors`](https://huggingface.co/Achilles822/bambu-breeze/resolve/main/weights/bambu-breeze-v1-fp16.safetensors?download=true)<br>[`bambu-breeze-vi.safetensors`](https://huggingface.co/Achilles822/bambu-breeze/resolve/main/weights/bambu-breeze-vi.safetensors?download=true)<br>[`bambu-breeze-en.safetensors`](https://huggingface.co/Achilles822/bambu-breeze/resolve/main/weights/bambu-breeze-en.safetensors?download=true) | 629.9 MB |
| **only a CPU** | [`bambu_bert.onnx`](https://huggingface.co/Achilles822/bambu-breeze/resolve/main/onnx/bambu_bert.onnx?download=true)<br>[`bambu_synth.onnx`](https://huggingface.co/Achilles822/bambu-breeze/resolve/main/onnx/bambu_synth.onnx?download=true)<br>[`bambu_synth_vi.onnx`](https://huggingface.co/Achilles822/bambu-breeze/resolve/main/onnx/bambu_synth_vi.onnx?download=true)<br>[`bambu_synth_en.onnx`](https://huggingface.co/Achilles822/bambu-breeze/resolve/main/onnx/bambu_synth_en.onnx?download=true) | 628.8 MB |

Both have all 25 voices. To fine-tune, start from [`bambu.pth`](https://huggingface.co/Achilles822/bambu-breeze/resolve/main/weights/bambu.pth?download=true) (762.5 MB).

### Usage

Get the code and the weights, install the dependencies, then call `BambuServer` from `code/`. Output is 24 kHz mono.

```sh
git clone https://github.com/Biubiu82/bambu-breeze && cd bambu-breeze
hf download Achilles822/bambu-breeze weights/bambu-breeze-v1-fp16.safetensors weights/bambu-breeze-vi.safetensors weights/bambu-breeze-en.safetensors --local-dir .   # GPU, all 25 voices
hf download Achilles822/bambu-breeze --include "onnx/bambu_bert.onnx" --include "onnx/bambu_synth*.onnx" --local-dir .   # CPU, all 25 voices
```

```py
# pip install torch munch pyyaml "transformers<5" einops einops-exts safetensors librosa soundfile scipy matplotlib pandas sea-g2p jieba
# Chinese and Japanese also need: pip install cn2an pypinyin pypinyin-dict pyopenjtalk-plus
import sys; sys.path.insert(0, "code")
from bambu_server import BambuServer
import soundfile as sf

tts = BambuServer("weights/bambu-breeze-v1-fp16.safetensors", "config.yml", "voices")
wavs = tts.speak(
    ["Xin chào, hôm nay trời đẹp quá.", "Giá vàng tăng 1,5% trong phiên sáng nay."],
    ["vi_nu2_bac", "vi_nam1_bac"],
)
for i, w in enumerate(wavs):
    sf.write(f"out_{i}.wav", w, 24000)
```

The language follows the voice: a `vi_` voice reads Vietnamese, with any English words in it, and an `en_` voice reads English. For another language with a `vi_` voice, add `lang=`: `"en"`, `"zh"`, `"ja"`, or through espeak-ng (`pip install phonemizer`, `apt install espeak-ng`) `"es"`, `"fr"`, `"it"`, `"pt"`, `"hi"`.

Text first goes through a Vietnamese normalizer (numbers, dates, units, currencies, abbreviations, chemistry and math formulas), then through [sea-g2p](https://pypi.org/project/sea-g2p/) to IPA with tone tokens. `speak` takes a list of sentences and reads them in one GPU pass. Each voice uses its own fixed style vector. For longer text, `split_sentences` in `code/text_tools.py` returns the pieces to pass to it, and keeps very short sentences together with the next one.

On a CPU, without PyTorch:

```py
# pip install onnxruntime numpy soundfile sea-g2p jieba num2words
import sys; sys.path[:0] = ["code", "code/src"]
from bambu_onnx import Bambu
import soundfile as sf

tts = Bambu("onnx", threads=4)
sf.write("out.wav", tts.speak("Xin chào, hôm nay trời đẹp quá.", "vi_nu2_bac"), 24000)
```

### OpenAI-compatible server

Apps that already use OpenAI's voices only need a new `base_url`. Sound is sent sentence by sentence, and callers share the GPU.

```sh
pip install fastapi uvicorn            # and ffmpeg for mp3, opus, aac, flac
python code/openai_server.py           # add --fast to serve more callers (about 3 minutes to start)
```

```py
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8880/v1", api_key="not-needed")
with client.audio.speech.with_streaming_response.create(
        model="bambu", voice="vi_nu2_bac", input="Xin chào, mình là Bambu.", response_format="mp3") as r:
    r.stream_to_file("out.mp3")
```

One RTX 3060 serves up to 80 callers at once with `--fast`, and the first sound comes in about a quarter of a second.

- Formats: `mp3`, `opus`, `aac`, `flac`, `wav`, `pcm`, and `ulaw` / `alaw` (G.711, 8 kHz) for telephone lines.
- `POST /v1/audio/timestamps` also returns the predicted time of every word.
- Set `BAMBU_API_KEY` to require a key.
- `code/llm_voice.py` is an example that speaks the answer of Claude or ChatGPT while it is being written.

### Quality

Word error rate on [FLEURS](https://huggingface.co/datasets/google/fleurs), 347 sentences per language. Lower is better.

| | Bambu Breeze | Human recordings |
| - | ------------ | ---------------- |
| Vietnamese | **1.5%** | 2.7% |
| English | **1.3%** | 2.2% |

### Speed

| | RTX 3060 | CPU, 4 threads |
| - | -------- | -------------- |
| A 20-word sentence | 0.13 s | 2.7 s |
| Many listeners at once | 128 real-time streams | |

How it was measured, and every number: [BENCHMARKS.md](BENCHMARKS.md).

### Limitations

- A sentence of one to three words on its own, such as "Chiều rồi.", can sound distorted. Read together with the next sentence it is fine.
- Long nested formulas are read too fast, with no pauses at brackets.
- Rare reduplicatives and some Central Highlands place names may be mispronounced.
- With the Vietnamese voices, English and the other languages are intelligible but carry a Vietnamese accent. For English, use the `en_` voices.

### Acknowledgements

- 🛠️ [@hexgrad](https://huggingface.co/hexgrad) for [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M), the base model.
- 🏗️ [@yl4579](https://github.com/yl4579) for StyleTTS 2 (MIT, `code/may_kokoro/st2`).
- 🔤 sea-g2p for Vietnamese grapheme-to-phoneme.
- 👂 QUAN-Transcribe for ASR evaluation.

Licensed under Apache-2.0, the same as Kokoro-82M.

<p align="center"><img src="assets/mascot-beret.png" width="280" alt="Bambu mascot, a yellow bird in a red beret"></p>
