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

Good for assistants, news, reading apps and phone lines.

### Which one do I need?

| I want | Use | Voices | Size |
| ------ | --- | ------ | ---- |
| just to try it | the [demo](https://huggingface.co/spaces/Achilles822/bambu-demo), nothing to install | 25 | |
| all the voices, on an NVIDIA GPU | **GPU version** | 25 | 629.9 MB |
| to run without a GPU | **CPU version** | 10 | 325.2 MB |
| to fine-tune | **full checkpoint** | 10 | 762.5 MB |
| English with emotion | [Bambu Gale](https://huggingface.co/Achilles822/bambu-gale), hosted by Bambu Labs | 25 | |

The CPU version and the full checkpoint have the first ten voices. An Nhiên, Nhật Minh and Hoàng Long have been retrained since: same name, same id, and the GPU version uses the new reading.

### Download

| Version | Files | Size |
| ------- | ----- | ---- |
| **GPU** | [`weights/bambu-breeze-v1-fp16.safetensors`](https://huggingface.co/Achilles822/bambu-breeze/resolve/main/weights/bambu-breeze-v1-fp16.safetensors?download=true)<br>[`weights/bambu-breeze-vi.safetensors`](https://huggingface.co/Achilles822/bambu-breeze/resolve/main/weights/bambu-breeze-vi.safetensors?download=true)<br>[`weights/bambu-breeze-en.safetensors`](https://huggingface.co/Achilles822/bambu-breeze/resolve/main/weights/bambu-breeze-en.safetensors?download=true) | 163.6 MB, the first voices<br>270.1 MB, 12 Vietnamese voices: 9 new, 3 retrained<br>196.2 MB, 6 English voices |
| **CPU** | [`onnx/bambu_bert.onnx`](https://huggingface.co/Achilles822/bambu-breeze/resolve/main/onnx/bambu_bert.onnx?download=true)<br>[`onnx/bambu_synth.onnx`](https://huggingface.co/Achilles822/bambu-breeze/resolve/main/onnx/bambu_synth.onnx?download=true) | 23.1 MB<br>302.1 MB |
| **Full checkpoint** | [`weights/bambu.pth`](https://huggingface.co/Achilles822/bambu-breeze/resolve/main/weights/bambu.pth?download=true) | 762.5 MB |

On a GPU, the first file is always needed; the other two add their voices.

### Usage

Get the code and the weights, install the dependencies, then call `BambuServer` from `code/`. Output is 24 kHz mono.

```sh
git clone https://github.com/Biubiu82/bambu-breeze && cd bambu-breeze
hf download Achilles822/bambu-breeze weights/bambu-breeze-v1-fp16.safetensors weights/bambu-breeze-vi.safetensors weights/bambu-breeze-en.safetensors --local-dir .   # GPU, all 25 voices
hf download Achilles822/bambu-breeze onnx/bambu_bert.onnx onnx/bambu_synth.onnx --local-dir .   # CPU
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
# Chinese and Japanese also need: pip install cn2an pypinyin pypinyin-dict pyopenjtalk-plus
import sys; sys.path[:0] = ["code", "code/src"]
import numpy as np, soundfile as sf
from bambu_onnx import Bambu
from may_kokoro.tokens import encode_ids

tts = Bambu("onnx", threads=4)
wav = tts(encode_ids("Xin chào, hôm nay trời đẹp quá.", "vi"), np.load("voices/vi_nu2_bac.npy"))
sf.write("out.wav", wav, 24000)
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

| One RTX 3060, over HTTP | Callers at once | First sound, median | First sound, 95% of requests |
| ----------------------- | --------------- | ------------------- | ---------------------------- |
| default | 24 | 0.28 s | 0.43 s |
| `--fast` | 80 | 0.23 s | 0.46 s |

These are callers over HTTP, each waiting for its first sound. The 128 streams under [Speed](#speed) are a different count: sound made in real time on the GPU, without HTTP.

- Formats: `mp3`, `opus`, `aac`, `flac`, `wav`, `pcm`, and `ulaw` / `alaw` (G.711, 8 kHz) for telephone lines.
- `POST /v1/audio/timestamps` also returns the predicted time of every word.
- Set `BAMBU_API_KEY` to require a key.
- `code/llm_voice.py` is an example that speaks the answer of Claude or ChatGPT while it is being written.

### Quality

Word error rate on [FLEURS](https://huggingface.co/datasets/google/fleurs), 347 sentences per language, counted when two speech recognizers both mark the word wrong. Lower is better.

| | Bambu Breeze | Human recordings, same sentences |
| - | ------------ | -------------------------------- |
| New Vietnamese voices | **1.48%** | 2.73% |
| First ten voices | **1.40%** | 2.73% |
| English voices | **1.29%** | 2.16% |

FLEURS is read by volunteers in rooms with noise, while Bambu's audio is clean. So this says Bambu is easy to understand, not that it reads better than people.

<details><summary>First evaluation, v1.0, with both recognizers</summary>

[FLEURS](https://huggingface.co/datasets/google/fleurs) Vietnamese test set: 347 sentences, 10,896 words. Bambu reads every sentence twice (2 seeds, voices rotating over all 10). The real FLEURS recordings of the same sentences are scored the same way. Text is normalized before scoring (numbers to words, punctuation removed). Two ASR models transcribe the audio; the consensus row counts a word as wrong only when both models mark it wrong.

| WER (lower is better) | Human recordings | Bambu | Difference (95% CI) |
| --------------------- | ---------------- | ----- | ------------------- |
| Zipformer-30M-RNNT | 6.54% | 4.30% | −2.24 (−2.71 to −1.79) |
| Qwen3-ASR-1.7B | 5.27% | 2.82% | −2.45 (−2.99 to −1.92) |
| **Consensus (both ASRs)** | **2.73%** | **1.47%** | **−1.27 (−1.57 to −0.97)** |

FLEURS recordings are read by volunteers and carry room noise, while Bambu's audio is clean, so a lower WER means ASR models understand Bambu at least as well as real speech; it does not mean Bambu reads better than people. Most remaining Bambu errors are foreign names and codes such as "802.11n".

</details>

### Speed

| | GPU version | CPU version |
| - | ----------- | ----------- |
| Measured on | one RTX 3060 | 4 threads of an AMD EPYC 7662 |
| Time for a 20-word sentence | about 0.13 s | 2.7 s |
| Faster than real time | about 40 to 50× | 2.3× |
| Memory | 1.24 GB VRAM, all voices | 737 MB RAM |
| Loading | 8.8 s, all voices | 1.04 s |

**Many listeners at once:** one RTX 3060 keeps up with **128 real-time streams**, using 4.62 GB VRAM (v1.1, PyTorch 2.8; another RTX 3060, running at 1.3 GHz, stayed below 96). `speak` puts up to 48 sentences in one GPU pass, and every sentence comes out as if it were read alone: in a mix of 48 short and long sentences, 47 have exactly the same length as when read one by one, and the number of pauses is the same.

For this speed, call `tts.warm_up()` once before serving. It compiles the model with `torch.compile`, takes 2 to 3 minutes and needs a C compiler (`apt install build-essential`). Without it, one RTX 3060 keeps up with 48 to 64 streams.

<details><summary>All measurements</summary>

| First ten voices | Full checkpoint | GPU | CPU |
| - | ----- | ---------- | ---------- |
| Runs on | NVIDIA GPU | NVIDIA GPU | CPU |
| Weights stored as | 32-bit | 16-bit | 32-bit |
| Parameters used to speak | 81.76M | 81.76M | 81.76M |
| Download | 762.5 MB | 163.6 MB | 325.2 MB |
| Time for a 20-word sentence | 105.8 ms | 103.0 ms | 2677 ms |
| Speed vs real time | 51.8× | 54.6× | 2.3× |
| Peak memory | 752 MB VRAM | 750 MB VRAM | 737 MB RAM |
| Load time | 6.5 s | 5.8 s | 1.04 s |
| WER on FLEURS (both ASRs) | 1.45% | 1.49% | 1.46% |

Measured on one RTX 3060 and, for the CPU, 4 threads of an AMD EPYC 7662, one sentence at a time, median of 30 (GPU) or 10 (CPU) runs. WER here is one reading of the 347 sentences per version, same voices.

| CPU threads | 1 | 2 | 4 | 8 |
| ----------------------- | - | - | - | - |
| Time for a 20-word sentence | 5152 ms | 2973 ms | 2677 ms | 3664 ms |
| Speed vs real time | 1.2× | 2.1× | 2.3× | 1.7× |

**All voices, on one machine** (another RTX 3060, 16-bit weights):

| | First ten voices | New Vietnamese | New English |
| - | --------- | --------------- | ------------ |
| Time for a 20-word sentence | 126.6 ms | 126.3 ms | 145.4 ms |
| Speed vs real time | 41.4× | 42.6× | 52.6× |
| Peak memory | 630 MB VRAM | 721 MB VRAM | 760 MB VRAM |
| WER on FLEURS (both ASRs) | 1.40% | 1.48% | 1.29% |
| Human recordings, same sentences | 2.73% | 2.73% | 2.16% |

WER is one reading of 347 sentences per column, in Vietnamese or English.

</details>

### Limitations

- A sentence of one to three words on its own, such as "Chiều rồi.", can sound distorted. Read together with the next sentence it is fine.
- Long nested formulas are read too fast, with no pauses at brackets.
- Rare reduplicatives and some Central Highlands place names may be mispronounced.
- With the Vietnamese voices, English and the other languages are intelligible but carry a Vietnamese accent. For English, use the `en_` voices.
- The English voices keep an even tone. For more expression, see [Bambu Gale](https://huggingface.co/Achilles822/bambu-gale).

### Acknowledgements

- 🛠️ [@hexgrad](https://huggingface.co/hexgrad) for [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M), the base model.
- 🏗️ [@yl4579](https://github.com/yl4579) for StyleTTS 2 (MIT, `code/may_kokoro/st2`).
- 🔤 sea-g2p for Vietnamese grapheme-to-phoneme.
- 👂 QUAN-Transcribe for ASR evaluation.

Licensed under Apache-2.0, the same as Kokoro-82M.

<p align="center"><img src="assets/mascot-beret.png" width="280" alt="Bambu mascot, a yellow bird in a red beret"></p>
