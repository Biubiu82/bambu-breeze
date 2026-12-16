<p align="center"><img src="assets/bambu-icon.png" width="112" alt="Bambu logo"></p>

<h1 align="center">Bambu</h1>

**Bambu** is an open-weight Vietnamese text-to-speech model with 82 million parameters, fine-tuned from [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M). It reads Vietnamese with full tones, handles numbers, dates, units and formulas, and can read English words and sentences inside Vietnamese text. It runs faster than real time on a CPU.

- 🚀 **Demo:** [Bambu demo](https://huggingface.co/spaces/Achilles822/bambu-demo)
- 🤗 **Model and weights:** [Achilles822/bambu](https://huggingface.co/Achilles822/bambu)
- 🎧 **Listen:** [voices](https://huggingface.co/Achilles822/bambu/blob/main/VOICES.md), [other languages](https://huggingface.co/Achilles822/bambu/blob/main/SAMPLES.md)

### Usage

Get the code and the weights, install the dependencies, then call `BambuServer` from `code/`. Output is 24 kHz mono.

```sh
git clone https://github.com/Biubiu82/bambu && cd bambu
hf download Achilles822/bambu --local-dir . --include "weights/*" "onnx/*" "*.t7"
```

```py
# pip install torch munch pyyaml "transformers<5" einops einops-exts librosa soundfile scipy matplotlib pandas sea-g2p jieba
import sys; sys.path.insert(0, "code")
from bambu_server import BambuServer
import soundfile as sf

tts = BambuServer("weights/bambu.pth", "config.yml", "voices")  # torch.compile on first use (~2.5 min); GPUs older than Turing run without it
wavs = tts.speak(
    ["Xin chào, hôm nay trời đẹp quá.", "Giá vàng tăng 1,5% trong phiên sáng nay."],
    ["vi_nu2_bac", "vi_nam1_bac"],
)
for i, w in enumerate(wavs):
    sf.write(f"out_{i}.wav", w, 24000)
```

Text first goes through a Vietnamese normalizer (numbers, dates, units, currencies, abbreviations, chemistry and math formulas), then through [sea-g2p](https://pypi.org/project/sea-g2p/) to IPA with tone tokens. `speak` reads one sentence at a time, and each voice uses its own fixed style vector. Split long text into sentences before calling it.

Other languages: `lang="en"`, `"zh"`, `"ja"`, and through espeak-ng (`pip install phonemizer`, `apt install espeak-ng`) `"es"`, `"fr"`, `"it"`, `"pt"`, `"hi"`.

CPU without PyTorch: `code/bambu_onnx.py`, class `Bambu("onnx")`, takes token ids and a voice vector from `voices/`.

### Voices

| Name | Speaker | Voice id |
| ---- | ------- | -------- |
| **An Nhiên** | Female, Northern (Nữ, miền Bắc) | `vi_nu2_bac` |
| **Nhật Minh** | Male, Northern (Nam, miền Bắc) | `vi_nam1_bac` |
| **Hoàng Long** | Male, Northern (Nam, miền Bắc) | `vi_nam10_bac` |
| **Bảo Ngọc** | Female, Northern (Nữ, miền Bắc) | `vi_nu1_bac` |
| **Khánh Linh** | Female, Northern (Nữ, miền Bắc) | `vi_nu4_bac` |
| **Tường Vy** | Female, Southern (Nữ, miền Nam) | `vi_nu6_nam` |
| **Gia Huy** | Male, Northern (Nam, miền Bắc) | `vi_nam2_bac` |
| **Thanh Phong** | Male, Northern (Nam, miền Bắc) | `vi_nam4_bac` |
| **Anh Khoa** | Male, Southern (Nam, miền Nam) | `vi_nam7_nam` |
| **Tuấn Kiệt** | Male, Southern (Nam, miền Nam) | `vi_nam8_nam` |

### Evaluation

[FLEURS](https://huggingface.co/datasets/google/fleurs) Vietnamese test set: 347 sentences, 10,896 words. Bambu reads every sentence twice (2 seeds, voices rotating over all 10). The real FLEURS recordings of the same sentences are scored the same way. Text is normalized before scoring (numbers to words, punctuation removed). Two ASR models transcribe the audio; the consensus row counts a word as wrong only when both models mark it wrong.

| WER (lower is better) | Human recordings | Bambu | Difference (95% CI) |
| --------------------- | ---------------- | ----- | ------------------- |
| Zipformer-30M-RNNT | 6.54% | 4.30% | −2.24 (−2.71 to −1.79) |
| Qwen3-ASR-1.7B | 5.27% | 2.82% | −2.45 (−2.99 to −1.92) |
| **Consensus (both ASRs)** | **2.73%** | **1.47%** | **−1.27 (−1.57 to −0.97)** |

FLEURS recordings are read by volunteers and carry room noise, while Bambu's audio is clean, so a lower WER means ASR models understand Bambu at least as well as real speech; it does not mean Bambu reads better than people. Most remaining Bambu errors are foreign names and codes such as "802.11n".

### Speed

Bambu runs faster than real time even on a CPU.

| Hardware | Speed |
| -------- | ----- |
| RTX 3060 | A 15-word sentence in about 0.1 s |
| RTX 3060, batched (`bucket` > 1) | 144 real-time streams at once, 5 GB VRAM; shorter sentences in a batch can get extra pauses, so batching is off by default |
| CPU, 2–4 threads | 2–3× faster than real time |

### Limitations

- Long nested formulas are read too fast, with no pauses at brackets.
- Rare reduplicatives and some Central Highlands place names may be mispronounced.
- English and the other languages are intelligible but carry a Vietnamese accent.

### Acknowledgements

- 🛠️ [@hexgrad](https://huggingface.co/hexgrad) for Kokoro-82M, the base model.
- 🏗️ [@yl4579](https://github.com/yl4579) for StyleTTS 2 (MIT, `code/may_kokoro/st2`).
- 🔤 sea-g2p for Vietnamese grapheme-to-phoneme.
- 👂 QUAN-Transcribe for ASR evaluation.

Licensed under Apache-2.0, the same as Kokoro-82M.

<p align="center"><img src="assets/mascot-beret.png" width="280" alt="Bambu mascot, a yellow bird in a red beret"></p>
