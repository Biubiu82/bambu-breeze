# Benchmarks

## Quality

Word error rate on [FLEURS](https://huggingface.co/datasets/google/fleurs), 347 sentences per language, counted when two speech recognizers both mark the word wrong. Lower is better.

| | Bambu Breeze | Human recordings, same sentences |
| - | ------------ | -------------------------------- |
| New Vietnamese voices | **1.48%** | 2.73% |
| First ten voices | **1.40%** | 2.73% |
| English voices | **1.29%** | 2.16% |

FLEURS is read by volunteers in rooms with noise, while Bambu's audio is clean. So this says Bambu is easy to understand, not that it reads better than people.

### First evaluation, v1.0

[FLEURS](https://huggingface.co/datasets/google/fleurs) Vietnamese test set: 347 sentences, 10,896 words. Bambu reads every sentence twice (2 seeds, voices rotating over all 10). The real FLEURS recordings of the same sentences are scored the same way. Text is normalized before scoring (numbers to words, punctuation removed). Two ASR models transcribe the audio; the consensus row counts a word as wrong only when both models mark it wrong.

| WER (lower is better) | Human recordings | Bambu | Difference (95% CI) |
| --------------------- | ---------------- | ----- | ------------------- |
| Zipformer-30M-RNNT | 6.54% | 4.30% | −2.24 (−2.71 to −1.79) |
| Qwen3-ASR-1.7B | 5.27% | 2.82% | −2.45 (−2.99 to −1.92) |
| **Consensus (both ASRs)** | **2.73%** | **1.47%** | **−1.27 (−1.57 to −0.97)** |

FLEURS recordings are read by volunteers and carry room noise, while Bambu's audio is clean, so a lower WER means ASR models understand Bambu at least as well as real speech; it does not mean Bambu reads better than people. Most remaining Bambu errors are foreign names and codes such as "802.11n".

## Speed

| | GPU version | CPU version |
| - | ----------- | ----------- |
| Measured on | one RTX 3060 | 4 threads of an AMD EPYC 7662 |
| Time for a 20-word sentence | about 0.13 s | 2.7 s |
| Faster than real time | about 40 to 50× | 2.3× |
| Memory | 1.24 GB VRAM, all voices | 737 MB RAM |
| Loading | 8.8 s, all voices | 1.04 s |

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

## Many listeners

**Many listeners at once:** one RTX 3060 keeps up with **128 real-time streams**, using 4.62 GB VRAM (v1.1, PyTorch 2.8; another RTX 3060, running at 1.3 GHz, stayed below 96). `speak` puts up to 48 sentences in one GPU pass, and every sentence comes out as if it were read alone: in a mix of 48 short and long sentences, 47 have exactly the same length as when read one by one, and the number of pauses is the same.

For this speed, call `tts.warm_up()` once before serving. It compiles the model with `torch.compile`, takes 2 to 3 minutes and needs a C compiler (`apt install build-essential`). Without it, one RTX 3060 keeps up with 48 to 64 streams.

## Server

| One RTX 3060, over HTTP | Callers at once | First sound, median | First sound, 95% of requests |
| ----------------------- | --------------- | ------------------- | ---------------------------- |
| default | 24 | 0.28 s | 0.43 s |
| `--fast` | 80 | 0.23 s | 0.46 s |

These are callers over HTTP, each waiting for its first sound. The 128 streams under Many listeners are a different count: sound made in real time on the GPU, without HTTP.

[Back to the model card](https://huggingface.co/Achilles822/bambu-breeze)
