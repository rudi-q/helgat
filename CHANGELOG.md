# Changelog

## Unreleased (0.4.0.dev0)

- **Sequential prosodic phrase-boundary detector (`phrasing.py`, prosody only by default).** Replaces the 3-cue additive boundary rule with a two-stage prosodic boundary detector combining measured silences, CMUdict intrinsic-phoneme-normalised pre-boundary lengthening, post-boundary anacrusis, speaker-normalised pitch reset, edge intensity/creak cues, and multi-scale Continuous Wavelet Transform (CWT) boundary valleys (Suni et al., 2017), trained on 6 Santa Barbara Corpus tuning recordings (`SBC TUNE`) via out-of-fold sequential stacking. Recognised punctuation is an opt-in cue (`transcribe(..., use_punctuation=True)`), since it reflects grammar as well as sound. On the 5 unseen held-out Santa Barbara recordings (`SBC TEST`), boundary κ rises from **0.40 → 0.57** prosody-only (95 % CI 0.48–0.65; precision 73 %) and from **0.66 → 0.70** with `use_punctuation=True`, while keeping pause presence at **κ 0.53** and pause-length class (`< 0.2 s` vs longer) at **κ 0.17**.
- **Final pitch (`contour.py`):** pitch rules decide clear cases (high rise → `?`, fall to the bottom 10 % of the range → `.`); a 15-feature convex L2 logistic-regression classifier trained on `SBC TUNE` (no text features) decides ambiguous endings. Held-out Santa Barbara final-pitch κ is **0.17** across 822 matched phrase ends (vs 0.20 across 501 mostly turn-final pauses under the earlier pause-heavy boundary rule, and 0.14 in 0.3.0).
- **Reproducible training & ablation (`training/`):** added `training/train_models.py`, `training/ablation_cv.py`, `training/sbc_io.py`, and `training/README.md` with fixed seeds and `--write` / `--check` verification to regenerate `phrasing.py` and `contour.py` weights and reproduce the 6-fold recording-disjoint `SBC TUNE` ablation table.
- **Accents:** optional declination correction (`THRESHOLDS['declination']`, off by default; it didn't help in tests).
- **Licence:** GPL-3.0-or-later (`LICENSE`), with `NOTICE.md` on the runtime models: the MMS forced aligner is CC BY-NC 4.0, so helgat may only be used non-commercially.
- **One input path:** every input (WAV, other formats via ffmpeg, NumPy arrays, Praat sounds) is mixed to mono and resampled to 16 kHz the same way; a WAV and a lossless FLAC of the same audio now give identical results.
- **Integer arrays** (e.g. int16 PCM) are scaled from their type's full range instead of being misread.
- **Non-speech:** pure tones and noise raise a clear `ValueError` instead of a made-up transcript (music can still produce one). A `UserWarning` flags low recognition confidence (e.g. non-English speech); the mean word probability is in `Transcript.asr_confidence`.
- **More repeatable:** Whisper's sampling fallback uses a fixed seed. Runs in the same Python session agree, but separate sessions can still recognise a few words differently (for an 86 s phone call, 217–231 words across runs), probably from tiny rounding differences in multi-threaded computation. Benchmark figures on short recordings can therefore shift by a few hundredths between runs.
- **Long audio:** forced alignment runs in pieces of about 30 s, so long recordings work in one call with bounded memory.
- **Clearer errors** for undecodable files and a missing ffmpeg; the command line prints them and exits with code 2.
- A notice is logged before the first model download.
- **Tests** use public-domain LibriVox speech and Praat-manipulated versions of it (`tests/data/CREDITS.md`) instead of text-to-speech clips.
- Upper version bounds for the dependencies; `CITATION.cff`, `CONTRIBUTING.md`, this changelog.
- Documentation: honest status separating held-out Santa Barbara benchmarks from development checks, generic install instructions, corrected licence information.

## 0.3.0

- **Phrase boundaries:** a pause no longer forces a new line on its own; boundaries come from a weighted score of pause, final lengthening, pitch reset and recognised punctuation, tuned on Santa Barbara Corpus recordings (held-out boundary κ 0.57 → 0.66).
- **Final pitch** is measured over the last 0.5 s of voiced speech, from the turning point to the end; thresholds re-tuned.
- New option `transcribe(..., cpu_threads=N)`.

## 0.2.0

- Capitals on the dictionary-stressed syllable (CMU Pronouncing Dictionary).
- Pitch-jump arrows only into the focus-accented word.
- With `start`/`end`, the speaker's median pitch and range are measured on the whole recording.

## 0.1.0

- First version: `speech2gat2.transcribe()` with words from Whisper, MMS forced alignment, Praat measurements and rule-based basic-level GAT 2.
