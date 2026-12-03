# Automatic GAT 2 transcription: method

Technical description of the automatic GAT 2 engine in this package (`src/helgat/speech2gat2/`), written so it can be cited from, defended, and reproduced. Every number below was copied from the code and checked against it on 2026-12-03 (`helgat 0.4.0.dev0`). **If the code changes, update this file in the same commit.**

## Contents

1. [In one paragraph](#1-in-one-paragraph)
2. [What kind of method it is](#2-what-kind-of-method-it-is)
3. [Pipeline overview](#3-pipeline-overview)
4. [Stage by stage](#4-stage-by-stage)
5. [From measurements to GAT 2 symbols](#5-from-measurements-to-gat-2-symbols)
6. [Output format](#6-output-format)
7. [Why it was built this way](#7-why-it-was-built-this-way)
8. [How it was built](#8-how-it-was-built)
9. [Testing so far](#9-testing-so-far)
10. [Known limitations](#10-known-limitations)
11. [Alternatives](#11-alternatives)
12. [Reproducing it](#12-reproducing-it)
13. [References](#13-references)

---

## 1. In one paragraph

The engine is a **hybrid acoustic-phonetic pipeline** that turns a recording into a draft of a **basic-level GAT 2** transcript. Pretrained neural models are used only for the **word layer**: Whisper recognizes the words and Meta's MMS aligner finds when each word starts and ends. Everything **prosodic** is derived from classic signal processing in Praat (pitch, intensity, duration, silences), phoneme-duration normalisation (CMUdict), and multi-scale Continuous Wavelet Transform (CWT) boundary valleys (Suni et al., 2017). Two small supervised models — both trained strictly on 6 tuning recordings of the Santa Barbara Corpus without text or punctuation features (`training/`) — handle the hardest conversational decisions: a **two-stage sequential multilayer perceptron** (`phrasing.py`) estimates intonation-phrase boundaries across inter-word gaps, and a **15-feature multinomial logistic regression** (`contour.py`) classifies phrase endings that pitch rules alone leave ambiguous. Focus accents, pauses and pitch jumps come directly from explicit acoustic rules. Every symbol in the output carries the measurement that produced it and a flag when the decision is uncertain.

**Short label:** *hybrid acoustic-phonetic automatic GAT 2 with CWT-assisted prosodic phrasing.*

## 2. What kind of method it is

| Property | Value |
|---|---|
| Type | Hybrid acoustic-phonetic: explicit measurement rules + two compact classifiers over interpretable prosodic features |
| Learning | Supervised on 6 Santa Barbara Corpus tuning recordings (`SBC005`, `SBC007`, `SBC025`, `SBC028`, `SBC041`, `SBC043`; no GAT 2 training data) for phrase boundaries (`phrasing.py`) and ambiguous phrase-final pitch (`contour.py`, 1,744 phrase ends); unsupervised for accents, pauses and pitch jumps |
| Determinism | Within one Python session the same input gives the same output (Whisper's sampling fallback runs with a fixed seed). Separate sessions can recognise a few words differently, probably from rounding differences in multi-threaded computation; for an 86 s phone call, 217–231 words across runs. Lossy versions of a recording (MP3, OGG) can give slightly different symbols than the WAV, because compression changes the audio |
| Normalization | Prominence: z-scores within the utterance. Pitch: semitones relative to the speaker's median F0. Pitch height: position within the speaker's range in the clip. Pre-boundary lengthening: word duration per expected phoneme duration unit relative to a 9-word local window |
| Thresholds | Boundary threshold (`DEFAULT_THRESHOLD = 0.45`) and opt-in punctuation weight (`w_punct = 2.35`) selected by 6-fold recording-disjoint cross-validation on the 6 Santa Barbara tuning recordings and checked once on 5 held-out recordings (`SBC017`, `SBC020`, `SBC036`, `SBC040`, `SBC052`); other thresholds are explicit phonetic defaults. Accuracy is limited: see §9 |
| Target notation | GAT 2 basic transcript (Selting et al., 2009; Couper-Kuhlen & Barth-Weingarten, 2011), plus the pitch jumps `↑` `↓` from the fine transcript |
| Language | English only |
| Speakers | One speaker per clip; no overlap or speaker diarization |

## 3. Pipeline overview

```
audio (mp3, wav, m4a …)
  → ffmpeg: 16 kHz mono
  → Praat via Parselmouth: F0 track (60–500 Hz), intensity contour
  → Whisper base.en: words                         ┐ word layer
  → MMS forced aligner: word start and end times   ┘ (neural)
  → syllable nuclei from voiced intensity peaks
  → per-syllable features → prominence score
  → phrasing.py: 36 gap features (Praat + CMUdict + CWT valleys) → sequential boundary probabilities
  → rules.py + contour.py → GAT 2 lines: phrases, focus accents, final pitch, pauses, ↑ ↓
```

## 4. Stage by stage

### 4.1 Audio

Every input takes the same path: WAV files are read directly, other formats are decoded by ffmpeg at their native rate, NumPy arrays and Praat sounds are taken as they are (integer arrays scaled from their type's full range); then everything is mixed to mono and resampled to 16 kHz with Praat. So a WAV and a lossless FLAC of the same audio give identical results, and all measurements run at 16 kHz.

### 4.2 Acoustic analysis (Praat via Parselmouth)

- **F0:** Praat's autocorrelation method (`To Pitch (ac)`; Boersma, 1993), time step 10 ms, floor 60 Hz, ceiling 500 Hz, all other settings at Praat defaults.
- **Reference F0:** the median of all voiced frames (Hz). When only a window of a recording is transcribed (`start`/`end`), it is measured on the whole recording. Pitch values are expressed in semitones relative to it: st = 12 · log2(f / f_ref).
- **Intensity:** Praat `To Intensity`, minimum pitch 100 Hz, time step 5 ms. Values below (maximum − 50 dB) are raised to that floor, so digital silence doesn't produce extreme values.

### 4.3 Words

- faster-whisper (a CTranslate2 implementation of Whisper; Radford et al., 2023), model `base.en`, int8 on CPU, word timestamps on, language English. When greedy decoding fails, Whisper retries with random sampling; the random seed is fixed (0), so runs in one session agree (see Determinism above for runs in separate sessions).
- **Non-speech:** a recognised segment is dropped when Whisper's no-speech probability is above 0.6 and its mean word probability below 0.3. Pure tones and noise otherwise come out as a word or two ("you", "heh heh"); with nothing left, `transcribe` raises a `ValueError` (music can still produce a transcript).
- **Confidence:** the mean word probability is reported as `asr_confidence`; below 0.6 a warning says the audio may not be clear English speech (real read English in the tests: 0.87–0.95; a German LibriVox reader: 0.50). Whisper `base.en` can't detect the language itself, so this is the only language check.

### 4.4 Word timing: forced alignment

Whisper's own word timestamps were too coarse (see [§8](#8-how-it-was-built)), so the words are re-timed:

- **Aligner:** torchaudio `MMS_FA`, a wav2vec 2.0-based CTC aligner from Meta's MMS project (Pratap et al., 2024). Its memory grows quickly with the length of the audio, so audio longer than 45 s is aligned in pieces of at most about 30 s, each cut in the middle of the widest gap between recognised words in its second half (a 6-minute talk: about 2 minutes and 3.3 GB on a laptop CPU). Text is romanized first: lower case, `ß` → `ss`, accents stripped, only a–z and the apostrophe kept. Words with nothing left keep Whisper's times.
- **Word edges.** CTC aligners mark short "spikes", not the full extent of a word, so:
  1. Gaps under 0.25 s between neighbouring words are closed: the earlier word ends where the next one starts.
  2. Longer gaps are treated as real pauses: the earlier word is extended only to its last frame louder than (maximum − 25 dB).
  3. The first word starts no later than the first loud frame; the last word ends at the last loud frame (at most 0.6 s after the aligner's end).
  4. If a word still contains a silence ≥ 0.15 s (silence defined in [§4.6](#46-silences)), it is cut at the longest one. If the silence is in the word's tail, the word ends where the silence starts and the next word starts where it ends. If it's at the head, the word starts after the silence and the previous word ends before it.

### 4.5 Syllable nuclei and boundaries

After de Jong & Wempe (2009), within each aligned word:

- Candidates are intensity peaks louder than the **word's median intensity**.
- A candidate counts only if it is **voiced** (Praat has an F0 value at that time).
- Two neighbouring candidates are separate syllables only if the intensity between them dips at least **2 dB** below the quieter of the two. Otherwise they merge and the louder peak is kept.
- Every word gets at least one syllable. If no candidate survives, its loudest point is used.
- Syllable boundaries are the intensity minima between neighbouring nuclei; the outer boundaries are the word edges.

### 4.6 Silences

A frame is silent when its intensity is below max(5th percentile + 6 dB, 90th percentile − 25 dB) of the clip. A run of silent frames counts as a **pause** if it lasts at least **0.13 s**; shorter silences are treated as stop closures. In controlled tests (silences inserted between words), pauses shorter than about 0.2 s are seldom detected, because surrounding coarticulation fills the dip at this threshold. Each pause is assigned to the word boundary it falls in: between the last syllable nucleus of one word and the first nucleus of the next.

### 4.7 Per-syllable features and prominence

- **F0 max:** the highest voiced F0 in the syllable, in semitones relative to the speaker's median (from the raw Praat track).
- **Intensity:** the mean intensity over the syllable (dB).
- **Duration:** the syllable's length (s).
- Each feature is z-scored across **all syllables in the clip**. A missing F0 gets z = 0, i.e. it counts as average.
- **Prominence = 0.4 · z(F0 max) + 0.4 · z(intensity) + 0.2 · z(duration).**
- **Word prominence** = the highest syllable prominence in the word.

### 4.8 F0 cleaning for the GAT 2 rules

The GAT 2 rules and `phrasing.py` use a cleaned copy of the F0 track ([§4.7](#47-per-syllable-features-and-prominence) uses the raw one):

1. **Spikes and octave errors:** frames more than 4 st away from the median of the surrounding 7 frames are dropped. Only voiced frames count towards that median.
2. **Creak and tracking errors at the edges of voicing:** within each voiced stretch, one-frame jumps of more than 3 st count as breaks. A fragment of at most 70 ms between such a break and the start or end of the stretch is dropped. Real pitch moves continuously; a short fragment after an abrupt break is not a pitch movement.
3. **Speaker range:** the 5th to 95th percentile of the cleaned F0 (widened to at least 2 st). When only a window is transcribed, the range comes from the whole recording, so "high" and "low" mean the same in every window. The **height** of a value is its position in that range, from 0 (bottom) to 1 (top).

### 4.9 Prosodic boundary features and sequential phrasing (`phrasing.py`)

In spontaneous conversation, nearly half of all intonation-unit boundaries have no ≥ 0.30 s pause. `phrasing.py` scores every inter-word gap in two stages without using ASR text or punctuation:

1. **Intrinsic phoneme duration normalisation (`phone_info`).** Each word's expected duration units are summed over its CMUdict phonemes (tense vowels 1.20 stressed / 0.95 unstressed, lax vowels 0.90 / 0.60, fricatives 0.55, oral stops/affricates 0.42, sonorants 0.48; orthographic fallback for out-of-vocabulary words; after Wightman et al., 1992). Dividing word duration by expected units prevents inherently long words (*imprisonment*, *executioner*) from mimicking phrase-final lengthening.
2. **Multi-scale CWT boundary valleys (`cwt_fixed_scales`).** Cleaned F0, intensity and log relative duration are interpolated onto a 100 Hz grid, z-scored, and convolved via FFT with a Mexican Hat wavelet across 13 log-spaced temporal scales (`0.04 · 2^(j/3)` s, `j = 0…12`; ~40 ms to 640 ms; after Suni et al., 2017). Prosodic phrase breaks produce simultaneous multi-scale valleys in energy, pitch and inverse duration (`val_en_s`, `val_en_l`, `val_dur`, `val_f0`, and their product `cwt_mult`), whereas expressive lengthening on a phrase-internal accented word lacks a boundary valley.
3. **Stage-1 acoustic-prosodic MLP (36 → 24 → 1, `tanh`).** Combines silence cues (`gs`, `gsh` ≥ 0.10 s micro-dips, `log_gs`, `log_gsh`, `raw_g`, `v_gap`, `min_db_rel`, `stop_junc`, `gs_contrast`), local speech-rate cues (`rel_len` against a 9-word window, `log_rel_len`, `syl_len`, post-boundary `anacrusis` speedup), pitch reset and excursion (`f0_reset`, `f0_up`, `f0_abs`, `f0_up_med`, `f0_end_L`, `f0_slope_L`, `f0_exc_L`), CWT valleys and flanking prominence (`val_en_s`, `val_en_l`, `val_dur`, `val_f0`, `cwt_mult`, `cwt_contrast`, `cwt_prom_L`, `cwt_prom_R`), edge voice/intensity cues (`int_drop`, `int_reb`, `creak`, `unv_tail`), and rhythmic span (`wL_dur`, `wR_dur`, `span_left_s`, `span_right_s`).
4. **Stage-2 sequential context MLP (11 → 12 → 1, `tanh`).** Trained strictly on 6-fold **out-of-fold** Stage-1 probabilities over a 5-gap window (`p_{i-2}…p_{i+2}`, `logit(p_i)`, local peak contrast `p_i − max(p_{i-1}, p_{i+1})`, adjacent word durations, and short-function-word clitic interactions) so boundary placement respects phrase rhythm and improves downstream phrase-final pitch alignment.

## 5. From measurements to GAT 2 symbols

All thresholds are in `THRESHOLDS` in `rules.py` (exposed as `speech2gat2.THRESHOLDS`).

| Symbol | Rule | Flagged uncertain when |
|---|---|---|
| **New line** (intonation phrase boundary after a word) | Prosody only (default): a pause ≥ `0.85 s`, or Stage-2 prosodic boundary probability ≥ `0.45` (`DEFAULT_THRESHOLD`, chosen on the flat 6-fold OOF κ plateau on `SBC TUNE` to favour precision on read speech). With `use_punctuation=True`: `long_pause = 1.20 s`, and ASR punctuation after the word adds `+2.35` log-odds (`w_punct`) before thresholding | Pause-forced boundary has pause `< 1.20 s` (`1.70 s` with punctuation), or probability is within `+0.14` of the threshold (`< 0.59`) |
| `akZENT` focus accent | The word containing the most prominent syllable of the phrase (one per phrase). CAPS go on that word's **lexically stressed syllable**, looked up in the CMU Pronouncing Dictionary (first pronunciation listed; primary stress). The written word is split into that many syllables with `pyphen` en_US hyphenation or a vowel-group split. Words not in the dictionary fall back to the acoustically most prominent syllable | Its lead over the next syllable is `< 0.30 z`, or no written split has the right number of syllables |
| `?` rising high | A clear high rise (≥ `3.5 st`, ending at ≥ `40 %` of the speaker's range), or an ending the classifier reads as an appeal where the pitch doesn't fall | The classifier decided and was `< 55 %` sure, or `< 6` pitch frames |
| `,` rising to mid | A rise ≥ `1.5 st` that isn't `?` | As above |
| `-` level | Change between `−1.5` and `+1.5 st` | As above |
| `;` falling to mid | Any other fall ≥ `1.5 st` | As above |
| `.` falling low | A fall ≥ `1.5 st` ending at ≤ `10 %` of the range | As above |
| `(.)` `(-)` `(--)` `(---)` `(1.4)` | Measured pause: `< 0.2 s` · `0.2–0.5 s` · `0.5–0.8 s` · `0.8–1.0 s` · `> 1.0 s` written as measured | Micropause (`< 0.2 s`) |
| `↑` / `↓` before the accented word | Only the focus-accented word can carry one: the median F0 of its first syllable differs by ≥ `6 st` from the previous syllable's (syllables with ≥ 3 voiced frames, within the phrase) | The step is `< 8 st` |

**Final pitch, in detail.** Measured over the last `0.5 s` of voiced speech in the phrase (cleaned F0, semitones). *End* = median of the last 3 frames. The movement is measured from its turning point: *fall* = end minus the 95th percentile of the frames before the end, *rise* = end minus their 5th percentile, and whichever is larger in magnitude is the *change*. *Height* = position of the end in the speaker's range. With fewer than 4 frames, `-` is written as a placeholder and flagged.

**Final pitch, the decision (`contour.py`).** Pitch rules decide the clear cases: a clear high rise is `?`, and a fall of ≥ 1.5 st ending in the bottom 10 % of the speaker's range is `.`. Every other ending goes to `contour.py`, a convex L2 multinomial logistic regression (`l2 = 1.0`) predicting *final / continuing / appeal* from 15 acoustic features (`d05`, `rise05`, `fall05`, `h_end`, `end_st`, `slope02`, `slope05`, `d02`, `end_minus_med`, `h_max`, `unvoiced_tail`, `int_drop`, `phrase_dur`, `last_syl_dur`, `n05`), fitted on 1,744 expert-labelled phrase ends from the 6 `SBC TUNE` recordings (`training/train_models.py`). Appeal and not falling → `?`; otherwise a rise ≥ 1.5 st → `,`, a fall ≥ 1.5 st → `;`, else `-`. The classifier uses no text or punctuation.

**Pauses and lines.** Only a pause ≥ `0.85 s` (`1.20 s` with punctuation) forces a phrase end on its own; shorter pauses stay inside the line (`(.)`, `(-)`, `(--)`) unless the prosodic model predicts a boundary. Pauses between phrases get their own line.

## 6. Output format

- One intonation phrase per line, numbered `001`, `002` …, with the speaker label `S:` on the first line (single speaker).
- Words in lower case with ASR punctuation removed. The final pitch symbol is attached to the last word (`car.`); `↑` and `↓` are attached to the following word (`↑CAR`).
- Every symbol carries a `reason` (the measurement behind it) and an `uncertain` flag. In a Jupyter notebook the transcript renders with the reason on hover and uncertain symbols underlined; `Transcript.explain()` prints every symbol with its reason.

Example (public-domain reading of Chekhov's *The Bet*, `tests/data/bet_execution.wav`):

```
001   S:  execution KILLS instantly?
002       (-)
003       LIFE imprisonment kills by degrees.
004       (--)
005       who is the more huMANE executioner.
006       (-)
007       one who kills you in a few SEConds?
008       (-)
009       or one who DRAWS the life out of you incessantly.
010       (-)
011       for YEARS.
```

## 7. Why it was built this way

- **Explicit acoustic evidence first:** every symbol can be traced to human-readable acoustic cues (`pause`, `final lengthening`, `pitch reset`, `prosodic boundary valley`, semitone movement, range height), and requires no GAT 2 training corpus.
- **Praat measurements:** the standard tool in phonetics, with citable methods and settings.
- **Forced alignment instead of Whisper's timestamps:** Whisper's word times were badly off on the first test clip (see [§8](#8-how-it-was-built)).
- **Z-scores within the utterance:** make pitch, loudness and length comparable across recordings and speakers. The price: every clip has a "most prominent" syllable, even a flat one.
- **Weights 0.4 / 0.4 / 0.2:** gives pitch and intensity equal weight and duration less, because duration is confounded with phrase-final lengthening.
- **Keep only components that earn their complexity in cross-validation:** candidate upgrades (stop-gated silences, word-bound trimming, speaker-register clustering, LoMA accent blending, neural contour MLP) were tested via recording-disjoint 6-fold cross-validation on `SBC TUNE` ([§8](#8-how-it-was-built)), and components without a clear gain were dropped.
- **Uncertainty flags:** point a human checker to borderline decisions, and keep the output honest about them.

## 8. How it was built

The engine was built in iterations, each tested on clips with a known answer:

1. **Prominence viewer first**, with Praat features and Whisper's words. **Problem:** Whisper's word timestamps squeezed 1.6 s of speech into 0–1.2 s. **Fix:** the MMS forced aligner.
2. **Problem:** the CTC aligner marks short spikes, not full word extents. **Fix:** close small gaps (`< 0.25 s`) and extend the edges of the utterance ([§4.4](#44-word-timing-forced-alignment)).
3. **Problem:** Windows' text-to-speech ignored the stress markup, so the first test clips had no known stress. **Fix:** controlled stimuli made by Praat PSOLA resynthesis.
4. **GAT 2 module added**, revealing three bugs fixed in 0.1.0: words stretched across pauses (cut at internal silences ≥ 0.15 s), unvoiced frames counted in the F0 running median (median over voiced frames only), and phrase-final creak misread as a fall (drop ≤ 70 ms edge fragments after > 3 st breaks).
5. **Controlled rise contour** replaced outright in PSOLA tests so question rises reach +8 st cleanly.
6. **Uncertainty rules refined** so only thresholds that can flip a decision trigger flags.
7. **Scope set to English only.**
8. **Version 0.2.0, after a first look at real speech** (a TEDx talk): dictionary-stressed syllable capitals via CMUdict, pitch-jump arrows restricted to the focus-accented word, whole-recording pitch reference for `start`/`end` windows, and a single shared package engine.
9. **Version 0.3.0, after benchmarking:** pause made one weighted cue among several (tuned with punctuation on 6 Santa Barbara recordings; held-out boundary κ 0.57 → 0.66) and final pitch widened to 0.5 s; `cpu_threads` option added.
10. **Version 0.4.0 baseline, final pitch and opt-in punctuation:** pitch rules decide clear rises/falls and `contour.py` (15-feature logistic regression) decides ambiguous phrase ends. Recognised punctuation was made opt-in (`use_punctuation=False` by default) because it reflects grammar as well as sound; without punctuation, the 3-cue additive boundary heuristic dropped from held-out κ 0.66 to 0.40 (recall 35 %).
11. **Version 0.4.0 prosodic phrasing upgrade and 6-fold `SBC TUNE` ablation.** To recover non-pause prosodic boundaries without text cues, five candidate components were evaluated strictly via **6-fold recording-disjoint cross-validation on the 6 `SBC TUNE` recordings** (`SBC005`, `SBC007`, `SBC025`, `SBC028`, `SBC041`, `SBC043`; never touching the 5 held-out `TEST` recordings; reproducible via `training/ablation_cv.py`):

| Configuration (6-fold recording-disjoint CV on `SBC TUNE` only) | Boundary κ (F1) | Pause κ | Pause-len κ | Final pitch κ | Decision |
|---|---|---|---|---|---|
| 0. Baseline 0.4.0 heuristic + 15-feature LogReg | 0.425 (0.507) | 0.524 | 0.212 | 0.250 (n = 750) | Baseline |
| 1a. + Dual-resolution stop-gated pause filter | 0.422 (0.500) | 0.530 | **0.101** | 0.268 (n = 712) | **Dropped** (halved micropause `< 0.2 s` κ) |
| 1b. + Iterative word-edge silence trimming (`refine_word_bounds`) | 0.544 (0.618) | 0.520 | 0.209 | 0.225 (n = 1,008) | **Dropped** (−0.015 boundary κ vs 0.4.0 bounds; inflated short function-word intensity) |
| 1c. + Turn-register bimodal F0 clustering (vs unimodal) | 0.545 (0.619) | 0.520 | 0.209 | 0.219 (n = 1,010) | **Dropped** (+0.001 boundary κ, −0.006 final pitch κ) |
| 2a. Stage-1 phrasing MLP without CWT (28 Praat + CMUdict features) | 0.554 (0.627) | 0.524 | 0.212 | 0.226 (n = 1,033) | **Kept** (+0.129 boundary κ) |
| 2b. Stage-1 phrasing MLP + CWT boundary valleys (36 features) | 0.563 (0.637) | 0.524 | 0.212 | 0.232 (n = 1,071) | **Kept** (+0.009 boundary κ; suppresses false splits on read-narration accents) |
| 2c. **Two-stage phrasing MLP (+ CWT) + 15-feature LogReg** | **0.559 (0.629)** | **0.524** | **0.212** | **0.248 (n = 1,007)** | **Selected** (precision 69 %, restores `TUNE` final-pitch κ to 0.248, zero narration splits) |
| 3. + 24-feature neural contour MLP (vs 15-feature LogReg at matched boundaries) | 0.559 (0.631) | 0.533 | 0.211 | **0.177** (vs 0.216) | **Dropped** (−0.039 final-pitch κ at matched boundaries) |
| 4. + LoMA wavelet accent blend (`LOMA_WEIGHT = 0.40`) | — | — | — | — | **Dropped** (post-pause step-edge bias accented initial function words and broke window vs whole-file consistency) |

Only the two-stage prosodic + CWT phrasing detector (`phrasing.py`) earned a clear, consistent gain (+0.134 boundary κ on `SBC TUNE` without hurting `pause` or `pause_len`), so `engine.py`, `api.py`, syllable prominence, pause detection, and the 15-feature `contour.py` architecture were kept intact.

## 9. Testing so far

### 9.1 Regression tests on real speech (`pytest`)

Public-domain LibriVox readings and Praat-manipulated versions (`tests/data/CREDITS.md`; 48 tests total):

| Clip | Tests | Draft output |
|---|---|---|
| Chekhov, *The Bet* (`bet_execution.wav`, 12.8 s, whole file and `2.0–4.0 s` window) | Phrases, pauses, accents, whole-file vs window consistency | Identical `LIFE imprisonment kills by degrees.` in both whole-file and window modes (see [§6](#6-output-format)) |
| "Execution kills instantly", +8 st rise / −8 st fall imposed | Rising and falling finals | `execution kills INstantly?` and `execution KILLS instantly.` |
| Sentence with `degrees` boosted in pitch, loudness and length | Accent placement | `deGREES` gets the focus accent |
| Ferber, *Long Distance* (`letter.wav`) | Expressive narration phrasing (`use_punctuation=False` and `True`) | `here's a LETter for you.` / `(-)` / `she infused a lot of GLAD into her voice.` / `(--)` / `but chet only cast a languid eye upON it and said-` / `(--)` / `YEAH?` / `(---)` / `i'll ↑READ it to you shall i it's a nice fat one.` (with `use_punctuation=True`, splits cleanly after `shall i;`) |

### 9.2 Independent held-out benchmark: Santa Barbara Corpus (`TEST`)

Scored once after freezing all code and weights on the **5 unseen SBCSAE recordings** (`SBC017`, `SBC020`, `SBC036`, `SBC040`, `SBC052`; 97 windows, ~75 minutes of conversation; 95 % bootstrap CIs over recordings; `sbc/score_v04.py` protocol):

| Metric | 0.4.0 baseline (prosody only) | Current 0.4.0.dev0 (prosody only) | Current 0.4.0.dev0 (`use_punctuation=True`) | Two human experts (same audio) |
|---|---|---|---|---|
| **Phrase boundaries (κ)** | 0.40 (0.32–0.48) | **0.57** (0.48–0.65; F1 0.63, P 73 %, R 55 %) | **0.70** (0.64–0.75; F1 0.75, P 76 %, R 73 %; vs 0.66 baseline) | 0.83 |
| **Pause presence (κ)** | 0.53 (0.48–0.58) | **0.53** (0.48–0.58) | **0.53** (0.48–0.58) | 0.84 |
| **Pause-length class (κ, `< 0.2 s` vs `≥ 0.2 s`)** | 0.17 (0.11–0.27; acc 62 %) | **0.17** (0.11–0.27; acc 62 %) | **0.17** (0.11–0.27; acc 62 %) | — |
| **Final pitch (κ, rising / continuing / final)** | 0.20 (n = 501; `0.17` at n = 1,073 with punctuation) | **0.17** (0.06–0.28; acc 51 %, n = 822) | **0.17** (0.08–0.28; acc 52 %, n = 1,086) | 0.74 |

Pooled across all 11 SBCSAE recordings (`TUNE + TEST`): prosody-only boundary κ **0.57** (0.52–0.62), pause κ **0.53**, pause-length κ **0.20**, final-pitch κ **0.21** (n = 1,853); with `use_punctuation=True`, boundary κ **0.70** (0.67–0.73) and final-pitch κ **0.20** (n = 2,429).

**Trade-off disclosure on held-out final pitch.** Held-out `terminal` κ moves from `0.20` (baseline prosody-only, evaluated on `501` mostly long-pause turn endings) to `0.17` (`822` matched endings — matching the baseline's `0.17` when punctuation recovered `1,073` endings). Recovering 64 % more boundaries brings in many pause-free phrase-internal intonation units whose subtle continuing/falling contours are harder to separate acoustically than turn-final pauses.

### 9.3 Development checks (not independent held-out benchmarks)

The recordings and synthetic suites below were inspected during error analysis and development, so they are reported strictly as **development** checks using paired / full-set figures:

1. **Human GAT 2 phone-call excerpt (`SweetguyfromLaguna`, 86 s, paired on identical recognised words):**
   - Phrase boundaries: **κ 0.54** (F1 0.63, P 66 %, R 60 %) vs `0.37` in 0.4.0 baseline; with `use_punctuation=True`, **κ 0.58** (F1 0.67) vs `0.47`.
   - Pause presence: **κ 0.31** (unchanged).
   - Focus accents: **κ 0.35** (`0.33` with punctuation) vs `0.18` (`0.21`) in 0.4.0 baseline — an indirect benefit of more accurate phrase segmentation, since GAT 2 assigns one focus accent per intonation phrase.
   - Final pitch (5 GAT 2 categories, n = 20 matched boundaries on this 86 s call): **κ −0.01** (20 % correct; `−0.06` with punctuation, n = 23), vs `0.19` (37 %, n = 19) in 0.4.0 baseline. With only ~20 matched boundaries on a noisy two-party phone call, single-clip κ has wide variance; use the 822-boundary held-out SBCSAE figure (`κ 0.17`) as the reliable estimate.
2. **Controlled Praat manipulations across 6 LibriVox readers (full 1,271-clip suite: 272 final-pitch, 831 accent, 168 pause clips):**
   - *Final pitch (272 clips):* ≥ 4 st movements get the right 3-way direction in **93 %** (149/160), 2–3 st in **83 %** (53/64), and near-level endings (±1 st) in **27 %** (13/48; usually written as falls).
   - *Focus accents (831 clips across 14 conditions):* strong combined boost (`+6 st, +6 dB, ×1.45`) wins the accent in **75 %** (47/63), medium combined boost in **49 %** (31/63), `+8 st` pitch alone in **51 %** (32/63), `+6 dB` loudness alone in **32 %** (20/63), and `×1.45` duration alone in **29 %** (18/63).
   - *Pauses (168 clips):* inserted silences of ≥ 0.20 s are detected in **100 %** (85/85) of clips; short 0.10–0.15 s silences in **21 %** (4/19).
3. **Informal check (TEDx talk, Will Stephen, 60–75 s fast speech):** where 0.3.0/0.4.0 merged rapid pause-free clauses into a single 9-second line, the sequential prosodic detector separates clauses at lengthened/reset junctures without ASR punctuation.
4. **Robustness** (against helgat's own clean output on the phone call): MP3 at 32 kbps, sample-rate changes, volume scaling and stereo leave most decisions intact (boundary κ ≥ 0.82). White noise at 30 dB SNR keeps boundaries around κ 0.82 but flips roughly a third of final-pitch symbols; at 10 dB SNR or with competing talk, recognition and pitch tracking degrade sharply. Telephone band-limiting (300–3400 Hz) primarily hurts accents and final pitch.

## 10. Known limitations

- **Accuracy is limited** (see [§9](#9-testing-so-far)): held-out conversational agreement is moderate for phrase boundaries (κ 0.57 prosody-only, 0.70 with punctuation) and pause presence (κ 0.53), and weak for pause-length classes (κ 0.17) and final pitch (κ 0.17; near-level endings within ±1 st are usually written as falls).
- **Music** can still produce a made-up transcript (pure tones and noise are rejected).
- Prominence uses F0 **height**, not the shape of the pitch movement, with no active correction for declination (favours early words) or phrase-final lengthening.
- Syllables are acoustic (intensity peaks), so the count can be wrong ("didn't" often gets two).
- Which **word** carries the accent is decided acoustically; which **syllable** gets the capitals comes from CMUdict, so a deliberately shifted lexical stress ("I said EXport, not IMport") still lands on the dictionary syllable.
- The speaker's range comes from the audio passed in (the whole file when `start`/`end` is used). Standalone one- or two-word clips lack enough speech to estimate a reliable pitch range; keep a speaker's minimal-pair items in one recording and transcribe windows.
- The pitch floor and ceiling are fixed at 60–500 Hz rather than adapted per speaker.
- One focus accent per phrase; no secondary accents.
- **Not marked:** lengthening `:`, loudness and tempo (`<<f>>`, `<<all>>` …), register, voice quality, breathing, laughter, overlap, latching.
- Whisper drops fillers, hesitations and repairs that GAT 2 keeps. Its punctuation is stripped from the text and used as a boundary cue only with `use_punctuation=True`.
- Single speaker only.

## 11. Alternatives

| Approach | Example | Compared with this engine |
|---|---|---|
| **Purely heuristic rules** | helgat 0.1–0.3 | Hand-set thresholds on Praat measurements; missed ~65 % of conversational boundaries once ASR punctuation was turned off |
| **Wavelet-based** | Suni, Šimko, Aalto & Vainio (2017); Wavelet Prosody Toolkit | Multi-scale CWT of F0, energy and duration. helgat adopts multi-scale CWT valleys as boundary features inside `phrasing.py`, while keeping explicit syllable prominence (blending global LoMA ridges hurt post-pause function words and window consistency in ablation) |
| **Supervised machine learning** | AuToBI (Rosenberg, 2010) | Classifiers trained on ToBI-labelled corpora; outputs ToBI rather than GAT 2 |
| **End-to-end** | A speech LLM prompted to write GAT 2 | No explicit acoustic measurements, so symbols cannot be audited against signal evidence |

## 12. Reproducing it

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"            # from a clone of this repository; ffmpeg is needed for non-WAV audio
```

```python
from helgat import speech2gat2
t = speech2gat2.transcribe("tests/data/bet_execution.wav")
t.explain()   # the transcript, then every symbol with the measurement behind it
```

Command line: `speech2gat2 tests/data/bet_execution.wav --explain`. Tests: `python -m pytest`. Test clips: `python tests/data/make_clips.py` rebuilds them from LibriVox.

**Regenerating the learned weights (`phrasing.py` and `contour.py`):** [`training/README.md`](training/README.md) gives the exact commands, fixed random seeds (`SEED_S1 = 0`, `SEED_S2 = 1`, `OMP_NUM_THREADS = 1`), and SBCSAE directory paths for `training/train_models.py` (`--write` to regenerate, `--check` to verify bit-for-bit equality against the committed files) and `training/ablation_cv.py` (6-fold `SBC TUNE` ablation).

The first run downloads Whisper `base.en` (~145 MB) and the MMS aligner (~1.2 GB; CC BY-NC 4.0, non-commercial). `pyproject.toml` gives tested version ranges; the exact versions used for the numbers here were Python 3.12, torch 2.15, torchaudio 2.11, faster-whisper 1.2.1 and Parselmouth 0.4.7.

**Where things are in the code:**

| File | Contains |
|---|---|
| `src/helgat/speech2gat2/engine.py` | `to_mono16k` (the single input path), `load_sound`, `recognize_words` (Whisper, non-speech filter, confidence), `align` (MMS in pieces via `_align_chunks`, plus word-edge fixes), `find_silences`, `find_nuclei`, `syllables_for_word`, `measure`, `score` (prominence), `analyze`, `WEIGHTS`, `MIN_DIP_DB` |
| `src/helgat/speech2gat2/phrasing.py` | `phone_info` (CMUdict intrinsic phone duration normalisation), `cwt_fixed_scales` (100 Hz Mexican Hat CWT valleys), `gap_features` (36 inter-word prosodic features), `stage2_context`, `score_gaps`, and the learned `S1_*`, `S2_*`, `DEFAULT_THRESHOLD` weights |
| `src/helgat/speech2gat2/contour.py` | The 15-feature phrase-final pitch logistic regression: `features`, `classify`, `FEATURES`, `MEAN`, `SCALE`, `WEIGHTS` |
| `src/helgat/speech2gat2/rules.py` | `THRESHOLDS`, `PUNCTUATION`, `Track` (F0 cleaning and speaker range), `lexical_stress`, `spell_accent` (CAPS placement), `accent_scores`, `final_symbol`, `draft` (all GAT 2 rules), `to_text` |
| `src/helgat/speech2gat2/api.py` | `transcribe` (input handling, `start`/`end` windows, source-audio timestamps) and result types `Transcript`, `Line`, `Symbol`, `WordInfo`, `SyllableInfo` |
| `src/helgat/speech2gat2/cli.py` | The `speech2gat2` command |
| `training/` | `sbc_io.py`, `train_models.py`, `ablation_cv.py`, and `README.md` for deterministic weight regeneration and 6-fold CV on `SBC TUNE` |

## 13. References

- Boersma, P. (1993). Accurate short-term analysis of the fundamental frequency and the harmonics-to-noise ratio of a sampled sound. *Proceedings of the Institute of Phonetic Sciences, University of Amsterdam, 17*, 97–110.
- Boersma, P., & Weenink, D. *Praat: doing phonetics by computer* [Computer software]. https://www.praat.org
- Couper-Kuhlen, E., & Barth-Weingarten, D. (2011). A system for transcribing talk-in-interaction: GAT 2. *Gesprächsforschung, 12*, 1–51.
- Carnegie Mellon University. *The CMU Pronouncing Dictionary* (version 0.7b) [Data set]. http://www.speech.cs.cmu.edu/cgi-bin/cmudict
- Du Bois, J. W., et al. (2000–2005). *Santa Barbara Corpus of Spoken American English*, Parts 1–4. Linguistic Data Consortium.
- de Jong, N. H., & Wempe, T. (2009). Praat script to detect syllable nuclei and measure speech rate automatically. *Behavior Research Methods, 41*(2), 385–390.
- Jadoul, Y., Thompson, B., & de Boer, B. (2018). Introducing Parselmouth: A Python interface to Praat. *Journal of Phonetics, 71*, 1–15.
- Pratap, V., et al. (2024). Scaling speech technology to 1,000+ languages. *Journal of Machine Learning Research, 25*.
- Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2023). Robust speech recognition via large-scale weak supervision. *Proceedings of ICML 2023*.
- Rosenberg, A. (2010). AuToBI: A tool for automatic ToBI annotation. *Proceedings of Interspeech 2010*.
- Selting, M., et al. (2009). Gesprächsanalytisches Transkriptionssystem 2 (GAT 2). *Gesprächsforschung, 10*, 353–402.
- Suni, A., Šimko, J., Aalto, D., & Vainio, M. (2017). Hierarchical representation and estimation of prosody using continuous wavelet transform. *Computer Speech & Language, 45*, 123–136.
- Wightman, C. W., Shattuck-Hufnagel, S., Ostendorf, M., & Price, P. J. (1992). Segmental durations in the vicinity of prosodic phrase boundaries. *Journal of the Acoustical Society of America, 91*(3), 1707–1717.

Software: faster-whisper (SYSTRAN), torchaudio `MMS_FA`, Parselmouth, `pyphen`, `cmudict`, ffmpeg. Tested versions are listed in `README.md`.

*The Suni et al. (2017) entry was checked against the publisher's record; check the others against the originals before citing them.*
