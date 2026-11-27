# Automatic GAT 2 transcription: method

Technical description of the automatic GAT 2 engine in this package (`src/helgat/speech2gat2/engine.py` and `rules.py`), written so it can be cited from, defended, and reproduced. Every number below was copied from the code and checked against it on 2026-11-24 (helgat 0.3.0). **If the code changes, update this file in the same commit.**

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

The engine is a **rule-based (knowledge-based) acoustic-phonetic pipeline** that turns a recording into a draft of a **basic-level GAT 2** transcript. Neural models are used only for the **word layer**: Whisper recognizes the words and Meta's MMS aligner finds when each word starts and ends. Everything **prosodic** is measured with classic signal processing in Praat (pitch, intensity, duration, silences) and converted into GAT 2 symbols by **thresholds**, most of them hand-set, some tuned on recordings of the Santa Barbara Corpus. The one learned component is a **small final-pitch classifier** (a logistic regression on 15 acoustic features), which decides only the phrase endings that pitch alone leaves ambiguous. Every symbol in the output carries the measurement that produced it and a flag when the decision is uncertain.

**Short label:** *rule-based automatic GAT 2 from acoustic measurements.* It is **not** wavelet-based (see [§11](#11-alternatives)).

## 2. What kind of method it is

| Property | Value |
|---|---|
| Type | Rule-based / heuristic (knowledge-based) |
| Learning | Unsupervised, except the final-pitch classifier: supervised, trained on 1,309 phrase ends from 6 Santa Barbara Corpus recordings (no GAT 2 data) |
| Determinism | The same input gives the same output: Whisper's sampling fallback runs with a fixed seed (since 0.4.0). Lossy versions of a recording (MP3, OGG) can give slightly different symbols than the WAV, because compression changes the audio |
| Normalization | Prominence: z-scores within the utterance. Pitch: semitones relative to the speaker's median F0. Pitch height: position within the speaker's range in the clip |
| Thresholds | Phrase-boundary and final-pitch settings **tuned on 6 recordings of the Santa Barbara Corpus** and checked on 5 others (0.3.0); all other thresholds are hand-set starting values. Accuracy is limited: see §9 |
| Target notation | GAT 2 basic transcript (Selting et al., 2009; Couper-Kuhlen & Barth-Weingarten, 2011), plus the pitch jumps `↑` `↓` from the fine transcript |
| Language | English only |
| Speakers | One speaker per clip; no overlap or speaker handling |

## 3. Pipeline overview

```
audio (mp3, wav, m4a …)
  → ffmpeg: 16 kHz mono
  → Praat via Parselmouth: F0 track, intensity contour
  → Whisper base.en: words                         ┐ word layer
  → MMS forced aligner: word start and end times   ┘ (neural)
  → syllable nuclei from intensity peaks
  → per-syllable features → prominence score
  → rules → GAT 2 lines: phrases, focus accents, final pitch, pauses, ↑ ↓
```

## 4. Stage by stage

### 4.1 Audio

Every input takes the same path: WAV files are read directly, other formats are decoded by ffmpeg at their native rate, NumPy arrays and Praat sounds are taken as they are (integer arrays scaled from their type's full range); then everything is mixed to mono and resampled to 16 kHz with Praat. So a WAV and a lossless FLAC of the same audio give identical results, and all measurements run at 16 kHz.

### 4.2 Acoustic analysis (Praat via Parselmouth)

- **F0:** Praat's autocorrelation method (`To Pitch (ac)`; Boersma, 1993), time step 10 ms, floor 60 Hz, ceiling 500 Hz, all other settings at Praat defaults.
- **Reference F0:** the median of all voiced frames (Hz). When only a window of a recording is transcribed (`start`/`end`), it is measured on the whole recording. Pitch values are expressed in semitones relative to it: st = 12 · log2(f / f_ref).
- **Intensity:** Praat `To Intensity`, minimum pitch 100 Hz, time step 5 ms. Values below (maximum − 50 dB) are raised to that floor, so digital silence doesn't produce extreme values.

### 4.3 Words

- faster-whisper (a CTranslate2 implementation of Whisper; Radford et al., 2023), model `base.en`, int8 on CPU, word timestamps on, language English. When greedy decoding fails, Whisper retries with random sampling; the random seed is fixed (0), so repeated runs agree.
- **Non-speech:** a recognised segment is dropped when Whisper's no-speech probability is above 0.6 and its mean word probability below 0.3. Tones, noise and music otherwise come out as a word or two ("you", "heh heh"); with nothing left, `transcribe` raises a `ValueError`.
- **Confidence:** the mean word probability is reported as `asr_confidence`; below 0.6 a warning says the audio may not be clear English speech (real read speech in the tests: 0.87–0.95; German read by an English voice: 0.51). Whisper `base.en` can't detect the language itself, so this is the only language check.

### 4.4 Word timing: forced alignment

Whisper's own word timestamps were too coarse (see [§8](#8-how-it-was-built)), so the words are re-timed:

- **Aligner:** torchaudio `MMS_FA`, a wav2vec 2.0-based CTC aligner from Meta's MMS project (Pratap et al., 2024). Its memory grows quickly with the length of the audio, so audio longer than 45 s is aligned in pieces of at most about 30 s, each cut in the middle of the widest gap between recognised words in its second half (a 6-minute talk: about 2 minutes and 3.3 GB on a laptop CPU; before, 2 minutes of audio exhausted the memory). Text is romanized first: lower case, `ß` → `ss`, accents stripped, only a–z and the apostrophe kept. Words with nothing left keep Whisper's times.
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

A frame is silent when its intensity is below max(5th percentile + 6 dB, 90th percentile − 25 dB) of the clip. A run of silent frames counts as a **pause** if it lasts at least **0.13 s**; shorter silences are treated as stop closures. In controlled tests (silences inserted between words), pauses shorter than about 0.2 s were not detected in practice, because the surrounding sounds fill the gap at this threshold. Each pause is assigned to the word boundary it falls in: between the last syllable nucleus of one word and the first nucleus of the next.

### 4.7 Per-syllable features and prominence

- **F0 max:** the highest voiced F0 in the syllable, in semitones relative to the speaker's median (from the raw Praat track).
- **Intensity:** the mean intensity over the syllable (dB).
- **Duration:** the syllable's length (s).
- Each feature is z-scored across **all syllables in the clip**. A missing F0 gets z = 0, i.e. it counts as average.
- **Prominence = 0.4 · z(F0 max) + 0.4 · z(intensity) + 0.2 · z(duration).**
- **Word prominence** = the highest syllable prominence in the word.

### 4.8 F0 cleaning for the GAT 2 rules

The GAT 2 rules use a cleaned copy of the F0 track ([§4.7](#47-per-syllable-features-and-prominence) uses the raw one):

1. **Spikes and octave errors:** frames more than 4 st away from the median of the surrounding 7 frames are dropped. Only voiced frames count towards that median.
2. **Creak and tracking errors at the edges of voicing:** within each voiced stretch, one-frame jumps of more than 3 st count as breaks. A fragment of at most 70 ms between such a break and the start or end of the stretch is dropped. Real pitch moves continuously; a short fragment after an abrupt break is not a pitch movement.
3. **Speaker range:** the 5th to 95th percentile of the cleaned F0 (widened to at least 2 st). When only a window is transcribed, the range comes from the whole recording, so "high" and "low" mean the same in every window. The **height** of a value is its position in that range, from 0 (bottom) to 1 (top).

## 5. From measurements to GAT 2 symbols

All thresholds are in the `THRESHOLDS` dictionary in `rules.py` (also available as `speech2gat2.THRESHOLDS`).

| Symbol | Rule | Flagged uncertain when |
|---|---|---|
| **New line** (intonation phrase boundary after a word) | Prosody only (default): a pause ≥ 0.3 s. Otherwise a cue score ≥ 1.0, adding up: a shorter pause +0.6; final syllable ≥ 1.4 × the clip's median syllable duration +0.4; pitch reset ≥ 3 st (mean of the first 3 voiced frames of the next word minus the last 3 of this word, each within 0.15 s of the boundary) +0.4. Weights tuned on 6 Santa Barbara Corpus recordings without punctuation. With `use_punctuation=True`: a pause ≥ 1.5 s, lengthening and reset +0.7 each, and punctuation from speech recognition after the word +1.2 (the 0.3.0 settings) | The pause is < 0.8 s (with punctuation: < 2.0 s), or the cue score is < 1.5 |
| `akZENT` focus accent | The word containing the most prominent syllable of the phrase (one per phrase). CAPS go on that word's **lexically stressed syllable**, looked up in the CMU Pronouncing Dictionary (first pronunciation listed; primary stress). The written word is split into that many syllables with `pyphen` en_US hyphenation or a vowel-group split. Words not in the dictionary fall back to the acoustically most prominent syllable | Its lead over the next syllable is < 0.30 z, or no written split has the right number of syllables |
| `?` rising high | A clear high rise (≥ 3.5 st, ending at ≥ 40 % of the speaker's range), or an ending the classifier reads as an appeal where the pitch doesn't fall | The classifier decided and was < 55 % sure, or < 6 pitch frames |
| `,` rising to mid | A rise ≥ 1.5 st that isn't `?` | As above |
| `-` level | Change between −1.5 and +1.5 st | As above |
| `;` falling to mid | Any other fall ≥ 1.5 st | As above |
| `.` falling low | A fall ≥ 1.5 st ending at ≤ 10 % of the range | As above |
| `(.)` `(-)` `(--)` `(---)` `(1.4)` | Measured pause: < 0.2 s · 0.2–0.5 s · 0.5–0.8 s · 0.8–1.0 s · > 1.0 s written as measured | Micropause (< 0.2 s) |
| `↑` / `↓` before the accented word | Only the focus-accented word can carry one: the median F0 of its first syllable differs by ≥ 6 st from the previous syllable's (syllables with ≥ 3 voiced frames, within the phrase) | The step is < 8 st |

**Final pitch, in detail.** It is measured over the last 0.5 s of voiced speech in the phrase (cleaned F0, semitones). *End* = median of the last 3 frames. The movement is measured from its turning point: *fall* = end minus the 95th percentile of the frames before the end, *rise* = end minus their 5th percentile, and whichever is larger in size is the *change*. *Height* = position of the end in the speaker's range. With fewer than 4 frames, `-` is written as a placeholder and flagged. (Until 0.2.0 the change was the difference between the medians of the first and last fifth of the final syllable, which caught only about 58 % of a real movement.)

**Final pitch, the decision (0.4.0).** Pitch decides the clear cases: a clear high rise is `?`, a fall of at least 1.5 st ending in the bottom 10 % of the speaker's range is `.`. Every other ending goes to a small classifier: a multinomial logistic regression that predicts *final / continuing / appeal* from 15 acoustic features (final change over the last 0.5 s, rise and fall separately, change over the last 0.2 s, slopes over 0.2 s and 0.5 s, end height in the range, end value, end minus the phrase median, phrase maximum height, number of voiced frames, unvoiced tail before the phrase end, loudness drop over the last 0.2 s, phrase duration, last-syllable duration). It was trained on 1,309 phrase ends from 6 Santa Barbara Corpus recordings (classes from the corpus's end marks) and is stored as plain numbers in `contour.py`. The symbol then follows the class and the measured direction: appeal and not falling → `?`; otherwise a rise ≥ 1.5 st → `,`, a fall ≥ 1.5 st → `;`, else `-`. So `.` always means a fall to the bottom of the range, as in GAT 2. The classifier deliberately uses no text: recognised punctuation would raise agreement with the corpus but describes grammar, not pitch. Each final symbol's reason says how it was decided ("clear high rise", "clear fall to the bottom of the range" or "classified as …").

**Uncertain** final symbols: the classifier decided and was less than 55 % sure, or there were fewer than 6 pitch frames. Endings decided by clear pitch are never flagged.

**Pauses and lines.** Only a pause ≥ 1.5 s always ends a phrase; shorter pauses stay inside the line (`(.)`, `(-)`, `(--)`, `(---)`) unless other cues add up to a boundary. Pauses between phrases get their own line.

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

- **Rule-based first:** quick to build and fully transparent. Every symbol can be traced to a measurement and argued about, and it needs no labelled GAT 2 data, which doesn't exist in usable quantities for this design.
- **Praat measurements:** the standard tool in phonetics, with citable methods and settings.
- **Forced alignment instead of Whisper's timestamps:** Whisper's word times were badly off on the first test clip (see [§8](#8-how-it-was-built)).
- **Z-scores within the utterance:** make pitch, loudness and length comparable across recordings and speakers. The price: every clip has a "most prominent" syllable, even a flat one.
- **Weights 0.4 / 0.4 / 0.2:** a starting point that gives pitch and intensity equal weight and duration less, because duration is confounded with phrase-final lengthening. Not fitted to data.
- **Speaker-relative pitch height:** GAT 2's final pitch categories (rising to mid vs high, falling to mid vs low) are relative to the speaker's range.
- **Uncertainty flags:** point a human checker to borderline decisions, and keep the output honest about them.

## 8. How it was built

The engine was built in iterations, each tested on clips with a known answer:

1. **Prominence viewer first**, with Praat features and Whisper's words. **Problem:** Whisper's word timestamps squeezed 1.6 s of speech into 0–1.2 s. **Fix:** the MMS forced aligner.
2. **Problem:** the CTC aligner marks short spikes, not full word extents. **Fix:** close small gaps and extend the edges of the utterance ([§4.4](#44-word-timing-forced-alignment)).
3. **Problem:** Windows' text-to-speech ignored the stress markup, so the first test clips had no known stress. **Fix:** controlled stimuli made by Praat PSOLA resynthesis. One word at a time gets pitch × 1.35 (≈ +5 st), amplitude × 1.8 (≈ +5 dB) and duration × 1.3.
4. **GAT 2 module added**, then tested on new text-to-speech clips (a statement, two phrases with a pause, a short dialogue). That revealed three bugs:
   - **The aligner stretched a word across a 1.8 s pause** and onto the next word's onset, so the pause looked like part of a word. **Fix:** cut words at internal silences.
   - **F0 cleaning counted unvoiced frames as 0 Hz,** so the running median removed the last frames of every phrase, exactly where final pitch is measured. **Fix:** median over voiced frames only.
   - **Phrase-final creak** (a sudden one-frame drop to about 73 Hz) was read as a fall. **Fix:** drop short fragments after one-frame breaks at the edges of voicing.
5. **Problem:** text-to-speech doesn't produce a question rise on a single word. A first attempt, multiplying F0 upwards, cancelled out the original fall and produced a flat contour; the engine correctly called it level (`-`). **Fix:** replace the contour outright (100 → 112 → 95 → 155 Hz, a final rise of ≈ 8.5 st), which gives `oKAY?`.
6. **Uncertainty rules refined:** only thresholds that could actually flip a decision count, and missing values are handled safely.
7. **Scope set to English only.**
8. **Version 0.2.0, after a first look at real speech** (a TEDx talk):
   - **Problem:** capitals on the wrong syllable (`sciENtist`, `inspirING`), because the syllable was guessed from the audio. **Fix:** take the stressed syllable from the CMU Pronouncing Dictionary (`SCIentist`, `inSPIRing`).
   - **Problem:** far too many pitch-jump arrows in lively speech (five in one line). **Fix:** mark a jump only into the focus-accented word.
   - **Problem:** with `start`/`end`, pitch height was judged against the window alone. **Fix:** measure the speaker's median and range on the whole recording.
   - **One engine:** the web app now imports the engine from the helgat package instead of keeping its own copy.
9. **Version 0.3.0, after benchmarking** (against a human GAT 2 transcript and the Santa Barbara Corpus):
   - **Problem:** every pause ≥ 0.2 s started a new line, so conversation was over-split (boundary precision 42 % against GAT 2). **Fix:** a pause is now one weighted cue; the weights were tuned on 6 Santa Barbara recordings. On 5 held-out recordings boundary agreement rose from κ 0.57 to 0.66 (F1 0.63 → 0.72).
   - **Problem:** final pitch was measured inside the last syllable only and caught about 58 % of a movement. **Fix:** measure over the last 0.5 s, from the turning point to the end, with thresholds tuned on the same 6 recordings. On held-out data this changed little (κ 0.10 → 0.14): final pitch remains the weakest part.
   - **New option:** `cpu_threads` for speech recognition (a small speed gain; recognition isn't the slowest step).
10. **Version 0.4.0, final pitch.** Threshold tuning alone barely helped on real speech. A feature analysis on 2,331 phrase ends showed why: pitch separates the end classes only weakly in conversation (a pitch-only classifier reached held-out κ 0.12; adding timing and loudness, 0.22). So pitch now decides the clear cases and a small classifier the ambiguous ones; a classifier on its own never wrote `?`, even for a 10-semitone rise. Declination correction for accents and re-weighting the prominence score were tested too and didn't improve both the controlled and the real-speech checks, so they aren't used (declination correction exists as an option, switched off).
11. **Version 0.4.0, punctuation.** Up to here, recognised punctuation was one of the boundary cues, and the strongest. It encodes grammar as well as sound, so it would make "prosodic" annotation partly textual. It is now off by default (`use_punctuation=False`) and the prosodic cues were re-tuned without it (held-out boundary κ 0.37 → 0.40; with punctuation 0.66).

## 9. Testing so far

**Synthetic test clips.** The development tests use synthetic speech (Windows text-to-speech voices, some manipulated in Praat), because the right answer is known in advance. They are smoke tests made during development, and the code was adjusted on them. They show that the engine behaves as designed, not how accurate it is.

| Clip | Tests | Draft output |
|---|---|---|
| `t1`–`t5`: one word boosted in pitch, loudness and length | Accent placement | `I didn't take your car.` · `i ↑DIDn't take your car.` · `i didn't TAKE your car.` · `i didn't take YOUR car.` · `i didn't take your ↑CAR;` → accent on the boosted word in 5 of 5 |
| `t0`: neutral | No designed accent | `i DIDn't take your car.` (accent flagged uncertain) |
| `g2`: "Okay." | Falling final | `oKAY.` |
| `g5`: "Okay" with a constructed final rise | Rising final | `oKAY?` |
| `g3`: "Old men, and women." | Two phrases with a pause | `OLD men-` / `(---)` / `and WOMen.` |
| `g4`: dialogue with pauses | Phrases, pauses, question rise | See the example in [§6](#6-output-format) |

These synthetic clips were used during development and are no longer bundled. The regression tests (`pytest`) now use public-domain LibriVox speech and Praat-manipulated versions of it with known answers (`tests/data/CREDITS.md`): a final rise and a final fall of 8 semitones imposed on the same sentence (`instantly?` / `instantly.`) and a boosted word (`deGREES`).

**Real speech, informal check.** The engine was also run on a real recording, the talk "How to sound smart in your TEDx Talk" (Will Stephen, TEDxNewYork). Listening along, the author judged the transcription good overall. This was an informal check, not a blind comparison, and the talk is an easy case: a professional speaker on a studio microphone with clear, deliberately exaggerated intonation. One visible error: in fast speech (60–75 s), several phrases were merged into one line.

**Benchmarks (0.4.0, real speech, November 2026).** Agreement (Cohen's κ; 0 = chance, 1 = perfect). Prosody only (the default); with `use_punctuation=True` in brackets:

| | Human GAT 2 sample (86 s phone call) | Santa Barbara Corpus, 5 held-out recordings | Two experts, same audio |
|---|---|---|---|
| Phrase boundaries | 0.35 (0.44) | 0.40 (0.66) | 0.83 |
| Pauses | 0.27 | 0.53 | 0.84 |
| Focus accents | 0.21 | not marked in the corpus | |
| Final pitch | 0.16 (5 categories, 35 % correct, n = 20) | 0.20 (rising / continuing / final; 0.17 with punctuation) | 0.74 |

Punctuation from speech recognition was doing much of the phrasing work: without it, boundary agreement on held-out conversation falls from 0.66 to 0.40. It is therefore optional, since it reflects grammar as well as sound.

**Controlled tests on real voices.** Sentences from 6 LibriVox readers, with only one property changed in Praat (272 final-pitch, 816 accent and 168 pause versions):
- final pitch: an imposed rise or fall of ≥ 4 st gets the right direction in 93 % of cases, 2–3 st in 83 %; a near-level ending (±1 st) is recognised as level in only 27 % (usually written as a fall)
- accents: a word made more prominent becomes the accent in 71 % of cases when pitch, loudness and length are all raised strongly, 49 % for a pitch rise of 8 st alone, and 25–32 % for a loudness or length change alone
- pauses: an inserted silence of ≥ 0.2 s is always marked (when the word is recognised); shorter ones rarely

**Robustness** (changes against helgat's own output on the clean audio): MP3 at 32 kbps, other sample rates, volume changes and stereo leave most decisions unchanged (boundary κ ≥ 0.82 on the phone call). Noise matters: on the phone call, white noise at 30 dB SNR keeps boundaries at κ 0.82 but changes a third of the final-pitch symbols; at 10 dB SNR, or with background talk at 10 dB, the transcript falls apart. A telephone band (300–3400 Hz) mainly hurts accents (κ 0.30) and final pitch.

The Santa Barbara Corpus uses a related notation (Du Bois), calibrated against GAT 2 on a shared excerpt. Clear single-speaker speech scores better than conversation. The full benchmark reports are not part of this repository.

**Not done yet:** benchmarks on clean single-speaker recordings such as minimal pairs; a second human GAT 2 reference.

## 10. Known limitations

- **Accuracy is limited** (see [§9](#9-testing-so-far)): phrase boundaries and pauses agree moderately with human transcribers (boundaries better with `use_punctuation=True`), focus accents and final pitch only weakly (κ about 0.2). Near-level endings (within ±1 st) are usually written as falls. On real voices with a manipulated ending, movements of ≥ 4 st get the right direction in 93 % of cases.
- **Music** can still produce a made-up transcript (pure tones and noise are rejected).
- Prominence uses F0 **height**, not the shape of the pitch movement. There is no correction for declination (pitch drifting down over a phrase favours early words) or for phrase-final lengthening (favours last words).
- Syllables are acoustic (intensity peaks), so the count can be wrong; "didn't" often gets two.
- Which **word** carries the accent is decided acoustically; which **syllable** gets the capitals comes from the dictionary. A deliberately shifted stress ("I said EXport, not IMport") would therefore be written on the dictionary syllable. Splitting the written word still relies on hyphenation, which isn't the same as syllabification.
- The speaker's range comes from the audio the engine is given (the whole recording, when a window of it is transcribed). For a standalone one- or two-word clip, which is what a minimal-pair item is, that's unreliable. Fix: record each speaker's items in one file and transcribe them as windows, or add a reference recording per speaker.
- The pitch floor and ceiling are fixed at 60–500 Hz instead of being adapted to the speaker.
- One focus accent per phrase; no secondary accents.
- **Not marked:** lengthening `:`, loudness and tempo (`<<f>>`, `<<all>>` …), register, voice quality, breathing, laughter, overlap, latching.
- Whisper drops fillers, hesitations and repairs that GAT 2 keeps. It also adds punctuation, partly *from* the intonation and partly from grammar; it is removed from the output and used as a boundary cue only with `use_punctuation=True`.
- Single speaker only.

## 11. Alternatives

| Approach | Example | Compared with this engine |
|---|---|---|
| **Rule-based** (this engine) | — | Hand-set thresholds on Praat measurements |
| **Wavelet-based** | Suni, Šimko, Aalto & Vainio (2017); the Wavelet Prosody Toolkit | Also unsupervised. Estimates prominences and boundaries from a multi-scale continuous wavelet transform of the prosodic signal (in the toolkit, a combination of F0, energy and duration). Evaluated on the Boston University Radio News corpus. Candidate replacement for the prominence score and the boundary rule; final pitch and pauses would stay rule-based, giving a hybrid |
| **Supervised machine learning** | AuToBI (Rosenberg, 2010) | Classifiers trained on ToBI-labelled corpora. Outputs ToBI, not GAT 2. helgat uses supervised learning only for ambiguous final pitch |
| **End-to-end** | A speech LLM prompted to write GAT 2 | No explicit measurements, so the output can't be traced to evidence |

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

The first run downloads Whisper `base.en` (~145 MB) and the MMS aligner (~1.2 GB; CC BY-NC 4.0, non-commercial). `pyproject.toml` gives tested version ranges; the exact versions used for the numbers here were Python 3.12, torch 2.15, torchaudio 2.11, faster-whisper 1.2.1 and Parselmouth 0.4.7.

**Where things are in the code** (`src/helgat/speech2gat2/`):

| File | Contains |
|---|---|
| `engine.py` | `to_mono16k` (the one input path), `load_sound`, `recognize_words` (Whisper, non-speech filter, confidence), `align` (MMS in pieces via `_align_chunks`, plus word-edge fixes), `find_silences`, `find_nuclei`, `syllables_for_word`, `measure`, `score` (prominence), `analyze` (the whole acoustic pipeline), `WEIGHTS`, `MIN_DIP_DB` |
| `rules.py` | `THRESHOLDS`, `Track` (F0 cleaning and speaker range), `lexical_stress`, `spell_accent` (CAPS placement), `accent_scores`, `final_symbol`, `draft` (all GAT 2 rules), `to_text` |
| `contour.py` | The final-pitch classifier: `features`, `classify`, and its coefficients (`FEATURES`, `MEAN`, `SCALE`, `WEIGHTS`) |
| `api.py` | `transcribe` (input handling, the `start`/`end` window, times in source-audio seconds) and the result types `Transcript`, `Line`, `Symbol`, `WordInfo`, `SyllableInfo` |
| `cli.py` | the `speech2gat2` command |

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

Software: faster-whisper (SYSTRAN), torchaudio `MMS_FA`, Parselmouth, `pyphen`, `cmudict`, ffmpeg. Tested versions are listed in `README.md`.

*The Suni et al. (2017) entry was checked against the publisher's record; check the others against the originals before citing them.*
