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
13. [Questions your supervisors may ask](#13-questions-your-supervisors-may-ask)
14. [Thesis paragraph (draft)](#14-thesis-paragraph-draft)
15. [References](#15-references)

---

## 1. In one paragraph

The engine is a **rule-based (knowledge-based) acoustic-phonetic pipeline** that turns a recording into a draft of a **basic-level GAT 2** transcript. Neural models are used only for the **word layer**: Whisper recognizes the words and Meta's MMS aligner finds when each word starts and ends. Everything **prosodic** is measured with classic signal processing in Praat (pitch, intensity, duration, silences) and converted into GAT 2 symbols by **hand-set thresholds**. Nothing about prosody is learned from data. Every symbol in the output carries the measurement that produced it and a flag when the decision is uncertain.

**Short label for the thesis:** *rule-based automatic GAT 2 from acoustic measurements.* It is **not** wavelet-based (see [§11](#11-alternatives)).

## 2. What kind of method it is

| Property | Value |
|---|---|
| Type | Rule-based / heuristic (knowledge-based) |
| Learning | Unsupervised: no labelled training data, nothing trained on GAT 2 or ToBI |
| Determinism | Same audio and same model versions give the same output |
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

Non-WAV input is converted with ffmpeg to 16 kHz mono WAV. WAV files are read directly and mixed to mono.

### 4.2 Acoustic analysis (Praat via Parselmouth)

- **F0:** Praat's autocorrelation method (`To Pitch (ac)`; Boersma, 1993), time step 10 ms, floor 60 Hz, ceiling 500 Hz, all other settings at Praat defaults.
- **Reference F0:** the median of all voiced frames (Hz). When only a window of a recording is transcribed (`start`/`end`), it is measured on the whole recording. Pitch values are expressed in semitones relative to it: st = 12 · log2(f / f_ref).
- **Intensity:** Praat `To Intensity`, minimum pitch 100 Hz, time step 5 ms. Values below (maximum − 50 dB) are raised to that floor, so digital silence doesn't produce extreme values.

### 4.3 Words

- faster-whisper (a CTranslate2 implementation of Whisper; Radford et al., 2023), model `base.en`, int8 on CPU, word timestamps on, language English.

### 4.4 Word timing: forced alignment

Whisper's own word timestamps were too coarse (see [§8](#8-how-it-was-built)), so the words are re-timed:

- **Aligner:** torchaudio `MMS_FA`, a wav2vec 2.0-based CTC aligner from Meta's MMS project (Pratap et al., 2024). Text is romanized first: lower case, `ß` → `ss`, accents stripped, only a–z and the apostrophe kept. Words with nothing left keep Whisper's times.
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

A frame is silent when its intensity is below max(5th percentile + 6 dB, 90th percentile − 25 dB) of the clip. A run of silent frames counts as a **pause** if it lasts at least **0.13 s**; shorter silences are treated as stop closures. Each pause is assigned to the word boundary it falls in: between the last syllable nucleus of one word and the first nucleus of the next.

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
| **New line** (intonation phrase boundary after a word) | A pause ≥ 1.5 s. Otherwise a cue score ≥ 1.0, adding up: a shorter pause +0.6; final syllable ≥ 1.4 × the clip's median syllable duration +0.7; pitch reset ≥ 3 st (mean of the first 3 voiced frames of the next word minus the last 3 of this word, each within 0.15 s of the boundary) +0.7; punctuation from speech recognition after the word +1.2. So a pause alone no longer ends a phrase, while recognised punctuation alone does | The pause is < 2.0 s, or the cue score is < 1.5 |
| `akZENT` focus accent | The word containing the most prominent syllable of the phrase (one per phrase). CAPS go on that word's **lexically stressed syllable**, looked up in the CMU Pronouncing Dictionary (first pronunciation listed; primary stress). The written word is split into that many syllables with `pyphen` en_US hyphenation or a vowel-group split. Words not in the dictionary fall back to the acoustically most prominent syllable | Its lead over the next syllable is < 0.30 z, or no written split has the right number of syllables |
| `?` rising high | Final rise ≥ 3.5 st **and** the end is at ≥ 40 % of the speaker's range | Close to a threshold (below) |
| `,` rising to mid | Rise ≥ 1.5 st (and not `?`) | Close to a threshold |
| `-` level | Change between −1.5 and +1.5 st | Close to a threshold |
| `;` falling to mid | Fall ≥ 1.5 st, end above 20 % of the range | Close to a threshold |
| `.` falling low | Fall ≥ 1.5 st, end at or below 20 % of the range | Close to a threshold |
| `(.)` `(-)` `(--)` `(---)` `(1.4)` | Measured pause: < 0.2 s · 0.2–0.5 s · 0.5–0.8 s · 0.8–1.0 s · > 1.0 s written as measured | Micropause (< 0.2 s) |
| `↑` / `↓` before the accented word | Only the focus-accented word can carry one: the median F0 of its first syllable differs by ≥ 6 st from the previous syllable's (syllables with ≥ 3 voiced frames, within the phrase) | The step is < 8 st |

**Final pitch, in detail.** It is measured over the last 0.5 s of voiced speech in the phrase (cleaned F0, semitones). *End* = median of the last 3 frames. The movement is measured from its turning point: *fall* = end minus the 95th percentile of the frames before the end, *rise* = end minus their 5th percentile, and whichever is larger in size is the *change*. *Height* = position of the end in the speaker's range. With fewer than 4 frames, `-` is written as a placeholder and flagged. (Until 0.2.0 the change was the difference between the medians of the first and last fifth of the final syllable, which caught only about 58 % of a real movement.)

**"Close to a threshold"** means any of the following:
- The change is within 0.7 st of ±1.5 st.
- For rises: the change is within 0.7 st of 3.5 st (when the end is high enough for that to matter), or the end height is within 0.08 of 40 %.
- For falls: the end height is within 0.08 of 20 %.
- There are fewer than 6 frames.

**Pauses and lines.** Only a pause ≥ 1.5 s always ends a phrase; shorter pauses stay inside the line (`(.)`, `(-)`, `(--)`, `(---)`) unless other cues add up to a boundary. Pauses between phrases get their own line.

## 6. Output format

- One intonation phrase per line, numbered `001`, `002` …, with the speaker label `S:` on the first line (single speaker).
- Words in lower case with ASR punctuation removed. The final pitch symbol is attached to the last word (`car.`); `↑` and `↓` are attached to the following word (`↑CAR`).
- Every symbol carries a `reason` (the measurement behind it) and an `uncertain` flag. In a Jupyter notebook the transcript renders with the reason on hover and uncertain symbols underlined; `Transcript.explain()` prints every symbol with its reason.

Example (synthetic test dialogue):

```
001   S:  pizza again toNIGHT?
002       (1.8)
003       I had pizza yesterday.
004       (2.3)
005       FINE.
006       (-)
007       LET'S do thai.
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

`g4`, `g5` and `t4` are bundled in `tests/data/` and checked by the regression tests (`pytest`).

**Real speech, informal check.** The engine was also run on a real recording, the talk "How to sound smart in your TEDx Talk" (Will Stephen, TEDxNewYork). Listening along, the author judged the transcription good overall. This was an informal check, not a blind comparison, and the talk is an easy case: a professional speaker on a studio microphone with clear, deliberately exaggerated intonation. One visible error: in fast speech (60–75 s), several phrases were merged into one line.

**Benchmarks (0.3.0).** Agreement (Cohen's κ; 0 = chance, 1 = perfect):

| | Human GAT 2 sample (86 s phone call) | Santa Barbara Corpus, 5 held-out recordings | Two experts, same audio |
|---|---|---|---|
| Phrase boundaries | 0.32 | 0.66 | 0.83 |
| Pauses | 0.36 | 0.53 | 0.84 |
| Focus accents | 0.19 | not marked in the corpus | |
| Final pitch | ≈ 0 (chance) | 0.14 (rising / continuing / final) | 0.74 |

The Santa Barbara Corpus uses a related notation (Du Bois), calibrated against GAT 2 on a shared excerpt. Clear single-speaker speech scores better than conversation. Full reports: the benchmark folder of the thesis project.

**Not done yet:** benchmarks on clean single-speaker recordings such as minimal pairs; a second human GAT 2 reference.

## 10. Known limitations

- **Accuracy is limited** (see [§9](#9-testing-so-far)): phrase boundaries and pauses agree moderately with human transcribers, focus accents weakly, and final pitch hardly better than chance.
- Prominence uses F0 **height**, not the shape of the pitch movement. There is no correction for declination (pitch drifting down over a phrase favours early words) or for phrase-final lengthening (favours last words).
- Syllables are acoustic (intensity peaks), so the count can be wrong; "didn't" often gets two.
- Which **word** carries the accent is decided acoustically; which **syllable** gets the capitals comes from the dictionary. A deliberately shifted stress ("I said EXport, not IMport") would therefore be written on the dictionary syllable. Splitting the written word still relies on hyphenation, which isn't the same as syllabification.
- The speaker's range comes from the audio the engine is given (the whole recording, when a window of it is transcribed). For a standalone one- or two-word clip, which is what a minimal-pair item is, that's unreliable. Fix: record each speaker's items in one file and transcribe them as windows, or add a reference recording per speaker.
- The pitch floor and ceiling are fixed at 60–500 Hz instead of being adapted to the speaker.
- One focus accent per phrase; no secondary accents.
- **Not marked:** lengthening `:`, loudness and tempo (`<<f>>`, `<<all>>` …), register, voice quality, breathing, laughter, overlap, latching.
- Whisper drops fillers, hesitations and repairs that GAT 2 keeps. It also adds punctuation partly *from* the intonation (used here only as a weak boundary cue, and removed from the output).
- Single speaker only.

## 11. Alternatives

| Approach | Example | Compared with this engine |
|---|---|---|
| **Rule-based** (this engine) | — | Hand-set thresholds on Praat measurements |
| **Wavelet-based** | Suni, Šimko, Aalto & Vainio (2017); the Wavelet Prosody Toolkit | Also unsupervised. Estimates prominences and boundaries from a multi-scale continuous wavelet transform of the prosodic signal (in the toolkit, a combination of F0, energy and duration). Evaluated on the Boston University Radio News corpus. Candidate replacement for the prominence score and the boundary rule; final pitch and pauses would stay rule-based, giving a hybrid |
| **Supervised machine learning** | AuToBI (Rosenberg, 2010) | Classifiers trained on ToBI-labelled corpora. Outputs ToBI, not GAT 2 |
| **End-to-end** | A speech LLM prompted to write GAT 2 | No explicit measurements, so the output can't be traced to evidence |

## 12. Reproducing it

```
# once: an environment outside any synced folder, then an editable install of this package
uv venv ~/.venvs/helgat --python 3.12
uv pip install --python ~/.venvs/helgat/Scripts/python.exe -e ".[dev]" \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
```

```python
from helgat import speech2gat2
t = speech2gat2.transcribe("tests/data/g4_pizza_dialogue.wav")
t.explain()   # the transcript, then every symbol with the measurement behind it
```

Command line: `speech2gat2 tests/data/g4_pizza_dialogue.wav --explain`. Tests: `python -m pytest`.

The first run downloads Whisper `base.en` (~145 MB) and the MMS aligner (~1.2 GB). Tested versions are listed in `README.md`.

**Where things are in the code** (`src/helgat/speech2gat2/`):

| File | Contains |
|---|---|
| `engine.py` | `load_sound`, `recognize_words` (Whisper), `align` (MMS + word-edge fixes), `find_silences`, `find_nuclei`, `syllables_for_word`, `measure`, `score` (prominence), `analyze` (the whole acoustic pipeline), `WEIGHTS`, `MIN_DIP_DB` |
| `rules.py` | `THRESHOLDS`, `Track` (F0 cleaning and speaker range), `ortho_syllables` (CAPS placement), `draft` (all GAT 2 rules), `to_text` |
| `api.py` | `transcribe` (input handling, the `start`/`end` window, times in source-audio seconds) and the result types `Transcript`, `Line`, `Symbol`, `WordInfo`, `SyllableInfo` |
| `cli.py` | the `speech2gat2` command |

## 13. Questions your supervisors may ask

**"How did you build it?"**
As a Python pipeline: Whisper and the MMS aligner give the words and their timing, Praat (through Parselmouth) gives pitch, intensity and syllable measurements, and hand-set rules turn those into GAT 2 symbols. It was built in iterations, each tested on synthetic clips with known answers; each round fixed the problems those tests revealed ([§8](#8-how-it-was-built)).

**"Why rule-based, and not our wavelet method or a trained model?"**
There's no labelled GAT 2 data to train a model on, and rules are transparent: every symbol shows the measurement behind it. The wavelet method is the planned second method for prominence and boundaries, and I'd welcome your advice on using the toolkit.

**"How do you define prominence? Where do the weights come from?"**
A weighted sum of z-scores within the utterance: 0.4 maximum F0, 0.4 mean intensity, 0.2 duration. The weights are a starting point, not fitted. I know it uses pitch height rather than movement and doesn't correct for declination or final lengthening.

**"How are syllables found?"**
Voiced intensity peaks separated by dips of at least 2 dB, inside each aligned word, after de Jong & Wempe (2009).

**"How do you decide between `?` and `,`, or `;` and `.`?"**
By the F0 change over the final syllable (≥ 1.5 st counts as movement; ≥ 3 st plus an end in the top 40 % of the range is "rising high") and by where the pitch ends in the speaker's range. The range currently comes from the clip itself, which is unreliable for short clips; the fix is a reference recording per speaker.

**"How accurate is it?"**
It hasn't been measured yet. It behaves as designed on synthetic test clips, and on a real TEDx talk the output looked good while I listened along, but that was an informal check. I'll compare it with my own GAT 2 transcription of every item, symbol by symbol, with Cohen's kappa.

**"What about pitch-tracking errors?"**
Praat's autocorrelation method with a 60–500 Hz range, then a median filter against octave jumps and removal of short creaky fragments at the edges of voicing. A speaker-adapted floor and ceiling would be better.

**"Doesn't Whisper bias the input?"**
Whisper drops fillers and adds punctuation partly from the intonation. The engine uses that punctuation only as a weak phrase-boundary cue and strips it from the output. In the experiment, the plain baseline should use the same Whisper words without punctuation, so the conditions differ only in prosody.

**"Why not AuToBI or another ToBI tool?"**
They produce ToBI labels and are trained on American English corpora. ToBI categories don't map one-to-one onto GAT 2's, and GAT 2 is the notation this thesis tests.

**"Which GAT 2 level does it produce?"**
The basic level, plus `↑` `↓` from the fine level. Lengthening, loudness, tempo and voice quality aren't measured yet, so I expect little benefit on the irony items (part of H3).

**"Is it reproducible?"**
Yes. It's deterministic, the code and thresholds are under version control, and the package versions are pinned.

## 14. Thesis paragraph (draft)

> Automatic GAT 2 annotations were generated with a rule-based acoustic pipeline. Word boundaries were obtained by forced alignment with the MMS aligner (Pratap et al., 2024). Fundamental frequency (autocorrelation method; Boersma, 1993) and intensity were extracted in Praat via Parselmouth (Jadoul et al., 2018), and syllable nuclei were located as voiced intensity peaks (after de Jong & Wempe, 2009). Each syllable's prominence was computed as a weighted sum of within-utterance z-scores of maximum F0, mean intensity and duration. Hand-set thresholds then mapped these measurements to basic-level GAT 2 symbols: intonation phrase boundaries (pauses, pre-boundary lengthening, F0 reset), one focus accent per phrase (the most prominent syllable), the final pitch movement (the F0 change over the final syllable in semitones, and its end point relative to the speaker's range), and pauses (measured silences mapped to GAT 2 duration categories).

Words come from Whisper (`base.en`); the aligner re-times them.

## 15. References

- Boersma, P. (1993). Accurate short-term analysis of the fundamental frequency and the harmonics-to-noise ratio of a sampled sound. *Proceedings of the Institute of Phonetic Sciences, University of Amsterdam, 17*, 97–110.
- Boersma, P., & Weenink, D. *Praat: doing phonetics by computer* [Computer software]. https://www.praat.org
- Couper-Kuhlen, E., & Barth-Weingarten, D. (2011). A system for transcribing talk-in-interaction: GAT 2. *Gesprächsforschung, 12*, 1–51.
- Carnegie Mellon University. *The CMU Pronouncing Dictionary* (version 0.7b) [Data set]. http://www.speech.cs.cmu.edu/cgi-bin/cmudict
- de Jong, N. H., & Wempe, T. (2009). Praat script to detect syllable nuclei and measure speech rate automatically. *Behavior Research Methods, 41*(2), 385–390.
- Jadoul, Y., Thompson, B., & de Boer, B. (2018). Introducing Parselmouth: A Python interface to Praat. *Journal of Phonetics, 71*, 1–15.
- Pratap, V., et al. (2024). Scaling speech technology to 1,000+ languages. *Journal of Machine Learning Research, 25*.
- Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2023). Robust speech recognition via large-scale weak supervision. *Proceedings of ICML 2023*.
- Rosenberg, A. (2010). AuToBI: A tool for automatic ToBI annotation. *Proceedings of Interspeech 2010*.
- Selting, M., et al. (2009). Gesprächsanalytisches Transkriptionssystem 2 (GAT 2). *Gesprächsforschung, 10*, 353–402.
- Suni, A., Šimko, J., Aalto, D., & Vainio, M. (2017). Hierarchical representation and estimation of prosody using continuous wavelet transform. *Computer Speech & Language, 45*, 123–136.

Software: faster-whisper (SYSTRAN), torchaudio `MMS_FA`, Parselmouth, `pyphen`, `cmudict`, ffmpeg. Tested versions are listed in `README.md`.

*Check every reference against the original before it goes into the thesis. The Suni et al. (2017) entry was verified on 2026-11-10; the others are from memory.*
