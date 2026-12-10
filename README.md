# HELGAT: Heuristic English Labeller for GAT Annotation of Talk

`helgat.speech2gat2` turns English speech into a **draft basic-level GAT 2 transcript** (Selting et al., 2009; Couper-Kuhlen & Barth-Weingarten, 2011): intonation phrases, focus accents, final pitch movements, pauses and pitch jumps. Every symbol comes with the measurement behind it.

> **Experimental research software.** Single speaker, English only, clean recordings. The output is a draft to check by ear, not a finished transcript; accuracy figures are under [Status](#status). Because of a model it downloads, helgat may only be used **non-commercially** ([Licensing](#licensing)).

```python
from helgat import speech2gat2

t = speech2gat2.transcribe("recording.wav")
print(t)
```

```
001   S:  execution KILLS instantly?
002       (-)
003       LIFE imprisonment kills by degrees.
004       (--)
005       who is the more huMANE executioner.
```

(From the test clip `tests/data/bet_execution.wav`, a public-domain LibriVox reading of Chekhov's *The Bet*.)

**The name:** **H**euristic, because its core rules and symbol mappings are explicit; **E**nglish, the language it handles; **L**abeller for **G**AT **A**nnotation, because it labels speech with GAT 2 symbols; and **T**alk, because GAT 2 is a system for transcribing talk-in-interaction.

## Contents

- [Status](#status)
- [Install](#install)
- [Quickstart](#quickstart)
- [API](#api)
- [GAT 2 symbols it produces](#gat-2-symbols-it-produces)
- [How it works](#how-it-works)
- [Command line](#command-line)
- [Limitations](#limitations)
- [Licensing](#licensing)
- [Development](#development)
- [Citing](#citing)

## Status

**Experimental (0.5.0).** Evaluated on **5 held-out conversational recordings** from the Santa Barbara Corpus of Spoken American English (`SBC017`, `SBC020`, `SBC036`, `SBC040`, `SBC052`; never used for training or model selection; Cohen's κ: 0 = chance, 1 = perfect; two expert transcribers agree at about 0.8):

| Held-out Santa Barbara Corpus (5 unseen recordings) | Agreement (95 % bootstrap CI) |
|---|---|
| Phrase boundaries (prosody only, default) | **κ 0.57** (0.48–0.65; F1 0.63, precision 73 %, recall 55 %; up from 0.40 in 0.4.0) |
| Phrase boundaries (`use_punctuation=True`) | **κ 0.70** (0.64–0.75; F1 0.75, precision 76 %, recall 73 %) |
| Pause presence | **κ 0.53** (0.48–0.58); pauses shorter than about 0.2 s are usually missed |
| Pause-length class (`< 0.2 s` micropause vs longer) | **κ 0.17** (0.11–0.27; accuracy 62 %) |
| Final pitch `? , - ; .` (collapsed to rising / continuing / final) | weak: **κ 0.17** (0.06–0.28; accuracy 51 % across 822 matched phrase ends; `0.17` with punctuation). Under the earlier pause-heavy boundary rule it was κ 0.20 across 501 mostly turn-final pauses: recovering 1.6× as many boundaries brings in harder, pause-free phrase-internal endings |
| Focus accents | not marked in the Santa Barbara Corpus |

**Development checks (inspected during development, not independent benchmarks):**
- *Single 86 s phone-call GAT 2 transcript (`SweetguyfromLaguna`, paired on identical recognised words):* phrase boundaries κ 0.54 prosody-only (`0.58` with punctuation; up from `0.37` and `0.47` in 0.4 baseline), pause presence κ 0.31, focus accents κ 0.35 (`0.33` with punctuation; up from `0.18` because cleaner phrase boundaries align one focus accent per phrase), 5-category final pitch κ −0.01 (20 % correct, n = 20 matched ends).
- *Controlled Praat manipulations across 6 LibriVox readers (full suite: 272 final-pitch, 831 accent and 168 pause clips):* imposed final rises/falls of ≥ 4 semitones get the right direction in **93 %** (149/160) of clips, 2–3 st in **83 %** (53/64), and near-level endings (±1 st) in **27 %** (13/48); a strongly boosted word takes the focus accent in **75 %** (47/63) of clips (**51 %**, 32/63 for +8 st pitch alone); inserted silences of ≥ 0.2 s are detected in **100 %** (85/85) of clips.

So: **phrasing and pauses are usable with checking; treat accents, pause-length classes and final pitch as rough guesses.** Full methodology, 6-fold tuning ablation and trade-offs are in [`METHOD.md`](METHOD.md#9-testing-so-far).

## Install

You need Python 3.10 or newer. For MP3, M4A, FLAC, OGG and other non-WAV formats you also need [ffmpeg](https://ffmpeg.org) on the PATH; WAV works without it.

```
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e .                      # from a clone of this repository
```

- **Smaller install:** on Linux, plain `pip` brings the CUDA build of PyTorch (several GB). For the CPU build, install PyTorch first: `pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu`.
- **First run:** the first transcription downloads two models once (about 1.35 GB: Whisper `base.en` ~145 MB, the MMS aligner ~1.2 GB) and loads them; a message is logged before each download. After that, a short clip takes a few seconds.
- **Jupyter:** select this environment as the notebook's kernel (in VS Code: *Select Kernel*), or register it once: `python -m ipykernel install --user --name helgat --display-name "Python (helgat)"`.

## Quickstart

```python
from helgat import speech2gat2

t = speech2gat2.transcribe("recording.wav")                       # the whole file
t                                                                 # in Jupyter: hover a symbol for its measurement
print(t)                                                          # plain GAT 2 text
t.explain()                                                       # every symbol with the measurement behind it

part = speech2gat2.transcribe("recording.mp3", start=3.2, end=5.0)  # only part of a recording

t.lines[0].text            # 'execution KILLS instantly?'
t.lines[0].symbols[-1]     # Symbol(text='?', kind='final', reason='final pitch rising high: …', uncertain=…, …)
t.asr_confidence           # how sure speech recognition was (mean word probability, 0–1)
t.to_dict()                # everything as plain Python data
t.to_json("recording.gat2.json")
```

A runnable notebook with outputs is in [`examples/quickstart.ipynb`](examples/quickstart.ipynb).

## API

### `speech2gat2.transcribe(audio, start=None, end=None, *, sample_rate=None, progress=None, cpu_threads=None, use_punctuation=False)`

| Parameter | Meaning |
|---|---|
| `audio` | A path to an audio file (WAV directly; other formats through ffmpeg), a NumPy array of samples, or a `parselmouth.Sound`. Every input is mixed to mono and resampled to 16 kHz the same way, so a WAV and a lossless FLAC of the same audio give the same result |
| `start`, `end` | Optional window in seconds. Only this part is transcribed, but all times in the result stay in seconds of the source audio, and the speaker's pitch range is measured on the whole recording. An `end` past the end of the audio is clamped |
| `sample_rate` | Sampling rate in Hz. Required for NumPy arrays: 1-D, or 2-D with channels (averaged). Floats are expected in [−1, 1]; integer arrays (e.g. int16 PCM) are scaled from their type's full range |
| `progress` | Optional callback `progress(step, frac=None, detail=None)`. Steps: `acoustics`, `load_asr`, `transcribe`, `load_aligner`, `align`, `syllables` |
| `cpu_threads` | CPU threads for speech recognition. Default: half the logical cores, between 4 and 8 |
| `use_punctuation` | Also use the speech recogniser's punctuation as a phrase-boundary cue. Boundaries then agree better with human transcribers, but punctuation reflects grammar as well as sound. Default: `False` (prosody only) |

**Returns** a `Transcript`.

**Raises:**
- `FileNotFoundError` if the file doesn't exist.
- `ValueError` for an invalid window, a missing `sample_rate`, a file that can't be decoded, or audio without voiced speech or recognised words. Pure tones and noise are dropped as non-speech, so they end here too (music can still produce a made-up transcript).
- `RuntimeError` if a non-WAV file needs ffmpeg and it isn't installed.

**Warns** (`UserWarning`) when speech recognition is unsure (mean word probability below 0.6), for example with non-English or very unclear speech: the draft is then unreliable.

**Long recordings** work in one call: forced alignment runs on pieces of about 30 s, cut between words. A 6-minute talk took about 2 minutes and 3.3 GB of memory on a laptop CPU.

**Repeated runs** in the same Python session give the same output (Whisper's sampling fallback uses a fixed seed). Separate sessions can recognise a few words differently, so the GAT 2 draft can differ slightly; save the transcript if you need exactly the same one again.

### `Transcript`

| Attribute or method | Meaning |
|---|---|
| `text` | The full GAT 2 transcript: numbered lines, speaker `S:` on the first line |
| `lines` | `list[Line]`, one per intonation phrase or pause line |
| `words` | `list[WordInfo]`: each word with timing, prominence and syllables |
| `start`, `end` | The analysed window, in seconds of the source audio |
| `speaker_f0_hz` | The speaker's median F0 over the whole recording |
| `asr_confidence` | Mean word probability from speech recognition (0–1) |
| `thresholds`, `weights` | The settings used (copies of `THRESHOLDS` and `WEIGHTS`) |
| `str(t)`, `print(t)` | The GAT 2 text |
| `t.explain()` | Prints the transcript, then every symbol with the measurement behind it; `(?)` marks uncertain decisions |
| `t.to_dict()`, `t.to_json(path=None)` | Everything as plain data or JSON (optionally saved to `path`) |
| `Transcript.from_json(path_or_string)`, `Transcript.from_dict(d)` | Load a saved transcript back. Store transcripts you will reuse: separate sessions can recognise a few words differently |
| Display in Jupyter | Rendered transcript: reasons on hover, uncertain symbols with a dotted underline |

### `Line`, `Symbol`, `WordInfo`, `SyllableInfo`

- **`Line`**: `number`, `text` (e.g. `"execution KILLS instantly?"`), `start`, `end`, `is_pause`, `symbols`.
- **`Symbol`**: `text`, `kind`, `reason` (the measurement; `None` for plain words), `uncertain`, `start`, `end`.
- **`WordInfo`**: `text`, `start`, `end`, `prominence`, `syllables`.
- **`SyllableInfo`**: `start`, `end`, `peak` (nucleus time), `f0_st` (max F0 in semitones relative to the speaker's median), `intensity_db`, `prominence`.

`Symbol.kind` is one of:

| Kind | Example |
|---|---|
| `word` | `execution` |
| `accent` | `KILLS`, `huMANE` (word with the focus accent; the accented syllable in capitals) |
| `final` | `?` `,` `-` `;` `.` |
| `pause` | `(.)` `(-)` `(--)` `(---)` `(1.8)` |
| `jump` | `↑` `↓` |

Constants: `speech2gat2.THRESHOLDS` (all decision thresholds), `speech2gat2.WEIGHTS` (prominence weights), `speech2gat2.__version__`.

## GAT 2 symbols it produces

| Symbol | Meaning | Decided from |
|---|---|---|
| new line | Intonation phrase boundary | A pause of at least 0.85 s, or a sequential prosodic boundary probability ≥ 0.45 combining pause duration, phoneme-normalised pre-boundary lengthening, post-boundary anacrusis, pitch reset, intensity/creak cues and multi-scale CWT boundary valleys (trained on 6 Santa Barbara Corpus recordings). Speech-recognition punctuation is added only with `use_punctuation=True` |
| `akZENT` | Focus accent | The word with the most prominent syllable of each phrase; capitals on its dictionary-stressed syllable (CMU Pronouncing Dictionary) |
| `?` | Final pitch rising high | A rise of at least 3.5 semitones ending in the top 60 % of the speaker's range, or a rising/level ending the classifier reads as an appeal |
| `,` | Rising to mid | A rise of at least 1.5 semitones |
| `-` | Level | A change smaller than 1.5 semitones |
| `;` | Falling to mid | Any other fall of at least 1.5 semitones |
| `.` | Falling low | A fall of at least 1.5 semitones ending in the bottom 10 % of the speaker's range |
| `(.)` `(-)` `(--)` `(---)` `(1.4)` | Pauses | Measured silence: under 0.2 s, 0.2–0.5 s, 0.5–0.8 s, 0.8–1.0 s, over 1.0 s (written as measured) |
| `↑` `↓` | Pitch jump (a fine-transcript symbol) | A step of at least 6 semitones into the accented word |

**Not marked:** secondary accents, lengthening `:`, loudness and tempo (`<<f>>`, `<<all>>` …), register, voice quality, breathing, laughter, overlap and latching.

## How it works

An acoustic-phonetic pipeline with two small prosodic classifiers trained on conversational data:

1. **Words:** Whisper `base.en` (faster-whisper); segments that are clearly not speech are dropped.
2. **Word timing:** re-timed with Meta's MMS forced aligner (in pieces of about 30 s for long audio), plus fixes for word edges and pauses.
3. **Measurements:** in Praat via Parselmouth: pitch (autocorrelation, 60–500 Hz), intensity, syllable nuclei (voiced intensity peaks, after de Jong & Wempe 2009) and silences.
4. **Prominence:** per syllable, `0.4·z(max F0) + 0.4·z(mean intensity) + 0.2·z(duration)`, z-scored within the utterance.
5. **Phrasing and rules:** a two-stage sequential prosodic detector (`phrasing.py`, combining Praat cues, phoneme-normalised lengthening after Wightman et al. 1992, and CWT boundary valleys after Suni et al. 2017) locates intonation-phrase boundaries; explicit rules and a 15-feature logistic regression (`contour.py`) assign GAT 2 symbols. Each symbol keeps its measurement and an uncertainty flag.

[`METHOD.md`](METHOD.md) documents every parameter, every rule, the 6-fold tuning ablation, limitations and references; [`training/README.md`](training/README.md) documents how to regenerate the learned weights from scratch.

## Command line

```
speech2gat2 recording.wav
speech2gat2 recording.mp3 --start 3.2 --end 5.0 --explain
speech2gat2 recording.wav --json recording.gat2.json
```

Errors (missing or undecodable file, no speech, missing ffmpeg) are printed as one line, with exit code 2.

## Limitations

- **Limited accuracy,** especially for final pitch (held-out κ 0.17 across 822 phrase ends; near-level endings are usually written as falls), pause-length classes (held-out κ 0.17) and focus accents (see [Status](#status)).
- **Scope:** single speaker, no overlapping talk, English only, clean recordings. Noise matters: even quiet background noise changes some decisions.
- **Pauses** shorter than about 0.2 s are usually not detected, although silences from 0.13 s count in principle.
- **Prominence** uses pitch height, not the shape of the pitch movement, and doesn't correct for declination or phrase-final lengthening; accents lean towards early words.
- **Syllables** are detected acoustically, so counts can be off ("didn't" often gets two). Capitals go on the dictionary-stressed syllable, so a deliberately shifted stress is not shown.
- **Pitch range** comes from the audio you pass in (the whole file, also when you use `start`/`end`). For a standalone one- or two-word clip it is unreliable; keep a speaker's items in one file and use windows.
- The pitch floor and ceiling are fixed at 60–500 Hz rather than adapted to the speaker.
- Whisper drops fillers, hesitations and repairs that GAT 2 would keep, and may adapt words to more standard spelling.
- **Lossy formats:** MP3 or OGG versions of a recording can give slightly different symbols than the WAV, because the compression changes the audio.

## Licensing

- **helgat's code:** [AGPL-3.0-or-later](LICENSE). Two of its dependencies, Parselmouth and the `cmudict` package, are GPL-3.0-or-later.
- **The MMS forced-aligner model** that helgat downloads at runtime is **CC BY-NC 4.0: non-commercial use only.** helgat can therefore only be used for non-commercial purposes such as research, teaching or personal use.
- **Other components:** Whisper and faster-whisper are MIT; PyTorch, torchaudio and NumPy are BSD-style; pyphen is GPL/LGPL/MPL. The CMU Pronouncing Dictionary *data* is BSD-style, but the `cmudict` Python package is GPL-3.0-or-later.
- **Phrase-boundary and final-pitch classifiers:** trained on 6 recordings of the Santa Barbara Corpus of Spoken American English (Du Bois et al., CC BY-ND 3.0 US). Only learned numerical weights are shipped, no corpus data (`training/`).
- **Test audio:** public-domain LibriVox recordings ([`tests/data/CREDITS.md`](tests/data/CREDITS.md)).

See [`NOTICE.md`](NOTICE.md) for the full list.

## Development

```
pip install -e ".[dev]"
python -m pytest                        # needs the models (downloaded on first use)
python tests/data/make_clips.py         # rebuild the test clips from LibriVox (network + ffmpeg)
```

The tests run on public-domain speech plus Praat-manipulated versions with known answers. Their expected transcripts are regression values: they pin today's behaviour, not accuracy. Tested on Windows 11 with Python 3.12 (torch 2.15, torchaudio 2.11); Linux and macOS should work but haven't been tested yet.

```
helgat/
├── pyproject.toml
├── README.md, METHOD.md            usage; full technical description
├── LICENSE, NOTICE.md              AGPL-3.0-or-later; model and dependency licences
├── CHANGELOG.md, CONTRIBUTING.md, CITATION.cff
├── src/helgat/speech2gat2/
│   ├── __init__.py                 public API
│   ├── api.py                      transcribe() and the result types
│   ├── engine.py                   loading, words, timing, syllables, prominence
│   ├── phrasing.py                 two-stage prosodic + CWT boundary detector
│   ├── contour.py                  phrase-final pitch classifier
│   ├── rules.py                    GAT 2 decision rules and thresholds
│   └── cli.py                      the speech2gat2 command
├── training/                       reproducible weight training and 6-fold CV ablation
├── tests/                          test_transcribe.py, test_accuracy.py, test_phrasing.py; data/
└── examples/quickstart.ipynb
```

## Citing

See [`CITATION.cff`](CITATION.cff). Please also cite GAT 2 (Selting et al., 2009; Couper-Kuhlen & Barth-Weingarten, 2011).

## References

- Couper-Kuhlen, E., & Barth-Weingarten, D. (2011). A system for transcribing talk-in-interaction: GAT 2. *Gesprächsforschung, 12*, 1–51.
- de Jong, N. H., & Wempe, T. (2009). Praat script to detect syllable nuclei and measure speech rate automatically. *Behavior Research Methods, 41*(2), 385–390.
- Selting, M., et al. (2009). Gesprächsanalytisches Transkriptionssystem 2 (GAT 2). *Gesprächsforschung, 10*, 353–402.
- Suni, A., Šimko, J., Aalto, D., & Vainio, M. (2017). Hierarchical representation and estimation of prosody using continuous wavelet transform. *Computer Speech & Language, 45*, 123–136.
- Wightman, C. W., Shattuck-Hufnagel, S., Ostendorf, M., & Price, P. J. (1992). Segmental durations in the vicinity of prosodic phrase boundaries. *Journal of the Acoustical Society of America, 91*(3), 1707–1717.

More in [`METHOD.md`](METHOD.md#13-references).
