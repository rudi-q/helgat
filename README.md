# HELGAT: Heuristic English Labeller for GAT Annotation of Talk

`helgat.speech2gat2` turns English speech into a **draft basic-level GAT 2 transcript** (Selting et al., 2009; Couper-Kuhlen & Barth-Weingarten, 2011): intonation phrases, focus accents, final pitch movements, pauses and pitch jumps. Every symbol comes with the measurement behind it.

```python
from helgat import speech2gat2

t = speech2gat2.transcribe("clip.wav")
print(t)
```

```
001   S:  pizza again toNIGHT?
002       (1.8)
003       I had pizza yesterday.
004       (2.3)
005       FINE.
006       (-)
007       LET'S do thai.
```

**The name:** **H**euristic, because it is rule-based; **E**nglish, the language it handles; **L**abeller for **G**AT **A**nnotation, because it labels speech with GAT 2 symbols; and **T**alk, because GAT 2 is a system for transcribing talk-in-interaction.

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
- [Tested with](#tested-with)
- [Development](#development)

## Status

**Experimental (0.3.0).**

- Accuracy has **not yet been validated** against human GAT 2 transcripts.
- Benchmarked against human transcriptions (κ: 0 = chance, 1 = perfect): phrase boundaries κ 0.66 and pauses κ 0.53 on held-out conversational recordings (two experts agree at about 0.8); focus accents κ 0.19 and final pitch about chance against a human GAT 2 transcript. Treat accents and final pitch as rough guesses.
- Treat the output as a draft to check by ear, not as a finished transcript.

## Install

Local install. You need Python 3.10 or newer, and `ffmpeg` on the PATH for MP3, M4A and other compressed formats (WAV works without it).

From this folder:

```
uv venv ~/.venvs/helgat --python 3.12
uv pip install --python ~/.venvs/helgat/Scripts/python.exe -e ".[dev]" \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
```

The extra index installs the CPU build of PyTorch, which is much smaller. Plain `pip install -e ".[dev]"` inside any virtual environment works too.

- **First run:** the first transcription downloads the models once (about 1.3 GB: Whisper `base.en` ~145 MB and the MMS aligner ~1.2 GB) and loads them, which takes around 30 s. After that, a short clip takes a few seconds.
- **Jupyter:** pick `~/.venvs/helgat` as the notebook's kernel or interpreter (in VS Code: *Select Kernel*). Optionally, register it once so it appears by name in any Jupyter:
  `~/.venvs/helgat/Scripts/python.exe -m ipykernel install --user --name helgat --display-name "Python (helgat)"`

## Quickstart

```python
from helgat import speech2gat2

t = speech2gat2.transcribe("clip.wav")                       # the whole file
t                                                            # in Jupyter: hover a symbol for its measurement
print(t)                                                     # plain GAT 2 text
t.explain()                                                  # every symbol with the measurement behind it

part = speech2gat2.transcribe("clip.mp3", start=3.2, end=5.0)  # only part of a recording

t.lines[0].text            # 'pizza again toNIGHT?'
t.lines[0].symbols[-1]     # Symbol(text='?', kind='final', reason='final pitch rising high: …', uncertain=False, …)
t.to_dict()                # everything as plain Python data
t.to_json("clip.gat2.json")
```

A runnable notebook with outputs is in [`examples/quickstart.ipynb`](examples/quickstart.ipynb).

## API

### `speech2gat2.transcribe(audio, start=None, end=None, *, sample_rate=None, progress=None)`

| Parameter | Meaning |
|---|---|
| `audio` | A path to an audio file (WAV directly; MP3, M4A and others through ffmpeg), a NumPy array of samples, or a `parselmouth.Sound` |
| `start`, `end` | Optional window in seconds. Only this part is transcribed, but all times in the result stay in seconds of the source audio. An `end` past the end of the audio is clamped |
| `sample_rate` | Sampling rate in Hz. Required when `audio` is a NumPy array (1-D, or 2-D with channels, which are averaged) |
| `progress` | Optional callback `progress(step, frac=None, detail=None)`. Steps: `acoustics`, `load_asr`, `transcribe`, `load_aligner`, `align`, `syllables` |

**Returns** a `Transcript`. **Raises** `FileNotFoundError` if the file doesn't exist, and `ValueError` for an invalid window, a missing `sample_rate`, a recording without voiced speech or without recognised words.

Words come from Whisper `base.en` (English only) and are re-timed by forced alignment, so the input needs no transcript.

### `Transcript`

| Attribute or method | Meaning |
|---|---|
| `text` | The full GAT 2 transcript: numbered lines, speaker `S:` on the first line |
| `lines` | `list[Line]`, one per intonation phrase or pause line |
| `words` | `list[WordInfo]`: each word with timing, prominence and syllables |
| `start`, `end` | The analysed window, in seconds of the source audio |
| `speaker_f0_hz` | The speaker's median F0 in the window |
| `thresholds`, `weights` | The settings used (copies of `THRESHOLDS` and `WEIGHTS`) |
| `str(t)`, `print(t)` | The GAT 2 text |
| `t.explain()` | Prints the transcript, then every symbol with the measurement behind it; `(?)` marks uncertain decisions |
| `t.to_dict()`, `t.to_json(path=None)` | Everything as plain data or JSON (optionally saved to `path`) |
| Display in Jupyter | Rendered transcript: reasons on hover, uncertain symbols with a dotted underline |

### `Line`, `Symbol`, `WordInfo`, `SyllableInfo`

- **`Line`**: `number`, `text` (e.g. `"pizza again toNIGHT?"`), `start`, `end`, `is_pause`, `symbols`.
- **`Symbol`**: `text`, `kind`, `reason` (the measurement; `None` for plain words), `uncertain`, `start`, `end`.
- **`WordInfo`**: `text`, `start`, `end`, `prominence`, `syllables`.
- **`SyllableInfo`**: `start`, `end`, `peak` (nucleus time), `f0_st` (max F0 in semitones relative to the speaker's median), `intensity_db`, `prominence`.

`Symbol.kind` is one of:

| Kind | Example |
|---|---|
| `word` | `pizza` |
| `accent` | `toNIGHT` (word with the focus accent; the accented syllable in capitals) |
| `final` | `?` `,` `-` `;` `.` |
| `pause` | `(.)` `(-)` `(--)` `(---)` `(1.8)` |
| `jump` | `↑` `↓` |

Constants: `speech2gat2.THRESHOLDS` (all decision thresholds), `speech2gat2.WEIGHTS` (prominence weights), `speech2gat2.__version__`.

## GAT 2 symbols it produces

| Symbol | Meaning | Decided from |
|---|---|---|
| new line | Intonation phrase boundary | A pause of at least 1.5 s, or a combination of cues: a shorter pause, final lengthening, a pitch reset and punctuation from speech recognition (weights tuned on real conversation) |
| `akZENT` | Focus accent | The word with the most prominent syllable of each phrase; capitals on its dictionary-stressed syllable (CMU Pronouncing Dictionary) |
| `?` | Final pitch rising high | A rise of at least 3.5 semitones ending in the top 60 % of the speaker's range |
| `,` | Rising to mid | A rise of at least 1.5 semitones |
| `-` | Level | A change smaller than 1.5 semitones |
| `;` | Falling to mid | A fall of at least 1.5 semitones ending above 20 % of the range |
| `.` | Falling low | A fall of at least 1.5 semitones ending at or below 20 % of the range |
| `(.)` `(-)` `(--)` `(---)` `(1.4)` | Pauses | Measured silence: under 0.2 s, 0.2–0.5 s, 0.5–0.8 s, 0.8–1.0 s, over 1.0 s (written as measured) |
| `↑` `↓` | Pitch jump (a fine-transcript symbol) | A step of at least 6 semitones into the accented word |

**Not marked:** secondary accents, lengthening `:`, loudness and tempo (`<<f>>`, `<<all>>` …), register, voice quality, breathing, laughter, overlap and latching.

## How it works

A rule-based acoustic-phonetic pipeline. Nothing about prosody is learned from data:

1. **Words:** Whisper `base.en` (faster-whisper).
2. **Word timing:** re-timed with Meta's MMS forced aligner, plus fixes for word edges and pauses.
3. **Measurements:** in Praat via Parselmouth: pitch (autocorrelation, 60–500 Hz), intensity, syllable nuclei (voiced intensity peaks, after de Jong & Wempe 2009) and silences.
4. **Prominence:** per syllable, `0.4·z(max F0) + 0.4·z(mean intensity) + 0.2·z(duration)`, z-scored within the utterance.
5. **Rules:** hand-set thresholds turn the measurements into the symbols above. Each symbol keeps its measurement and an uncertainty flag.

[`METHOD.md`](METHOD.md) documents every parameter, every rule, the design rationale, how the engine was built and tested, its limitations, alternatives and references.

## Command line

```
speech2gat2 clip.wav
speech2gat2 clip.mp3 --start 3.2 --end 5.0 --explain
speech2gat2 clip.wav --json clip.gat2.json
```

## Limitations

- Limited accuracy, especially for final pitch (about chance) and focus accents (see Status and METHOD.md §9).
- Prominence uses pitch height, not the shape of the pitch movement, and doesn't correct for declination or phrase-final lengthening.
- Syllables are detected acoustically, so counts can be off ("didn't" often gets two). Capitals go on the dictionary-stressed syllable, so a deliberately shifted stress is not shown.
- The speaker's pitch range comes from the audio you pass in (the whole file, also when you use `start`/`end`). For a standalone one- or two-word clip it is unreliable; keep a speaker's items in one file and use windows.
- The pitch floor and ceiling are fixed at 60–500 Hz rather than adapted to the speaker.
- Single speaker, English only. Whisper drops fillers, hesitations and repairs that GAT 2 would keep.

## Licensing

There is no `LICENSE` file yet: this is a local package. Settle the licence before sharing it, because the dependencies impose conditions:

- **Parselmouth** is GPL-3.0, so a published version would most likely need to be GPL-3.0 as well.
- The **MMS forced-alignment model** is CC BY-NC 4.0: **non-commercial use only**.
- **Whisper** (the model) and **faster-whisper** are MIT.
- **PyTorch / torchaudio** are BSD-style; **pyphen** is GPL 2+/LGPL 2.1+/MPL 1.1; the **CMU Pronouncing Dictionary** (`cmudict`) is BSD-style.

## Tested with

Python 3.12.3 on Windows 11 · praat-parselmouth 0.4.7 · faster-whisper 1.2.1 · torch 2.15.0+cpu · torchaudio 2.11.1+cpu · numpy 2.5.4 · pyphen 0.18.1 · cmudict 1.1.3 · ffmpeg (2025 build).

## Development

```
python -m pytest     # regression tests on the synthetic clips in tests/data (~15 s once the models are cached)
```

```
helgat/
├── pyproject.toml
├── README.md
├── METHOD.md                       full technical description
├── src/helgat/speech2gat2/
│   ├── __init__.py                 public API
│   ├── api.py                      transcribe() and the result types
│   ├── engine.py                   words, timing, syllables, prominence
│   ├── rules.py                    GAT 2 decision rules and thresholds
│   └── cli.py                      the speech2gat2 command
├── tests/                          test_transcribe.py, data/*.wav
└── examples/quickstart.ipynb
```

## References

- Couper-Kuhlen, E., & Barth-Weingarten, D. (2011). A system for transcribing talk-in-interaction: GAT 2. *Gesprächsforschung, 12*, 1–51.
- de Jong, N. H., & Wempe, T. (2009). Praat script to detect syllable nuclei and measure speech rate automatically. *Behavior Research Methods, 41*(2), 385–390.
- Selting, M., et al. (2009). Gesprächsanalytisches Transkriptionssystem 2 (GAT 2). *Gesprächsforschung, 10*, 353–402.

More in [`METHOD.md`](METHOD.md#15-references).
