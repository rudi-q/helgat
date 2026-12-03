# Reproducing the learned weights (`phrasing.py` and `contour.py`)

Only two components of `helgat.speech2gat2` contain learned parameters:

1. **`src/helgat/speech2gat2/phrasing.py`** — the two-stage prosodic phrase-boundary detector (`S1_*`, `S2_*`, `DEFAULT_THRESHOLD`), trained on acoustic + Continuous Wavelet Transform (CWT) inter-word gap features without ASR punctuation.
2. **`src/helgat/speech2gat2/contour.py`** — the 3-class phrase-final pitch classifier (`MEAN`, `SCALE`, `WEIGHTS`), a convex L2 multinomial logistic regression over 15 acoustic phrase-end features.

Both models are trained strictly on the **6 tuning recordings** of the Santa Barbara Corpus of Spoken American English (Du Bois et al., 2000–2005). No corpus audio or transcript text is distributed in this repository; only the fitted numerical weights are shipped.

## Corpus split

The 11 benchmarked SBCSAE recordings are divided into a fixed recording-disjoint split (each half includes a phone call, a monologue-like talk, and multi-party conversations):

- **Tuning / training (`TUNE`, 6 recordings):** `SBC005`, `SBC007`, `SBC025`, `SBC028`, `SBC041`, `SBC043`
- **Held-out evaluation (`TEST`, 5 recordings):** `SBC017`, `SBC020`, `SBC036`, `SBC040`, `SBC052` (never accessed by the scripts in `training/`)

## Data layout

Obtain the SBCSAE audio (`.wav`) and transcripts (`.trn`) from the UCSB / LDC release and convert the audio to 16 kHz mono WAV:

```bash
mkdir -p ~/benchmark-data/sbcsae/wav16
for f in /path/to/sbcsae/wav/*.wav; do
    ffmpeg -y -loglevel error -i "$f" -ac 1 -ar 16000 ~/benchmark-data/sbcsae/wav16/"$(basename "$f")"
done
```

Expected directory structure (configurable via `--wav-dir`, `--trn-dir`, `--cache-dir`, or `SBC_DATA`):

```text
$SBC_DATA/
├── wav16/               # SBC005.wav, SBC007.wav, ... (16 kHz mono PCM)
├── TRN/                 # SBC005.trn, SBC007.trn, ... (Latin-1 Du Bois transcripts)
└── helgat_cache_v04/    # optional cached ~45 s window word alignments (created automatically if absent)
```

## Regenerating and verifying the weights

All random seeds and solver settings are fixed (`SEED_S1 = 0`, `SEED_S2 = 1`, `OMP_NUM_THREADS = 1`; convex L2 logistic regression initialized at zero for `contour.py`).

From a clone of this repository with `helgat` installed (`pip install -e .`):

```bash
# Regenerate and write weights into phrasing.py and contour.py:
python training/train_models.py \
    --wav-dir ~/benchmark-data/sbcsae/wav16 \
    --trn-dir ~/benchmark-data/sbcsae/TRN \
    --cache-dir ~/benchmark-data/sbcsae/helgat_cache_v04 \
    --write

# Verify that the committed weights match the regenerated weights bit-for-bit:
python training/train_models.py \
    --wav-dir ~/benchmark-data/sbcsae/wav16 \
    --trn-dir ~/benchmark-data/sbcsae/TRN \
    --cache-dir ~/benchmark-data/sbcsae/helgat_cache_v04 \
    --check
```

> **Determinism note:** If `--cache-dir` already contains the cached Whisper + MMS word alignments, weight generation is 100% deterministic down to 6 decimal places. If `--cache-dir` does not exist yet, `sbc_io.py` runs Whisper (`base.en`) and MMS forced alignment first and caches the window JSONs; minor floating-point differences in multi-threaded ASR across machines can shift a few recognised words when building a fresh cache.

## Running the 6-fold recording-disjoint ablation

To reproduce the 6-fold recording-disjoint cross-validation ablation table on `SBC TUNE` reported in `METHOD.md`:

```bash
python training/ablation_cv.py \
    --wav-dir ~/benchmark-data/sbcsae/wav16 \
    --trn-dir ~/benchmark-data/sbcsae/TRN \
    --cache-dir ~/benchmark-data/sbcsae/helgat_cache_v04
```
