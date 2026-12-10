# Notices

helgat is free software: you can redistribute it and/or modify it under the terms of the GNU Affero General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version (see `LICENSE`). It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY.

## Models downloaded at runtime

helgat doesn't bundle any model. On first use, two models are downloaded and cached:

| Model | Used for | Licence |
|---|---|---|
| **MMS forced aligner** (Meta, via torchaudio `MMS_FA`) | Word timing | **CC BY-NC 4.0: non-commercial use only** |
| Whisper `base.en` (OpenAI, converted by SYSTRAN for faster-whisper) | Speech recognition | MIT |

Because of the aligner's licence, **helgat as a whole can only be used for non-commercial purposes** (research, teaching, personal use), even though helgat's own code is AGPL.

## Dependencies

| Package | Licence |
|---|---|
| praat-parselmouth (Praat in Python) | GPL-3.0-or-later |
| cmudict (Python package) | GPL-3.0-or-later; the CMU Pronouncing Dictionary data itself is BSD-style |
| pyphen | GPL-2.0+ / LGPL-2.1+ / MPL-1.1 (tri-licensed) |
| faster-whisper, CTranslate2 | MIT |
| torch, torchaudio, NumPy | BSD-style |
| ffmpeg (external program, not a Python dependency) | LGPL/GPL, depending on the build |

## Learned parameters

`src/helgat/speech2gat2/phrasing.py` and `src/helgat/speech2gat2/contour.py` contain small numerical weight arrays fitted on 6 recordings of the Santa Barbara Corpus of Spoken American English (Du Bois et al., 2000–2005; CC BY-ND 3.0 US; see `training/README.md`). No corpus audio or transcript text is distributed.

## Test audio

The clips in `tests/data` are cut from public-domain LibriVox recordings; see `tests/data/CREDITS.md`.
