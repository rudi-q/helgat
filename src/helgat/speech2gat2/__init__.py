"""speech2gat2: draft basic-level GAT 2 transcripts from English speech.

    from helgat import speech2gat2
    t = speech2gat2.transcribe("clip.wav")              # whole file
    t = speech2gat2.transcribe("clip.mp3", start=3.2, end=5.0)
    print(t)
    t.explain()

Experimental: accuracy has not yet been validated against human GAT 2 transcripts.
"""

from .api import Line, Symbol, SyllableInfo, Transcript, WordInfo, transcribe
from .engine import WEIGHTS
from .rules import THRESHOLDS

__version__ = "0.4.0.dev0"

__all__ = [
    "transcribe",
    "Transcript",
    "Line",
    "Symbol",
    "WordInfo",
    "SyllableInfo",
    "THRESHOLDS",
    "WEIGHTS",
    "__version__",
]
