# Test audio: sources and licences

All test audio is cut from **public-domain LibriVox recordings** ("All LibriVox recordings are in the public domain"). The archive.org item is licensed under the Creative Commons Public Domain mark. No attribution is legally required, but the readers and sources are credited here with thanks.

| File | Source | Reader | What was done |
|---|---|---|---|
| `bet_execution.wav` | Anton Chekhov, *The Bet*, in LibriVox *Short Story Collection 004*: <https://archive.org/details/stories_004_librivox> (`bet_chekhov_wsc_64kb.mp3`) | William Kuhn | Cut 81.45–94.25 s, converted to 16 kHz mono WAV |
| `bet_why.wav` | same recording | William Kuhn | Cut 203.65–214.35 s, converted |
| `letter.wav` | Edna Ferber, *Long Distance*, same collection (`long_distance_ferber_ehb_64kb.mp3`) | LibriVox volunteer (file code `ehb`) | Cut 217.35–232.95 s, converted |
| `execution_rise.wav` | *The Bet*, 81.6–83.45 s ("Execution kills instantly.") | William Kuhn | Praat PSOLA resynthesis: the last 0.45 s of voicing glides 8 semitones **up** |
| `execution_fall.wav` | same excerpt | William Kuhn | The same, gliding 8 semitones **down** |
| `degrees_boost.wav` | *The Bet*, 83.42–85.7 s ("Life imprisonment kills by degrees.") | William Kuhn | "degrees" boosted: pitch ×1.42 (+6 st), loudness ×2 (+6 dB), 30 % longer |

`make_clips.py` downloads the recordings and rebuilds every file above.
