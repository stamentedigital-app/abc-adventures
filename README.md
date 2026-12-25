# ABC Adventures Studio – audio pages

Static pages for GitHub Pages, used by the QR codes printed in the books.

- `french/` – audio app for *ABC Coloring Adventures: English & French Edition with Audio Pronunciation*: a kids' area (tap & listen, Find it! game, colors, numbers) and a parents' area (word list, alphabet, printables). No ads, no accounts, no cookies, no tracking.
- `french/audio/` – the 136 MP3 files. They are made automatically by the GitHub Action **Make pronunciation audio** (`.github/workflows/audio.yml`) with the open Kokoro voices (Apache 2.0) and checked with Whisper; the report is saved in `tools/audio_check.txt`.
- Until the audio files exist, the page reads the words with the device's own voice.

Make the audio on your own computer instead:

    python -m pip install -r tools/requirements.txt
    python tools/generate_audio.py --check

Test locally:

    python -m http.server 8000     # then open http://localhost:8000/french/

Voice credits: Kokoro TTS (Apache 2.0); Piper voice fr_FR-siwis-medium, trained on the SIWIS French Speech Synthesis Database (Idiap Research Institute, CC BY 4.0) and the Hi-Fi TTS dataset (CC BY 4.0).
