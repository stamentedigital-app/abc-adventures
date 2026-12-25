# -*- coding: utf-8 -*-
"""
Makes the pronunciation audio for
"ABC Coloring Adventures: English & French Edition with Audio Pronunciation".

For every clip it records several versions with open voices and keeps the one
that a speech recognizer (Whisper) understands best:
  - Kokoro (Apache 2.0): af_heart for English, ff_siwis for French
  - Piper fr_FR-siwis-medium for French (same SIWIS speaker as ff_siwis)

Usage (from the abc-adventures folder):
    python -m pip install -r tools/requirements.txt
    python tools/generate_audio.py --check
    python tools/generate_audio.py --check --only b-fr,number-2
The GitHub Action "Make pronunciation audio" runs this automatically.
"""
import argparse, json, os, re, unicodedata, difflib, wave, io, tempfile, urllib.request, pathlib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "french", "audio")
MODELS = os.path.join(HERE, "models")
KOKORO = {
    "kokoro-v1.0.onnx": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx",
    "voices-v1.0.bin": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
}
PIPER_FR = "fr_FR-siwis-medium"
PAD = 0.3
DIGITS = {"1": "un", "2": "deux", "3": "trois", "4": "quatre", "5": "cinq", "6": "six", "7": "sept", "8": "huit", "9": "neuf", "10": "dix"}
LETTER_ALIASES = {"letter-" + k: v for k, v in {
    "a": ["a", "ah"], "b": ["b", "be", "bee", "bay"], "c": ["c", "ce", "se", "ces", "ses"], "d": ["d", "de", "des"], "e": ["e", "eu", "euh"],
    "f": ["f", "effe", "ef"], "g": ["g", "ge", "j ai", "jai"], "h": ["h", "ache", "hache"], "i": ["i", "y", "il"], "j": ["j", "ji", "gi", "j y"],
    "k": ["k", "ka", "ca", "qu a"], "l": ["l", "elle", "el"], "m": ["m", "emme", "aime", "em"], "n": ["n", "enne", "haine", "en"], "o": ["o", "oh", "eau", "au"],
    "p": ["p", "pe", "pet", "pays"], "q": ["q", "ku", "cul", "qu"], "r": ["r", "erre", "air", "ere", "aire"], "s": ["s", "esse", "es"], "t": ["t", "te", "the", "tes"],
    "u": ["u", "eu", "hu"], "v": ["v", "ve", "vais", "vez"], "w": ["w", "double ve", "double v"], "x": ["x", "ixe", "ix", "icse"], "y": ["y", "i grec", "igrec"],
    "z": ["z", "zede", "zed"]}.items()}


def fetch(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 10000:
        return
    print("Downloading", os.path.basename(path), "...", flush=True)
    urllib.request.urlretrieve(url, path)


def norm(s):
    s = unicodedata.normalize("NFKD", s.lower()).encode("ascii", "ignore").decode()
    s = re.sub(r"\b(10|[1-9])\b", lambda m: DIGITS[m.group(1)], s)
    s = s.replace("-", " ").replace("'", " ")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", s)).strip()


def score(heard, clip):
    h = norm(heard)
    options = LETTER_ALIASES.get(clip["id"], []) + [clip["expect"]]
    return max(difflib.SequenceMatcher(None, h, norm(o)).ratio() for o in options)


def trim_and_pad(x, sr):
    import numpy as np
    x = x.astype(np.float32)
    env = np.abs(x)
    thr = max(float(env.max()) * 0.02, 1e-4)
    idx = np.where(env > thr)[0]
    if len(idx):
        a = max(0, idx[0] - int(sr * 0.03)); b = min(len(x), idx[-1] + int(sr * 0.08))
        x = x[a:b]
    pad = np.zeros(int(sr * PAD), dtype=np.float32)
    x = np.concatenate([pad, x, pad])
    peak = float(np.max(np.abs(x))) or 1.0
    return x / peak * 0.89


def to_mp3(x, sr, path):
    import numpy as np, lameenc
    enc = lameenc.Encoder()
    enc.set_bit_rate(96); enc.set_in_sample_rate(sr); enc.set_channels(1); enc.set_quality(2)
    data = enc.encode((x * 32767).astype(np.int16).tobytes()) + enc.flush()
    with open(path, "wb") as f:
        f.write(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="pick the best version with Whisper and report")
    ap.add_argument("--only", help="comma-separated clip ids")
    ap.add_argument("--whisper", default="medium")
    a = ap.parse_args()

    clips = json.load(open(os.path.join(HERE, "audio_list.json"), encoding="utf-8"))
    redo = os.path.join(HERE, "redo.txt")
    if not a.only and os.path.exists(redo) and open(redo).read().strip():
        a.only = ",".join(open(redo).read().split())
    if a.only:
        want = set(a.only.split(","))
        clips = [c for c in clips if c["id"] in want]
    os.makedirs(OUT, exist_ok=True); os.makedirs(MODELS, exist_ok=True)

    import numpy as np
    for n, u in KOKORO.items():
        fetch(u, os.path.join(MODELS, n))
    from kokoro_onnx import Kokoro
    kok = Kokoro(os.path.join(MODELS, "kokoro-v1.0.onnx"), os.path.join(MODELS, "voices-v1.0.bin"))

    piper = None
    try:
        from piper import PiperVoice, SynthesisConfig
        from piper.download_voices import download_voice
        if not os.path.exists(os.path.join(MODELS, PIPER_FR + ".onnx")):
            download_voice(PIPER_FR, pathlib.Path(MODELS))
        piper = PiperVoice.load(os.path.join(MODELS, PIPER_FR + ".onnx"))
    except Exception as e:
        print("Piper not available, using Kokoro only:", e, flush=True)

    def kokoro(text, lang, speed):
        voice, code = ("af_heart", "en-us") if lang == "en" else ("ff_siwis", "fr-fr")
        x, sr = kok.create(text, voice=voice, speed=speed, lang=code)
        return trim_and_pad(x, sr), sr

    def piper_say(text, ls):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            piper.synthesize_wav(text, w, syn_config=SynthesisConfig(length_scale=ls))
        buf.seek(0)
        with wave.open(buf, "rb") as r:
            sr = r.getframerate()
            x = np.frombuffer(r.readframes(r.getnframes()), dtype=np.int16).astype(np.float32) / 32768
        return trim_and_pad(x, sr), sr

    def candidates(c):
        t = c["text"]; bare = t.rstrip(" .!")
        out = [("kokoro-0.85", lambda: kokoro(t, c["lang"], 0.85))]
        for k, alt in enumerate(c.get("alts", [])):
            out.append((f"kokoro-alt{k}", lambda alt=alt: kokoro(alt, c["lang"], 0.85)))
            if c["lang"] == "fr" and piper:
                out.append((f"piper-alt{k}", lambda alt=alt: piper_say(alt, 1.15)))
        if c["lang"] == "fr" and piper:
            out.append(("piper-1.15", lambda: piper_say(t, 1.15)))
        out.append(("kokoro-1.0", lambda: kokoro(t, c["lang"], 1.0)))
        if c["lang"] == "fr" and piper:
            out.append(("piper-1.0", lambda: piper_say(t, 1.0)))
        if bare != t:
            out.append(("kokoro-0.9-bare", lambda: kokoro(bare, c["lang"], 0.9)))
        return out

    model = None
    if a.check:
        from faster_whisper import WhisperModel
        model = WhisperModel(a.whisper, device="cpu", compute_type="int8")

    resf = os.path.join(HERE, "audio_results.json")
    results = json.load(open(resf)) if os.path.exists(resf) else {}
    bad = []
    tmp = tempfile.mkdtemp()
    for i, c in enumerate(clips, 1):
        best = None
        for name, make in candidates(c):
            try:
                x, sr = make()
            except Exception as e:
                print("  ", c["id"], name, "failed:", e, flush=True)
                continue
            if not model:
                best = (1.0, name, x, sr, "")
                break
            p = os.path.join(tmp, "c.wav")
            with wave.open(p, "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
                w.writeframes((x * 32767).astype(np.int16).tobytes())
            segs, _ = model.transcribe(p, language=c["lang"], beam_size=5, condition_on_previous_text=False)
            heard = " ".join(s.text for s in segs).strip()
            sc = score(heard, c)
            if best is None or sc > best[0] + 1e-9:
                best = (sc, name, x, sr, heard)
            if sc >= 0.999:
                break
        sc, name, x, sr, heard = best
        to_mp3(x, sr, os.path.join(OUT, c["id"] + ".mp3"))
        ok = sc >= 0.8
        print(f"[{i}/{len(clips)}] {'OK    ' if ok else 'LISTEN'} {c['id']:<20} {name:<16} score {sc:.2f}  expected: {c['expect']!r:<26} heard: {heard!r}", flush=True)
        results[c["id"]] = {"engine": name, "score": round(sc, 2), "heard": heard, "expected": c["expect"]}
    if model:
        json.dump(results, open(resf, "w"), ensure_ascii=False, indent=1)
    allids = [c["id"] for c in json.load(open(os.path.join(HERE, "audio_list.json"), encoding="utf-8"))]
    bad = [i for i in allids if i in results and results[i]["score"] < 0.8]
    print("\nSUMMARY (all clips)")
    print(f"{len(allids) - len(bad)} of {len(allids)} clips understood clearly by the recognizer.")
    print("Listen to: " + (", ".join(bad) if bad else "none"))
    if piper:
        try:
            meta = json.load(open(os.path.join(MODELS, PIPER_FR + ".onnx.json")))
            print("Piper voice dataset:", meta.get("dataset"), "| language:", meta.get("language", {}).get("code"))
        except Exception:
            pass


if __name__ == "__main__":
    main()
