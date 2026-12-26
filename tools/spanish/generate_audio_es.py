# -*- coding: utf-8 -*-
"""
Makes the audio for the English-Spanish color guide of
"ABC Coloring Adventures: Bilingual Edition" (folder es/).

For every clip it records several versions with the open Kokoro voices (Apache 2.0)
and keeps the one that a speech recognizer (Whisper) understands best:
  - af_heart for English
  - ef_dora for Spanish, with Latin American pronunciation (espeak-ng "es-419")

Usage (from the abc-adventures folder):
    python -m pip install -r tools/requirements.txt
    python tools/spanish/generate_audio_es.py --check
    python tools/spanish/generate_audio_es.py --check --only b-es,number-2
The GitHub Action "Make Spanish audio" runs this automatically.
"""
import argparse, json, os, re, unicodedata, difflib, wave, tempfile, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "es", "audio")
MODELS = os.path.join(ROOT, "tools", "models")
KOKORO = {
    "kokoro-v1.0.onnx": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx",
    "voices-v1.0.bin": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
}
PAD = 0.3
DIGITS = {"1": "uno", "2": "dos", "3": "tres", "4": "cuatro", "5": "cinco", "6": "seis", "7": "siete", "8": "ocho", "9": "nueve", "10": "diez"}
DIGITS_EN = {"1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine", "10": "ten"}
LETTER_ALIASES = {"letter-" + k: v for k, v in {
    "a": ["a", "ah", "ha"], "b": ["b", "be", "ve"], "c": ["c", "ce", "se", "si"], "d": ["d", "de"], "e": ["e", "eh", "he", "y"],
    "f": ["f", "efe"], "g": ["g", "ge", "je", "he"], "h": ["h", "hache", "ache"], "i": ["i", "y", "hi"], "j": ["j", "jota"],
    "k": ["k", "ka", "ca", "que"], "l": ["l", "ele"], "m": ["m", "eme"], "n": ["n", "ene"], "nn": ["n", "ene", "ene", "enie", "ene"],
    "o": ["o", "oh", "ho"], "p": ["p", "pe"], "q": ["q", "cu", "ku", "qu"], "r": ["r", "erre", "ere"], "s": ["s", "ese", "es"],
    "t": ["t", "te"], "u": ["u", "uh", "hu"], "v": ["v", "ve", "be", "uve"], "w": ["w", "doble ve", "doble v", "doble u"],
    "x": ["x", "equis"], "y": ["y", "ye", "i griega"], "z": ["z", "zeta", "seta", "ceta"]}.items()}


def fetch(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 10000:
        return
    print("Downloading", os.path.basename(path), "...", flush=True)
    urllib.request.urlretrieve(url, path)


def norm(s, lang="es"):
    s = s.lower().replace("ñ", "nn")
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    d = DIGITS if lang == "es" else DIGITS_EN
    s = re.sub(r"\b(10|[1-9])\b", lambda m: d[m.group(1)], s)
    s = s.replace("-", " ").replace("'", " ")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", s)).strip()


def score(heard, clip):
    h = norm(heard, clip["lang"])
    options = LETTER_ALIASES.get(clip["id"], []) + [clip["expect"]]
    return max(difflib.SequenceMatcher(None, h, norm(o, clip["lang"])).ratio() for o in options)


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

    def kokoro(text, lang, speed, code=None, phonemes=False):
        voice, dcode = ("af_heart", "en-us") if lang == "en" else ("ef_dora", "es-419")
        x, sr = kok.create(text, voice=voice, speed=speed, lang=code or dcode, is_phonemes=phonemes)
        return trim_and_pad(x, sr), sr

    # Whisper often mishears a lone syllable ("e", "te", "sí"). Short clips are also checked
    # after a short lead-in sentence in the same voice, so the recognizer has some context.
    CARRIER = {"letter": "Esta es la letra", "number": "El número", "es": "Escucha", "en": "Listen"}
    carrier_audio = {}
    def carrier_for(c):
        kind = "letter" if c["id"].startswith("letter-") else "number" if c["id"].startswith("number-") else c["lang"]
        if kind not in carrier_audio:
            x, sr = kokoro(CARRIER[kind] + ",", c["lang"], 0.9)
            carrier_audio[kind] = (x[: -int(sr * PAD * 0.7)], sr)
        return CARRIER[kind], carrier_audio[kind]

    def candidates(c):
        t = c["text"]; bare = t.strip(" .!¡¿?")
        out = []
        if c.get("phonemes"):
            out.append(("phon-0.85", lambda: kokoro(c["phonemes"], c["lang"], 0.85, phonemes=True)))
            out.append(("phon-1.0", lambda: kokoro(c["phonemes"], c["lang"], 1.0, phonemes=True)))
        out.append(("dora-0.85", lambda: kokoro(t, c["lang"], 0.85)))
        for k, alt in enumerate(c.get("alts", [])):
            out.append((f"alt{k}-0.85", lambda alt=alt: kokoro(alt, c["lang"], 0.85)))
        out.append(("dora-1.0", lambda: kokoro(t, c["lang"], 1.0)))
        if bare != t:
            out.append(("bare-0.9", lambda: kokoro(bare, c["lang"], 0.9)))
        out.append(("dora-0.75", lambda: kokoro(t, c["lang"], 0.75)))
        if c["lang"] == "es":
            out.append(("es-0.85", lambda: kokoro(t, c["lang"], 0.85, "es")))
        return out

    model = None
    if a.check:
        from faster_whisper import WhisperModel
        model = WhisperModel(a.whisper, device="cpu", compute_type="int8")

    resf = os.path.join(HERE, "audio_results.json")
    results = json.load(open(resf)) if os.path.exists(resf) else {}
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
            def hear(audio):
                p = os.path.join(tmp, "c.wav")
                with wave.open(p, "wb") as w:
                    w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
                    w.writeframes((audio * 32767).astype(np.int16).tobytes())
                segs, _ = model.transcribe(p, language=c["lang"], beam_size=5, condition_on_previous_text=False)
                return " ".join(s.text for s in segs).strip()
            heard = hear(x)
            sc = score(heard, c)
            if sc < 0.8 and len(norm(c["expect"]).split()) <= 2:
                ctext, (cx, csr) = carrier_for(c)
                if csr == sr:
                    h2 = hear(np.concatenate([cx, x]))
                    n2 = norm(h2, c["lang"]); nc = norm(ctext, c["lang"])
                    rest = n2[len(nc):].strip() if n2.startswith(nc) else n2
                    s2 = score(rest, c)
                    if s2 > sc:
                        sc, heard = s2, f"[{ctext}] {h2}"
            if best is None or sc > best[0] + 1e-9:
                best = (sc, name, x, sr, heard)
            if sc >= 0.999:
                break
        sc, name, x, sr, heard = best
        to_mp3(x, sr, os.path.join(OUT, c["id"] + ".mp3"))
        ok = sc >= 0.8
        print(f"[{i}/{len(clips)}] {'OK    ' if ok else 'LISTEN'} {c['id']:<20} {name:<12} score {sc:.2f}  expected: {c['expect']!r:<26} heard: {heard!r}", flush=True)
        results[c["id"]] = {"engine": name, "score": round(sc, 2), "heard": heard, "expected": c["expect"]}
    if model:
        json.dump(results, open(resf, "w"), ensure_ascii=False, indent=1)
    allids = [c["id"] for c in json.load(open(os.path.join(HERE, "audio_list.json"), encoding="utf-8"))]
    bad = [i for i in allids if i in results and results[i]["score"] < 0.8]
    print("\nSUMMARY (all clips)")
    print(f"{len(allids) - len(bad)} of {len(allids)} clips understood clearly by the recognizer.")
    print("Listen to: " + (", ".join(bad) if bad else "none"))


if __name__ == "__main__":
    main()
