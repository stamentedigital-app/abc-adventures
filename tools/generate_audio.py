# -*- coding: utf-8 -*-
"""
Genera los audios de pronunciación del libro
"ABC Coloring Adventures: English & French Edition".

Voces: Kokoro (modelo abierto, licencia Apache 2.0)
  - Inglés: af_heart (voz femenina, inglés de EE. UU.)
  - Francés: ff_siwis (voz femenina, francés)

Uso (desde la carpeta abc-adventures):
    python -m pip install -r tools/requirements.txt
    python tools/generate_audio.py            # genera los 136 audios en french/audio/
    python tools/generate_audio.py --check    # además revisa cada audio con reconocimiento de voz

La primera vez descarga el modelo de voz (unos 340 MB) en tools/models/.
"""
import argparse, json, os, sys, urllib.request, re, unicodedata, difflib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "french", "audio")
MODELS = os.path.join(HERE, "models")
FILES = {
    "kokoro-v1.0.onnx": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx",
    "voices-v1.0.bin": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
}
VOICE = {"en": ("af_heart", "en-us"), "fr": ("ff_siwis", "fr-fr")}
SPEED = 0.85      # un poco más lento que lo normal, para aprender
PAD = 0.25        # segundos de silencio al inicio y al final


def download():
    os.makedirs(MODELS, exist_ok=True)
    for name, url in FILES.items():
        path = os.path.join(MODELS, name)
        if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
            continue
        print("Descargando", name, "...")
        try:
            urllib.request.urlretrieve(url, path)
        except Exception as e:
            sys.exit(f"No se pudo descargar {name}: {e}\n"
                     "Revisa la página del proyecto kokoro-onnx en GitHub (sección de archivos del modelo) "
                     "y pon el archivo a mano en tools/models/.")


def to_mp3(samples, sr, path):
    import numpy as np, lameenc
    pad = np.zeros(int(sr * PAD), dtype=np.float32)
    x = np.concatenate([pad, samples.astype(np.float32), pad])
    peak = float(np.max(np.abs(x))) or 1.0
    x = x / peak * 0.89                       # mismo volumen en todos los audios
    pcm = (x * 32767).astype(np.int16).tobytes()
    enc = lameenc.Encoder()
    enc.set_bit_rate(96); enc.set_in_sample_rate(sr); enc.set_channels(1); enc.set_quality(2)
    data = enc.encode(pcm) + enc.flush()
    with open(path, "wb") as f:
        f.write(data)


def norm(s):
    s = unicodedata.normalize("NFKD", s.lower()).encode("ascii", "ignore").decode()
    s = s.replace("-", " ").replace("'", " ")
    return re.sub(r"[^a-z0-9 ]+", "", re.sub(r"\s+", " ", s)).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="revisar cada audio con reconocimiento de voz (Whisper)")
    ap.add_argument("--only", help="generar solo estos audios, separados por coma (ej. a-fr,b-fr)")
    ap.add_argument("--speed", type=float, default=SPEED)
    a = ap.parse_args()

    clips = json.load(open(os.path.join(HERE, "audio_list.json"), encoding="utf-8"))
    if a.only:
        want = set(a.only.split(","))
        clips = [c for c in clips if c["id"] in want]
    os.makedirs(OUT, exist_ok=True)

    download()
    from kokoro_onnx import Kokoro
    k = Kokoro(os.path.join(MODELS, "kokoro-v1.0.onnx"), os.path.join(MODELS, "voices-v1.0.bin"))
    for i, c in enumerate(clips, 1):
        voice, lang = VOICE[c["lang"]]
        samples, sr = k.create(c["text"], voice=voice, speed=a.speed, lang=lang)
        to_mp3(samples, sr, os.path.join(OUT, c["id"] + ".mp3"))
        print(f"[{i}/{len(clips)}] {c['id']}.mp3  ->  {c['text']}")

    if a.check:
        from faster_whisper import WhisperModel
        model = WhisperModel("small", device="cpu", compute_type="int8")
        bad = []
        print("\nRevisión con reconocimiento de voz:")
        for c in clips:
            if c["id"].startswith("letter-"):
                print(f"  ESCUCHAR  {c['id']:<20} (nombre de letra: revísalo de oído)")
                continue
            segs, _ = model.transcribe(os.path.join(OUT, c["id"] + ".mp3"), language=c["lang"], beam_size=5)
            heard = " ".join(s.text for s in segs).strip()
            score = difflib.SequenceMatcher(None, norm(heard), norm(c["expect"])).ratio()
            ok = score >= 0.75
            print(f"  {'OK      ' if ok else 'REVISAR '}  {c['id']:<20} esperado: {c['expect']!r:<28} oído: {heard!r}")
            if not ok:
                bad.append(c["id"])
        print("\nTodo bien." if not bad else "\nEscucha estos audios: " + ", ".join(bad))


if __name__ == "__main__":
    main()
