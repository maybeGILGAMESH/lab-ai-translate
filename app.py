"""Real-time Whisper Speech-to-Text + Translation + TTS Service.

Pipeline: Whisper (speech→text) → NLLB-200 (translate) → edge-tts (speak)

Usage:
    python app.py                        # turbo model, port 8765
    python app.py --model large-v3       # large-v3 model
    python app.py --port 9000            # custom port
"""

import argparse
import asyncio
import gc
import io
import json
import logging
import re
import tempfile
import time
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import edge_tts
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
    AutoTokenizer,
    pipeline,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
TRANSCRIPTS_DIR = BASE_DIR / "transcripts"
TRANSCRIPTS_DIR.mkdir(exist_ok=True)
TTS_CACHE_DIR = BASE_DIR / "tts_cache"
TTS_CACHE_DIR.mkdir(exist_ok=True)

WHISPER_PATHS = {
    "turbo": Path.home() / "ruslan" / "whisper_large3_turbo",
    "large-v3": Path.home() / "ruslan" / "whisper_large3",
}

NLLB_PATH = Path.home() / "ruslan" / "nllb-200-distilled-600M"

SAMPLE_RATE = 16000
TTS_PROXY = "http://127.0.0.1:12334"

# NLLB language codes (BCP-47 → NLLB flores200)
LANG_TO_NLLB = {
    "ru": "rus_Cyrl", "en": "eng_Latn", "de": "deu_Latn", "fr": "fra_Latn",
    "es": "spa_Latn", "zh": "zho_Hans", "ja": "jpn_Jpan", "ko": "kor_Hang",
    "ar": "arb_Arab", "uk": "ukr_Cyrl", "pt": "por_Latn", "it": "ita_Latn",
    "tr": "tur_Latn", "hi": "hin_Deva", "pl": "pol_Latn", "nl": "nld_Latn",
    "cs": "ces_Latn", "sv": "swe_Latn", "ka": "kat_Geor", "he": "heb_Hebr",
    "vi": "vie_Latn", "th": "tha_Thai", "id": "ind_Latn", "ro": "ron_Latn",
}

# edge-tts voice per target language
LANG_TO_VOICE = {
    "ru": "ru-RU-DmitryNeural", "en": "en-US-GuyNeural", "de": "de-DE-ConradNeural",
    "fr": "fr-FR-HenriNeural", "es": "es-ES-AlvaroNeural", "zh": "zh-CN-YunxiNeural",
    "ja": "ja-JP-KeitaNeural", "ko": "ko-KR-InJoonNeural", "ar": "ar-SA-HamedNeural",
    "uk": "uk-UA-OstapNeural", "pt": "pt-BR-AntonioNeural", "it": "it-IT-DiegoNeural",
    "tr": "tr-TR-AhmetNeural", "hi": "hi-IN-MadhurNeural", "pl": "pl-PL-MarekNeural",
    "nl": "nl-NL-MaartenNeural", "cs": "cs-CZ-AntoninNeural", "sv": "sv-SE-MattiasNeural",
}

HALLUCINATION_PATTERNS = re.compile(
    r"(субтитр|subtitles?\s+(by|made|created)|"
    r"редактор|корректор|продолжение\s+след|"
    r"подписывайтесь|subscribe|thanks?\s+for\s+watching|"
    r"amara\.org|DimaTorzok|А\.Семкин|А\.Егорова|"
    r"transcribed\s+by|translated\s+by|"
    r"www\.|\.com|\.org|\.ru)",
    re.IGNORECASE,
)

app = FastAPI(title="Lab AI RUDN Translate")

# --- Whisper globals ---
whisper_pipe = None
current_whisper = None
_whisper_loading = False

# --- NLLB globals ---
nllb_model = None
nllb_tokenizer = None
nllb_device = None


def load_whisper(model_name: str):
    global whisper_pipe, current_whisper, _whisper_loading

    if _whisper_loading:
        raise RuntimeError("Whisper is already loading")

    model_path = WHISPER_PATHS.get(model_name)
    if not model_path or not model_path.exists():
        raise ValueError(f"Whisper model not found: {model_name} -> {model_path}")

    _whisper_loading = True
    try:
        if whisper_pipe is not None:
            logger.info("Unloading Whisper '%s'...", current_whisper)
            del whisper_pipe
            whisper_pipe = None
            current_whisper = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        logger.info("Loading Whisper '%s' from %s ...", model_name, model_path)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32

        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            str(model_path), torch_dtype=dtype, low_cpu_mem_usage=True,
        ).to(device)
        processor = AutoProcessor.from_pretrained(str(model_path))

        whisper_pipe = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            torch_dtype=dtype,
            device=device,
        )
        whisper_pipe.model.generation_config.forced_decoder_ids = None
        current_whisper = model_name

        vram = torch.cuda.memory_allocated() / 1024 / 1024 if device == "cuda" else 0
        logger.info("Whisper '%s' loaded on %s (VRAM: %.0f MB)", model_name, device, vram)
    finally:
        _whisper_loading = False


def load_nllb():
    global nllb_model, nllb_tokenizer, nllb_device

    if not NLLB_PATH.exists():
        logger.warning("NLLB model not found at %s — translation disabled", NLLB_PATH)
        return

    logger.info("Loading NLLB-200 from %s ...", NLLB_PATH)
    nllb_device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if nllb_device == "cuda" else torch.float32

    nllb_tokenizer = AutoTokenizer.from_pretrained(str(NLLB_PATH))
    nllb_model = AutoModelForSeq2SeqLM.from_pretrained(
        str(NLLB_PATH), torch_dtype=dtype, low_cpu_mem_usage=True,
    ).to(nllb_device)

    vram = torch.cuda.memory_allocated() / 1024 / 1024 if nllb_device == "cuda" else 0
    logger.info("NLLB-200 loaded on %s (total VRAM: %.0f MB)", nllb_device, vram)


def translate_text(text: str, src_lang: str, tgt_lang: str) -> str:
    """Translate text using NLLB-200."""
    if nllb_model is None or nllb_tokenizer is None:
        return ""
    if src_lang == tgt_lang:
        return ""

    src_nllb = LANG_TO_NLLB.get(src_lang, "eng_Latn")
    tgt_nllb = LANG_TO_NLLB.get(tgt_lang, "eng_Latn")

    nllb_tokenizer.src_lang = src_nllb
    inputs = nllb_tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    inputs = {k: v.to(nllb_device) for k, v in inputs.items()}

    tgt_token_id = nllb_tokenizer.convert_tokens_to_ids(tgt_nllb)

    with torch.no_grad():
        output = nllb_model.generate(
            **inputs,
            forced_bos_token_id=tgt_token_id,
            max_new_tokens=256,
        )

    translated = nllb_tokenizer.decode(output[0], skip_special_tokens=True)
    return translated.strip()


async def synthesize_speech(text: str, lang: str) -> bytes:
    """Generate TTS audio via edge-tts. Returns MP3 bytes."""
    voice = LANG_TO_VOICE.get(lang, "en-US-GuyNeural")
    communicate = edge_tts.Communicate(text, voice, proxy=TTS_PROXY)

    buf = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            buf.write(chunk["data"])
    return buf.getvalue()


# --- Audio processing helpers ---

def _audio_rms(audio_np: np.ndarray) -> float:
    return float(np.sqrt(np.mean(audio_np ** 2)))


def _is_hallucination(text: str) -> bool:
    if not text or len(text.strip()) < 2:
        return True
    return bool(HALLUCINATION_PATTERNS.search(text))


def _has_excessive_repetition(text: str, threshold: float = 0.55) -> bool:
    words = text.lower().split()
    if len(words) < 4:
        return False
    counts = Counter(words)
    if counts.most_common(1)[0][1] / len(words) > threshold:
        return True
    bigrams = [f"{words[i]} {words[i+1]}" for i in range(len(words) - 1)]
    if bigrams:
        bg_counts = Counter(bigrams)
        if bg_counts.most_common(1)[0][1] > max(3, len(bigrams) * 0.3):
            return True
    return False


def _has_char_repetition(text: str, max_repeat: int = 8) -> bool:
    return bool(re.search(r'(.)\1{' + str(max_repeat) + r',}', text))


def _clean_text(text: str) -> str | None:
    text = text.strip()
    if not text:
        return None
    if _is_hallucination(text):
        return None
    if _has_excessive_repetition(text):
        return None
    if _has_char_repetition(text):
        return None
    return text[:500] if len(text) > 500 else text


def transcribe_audio(audio_np: np.ndarray, language: str | None = None) -> dict:
    generate_kwargs = {
        "task": "transcribe",
        "no_repeat_ngram_size": 4,
    }
    if language:
        generate_kwargs["language"] = language

    return whisper_pipe(
        audio_np,
        generate_kwargs=generate_kwargs,
        return_timestamps=True,
    )


def format_srt(segments: list[dict]) -> str:
    lines = []
    for i, seg in enumerate(segments, 1):
        start = seg.get("start", 0.0)
        end = seg.get("end", start + 1.0)
        text = seg.get("text", "").strip()
        if not text:
            continue
        def ts(s):
            h, m = divmod(int(s), 3600)
            m, sec = divmod(m, 60)
            ms = int((s % 1) * 1000)
            return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"
        lines += [f"{i}", f"{ts(start)} --> {ts(end)}", text, ""]
    return "\n".join(lines)


# --- HTTP Endpoints ---

@app.get("/")
async def index():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/api/status")
async def get_status():
    return {
        "whisper": current_whisper,
        "whisper_available": list(WHISPER_PATHS.keys()),
        "whisper_loading": _whisper_loading,
        "nllb_loaded": nllb_model is not None,
        "tts_available": True,
    }


@app.post("/api/whisper/switch")
async def switch_whisper(data: dict):
    model_name = data.get("model")
    if model_name not in WHISPER_PATHS:
        return JSONResponse({"error": f"Unknown: {model_name}"}, status_code=400)
    if model_name == current_whisper:
        return {"status": "already_loaded", "model": model_name}
    if _whisper_loading:
        return JSONResponse({"error": "Already loading"}, status_code=409)
    try:
        load_whisper(model_name)
        return {"status": "ok", "model": current_whisper}
    except Exception as e:
        logger.error("Switch failed: %s", e, exc_info=True)
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/api/tts")
async def tts_endpoint(data: dict):
    """Generate TTS audio for given text and language."""
    text = data.get("text", "").strip()
    lang = data.get("lang", "en")
    if not text:
        return JSONResponse({"error": "No text"}, status_code=400)
    try:
        audio_bytes = await synthesize_speech(text, lang)
        if not audio_bytes:
            return JSONResponse({"error": "TTS returned empty"}, status_code=500)
        return StreamingResponse(
            io.BytesIO(audio_bytes),
            media_type="audio/mpeg",
            headers={"Content-Length": str(len(audio_bytes))},
        )
    except Exception as e:
        logger.error("TTS error: %s", e, exc_info=True)
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/api/transcripts")
async def list_transcripts():
    files = sorted(TRANSCRIPTS_DIR.glob("*"), key=lambda f: f.stat().st_mtime, reverse=True)
    return [
        {"name": f.name, "size": f.stat().st_size, "modified": f.stat().st_mtime}
        for f in files if f.is_file()
    ]


@app.get("/api/download/{filename}")
async def download_transcript(filename: str):
    path = TRANSCRIPTS_DIR / filename
    if not path.exists() or not path.is_file():
        return JSONResponse({"error": "Not found"}, status_code=404)
    return FileResponse(path, filename=filename)


@app.post("/api/save")
async def save_transcript(data: dict):
    segments = data.get("segments", [])
    if not segments:
        return JSONResponse({"error": "No segments"}, status_code=400)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    txt_lines = []
    for seg in segments:
        line = f"[{seg.get('timestamp', '')}] ({seg.get('src_lang', '')}) {seg.get('text', '')}"
        tr = seg.get("translation", "")
        if tr:
            line += f"\n         → ({seg.get('tgt_lang', '')}) {tr}"
        txt_lines.append(line)

    (TRANSCRIPTS_DIR / f"transcript_{ts}.txt").write_text("\n".join(txt_lines), encoding="utf-8")

    srt_segs, cum = [], 0.0
    for seg in segments:
        dur = seg.get("duration", 3.0)
        text = seg.get("text", "")
        tr = seg.get("translation", "")
        if tr:
            text = f"{text}\n{tr}"
        srt_segs.append({"start": cum, "end": cum + dur, "text": text})
        cum += dur
    (TRANSCRIPTS_DIR / f"transcript_{ts}.srt").write_text(format_srt(srt_segs), encoding="utf-8")

    logger.info("Saved transcript_%s", ts)
    return {"txt": f"transcript_{ts}.txt", "srt": f"transcript_{ts}.srt"}


# --- WebSocket ---

MIN_RMS = 0.005
MIN_AUDIO_SAMPLES = int(SAMPLE_RATE * 0.5)


@app.websocket("/ws/transcribe")
async def websocket_transcribe(ws: WebSocket):
    await ws.accept()
    logger.info("WS client connected")

    src_lang = "auto"
    tgt_lang = ""
    tts_enabled = False

    try:
        while True:
            message = await ws.receive()

            if "text" in message:
                data = json.loads(message["text"])
                if data.get("type") == "config":
                    src_lang = data.get("src_lang", "auto")
                    tgt_lang = data.get("tgt_lang", "")
                    tts_enabled = data.get("tts", False)
                    logger.info("Config: src=%s tgt=%s tts=%s", src_lang, tgt_lang, tts_enabled)
                    continue

            if "bytes" not in message:
                continue

            audio_np = np.frombuffer(message["bytes"], dtype=np.float32).copy()

            if len(audio_np) < MIN_AUDIO_SAMPLES:
                continue
            if _audio_rms(audio_np) < MIN_RMS:
                continue
            if whisper_pipe is None:
                await ws.send_json({"type": "error", "message": "Whisper not loaded"})
                continue

            lang_arg = src_lang if src_lang != "auto" else None

            t0 = time.perf_counter()
            result = transcribe_audio(audio_np, lang_arg)
            raw_text = result.get("text", "").strip()

            text = _clean_text(raw_text)
            if not text:
                if raw_text:
                    logger.info("Filtered: '%s'", raw_text[:80])
                continue

            # Detect source language for NLLB (use user selection or fallback to "ru")
            detected_src = src_lang if src_lang != "auto" else "ru"

            translation = ""
            if tgt_lang and tgt_lang != detected_src and nllb_model is not None:
                try:
                    translation = translate_text(text, detected_src, tgt_lang)
                    logger.info("Translated [%s→%s]: '%s' → '%s'",
                                detected_src, tgt_lang, text[:60], translation[:60])
                except Exception as e:
                    logger.error("NLLB error: %s", e)

            elapsed = time.perf_counter() - t0

            response = {
                "type": "transcription",
                "text": text,
                "translation": translation,
                "src_lang": detected_src,
                "tgt_lang": tgt_lang,
                "model": current_whisper,
                "duration": round(len(audio_np) / SAMPLE_RATE, 2),
                "processing_time": round(elapsed, 3),
                "timestamp": datetime.now().isoformat(),
            }

            # TTS: generate audio for translated text (or original if no translation)
            if tts_enabled and (translation or text):
                try:
                    tts_text = translation if translation else text
                    tts_lang = tgt_lang if translation else detected_src
                    audio_bytes = await synthesize_speech(tts_text, tts_lang)
                    if audio_bytes:
                        response["tts_audio"] = True
                        await ws.send_json(response)
                        await ws.send_bytes(audio_bytes)
                        continue
                except Exception as e:
                    logger.error("TTS error: %s", e)

            await ws.send_json(response)

    except WebSocketDisconnect:
        logger.info("WS client disconnected")
    except Exception as e:
        if "disconnect" not in str(e).lower():
            logger.error("WS error: %s", e, exc_info=True)


app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Whisper + NLLB + TTS Service")
    parser.add_argument("--model", default="turbo", choices=list(WHISPER_PATHS.keys()))
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="0.0.0.0")
    args = parser.parse_args()

    load_whisper(args.model)
    load_nllb()

    logger.info("Starting on http://%s:%d", args.host, args.port)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
