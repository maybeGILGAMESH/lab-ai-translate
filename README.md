# Lab AI RUDN Translate

Сервис распознавания речи, перевода и озвучки в реальном времени.

## Архитектура

```
Микрофон → [Whisper] → текст → [NLLB-200] → перевод → [edge-tts] → озвучка
              GPU              GPU              Cloud (proxy)
```

| Компонент | Модель | Размер | Назначение |
|-----------|--------|--------|------------|
| STT | `openai/whisper-large-v3-turbo` | 1.6 GB | Распознавание речи (15+ языков) |
| STT (alt) | `openai/whisper-large-v3` | 24 GB | Высокоточное распознавание |
| Translate | `facebook/nllb-200-distilled-600M` | 2.4 GB | Перевод текста (200+ языков) |
| TTS | `edge-tts` | — | Нейросетевая озвучка (через прокси) |

**VRAM при загрузке turbo + NLLB:** ~4.2 GB из 24 GB (RTX 4090/3090)

## Возможности

- Распознавание речи в реальном времени через WebSocket
- Перевод на 200+ языков (NLLB-200)
- Озвучка перевода нейросетевыми голосами (18 языков)
- Переключение модели STT на лету (turbo ↔ large-v3)
- Сохранение транскриптов (.txt + .srt)
- Фильтрация галлюцинаций Whisper (субтитры, повторы)
- VAD (Voice Activity Detection) на клиенте
- Web-интерфейс, работает в любом браузере

## Структура

```
whisper_service/
├── app.py                  # FastAPI backend (Whisper + NLLB + TTS)
├── static/
│   └── index.html          # Web UI (микрофон, транскрипция, перевод, озвучка)
├── transcripts/            # Сохранённые транскрипты (.txt, .srt)
└── README.md
```

## Зависимости

**Python-окружение:** `~/ruslan/test` (conda)

```
torch
transformers
fastapi
uvicorn[standard]
numpy
edge-tts
```

## Модели — скачивание

Все модели лежат в `~/ruslan/`. Прокси обязателен для скачивания.

```bash
conda activate test

export http_proxy="http://127.0.0.1:12334"
export https_proxy="http://127.0.0.1:12334"
export all_proxy="http://127.0.0.1:12334"
export HF_HUB_DISABLE_XET=1

# Whisper turbo (1.6 GB)
hf download openai/whisper-large-v3-turbo \
  --local-dir ~/ruslan/whisper_large3_turbo

# Whisper large-v3 (24 GB) — опционально
hf download openai/whisper-large-v3 \
  --local-dir ~/ruslan/whisper_large3

# NLLB-200 translation (2.4 GB)
hf download facebook/nllb-200-distilled-600M \
  --local-dir ~/ruslan/nllb-200-distilled-600M
```

## Запуск

```bash
conda activate test
cd ~/ruslan/whisper_service

# Стандартный запуск (turbo, порт 8765)
python app.py

# С выбором модели и порта
python app.py --model large-v3 --port 9000
```

Открыть `http://localhost:8765/` в браузере.

## API

| Endpoint | Метод | Описание |
|----------|-------|----------|
| `/` | GET | Web UI |
| `/api/status` | GET | Статус моделей |
| `/api/whisper/switch` | POST | Переключение STT модели `{"model": "turbo"}` |
| `/api/tts` | POST | Генерация озвучки `{"text": "...", "lang": "en"}` |
| `/api/transcripts` | GET | Список сохранённых транскриптов |
| `/api/download/{file}` | GET | Скачать транскрипт |
| `/api/save` | POST | Сохранить транскрипт |
| `/ws/transcribe` | WS | WebSocket для real-time распознавания |

### WebSocket протокол

**Клиент → Сервер:**
- JSON config: `{"type": "config", "src_lang": "ru", "tgt_lang": "en", "tts": true}`
- Binary: float32 PCM audio (16kHz, mono)

**Сервер → Клиент:**
- JSON: `{"type": "transcription", "text": "...", "translation": "...", "tts_audio": true, ...}`
- Binary (после JSON с `tts_audio: true`): MP3 аудио озвучки

## Поддерживаемые языки

### STT (распознавание)
auto, ru, en, de, fr, es, zh, ja, ko, ar, uk, pt, it, tr, hi

### Перевод (NLLB-200)
ru, en, de, fr, es, zh, ja, ko, ar, uk, pt, it, tr, hi, pl, nl, cs, sv, ka, he, vi, th, id, ro — и ещё 180+ через NLLB коды.

### TTS (озвучка)
ru, en, de, fr, es, zh, ja, ko, ar, uk, pt, it, tr, hi, pl, nl, cs, sv

## Известные особенности

- **edge-tts требует интернет** — озвучка идёт через прокси (`http://127.0.0.1:12334`). Без прокси — 503 ошибка.
- **Галлюцинации Whisper** — на тихих фрагментах модель может генерировать "Субтитры сделал...", повторяющиеся символы и т.п. Встроен фильтр (regex + repetition detector + RMS check).
- **`forced_decoder_ids`** — в generation config Whisper hardcoded `<|transcribe|>` токен. При загрузке модели он очищается (`= None`), чтобы `task` и `language` параметры работали.
- **Переключение модели** — при смене turbo↔large-v3 предыдущая модель выгружается из VRAM, вызывается `gc.collect()` + `torch.cuda.empty_cache()`.
