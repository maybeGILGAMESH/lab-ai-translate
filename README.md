# Whisper Translate Service

> Сервис распознавания речи, машинного перевода и нейросетевой озвучки в реальном времени на базе OpenAI Whisper, Meta NLLB-200 и Microsoft Edge TTS.

**Стек:** Python 3.10 · FastAPI · PyTorch · Hugging Face Transformers · WebSocket · CUDA · edge-tts

---

## Возможности

- **Распознавание речи (STT)** — Whisper large-v3-turbo (1.6 GB) или large-v3 (24 GB), 15+ языков, горячее переключение между моделями
- **Машинный перевод (MT)** — NLLB-200 distilled (600M параметров), 200+ языковых пар
- **Синтез речи (TTS)** — нейросетевые голоса Microsoft Edge (18 голосов), потоковый MP3
- **Real-time пайплайн** — на базе WebSocket, сквозная задержка ~135 мс (без TTS)
- **Фильтрация галлюцинаций** — 4-уровневый каскад: regex, статистика повторов слов, повторы символов, RMS-фильтр
- **Веб-интерфейс** — SPA с тёмной темой, VAD, VU-метром, историей транскрипций, экспортом в SRT/TXT

---

## Архитектура

```mermaid
flowchart LR
    subgraph client ["Браузер"]
        Mic["Микрофон\n16 kHz, mono"]
        VAD["VAD-фильтр\nRMS > 0.008"]
        UI["Панель\nтранскрипции"]
        Player["Аудиоплеер"]
    end

    subgraph server ["FastAPI-сервер (GPU)"]
        WS["WebSocket\n/ws/transcribe"]
        RMS["RMS-фильтр\n> 0.005"]
        Whisper["Whisper STT\nfloat16 CUDA"]
        Filter["Фильтр\nгаллюцинаций\n(4 уровня)"]
        NLLB["NLLB-200 MT\nfloat16 CUDA"]
        TTS["edge-tts"]
    end

    Mic -->|"PCM float32"| VAD
    VAD -->|"binary-чанки\n(0.5–6 с)"| WS
    WS --> RMS
    RMS --> Whisper
    Whisper -->|"сырой текст"| Filter
    Filter -->|"очищенный текст"| NLLB
    NLLB -->|"перевод"| TTS
    TTS -->|"MP3 байты"| WS

    WS -->|"JSON-результат"| UI
    WS -->|"binary MP3"| Player
```

### Компоненты

| Компонент | Модель / Технология | Размер | Назначение |
|---|---|---:|---|
| **STT** | `openai/whisper-large-v3-turbo` | 1.6 GB | Распознавание речи (15+ языков) |
| **STT** (альт.) | `openai/whisper-large-v3` | 24 GB | Высокоточное распознавание |
| **MT** | `facebook/nllb-200-distilled-600M` | 2.4 GB | Машинный перевод (200+ языков) |
| **TTS** | `edge-tts` (Microsoft) | — | Нейросетевой синтез речи (18 голосов) |
| **Backend** | FastAPI + Uvicorn | — | Асинхронный HTTP/WS-сервер |
| **Frontend** | HTML5 + CSS3 + vanilla JS | — | SPA с Web Audio API и VAD |

### Потребление VRAM

| Конфигурация | Whisper | NLLB | Итого | Свободно (24 GB GPU) |
|---|---:|---:|---:|---:|
| turbo + NLLB (по умолчанию) | 1.8 GB | 2.4 GB | **~4.7 GB** | 19.9 GB |
| large-v3 + NLLB | ~24 GB | 2.4 GB | **~27 GB** | OOM risk |
| только turbo (без перевода) | 1.8 GB | — | **~2.1 GB** | 22.5 GB |

---

## Поддерживаемые языки

| Язык | Код | STT | Перевод | TTS |
|---|:---:|:---:|:---:|:---:|
| Русский | ru | ✅ | ✅ | ✅ |
| Английский | en | ✅ | ✅ | ✅ |
| Немецкий | de | ✅ | ✅ | ✅ |
| Французский | fr | ✅ | ✅ | ✅ |
| Испанский | es | ✅ | ✅ | ✅ |
| Китайский | zh | ✅ | ✅ | ✅ |
| Японский | ja | ✅ | ✅ | ✅ |
| Корейский | ko | ✅ | ✅ | ✅ |
| Арабский | ar | ✅ | ✅ | ✅ |
| Украинский | uk | ✅ | ✅ | ✅ |
| Португальский | pt | ✅ | ✅ | ✅ |
| Итальянский | it | ✅ | ✅ | ✅ |
| Турецкий | tr | ✅ | ✅ | ✅ |
| Хинди | hi | ✅ | ✅ | ✅ |

NLLB-200 дополнительно поддерживает 180+ языков через flores200-коды.

---

## API

### REST-эндпоинты

| Эндпоинт | Метод | Описание |
|---|---|---|
| `/` | GET | Веб-интерфейс |
| `/api/status` | GET | Статус загруженных моделей и доступных функций |
| `/api/whisper/switch` | POST | Горячее переключение STT-модели (turbo ↔ large-v3) |
| `/api/tts` | POST | Генерация TTS-озвучки для произвольного текста |
| `/api/transcripts` | GET | Список сохранённых транскриптов |
| `/api/download/{file}` | GET | Скачивание файла транскрипта (.txt / .srt) |
| `/api/save` | POST | Сохранение текущей сессии в TXT + SRT |

### WebSocket

**Эндпоинт:** `ws://<host>:<port>/ws/transcribe`

**Клиент → Сервер:**
- JSON-конфигурация: `{"type": "config", "src_lang": "ru", "tgt_lang": "en", "tts": true}`
- Бинарные данные: float32 PCM аудио (16 kHz, mono)

**Сервер → Клиент:**
- JSON-результат с транскрипцией, переводом и метаданными
- Бинарный MP3 (при включённом TTS)

---

## Структура проекта

```
whisper_service/
├── app.py                  # FastAPI-бэкенд — пайплайн STT + MT + TTS
├── static/
│   └── index.html          # Веб-интерфейс — SPA с тёмной темой
├── transcripts/            # Сохранённые транскрипты (.txt + .srt)
├── tts_cache/              # Runtime-кеш TTS-аудио
├── requirements.txt        # Python-зависимости
├── .gitignore
└── README.md
```

---

## Установка и запуск

### Требования

- Python 3.10+
- NVIDIA GPU с CUDA (рекомендуется ≥ 6 GB VRAM для turbo + NLLB)
- Доступ в интернет (для edge-tts)

### Установка зависимостей

```bash
pip install -r requirements.txt
```

### Скачивание моделей

```bash
# Whisper large-v3-turbo (1.6 GB)
huggingface-cli download openai/whisper-large-v3-turbo \
  --local-dir ./models/whisper-large-v3-turbo

# NLLB-200 distilled (2.4 GB)
huggingface-cli download facebook/nllb-200-distilled-600M \
  --local-dir ./models/nllb-200-distilled-600M

# Whisper large-v3 (24 GB) — опционально, высокая точность
huggingface-cli download openai/whisper-large-v3 \
  --local-dir ./models/whisper-large-v3
```

### Запуск

```bash
# Стандартный запуск (модель turbo, порт 8765)
python app.py

# С выбором модели и порта
python app.py --model large-v3 --port 9000

# Доступ извне
python app.py --host 0.0.0.0 --port 8765
```

Открыть в браузере: `http://localhost:8765/`

### Аргументы командной строки

| Аргумент | По умолчанию | Описание |
|---|---|---|
| `--model` | `turbo` | Модель Whisper: `turbo` или `large-v3` |
| `--port` | `8765` | Порт HTTP/WS-сервера |
| `--host` | `0.0.0.0` | Адрес привязки |

---

## Известные ограничения

| Проблема | Описание |
|---|---|
| **edge-tts требует интернет** | TTS работает через облачный API Microsoft через прокси |
| **Галлюцинации Whisper** | Снижены 4-уровневым фильтром, но не устранены на 100% |
| **large-v3 + NLLB = OOM** | Суммарно ~27 GB превышает 24 GB VRAM; используйте turbo или отключите перевод |
| **ScriptProcessor deprecated** | Работает во всех текущих браузерах; миграция на AudioWorklet запланирована |

---

## Лицензия

MIT
