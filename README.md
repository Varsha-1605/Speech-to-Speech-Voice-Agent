# Amazon Nova 2 Sonic Console Streaming (Python)

This project is a modular, real-time speech-to-speech console client for Amazon Bedrock Nova Sonic (`amazon.nova-2-sonic-v1:0`).

It streams microphone audio to Bedrock, plays assistant audio in real time, supports barge-in, and handles model tool-use events.

## Current Project Status

The repository has been refactored into a modular structure.

- Primary entry point: `main.py`
- Alternate legacy/experimental script: `latest5.py`
- Core runtime modules: `core/`, `services/`, plus top-level helper modules (`tool_handler.py`, `utils.py`)

If you are starting fresh, use `main.py`.

## Features

- Real-time microphone input and speaker output using PyAudio
- Bidirectional Bedrock streaming with Nova Sonic
- Barge-in handling (interrupt assistant output when user starts speaking)
- Stream pooling with warm spare stream for fast reconnects
- Keepalive ping loop to reduce idle disconnects
- Tool-use handling with async execution and timeout protection
- Per-turn latency logging (thinking and time-to-first-audio)
- Rotating log file + optional debug console verbosity

## Architecture

### Entry points

- `main.py`: production-ready orchestrator using `StreamPool`
- `latest5.py`: older monolithic script kept for reference/testing

### Core modules

- `core/bedrock_manager.py`
   - Bedrock stream lifecycle
   - event send/receive loop
   - event dispatch (`textOutput`, `audioOutput`, `toolUse`, etc.)
   - tool request scheduling and result return
- `core/stream_pool.py`
   - maintains active + spare stream managers
   - reconnect strategy with exponential backoff
   - keepalive pings for active and spare streams
- `services/audio_streamer.py`
   - PyAudio input callback and output playback loop
   - forwards user audio to stream manager
   - handles barge-in output queue flush
- `services/events.py`
   - JSON event builders for Bedrock bidirectional protocol
- `tool_handler.py`
   - async tool execution with timeout (`TOOL_TIMEOUT_SECS`)
   - built-in tools: `getDateAndTimeTool`, `trackOrderTool`
- `utils.py`
   - logger setup + rotating file handler
   - per-turn latency tracker (`TurnTimer`)
- `config.py`
   - audio, queue, timeout, keepalive, and reconnect constants

## Prerequisites

- Python 3.12+
- AWS account with Bedrock model access for Nova Sonic
- AWS credentials configured in environment (or standard AWS credential chain)
- Working microphone and speaker/headset

## Installation

1. Create and activate a virtual environment.

Windows (PowerShell):

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Install dependencies.

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

3. Ensure AWS credentials are available.

Windows (PowerShell):

```powershell
$env:AWS_ACCESS_KEY_ID="your-access-key"
$env:AWS_SECRET_ACCESS_KEY="your-secret-key"
$env:AWS_DEFAULT_REGION="us-east-1"
```

macOS/Linux:

```bash
export AWS_ACCESS_KEY_ID="your-access-key"
export AWS_SECRET_ACCESS_KEY="your-secret-key"
export AWS_DEFAULT_REGION="us-east-1"
```

Notes:
- `main.py` calls `load_dotenv()`, so `.env` can also be used.
- Default model and region are currently set in code: `amazon.nova-2-sonic-v1:0`, `us-east-1`.

## Run

Standard mode:

```bash
python main.py
```

Debug mode:

```bash
python main.py --debug
```

Stop session by pressing Enter.

## Runtime Flow

1. `main.py` initializes logging and creates `StreamPool`.
2. `StreamPool` opens an active Bedrock stream and starts warming a spare stream.
3. `AudioStreamer` opens input/output audio devices.
4. Audio input chunks are streamed to Bedrock.
5. Assistant audio output chunks are played through speakers.
6. If stream drops, pool promotes spare stream or reconnects with backoff.
7. Tool-use events are executed asynchronously and results are sent back to Bedrock.

## Configuration

Tune these values in `config.py`:

- `INPUT_SAMPLE_RATE` (default `16000`)
- `OUTPUT_SAMPLE_RATE` (default `24000`)
- `CHUNK_SIZE` (default `1024`)
- `AUDIO_QUEUE_MAXSIZE` (default `200`)
- `TOOL_TIMEOUT_SECS` (default `20.0`)
- `KEEPALIVE_INTERVAL_S` (default `10.0`)
- `RECONNECT_MAX_TRIES` (default `5`)
- `RECONNECT_BASE_DELAY` (default `1.0`)

You can also update the assistant behavior by editing `DEFAULT_SYSTEM_PROMPT` in `core/bedrock_manager.py`.

## Logging

- Log file path: `logs/bedrock_stream.log`
- File logging is always DEBUG level.
- Console logging is INFO by default, DEBUG when `--debug` is used.
- Rotating log file is configured (10 MB, 5 backups).

Latency metrics are logged per user turn:

- Thinking latency (`T1 - T0`)
- Synthesis latency (`T2 - T1`)
- Time to first audio (`T2 - T0`)

## Built-in Tools

`ToolHandler` currently supports:

- `getDateAndTimeTool`
   - Returns PST-based date and time details
- `trackOrderTool`
   - Simulated order tracking response by `orderId`
   - Optional `requestNotifications` flag

## Troubleshooting

### 1) PyAudio install issues

Windows:

```bash
pip install pipwin
pipwin install pyaudio
```

macOS:

```bash
brew install portaudio
```

Ubuntu/Debian:

```bash
sudo apt-get update
sudo apt-get install -y portaudio19-dev
```

### 2) No microphone/speaker audio

- Verify OS input/output devices.
- Use a headset to reduce feedback and accidental interruptions.
- Check that sample rates are supported by your device.

### 3) AWS authentication or Bedrock access errors

- Confirm credentials are set in environment or AWS profile.
- Confirm model access for Nova Sonic in your AWS account/region.
- Verify region is aligned with enabled model access.

### 4) Frequent disconnects

- Check network stability.
- Review reconnect and keepalive logs in `logs/bedrock_stream.log`.
- Adjust `KEEPALIVE_INTERVAL_S` and reconnect settings if needed.

## Known Limitations

- Open-speaker testing can trigger feedback/interruptions; headset use is recommended.
- `trackOrderTool` is simulated mock logic (no real order backend).
- `latest5.py` may diverge from the modular runtime and is not the recommended primary path.