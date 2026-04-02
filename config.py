import pyaudio


LOG_FILE = "logs/bedrock_stream.log"


# Constants
INPUT_SAMPLE_RATE  = 16_000
OUTPUT_SAMPLE_RATE = 24_000
CHANNELS           = 1
FORMAT             = pyaudio.paInt16
CHUNK_SIZE         = 1_024
AUDIO_QUEUE_MAXSIZE  = 200          # backpressure cap
TOOL_TIMEOUT_SECS    = 20.0         # per-tool hard timeout
KEEPALIVE_INTERVAL_S = 10.0         # ping Bedrock every N s to hold the connection open
RECONNECT_MAX_TRIES  = 5            # max reconnect attempts before giving up
RECONNECT_BASE_DELAY = 1.0          # initial backoff delay (doubles each retry, capped at 30 s)


