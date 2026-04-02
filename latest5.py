import os
import asyncio
import base64
import json
import uuid
import warnings
import pyaudio
import pytz
import random
import hashlib
import datetime
import time
import logging
import logging.handlers
from aws_sdk_bedrock_runtime.client import BedrockRuntimeClient, InvokeModelWithBidirectionalStreamOperationInput
from aws_sdk_bedrock_runtime.models import InvokeModelWithBidirectionalStreamInputChunk, BidirectionalInputPayloadPart
from aws_sdk_bedrock_runtime.config import Config
from smithy_aws_core.identity.environment import EnvironmentCredentialsResolver

from dotenv import load_dotenv

load_dotenv()
warnings.filterwarnings("ignore")

LOG_FILE = "bedrock_stream_optimized_5.log"

# Constants
INPUT_SAMPLE_RATE  = 16_000
OUTPUT_SAMPLE_RATE = 24_000
CHANNELS           = 1
FORMAT             = pyaudio.paInt16
CHUNK_SIZE         = 1_024
AUDIO_QUEUE_MAXSIZE  = 200          # backpressure cap
TOOL_TIMEOUT_SECS    = 20.0         # per-tool hard timeout
KEEPALIVE_INTERVAL_S = 25.0         # ping Bedrock every N s to hold the connection open
RECONNECT_MAX_TRIES  = 5            # max reconnect attempts before giving up
RECONNECT_BASE_DELAY = 1.0          # initial backoff delay (doubles each retry, capped at 30 s)


# Logging
def setup_logging(debug: bool = False) -> logging.Logger:
    log_level = logging.DEBUG if debug else logging.INFO
    logger = logging.getLogger("bedrock_stream")
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)-8s] %(name)s | %(funcName)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_level)
    console_handler.setFormatter(fmt)
    logger.addHandler(console_handler)

    file_handler = logging.handlers.RotatingFileHandler(
        LOG_FILE, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)
    logger.info("Logging initialised — console level=%s, file=%s",
                logging.getLevelName(log_level), LOG_FILE)
    return logger


log = logging.getLogger("bedrock_stream")

# Per-turn latency tracker
class TurnTimer:
    """
    Tracks four timestamps for every user→assistant turn:

      T0  — user contentEnd received  (user stopped speaking)
      T1  — first assistant textOutput (model thinking done / first token)
      T2  — first audioOutput chunk received (audio synthesis started)
      T3  — first audio chunk played  (logged externally by AudioStreamer)

    Derived metrics logged automatically when each milestone is hit:
      thinking_ms  = T1 − T0   (ASR + model first-token latency)
      synthesis_ms = T2 − T1   (audio synthesis start latency)
      TTFA_ms      = T2 − T0   (total time-to-first-audio from speech end)
    """

    def __init__(self, turn_number: int):
        self.turn   = turn_number
        self.t0: float | None = None   # user speech ended
        self.t1: float | None = None   # first text token
        self.t2: float | None = None   # first audio chunk
        self._log = logging.getLogger("bedrock_stream.latency")

    def mark_user_end(self):
        self.t0 = time.perf_counter()
        self._log.debug("[turn %d] T0 — user contentEnd", self.turn)

    def mark_first_text(self):
        if self.t0 is None or self.t1 is not None:
            return
        self.t1 = time.perf_counter()
        thinking_ms = (self.t1 - self.t0) * 1000
        self._log.info("[turn %d] T1 — first text token | thinking=%.0f ms", self.turn, thinking_ms)

    def mark_first_audio(self) -> float | None:
        """Returns TTFA in seconds, or None if T0 was never set."""
        if self.t0 is None or self.t2 is not None:
            return None
        self.t2 = time.perf_counter()
        ttfa_ms      = (self.t2 - self.t0) * 1000
        synthesis_ms = (self.t2 - self.t1) * 1000 if self.t1 else None

        if synthesis_ms is not None:
            self._log.info(
                "[turn %d] T2 — first audio | thinking=%.0f ms  synthesis=%.0f ms  TTFA=%.0f ms",
                self.turn,
                (self.t1 - self.t0) * 1000,
                synthesis_ms,
                ttfa_ms,
            )
        else:
            self._log.info(
                "[turn %d] T2 — first audio | TTFA=%.0f ms  (no T1 recorded)",
                self.turn, ttfa_ms,
            )
        return self.t2 - self.t0


# Timing helpers
def time_it(label: str, fn):
    _log = logging.getLogger("bedrock_stream.timing")
    _log.debug("Starting timed block: %s", label)
    t0 = time.perf_counter()
    result = fn()
    elapsed = time.perf_counter() - t0
    _log.info("Timed block [%s] completed in %.4f s", label, elapsed)
    return result


async def time_it_async(label: str, fn):
    _log = logging.getLogger("bedrock_stream.timing")
    _log.debug("Starting async timed block: %s", label)
    t0 = time.perf_counter()
    result = await fn()
    elapsed = time.perf_counter() - t0
    _log.info("Async timed block [%s] completed in %.4f s", label, elapsed)
    return result

# Event builders
class Events:
    """Pure-function JSON event builders — no string-template injection risk."""

    @staticmethod
    def session_start(max_tokens=1024, top_p=0.9, temperature=0.7) -> str:
        return json.dumps({
            "event": {
                "sessionStart": {
                    "inferenceConfiguration": {
                        "maxTokens": max_tokens,
                        "topP": top_p,
                        "temperature": temperature,
                    }
                }
            }
        })

    @staticmethod
    def prompt_start(prompt_name: str, voice_id: str = "matthew") -> str:
        get_default_tool_schema = {"type": "object", "properties": {}, "required": []}
        get_order_tracking_schema = {
            "type": "object",
            "properties": {
                "orderId": {
                    "type": "string",
                    "description": "The order number or ID to track",
                },
                "requestNotifications": {
                    "type": "boolean",
                    "description": "Whether to set up notifications for this order",
                    "default": False,
                },
            },
            "required": ["orderId"],
        }
        return json.dumps({
            "event": {
                "promptStart": {
                    "promptName": prompt_name,
                    "textOutputConfiguration": {"mediaType": "text/plain"},
                    "audioOutputConfiguration": {
                        "mediaType": "audio/lpcm",
                        "sampleRateHertz": OUTPUT_SAMPLE_RATE,
                        "sampleSizeBits": 16,
                        "channelCount": 1,
                        "voiceId": voice_id,
                        "encoding": "base64",
                        "audioType": "SPEECH",
                    },
                    "toolUseOutputConfiguration": {"mediaType": "application/json"},
                    "toolConfiguration": {
                        "tools": [
                            {
                                "toolSpec": {
                                    "name": "getDateAndTimeTool",
                                    "description": "get information about the current date and time",
                                    "inputSchema": {"json": json.dumps(get_default_tool_schema)},
                                }
                            },
                            {
                                "toolSpec": {
                                    "name": "trackOrderTool",
                                    "description": (
                                        "Retrieves real-time order tracking information and detailed "
                                        "status updates for customer orders by order ID. Provides "
                                        "estimated delivery dates. Use this tool when customers ask "
                                        "about their order status or delivery timeline."
                                    ),
                                    "inputSchema": {"json": json.dumps(get_order_tracking_schema)},
                                }
                            },
                        ]
                    },
                }
            }
        })

    @staticmethod
    def content_start_audio(prompt_name: str, content_name: str) -> str:
        return json.dumps({
            "event": {
                "contentStart": {
                    "promptName": prompt_name,
                    "contentName": content_name,
                    "type": "AUDIO",
                    "interactive": True,
                    "role": "USER",
                    "audioInputConfiguration": {
                        "mediaType": "audio/lpcm",
                        "sampleRateHertz": INPUT_SAMPLE_RATE,
                        "sampleSizeBits": 16,
                        "channelCount": 1,
                        "audioType": "SPEECH",
                        "encoding": "base64",
                    },
                }
            }
        })

    @staticmethod
    def content_start_text(prompt_name: str, content_name: str, role: str) -> str:
        return json.dumps({
            "event": {
                "contentStart": {
                    "promptName": prompt_name,
                    "contentName": content_name,
                    "type": "TEXT",
                    "role": role,
                    "interactive": False,
                    "textInputConfiguration": {"mediaType": "text/plain"},
                }
            }
        })

    @staticmethod
    def content_start_tool(
        prompt_name: str, content_name: str, tool_use_id: str
    ) -> str:
        return json.dumps({
            "event": {
                "contentStart": {
                    "promptName": prompt_name,
                    "contentName": content_name,
                    "interactive": False,
                    "type": "TOOL",
                    "role": "TOOL",
                    "toolResultInputConfiguration": {
                        "toolUseId": tool_use_id,
                        "type": "TEXT",
                        "textInputConfiguration": {"mediaType": "text/plain"},
                    },
                }
            }
        })

    @staticmethod
    def text_input(prompt_name: str, content_name: str, content: str) -> str:
        return json.dumps({
            "event": {
                "textInput": {
                    "promptName": prompt_name,
                    "contentName": content_name,
                    "content": content,
                }
            }
        })

    @staticmethod
    def audio_input(prompt_name: str, content_name: str, b64_audio: str) -> str:
        return json.dumps({
            "event": {
                "audioInput": {
                    "promptName": prompt_name,
                    "contentName": content_name,
                    "content": b64_audio,
                }
            }
        })

    @staticmethod
    def tool_result(prompt_name: str, content_name: str, content) -> str:
        payload = content if isinstance(content, str) else json.dumps(content)
        return json.dumps({
            "event": {
                "toolResult": {
                    "promptName": prompt_name,
                    "contentName": content_name,
                    "content": payload,
                }
            }
        })

    @staticmethod
    def content_end(prompt_name: str, content_name: str) -> str:
        return json.dumps({
            "event": {
                "contentEnd": {
                    "promptName": prompt_name,
                    "contentName": content_name,
                }
            }
        })

    @staticmethod
    def prompt_end(prompt_name: str) -> str:
        return json.dumps({
            "event": {"promptEnd": {"promptName": prompt_name}}
        })

    @staticmethod
    def session_end() -> str:
        return json.dumps({"event": {"sessionEnd": {}}})


# Tool Processor
class ToolProcessor:
    def __init__(self):
        self._log = logging.getLogger("bedrock_stream.ToolProcessor")
        self._log.info("ToolProcessor initialised")

    async def process_tool_async(self, tool_name: str, tool_content: dict):
        self._log.info("Running tool: %s", tool_name)
        try:
            # Hard per-tool timeout so a hung tool never blocks the session
            result = await asyncio.wait_for(
                self._run_tool(tool_name, tool_content),
                timeout=TOOL_TIMEOUT_SECS,
            )
            self._log.debug("Tool [%s] result: %s", tool_name, result)
            return result
        except asyncio.TimeoutError:
            self._log.error("Tool [%s] timed out after %.1f s", tool_name, TOOL_TIMEOUT_SECS)
            return {"error": f"Tool {tool_name} timed out"}
        except Exception as exc:
            self._log.exception("Tool [%s] raised: %s", tool_name, exc)
            raise

    async def _run_tool(self, tool_name: str, tool_content: dict):
        tool = tool_name.lower()

        if tool == "getdateandtimetool":
            pst = pytz.timezone("America/Los_Angeles")
            now = datetime.datetime.now(pst)
            return {
                "formattedTime": now.strftime("%I:%M %p"),
                "date": now.strftime("%Y-%m-%d"),
                "year": now.year,
                "month": now.month,
                "day": now.day,
                "dayOfWeek": now.strftime("%A").upper(),
                "timezone": "PST",
            }

        elif tool == "trackordertool":
            # Simulated async delay
            await asyncio.sleep(2)

            content = tool_content.get("content", {})
            content_data = json.loads(content) if isinstance(content, str) else content
            order_id = str(content_data.get("orderId", ""))
            request_notifications = content_data.get("requestNotifications", False)

            if not order_id:
                return {
                    "error": "Invalid order ID format",
                    "orderStatus": "",
                    "estimatedDelivery": "",
                    "lastUpdate": "",
                }

            seed = int(hashlib.md5(order_id.encode(), usedforsecurity=False).hexdigest(), 16) % 10_000
            random.seed(seed)

            statuses = [
                "Order received", "Processing", "Preparing for shipment",
                "Shipped", "In transit", "Out for delivery", "Delivered", "Delayed",
            ]
            weights = [10, 15, 15, 20, 20, 10, 5, 3]
            status = random.choices(statuses, weights=weights, k=1)[0]

            today = datetime.datetime.now()
            if status == "Delivered":
                delivery_date = (today - datetime.timedelta(days=random.randint(0, 3))).strftime("%Y-%m-%d")
            elif status == "Out for delivery":
                delivery_date = today.strftime("%Y-%m-%d")
            else:
                delivery_date = (today + datetime.timedelta(days=random.randint(1, 10))).strftime("%Y-%m-%d")

            tracking_info: dict = {"orderStatus": status, "orderNumber": order_id}

            if request_notifications and status != "Delivered":
                tracking_info["notificationStatus"] = f"You will receive notifications for order {order_id}"

            if status == "Delivered":
                tracking_info["deliveredOn"]       = delivery_date
                tracking_info["deliveryLocation"]  = "Front Door"
            elif status == "Out for delivery":
                tracking_info["expectedDelivery"] = "Today"
            else:
                tracking_info["estimatedDelivery"] = delivery_date

            if status == "In transit":
                tracking_info["currentLocation"] = "Distribution Center"
            if status == "Delayed":
                tracking_info["additionalInfo"] = "Weather delays possible"

            self._log.info("trackOrderTool result: %s", tracking_info)
            return tracking_info

        else:
            self._log.warning("Unsupported tool: %s", tool_name)
            return {"error": f"Unsupported tool: {tool_name}"}


# ─────────────────────────────────────────────
# Bedrock Stream Manager
# ─────────────────────────────────────────────
class BedrockStreamManager:

    DEFAULT_SYSTEM_PROMPT = (
        "You are a warm, professional, and helpful male AI assistant. "
        "Give accurate answers that sound natural, direct, and human. "
        "Start by answering the user's question clearly in 1–2 sentences. "
        "Then, expand only enough to make the answer understandable, staying within 3–5 short sentences total. "
        "Avoid sounding like a lecture or essay. "
        "When reading order numbers, please read each digit individually, separated by pauses. "
        "For example, order #1234 should be read as 'order number one-two-three-four'."
    )

    def __init__(self, model_id: str = "amazon.nova-2-sonic-v1:0", region: str = "us-east-1"):
        self._log = logging.getLogger("bedrock_stream.BedrockStreamManager")
        self._log.info("Initialising — model=%s region=%s", model_id, region)

        self.model_id = model_id
        self.region   = region

        # ── asyncio primitives ──
        # Bounded queues prevent unbounded memory growth under backpressure
        self.audio_input_queue  = asyncio.Queue(maxsize=AUDIO_QUEUE_MAXSIZE)
        self.audio_output_queue = asyncio.Queue(maxsize=AUDIO_QUEUE_MAXSIZE)
        self.output_queue       = asyncio.Queue()

        # Use an Event for clean active/inactive signalling
        self._active = asyncio.Event()

        self.barge_in        = False
        self.bedrock_client  = None
        self.stream_response = None
        self.response_task   = None

        self.display_assistant_text = False
        self.role = None

        # Session identifiers
        self.prompt_name       = str(uuid.uuid4())
        self.content_name      = str(uuid.uuid4())
        self.audio_content_name = str(uuid.uuid4())

        # Tool state
        self.toolUseContent = ""
        self.toolUseId      = ""
        self.toolName       = ""
        self.pending_tool_tasks: dict[str, asyncio.Task] = {}

        # Per-turn latency tracking
        self._turn_number  = 0
        self._turn_timer: TurnTimer | None = None

        self.tool_processor = ToolProcessor()
        self._log.debug("prompt=%s audio_content=%s", self.prompt_name, self.audio_content_name)

    # Properties
    @property
    def is_active(self) -> bool:
        return self._active.is_set()

    # Client
    def _initialize_client(self):
        self._log.info("Creating Bedrock client — region=%s", self.region)
        config = Config(
            endpoint_uri=f"https://bedrock-runtime.{self.region}.amazonaws.com",
            region=self.region,
            aws_credentials_identity_resolver=EnvironmentCredentialsResolver(),
        )
        self.bedrock_client = BedrockRuntimeClient(config=config)

    # ── Stream init ─────────────────────────────────────────────────────────
    async def initialize_stream(self):
        self._log.info("Opening bidirectional stream")
        if not self.bedrock_client:
            self._initialize_client()

        try:
            self.stream_response = await time_it_async(
                "invoke_model_with_bidirectional_stream",
                lambda: self.bedrock_client.invoke_model_with_bidirectional_stream(
                    InvokeModelWithBidirectionalStreamOperationInput(model_id=self.model_id)
                ),
            )
            self._active.set()
            self._log.info("Stream opened")

            init_events = [
                Events.session_start(),
                Events.prompt_start(self.prompt_name),
                Events.content_start_text(self.prompt_name, self.content_name, "SYSTEM"),
                Events.text_input(self.prompt_name, self.content_name, self.DEFAULT_SYSTEM_PROMPT),
                Events.content_end(self.prompt_name, self.content_name),
            ]
            for ev in init_events:
                await self._send(ev)

            self.response_task = asyncio.create_task(self._process_responses())
            asyncio.create_task(self._process_audio_input())
            await asyncio.sleep(0.1)
            self._log.info("Stream ready")
            return self

        except Exception as exc:
            self._active.clear()
            self._log.exception("Failed to open stream: %s", exc)
            raise

    # Low-level send
    async def _send(self, event_json: str):
        if not self.stream_response or not self.is_active:
            self._log.warning("_send called on inactive stream — skipping")
            return
        chunk = InvokeModelWithBidirectionalStreamInputChunk(
            value=BidirectionalInputPayloadPart(bytes_=event_json.encode("utf-8"))
        )
        try:
            await self.stream_response.input_stream.send(chunk)
        except Exception as exc:
            self._log.exception("Error sending event: %s", exc)

    # Public send helpers
    async def send_audio_content_start_event(self):
        await self._send(Events.content_start_audio(self.prompt_name, self.audio_content_name))

    async def send_audio_content_end_event(self):
        if self.is_active:
            await self._send(Events.content_end(self.prompt_name, self.audio_content_name))

    async def send_prompt_end_event(self):
        if self.is_active:
            await self._send(Events.prompt_end(self.prompt_name))

    async def send_session_end_event(self):
        if self.is_active:
            await self._send(Events.session_end())
            self._active.clear()

    # Audio input
    def add_audio_chunk(self, audio_bytes: bytes):
        """drops oldest chunk if queue is full (backpressure)."""
        try:
            self.audio_input_queue.put_nowait(audio_bytes)
        except asyncio.QueueFull:
            # Drop the oldest chunk to make room
            try:
                self.audio_input_queue.get_nowait()
                self.audio_input_queue.put_nowait(audio_bytes)
                self._log.debug("Audio input queue full — dropped oldest chunk")
            except asyncio.QueueEmpty:
                pass

    async def _process_audio_input(self):
        self._log.debug("Audio input processor started")
        chunks_sent = 0
        while self.is_active:
            try:
                audio_bytes = await asyncio.wait_for(
                    self.audio_input_queue.get(), timeout=0.1
                )
                b64 = base64.b64encode(audio_bytes).decode("utf-8")
                await self._send(
                    Events.audio_input(self.prompt_name, self.audio_content_name, b64)
                )
                chunks_sent += 1
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break
            except Exception as exc:
                self._log.exception("Audio input processor error: %s", exc)
        self._log.debug("Audio input processor stopped — chunks sent: %d", chunks_sent)

    # Tool handling
    def handle_tool_request(self, tool_name: str, tool_content, tool_use_id: str):
        content_name = str(uuid.uuid4())
        self._log.info("Scheduling tool [%s] id=%s content=%s",
                       tool_name, tool_use_id, content_name)
        task = asyncio.create_task(
            self._execute_tool_and_send_result(
                tool_name, tool_content, tool_use_id, content_name
            )
        )
        self.pending_tool_tasks[content_name] = task
        task.add_done_callback(
            lambda t: self._on_tool_done(t, content_name)
        )

    def _on_tool_done(self, task: asyncio.Task, content_name: str):
        self.pending_tool_tasks.pop(content_name, None)
        if not task.cancelled() and (exc := task.exception()):
            self._log.error("Tool task [%s] failed: %s", content_name, exc)

    async def _execute_tool_and_send_result(
        self, tool_name: str, tool_content, tool_use_id: str, content_name: str
    ):
        try:
            result = await self.tool_processor.process_tool_async(tool_name, tool_content)
        except Exception as exc:
            self._log.exception("Tool [%s] execution error: %s", tool_name, exc)
            result = {"error": f"Tool execution failed: {exc}"}

        # Send result regardless of success/failure
        await self._send(Events.content_start_tool(self.prompt_name, content_name, tool_use_id))
        await self._send(Events.tool_result(self.prompt_name, content_name, result))
        await self._send(Events.content_end(self.prompt_name, content_name))
        self._log.info("Tool [%s] result sent to Bedrock", tool_name)

    # Response processor
    async def _process_responses(self):
        self._log.info("Response processor started")
        events_received = 0
        try:
            while self.is_active:
                try:
                    output = await self.stream_response.await_output()
                    result = await output[1].receive()

                    if not (result.value and result.value.bytes_):
                        continue

                    response_data = result.value.bytes_.decode("utf-8")
                    json_data = json.loads(response_data)
                    events_received += 1

                    if "event" in json_data:
                        await self._dispatch_event(json_data["event"])

                    await self.output_queue.put(json_data)

                except StopAsyncIteration:
                    self._log.info("Stream exhausted")
                    break
                except json.JSONDecodeError as exc:
                    self._log.warning("JSON decode error: %s", exc)
                except Exception as exc:
                    if "ValidationException" in str(exc):
                        self._log.error("Bedrock ValidationException: %s", exc)
                    else:
                        self._log.exception("Response processor error: %s", exc)
                    break

        finally:
            self._active.clear()
            self._log.info("Response processor stopped — events processed: %d", events_received)

    async def _dispatch_event(self, event: dict):
        """Route a single Bedrock event to the appropriate handler."""
        if "completionStart" in event:
            self._log.info("completionStart: %s", event)

        elif "contentStart" in event:
            cs = event["contentStart"]
            self.role = cs.get("role")
            if "additionalModelFields" in cs:
                try:
                    extra = json.loads(cs["additionalModelFields"])
                    self.display_assistant_text = extra.get("generationStage") == "SPECULATIVE"
                except json.JSONDecodeError:
                    pass
            self._log.info("contentStart — role=%s", self.role)

        elif "textOutput" in event:
            text = event["textOutput"]["content"]
            if '{ "interrupted" : true }' in text:
                self._log.info("Barge-in detected")
                self.barge_in = True
            if self.role == "ASSISTANT":
                # T1 — first text token from the model this turn
                if self._turn_timer:
                    self._turn_timer.mark_first_text()
                if self.display_assistant_text:
                    self._log.info("Assistant: %s", text)
                    print(f"Assistant: {text}")
            elif self.role == "USER":
                self._log.info("User: %s", text)
                print(f"User: {text}")

        elif "audioOutput" in event:
            audio_bytes = base64.b64decode(event["audioOutput"]["content"])
            # T2 — first audio chunk received from Bedrock this turn
            if self._turn_timer:
                self._turn_timer.mark_first_audio()
            try:
                self.audio_output_queue.put_nowait(audio_bytes)
            except asyncio.QueueFull:
                self._log.warning("Audio output queue full — dropping chunk")

        elif "toolUse" in event:
            self.toolUseContent = event["toolUse"]
            self.toolName       = event["toolUse"]["toolName"]
            self.toolUseId      = event["toolUse"]["toolUseId"]
            self._log.info("toolUse — name=%s id=%s", self.toolName, self.toolUseId)

        elif "contentEnd" in event:
            ce = event["contentEnd"]
            if ce.get("type") == "TOOL":
                self.handle_tool_request(self.toolName, self.toolUseContent, self.toolUseId)
            elif self.role == "USER":
                # T0 — user finished speaking; start a fresh timer for this turn
                self._turn_number += 1
                self._turn_timer = TurnTimer(self._turn_number)
                self._turn_timer.mark_user_end()
                self._log.debug("Turn %d timer started", self._turn_number)

        elif "completionEnd" in event:
            self._log.info("completionEnd")

        elif "usageEvent" in event:
            self._log.info("usageEvent: %s", event)

        else:
            self._log.debug("Unknown event type: %s", list(event.keys()))

    # Close 
    async def close(self):
        if not self.is_active:
            self._log.info("close() called on inactive stream")
            return

        self._log.info("Closing — cancelling %d pending tool task(s)",
                       len(self.pending_tool_tasks))
        for task in list(self.pending_tool_tasks.values()):
            task.cancel()

        if self.response_task and not self.response_task.done():
            self.response_task.cancel()

        await self.send_audio_content_end_event()
        await self.send_prompt_end_event()
        await self.send_session_end_event()

        if self.stream_response:
            await self.stream_response.input_stream.close()

        self._log.info("BedrockStreamManager closed")

# Stream Pool
class StreamPool:
    """
    Maintains one active BedrockStreamManager and one warm spare.

    Lifecycle
    ─────────
    • On start: opens active stream, then immediately begins warming a spare
      in the background so the next reconnect costs ~0 ms.
    • Keep-alive: sends a silent TEXT ping every KEEPALIVE_INTERVAL_S seconds
      on the active stream to prevent AWS idle-timeout.
    • On disconnect: promotes the warm spare to active (instant), notifies
      AudioStreamer via `_on_reconnect` callback, and starts warming a new spare.
    • Retry logic: exponential backoff (1 s, 2 s, 4 s … capped at 30 s) up to
      RECONNECT_MAX_TRIES before raising a fatal error.
    • All reconnects are transparent to the caller — `add_audio_chunk` and
      `audio_output_queue` always point to the current active manager.
    """

    def __init__(
        self,
        model_id: str = "amazon.nova-2-sonic-v1:0",
        region: str = "us-east-1",
        on_reconnect=None,          # async callable() — notified after each reconnect
    ):
        self._log        = logging.getLogger("bedrock_stream.StreamPool")
        self.model_id    = model_id
        self.region      = region
        self._on_reconnect = on_reconnect   # callback so AudioStreamer can re-send audio start

        self.active: BedrockStreamManager | None = None
        self._spare: BedrockStreamManager | None = None
        self._spare_task: asyncio.Task | None    = None
        self._keepalive_task: asyncio.Task | None = None
        self._reconnect_task: asyncio.Task | None = None
        self._closed = False

        self._reconnect_attempts = 0
        self._log.info("StreamPool created — model=%s region=%s", model_id, region)

    # Convenience proxy properties
    @property
    def audio_output_queue(self) -> asyncio.Queue:
        return self.active.audio_output_queue

    @property
    def barge_in(self) -> bool:
        return self.active.barge_in if self.active else False

    @barge_in.setter
    def barge_in(self, value: bool):
        if self.active:
            self.active.barge_in = value

    def add_audio_chunk(self, audio_bytes: bytes):
        if self.active:
            self.active.add_audio_chunk(audio_bytes)

    # Internal: build a fresh manager
    def _make_manager(self) -> BedrockStreamManager:
        return BedrockStreamManager(model_id=self.model_id, region=self.region)

    # Internal: open + init a manager, return it
    async def _open_manager(self) -> BedrockStreamManager:
        mgr = self._make_manager()
        await mgr.initialize_stream()
        return mgr

    # Start
    async def start(self) -> "StreamPool":
        self._log.info("StreamPool starting — opening active stream")
        t0 = time.perf_counter()
        self.active = await self._open_manager()
        self._log.info("Active stream ready in %.0f ms",
                       (time.perf_counter() - t0) * 1000)

        # Start watching the active stream for unexpected drops
        self._reconnect_task = asyncio.create_task(self._watch_active())
        # Warm a spare in the background immediately
        self._spare_task = asyncio.create_task(self._warm_spare())
        # Start keep-alive loop
        self._keepalive_task = asyncio.create_task(self._keepalive_loop())
        return self

    # Keep-alive
    async def _keepalive_loop(self):
        """Send a silent system ping every KEEPALIVE_INTERVAL_S to prevent idle close."""
        self._log.debug("Keep-alive loop started — interval=%.0f s", KEEPALIVE_INTERVAL_S)
        while not self._closed:
            try:
                await asyncio.sleep(KEEPALIVE_INTERVAL_S)
                if self._closed:
                    break
                if self.active and self.active.is_active:
                    # Send an empty text event as a no-op heartbeat
                    ping_content = str(uuid.uuid4())
                    await self.active._send(
                        Events.content_start_text(
                            self.active.prompt_name, ping_content, "SYSTEM"
                        )
                    )
                    await self.active._send(
                        Events.text_input(
                            self.active.prompt_name, ping_content, " "
                        )
                    )
                    await self.active._send(
                        Events.content_end(self.active.prompt_name, ping_content)
                    )
                    self._log.debug("Keep-alive ping sent")
            except asyncio.CancelledError:
                break
            except Exception as exc:
                self._log.warning("Keep-alive ping failed: %s", exc)
        self._log.debug("Keep-alive loop stopped")

    # Spare warming
    async def _warm_spare(self):
        """Open a spare stream in the background so the next reconnect is instant."""
        if self._closed:
            return
        self._log.info("Warming spare stream in background…")
        t0 = time.perf_counter()
        try:
            self._spare = await self._open_manager()
            self._log.info("Spare stream ready in %.0f ms",
                           (time.perf_counter() - t0) * 1000)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            self._log.warning("Failed to warm spare stream: %s — will retry on next reconnect", exc)
            self._spare = None

    # Watch active stream
    async def _watch_active(self):
        """Poll the active stream; trigger reconnect if it goes inactive unexpectedly."""
        while not self._closed:
            await asyncio.sleep(1.0)
            if self._closed:
                break
            if self.active and not self.active.is_active:
                self._log.warning("Active stream went inactive — triggering reconnect")
                await self._do_reconnect()

    # Reconnect
    async def _do_reconnect(self):
        """
        Promote spare → active (instant if warm), then warm a new spare.
        Retries with exponential backoff if the spare isn't ready yet.
        """
        if self._closed:
            return

        self._reconnect_attempts += 1
        attempt = self._reconnect_attempts
        self._log.info("Reconnect attempt %d / %d", attempt, RECONNECT_MAX_TRIES)

        if attempt > RECONNECT_MAX_TRIES:
            self._log.error("Exceeded max reconnect attempts (%d) — giving up", RECONNECT_MAX_TRIES)
            raise RuntimeError(f"StreamPool: exceeded {RECONNECT_MAX_TRIES} reconnect attempts")

        # Cancel old spare-warming task if still running
        if self._spare_task and not self._spare_task.done():
            self._spare_task.cancel()
            await asyncio.gather(self._spare_task, return_exceptions=True)

        t0 = time.perf_counter()

        if self._spare and self._spare.is_active:
            # ── Fast path: spare is already warm ──
            self._log.info("Promoting warm spare to active (instant reconnect)")
            old_active = self.active
            self.active = self._spare
            self._spare = None
            elapsed_ms = (time.perf_counter() - t0) * 1000
            self._log.info("Reconnect complete in %.0f ms (spare promoted)", elapsed_ms)
            # Close the old active quietly in the background
            asyncio.create_task(self._close_quietly(old_active))
        else:
            # ── Slow path: no warm spare, open a new one with backoff ──
            delay = min(RECONNECT_BASE_DELAY * (2 ** (attempt - 1)), 30.0)
            self._log.warning("No warm spare available — waiting %.1f s before reconnect", delay)
            await asyncio.sleep(delay)
            try:
                self.active = await self._open_manager()
                elapsed_ms = (time.perf_counter() - t0) * 1000
                self._log.info("Reconnect complete in %.0f ms (fresh open)", elapsed_ms)
                self._reconnect_attempts = 0  # reset on success
            except Exception as exc:
                self._log.exception("Reconnect failed: %s", exc)
                await self._do_reconnect()   # recurse → next attempt
                return

        # Notify AudioStreamer to re-send audio content start on new stream
        if self._on_reconnect:
            try:
                await self._on_reconnect()
            except Exception as exc:
                self._log.warning("on_reconnect callback error: %s", exc)

        # Start warming the next spare
        self._spare_task = asyncio.create_task(self._warm_spare())
        # Restart keepalive on new active
        if self._keepalive_task and not self._keepalive_task.done():
            self._keepalive_task.cancel()
        self._keepalive_task = asyncio.create_task(self._keepalive_loop())

    @staticmethod
    async def _close_quietly(mgr: BedrockStreamManager | None):
        if mgr is None:
            return
        try:
            await mgr.close()
        except Exception:
            pass

    # ── Send audio content start on the current active stream ────────────────
    async def send_audio_content_start_event(self):
        if self.active:
            await self.active.send_audio_content_start_event()

    # ── Close everything ─────────────────────────────────────────────────────
    async def close(self):
        self._log.info("StreamPool closing")
        self._closed = True

        for task in [self._keepalive_task, self._spare_task, self._reconnect_task]:
            if task and not task.done():
                task.cancel()

        await asyncio.gather(
            self._close_quietly(self.active),
            self._close_quietly(self._spare),
            return_exceptions=True,
        )
        self.active = None
        self._spare = None
        self._log.info("StreamPool closed")


# Audio Streamer
class AudioStreamer:

    def __init__(self, stream_pool: StreamPool, loop: asyncio.AbstractEventLoop = None):
        self._log = logging.getLogger("bedrock_stream.AudioStreamer")
        self.stream_pool = stream_pool
        self.loop = loop or asyncio.get_running_loop()
        self.is_streaming = False
        self._stop_event = asyncio.Event()

        self._log.info("Initialising PyAudio")
        self.p = time_it("PyAudio.init", pyaudio.PyAudio)

        self._log.info("Opening input stream — rate=%d", INPUT_SAMPLE_RATE)
        self.input_stream = time_it(
            "PyAudio.open_input",
            lambda: self.p.open(
                format=FORMAT,
                channels=CHANNELS,
                rate=INPUT_SAMPLE_RATE,
                input=True,
                frames_per_buffer=CHUNK_SIZE,
                stream_callback=self._input_callback,
            ),
        )

        self._log.info("Opening output stream — rate=%d", OUTPUT_SAMPLE_RATE)
        self.output_stream = time_it(
            "PyAudio.open_output",
            lambda: self.p.open(
                format=FORMAT,
                channels=CHANNELS,
                rate=OUTPUT_SAMPLE_RATE,
                output=True,
                frames_per_buffer=CHUNK_SIZE,
            ),
        )
        self._log.info("AudioStreamer ready")

    # PyAudio callback
    def _input_callback(self, in_data, frame_count, time_info, status):
        if status:
            self._log.warning("PyAudio input status: %s", status)
        if self.is_streaming and in_data:
            asyncio.run_coroutine_threadsafe(
                self._forward_audio(in_data), self.loop
            )
        return (None, pyaudio.paContinue)

    async def _forward_audio(self, audio_data: bytes):
        self.stream_pool.add_audio_chunk(audio_data)

    async def _on_reconnect(self):
        """Called by StreamPool after a seamless reconnect — re-sends audio content start."""
        self._log.info("Reconnect callback: re-sending audio content start on new stream")
        await self.stream_pool.send_audio_content_start_event()

    # Streaming lifecycle 
    async def start_streaming(self):
        if self.is_streaming:
            return

        self._log.info("Starting streaming session")
        print("Streaming started. Speak into your microphone…")
        print("Press Enter to stop.")

        # Register reconnect callback on pool
        self.stream_pool._on_reconnect = self._on_reconnect

        await time_it_async(
            "send_audio_content_start",
            lambda: self.stream_pool.send_audio_content_start_event(),
        )

        self.is_streaming = True
        self._stop_event.clear()

        if not self.input_stream.is_active():
            self.input_stream.start_stream()

        output_task = asyncio.create_task(self._play_output_audio())

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, input)

        self._log.info("Enter pressed — stopping")
        self._stop_event.set()
        output_task.cancel()
        await asyncio.gather(output_task, return_exceptions=True)
        await self.stop_streaming()

    async def _play_output_audio(self):
        self._log.info("Output playback started")
        chunks_played = 0
        loop = asyncio.get_running_loop()
        while self.is_streaming:
            try:
                if self.stream_pool.barge_in:
                    q = self.stream_pool.audio_output_queue
                    qsize = q.qsize()
                    self._log.info("Barge-in: dropping %d chunk(s)", qsize)
                    while not q.empty():
                        try:
                            q.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                    self.stream_pool.barge_in = False
                    await asyncio.sleep(0.05)
                    continue

                audio_data = await asyncio.wait_for(
                    self.stream_pool.audio_output_queue.get(), timeout=0.1
                )
                await loop.run_in_executor(None, self.output_stream.write, audio_data)
                chunks_played += 1

            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break
            except Exception as exc:
                if self.is_streaming:
                    self._log.exception("Playback error: %s", exc)
                await asyncio.sleep(0.05)

        self._log.info("Output playback stopped — chunks played: %d", chunks_played)

    async def stop_streaming(self):
        if not self.is_streaming:
            return

        self._log.info("Stopping AudioStreamer")
        self.is_streaming = False

        if self.input_stream:
            if self.input_stream.is_active():
                self.input_stream.stop_stream()
            self.input_stream.close()

        if self.output_stream:
            if self.output_stream.is_active():
                self.output_stream.stop_stream()
            self.output_stream.close()

        if self.p:
            self.p.terminate()

        await self.stream_pool.close()
        self._log.info("AudioStreamer stopped")


# Entry point
async def main(debug: bool = False):
    setup_logging(debug=debug)
    logger = logging.getLogger("bedrock_stream.main")
    logger.info("Application starting — debug=%s", debug)

    # StreamPool owns all Bedrock stream lifecycle (keep-warm + reconnect)
    pool = StreamPool(model_id="amazon.nova-2-sonic-v1:0", region="us-east-1")

    loop = asyncio.get_running_loop()

    # Open the active Bedrock stream and init PyAudio in parallel
    audio_streamer, _ = await asyncio.gather(
        asyncio.to_thread(lambda: AudioStreamer(pool, loop=loop)),
        pool.start(),
    )

    logger.info("Ready — entering streaming loop")
    try:
        await audio_streamer.start_streaming()
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt — shutting down")
        print("\nInterrupted.")
    except Exception as exc:
        logger.exception("Unexpected error: %s", exc)
    finally:
        await audio_streamer.stop_streaming()
        logger.info("Application exited cleanly")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Nova Sonic Python Streaming (optimised)")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    try:
        asyncio.run(main(debug=args.debug))
    except Exception as exc:
        logging.getLogger("bedrock_stream").exception("Fatal error: %s", exc)
        print(f"Fatal error: {exc}")
        if args.debug:
            import traceback
            traceback.print_exc()