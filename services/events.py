import json
from config import INPUT_SAMPLE_RATE, OUTPUT_SAMPLE_RATE
# Event builders
class Events:
    """JSON event builders for communicating with the assistant via the StreamPool."""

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

