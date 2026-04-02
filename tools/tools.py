import asyncio
import uuid
from services.events import Events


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
