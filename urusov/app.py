import json
import logging
import time
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .chat import LegalChat
from .configs import Config
from .prompts import Prompts
from .retrieval import IndexUnavailable

logger = logging.getLogger(__name__)


class ContentPart(BaseModel):
    type: str
    text: str = ""


class Message(BaseModel):
    role: str
    content: str | list[ContentPart] | None = None

    @property
    def text(self):
        if isinstance(self.content, list):
            return "\n".join(part.text for part in self.content if part.type == "text").strip()
        return (self.content or "").strip()



class ChatRequest(BaseModel):
    model: str
    messages: list[Message]
    stream: bool = False


class ChatAPI:
    def __init__(self, config: Config):
        self.config = config
        prompts = Prompts()
        self.chat = LegalChat(config, prompts)
        self.app = FastAPI(title="Urusov API")
        self.app.add_api_route("/v1/models", self.models, methods=["GET"])
        self.app.add_api_route("/v1/chat/completions", self.complete, methods=["POST"])

    def models(self):
        return {
            "object": "list",
            "data": [{"id": self.config.model_id, "object": "model", "owned_by": "urusov"}],
        }

    def complete(self, request: ChatRequest):
        config = self.config
        if request.model != config.model_id:
            raise HTTPException(404, "Unknown Urusov model.")
        user_index = next(
            (
                i
                for i in reversed(range(len(request.messages)))
                if request.messages[i].role == "user"
            ),
            None,
        )
        if user_index is None:
            raise HTTPException(422, "Добавьте вопрос.")
        latest = request.messages[user_index]
        question = latest.text
        if not question or len(question) > config.question_chars:
            raise HTTPException(422, f"Введите вопрос до {config.question_chars} символов.")

        previous = [
            item for item in request.messages[:user_index] if item.role in {"user", "assistant"}
        ]
        history = [
            {"role": item.role, "text": item.text[: config.question_chars]}
            for item in previous[-2 * config.history_turns :]
        ]
        # Open WebUI injects extracted document text as system context in this deployment.
        context = "\n\n".join(item.text for item in request.messages if item.role == "system")
        try:
            attachment = (
                {
                    "text": context[: config.attachment_chars],
                    "truncated": len(context) > config.attachment_chars,
                }
                if context
                else None
            )
            messages, sources = self.chat.prepare(question, history, attachment)
            envelope = {
                "id": f"chatcmpl-{uuid4().hex}",
                "created": int(time.time()),
                "model": config.model_id,
            }
            if request.stream:
                upstream = config.chat_client.chat.completions.create(
                    model=config.main_model, messages=messages, stream=True
                )
                return StreamingResponse(
                    self.stream(upstream, envelope, sources), media_type="text/event-stream"
                )
            answer = config.complete(messages, config.main_model)
        except HTTPException:
            raise
        except IndexUnavailable as exc:
            raise HTTPException(503, str(exc)) from exc
        except Exception as exc:
            logger.exception("Chat request failed")
            raise HTTPException(503, "Не удалось получить ответ. Попробуйте ещё раз.") from exc

        return {
            **envelope,
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": answer + sources},
                    "finish_reason": "stop",
                }
            ],
        }

    @staticmethod
    def stream(upstream, envelope, sources):
        def event(delta, reason=None):
            data = {
                **envelope,
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
            }
            return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"

        reason = "stop"
        with upstream as chunks:
            yield event({"role": "assistant"})
            for chunk in chunks:
                if chunk.choices:
                    choice = chunk.choices[0]
                    if choice.delta.content:
                        yield event({"content": choice.delta.content})
                    reason = choice.finish_reason or reason
        if sources:
            yield event({"content": sources})
        yield event({}, reason)
        yield "data: [DONE]\n\n"


app = ChatAPI(Config()).app

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=7860)
