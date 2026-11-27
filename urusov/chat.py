from html import escape

from .configs import Config
from .prompts import Prompts
from .retrieval import HybridRetriever


class LegalChat:
    def __init__(self, config: Config, prompts: Prompts):
        self.prompts = prompts
        self.retriever = HybridRetriever(config)

    def prepare(self, question: str, history, attachment: dict | None):
        passages = [
            {"id": number, "source": hit["metadata"], "text": hit["page_content"]}
            for number, hit in enumerate(self.retriever.retrieve(question), 1)
        ]
        messages = self.prompts.legal_messages(question, attachment, passages, history)
        if not passages:
            return messages, ""
        labels = [
            f"{passage['id']}. {escape(' '.join(passage['source'].split()))}"
            for passage in passages
        ]
        return messages, "\n\n**Найденные источники**\n\n" + "\n".join(labels)
