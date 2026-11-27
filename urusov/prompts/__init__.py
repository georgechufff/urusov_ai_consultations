import json
from pathlib import Path


class Prompts:
    directory = Path(__file__).resolve().parent

    def __init__(self):
        self.legal = self.read("legal_answer")

    def read(self, name: str) -> str:
        return (self.directory / name).read_text(encoding="utf-8-sig").strip()

    def legal_messages(self, question, attachment, passages, history):
        return [
            {"role": "system", "content": self.legal},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "conversation": history,
                        "legal_sources": passages,
                        "attachment": attachment,
                        "question": question,
                    },
                    ensure_ascii=False,
                ),
            },
        ]
