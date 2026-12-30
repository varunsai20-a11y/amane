"""Text replies that can also carry a verified bilingual spoken summary."""


class BilingualReply(str):
    def __new__(cls, display: str, english: str, japanese: str | None = None):
        reply = super().__new__(cls, display)
        reply.english = english
        reply.japanese = japanese
        return reply
