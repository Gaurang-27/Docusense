"""Private chat workflow over an injectable answer service and SQLite repository."""
import sqlite3
import time
from .observability import timed


class ChatService:
    def __init__(self, repository, answers, settings):
        self.repository, self.answers, self.settings = repository, answers, settings

    def send(self, chat_id: str, user_id: str, question: str, request_id: str):
        if not self.repository.chat(chat_id, user_id):
            raise KeyError(chat_id)
        previous = self.repository.exchange_by_request(chat_id, user_id, request_id)
        if previous:
            if previous['user_message']['content'] != question:
                raise ValueError('Request ID was already used for a different question.')
            return previous
        history = self.repository.recent_turns(chat_id, user_id, limit=5)
        if history is None:
            raise KeyError(chat_id)
        start = time.monotonic()
        answer = self.answers.ask(question, history=history)
        latency_ms = round((time.monotonic() - start) * 1000)
        try:
            with timed('persistence'):
                return self.repository.save_exchange(chat_id, user_id, request_id, question, answer,
                                                     self.settings.chat_model, latency_ms)
        except sqlite3.IntegrityError:
            # A concurrent retry may have committed the same request while this model call ran.
            previous = self.repository.exchange_by_request(chat_id, user_id, request_id)
            if previous and previous['user_message']['content'] == question:
                return previous
            raise
