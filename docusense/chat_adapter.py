"""Chat provider boundary used by the authenticated API."""

from langchain_groq import ChatGroq
from .gemini_adapter import GeminiChat, make_client


def build_chat_model(settings):
    if settings.llm_provider == 'groq':
        return ChatGroq(model=settings.chat_model, api_key=settings.groq_api_key,
                        temperature=0, timeout=30, max_retries=1)
    return GeminiChat(make_client(settings.google_api_key), settings.chat_model)
