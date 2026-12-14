"""Small google.genai boundary for the active Gemini embedding/chat paths."""
from types import SimpleNamespace

from .config import DocuSenseError, EMBEDDING_MODEL


def make_client(api_key):
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        raise DocuSenseError('Install the project venv dependencies to use Gemini.') from None
    # Match the previous v1beta integration and bound each remote request.
    try:
        return genai.Client(api_key=api_key, http_options=types.HttpOptions(
            api_version='v1beta', timeout=30_000))
    except Exception:
        raise DocuSenseError('Gemini client initialization failed. Check venv dependencies and proxy settings.') from None


class GeminiEmbeddings:
    def __init__(self, client, model=EMBEDDING_MODEL):
        self.client, self.model = client, model

    def embed_documents(self, texts):
        if not texts:
            return []
        vectors = []
        for start in range(0, len(texts), 100):
            batch = texts[start:start + 100]
            response = self.client.models.embed_content(
                model=self.model, contents=batch,
                config={'task_type': 'RETRIEVAL_DOCUMENT'})
            embeddings = response.embeddings or []
            if len(embeddings) != len(batch) or any(e.values is None for e in embeddings):
                raise DocuSenseError('Gemini returned incomplete document embeddings.')
            vectors.extend([list(e.values) for e in embeddings])
        return vectors

    def embed_query(self, text):
        response = self.client.models.embed_content(
            model=self.model, contents=text,
            config={'task_type': 'RETRIEVAL_QUERY'})
        embeddings = response.embeddings or []
        if len(embeddings) != 1 or embeddings[0].values is None:
            raise DocuSenseError('Gemini returned an incomplete query embedding.')
        return list(embeddings[0].values)


class GeminiChat:
    def __init__(self, client, model):
        self.client, self.model = client, model

    def invoke(self, prompt):
        response = self.client.models.generate_content(
            model=self.model, contents=prompt, config={'temperature': 0})
        return SimpleNamespace(content=response.text or '')
