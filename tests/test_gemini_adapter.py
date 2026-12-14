"""Provider contract tests without credentials or network calls."""
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from docusense.config import DocuSenseError, EMBEDDING_MODEL
from docusense.gemini_adapter import GeminiEmbeddings, GeminiChat, make_client


def test_client_uses_explicit_key_v1beta_and_bounded_timeout(monkeypatch):
    import google
    client = Mock()
    options = Mock(return_value='options')
    types = SimpleNamespace(HttpOptions=options)
    genai = SimpleNamespace(Client=client, types=types)
    monkeypatch.setitem(sys.modules, 'google.genai', genai)
    monkeypatch.setitem(sys.modules, 'google.genai.types', types)
    monkeypatch.setattr(google, 'genai', genai, raising=False)
    assert make_client('private-key') is client.return_value
    assert client.call_args.kwargs == {'api_key': 'private-key', 'http_options': 'options'}
    assert options.call_args.kwargs == {'api_version': 'v1beta', 'timeout': 30_000}


def test_client_setup_error_redacts_transport_details(monkeypatch):
    import google
    types = SimpleNamespace(HttpOptions=Mock(return_value='options'))
    genai = SimpleNamespace(Client=Mock(side_effect=RuntimeError('private proxy address')),
                            types=types)
    monkeypatch.setitem(sys.modules, 'google.genai', genai)
    monkeypatch.setitem(sys.modules, 'google.genai.types', types)
    monkeypatch.setattr(google, 'genai', genai, raising=False)
    with pytest.raises(DocuSenseError) as exc:
        make_client('private-key')
    assert 'proxy settings' in str(exc.value)
    assert 'private' not in str(exc.value)


def test_embedding_task_types_batch_order_and_empty_result():
    calls = []
    def embed_content(*, model, contents, config):
        calls.append((model, contents, config))
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[float(len(text)), 0.0, 2.0])
                                           for text in (contents if isinstance(contents, list)
                                                        else [contents])])
    embeddings = GeminiEmbeddings(SimpleNamespace(models=SimpleNamespace(embed_content=embed_content)))
    assert embeddings.embed_documents([]) == []
    assert len(embeddings.embed_documents(['a'] * 101)) == 101
    assert len(embeddings.embed_query('question')) == 3
    assert [len(c[1]) for c in calls[:2]] == [100, 1]
    assert all(c[0] == EMBEDDING_MODEL and c[2] == {'task_type': 'RETRIEVAL_DOCUMENT'}
               for c in calls[:2])
    assert calls[2] == (EMBEDDING_MODEL, 'question', {'task_type': 'RETRIEVAL_QUERY'})


def test_incomplete_embedding_response_fails_closed():
    client = SimpleNamespace(models=SimpleNamespace(embed_content=lambda **kw:
        SimpleNamespace(embeddings=[SimpleNamespace(values=None)])))
    embeddings = GeminiEmbeddings(client)
    with pytest.raises(DocuSenseError, match='incomplete document'):
        embeddings.embed_documents(['text'])
    with pytest.raises(DocuSenseError, match='incomplete query'):
        embeddings.embed_query('question')


def test_gemini_chat_returns_plain_content_and_no_automatic_tools():
    generate = Mock(return_value=SimpleNamespace(text='A cited answer [1].'))
    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate))
    assert GeminiChat(client, 'gemini-model').invoke('prompt').content == 'A cited answer [1].'
    assert generate.call_args.kwargs == {'model': 'gemini-model', 'contents': 'prompt',
                                        'config': {'temperature': 0}}
