from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
import sqlite3

from fastapi.testclient import TestClient

from docusense.api import create_app
from docusense.config import Settings
from docusense.repository import Repository
from test_api_stage1 import stage1_client


def upload_sample(client, auth):
    result = client.post('/api/v1/documents', headers=auth('admin@example.test', 'admin-password-123'),
        files={'file': ('sample.pdf', Path('data/sample.pdf').read_bytes(), 'application/pdf')})
    assert result.status_code == 201, result.text
    return result.json()['document']['document_id']


def new_chat(client, headers, title=None):
    result = client.post('/api/v1/chats', headers=headers, json={'title': title} if title else {})
    assert result.status_code == 201, result.text
    return result.json()['id']


def send(client, headers, chat_id, question, request_id=None):
    return client.post(f'/api/v1/chats/{chat_id}/messages', headers=headers,
                       json={'question': question, 'request_id': request_id or str(uuid4())})


def test_private_chats_survive_app_recreation_and_preserve_citations(tmp_path, setup_store):
    prompts = []
    def chat_factory(settings):
        def invoke(prompt):
            prompts.append(prompt)
            return SimpleNamespace(content='Full-time employees receive 20 days of paid annual leave [1].')
        return SimpleNamespace(invoke=invoke)
    client, repo, fake, auth = stage1_client(tmp_path, setup_store, chat_factory)
    doc_id = upload_sample(client, auth)
    alice = auth('alice@example.test', 'alice-password-123')
    bob = auth('bob@example.test', 'bob-password-123')
    first, second = new_chat(client, alice), new_chat(client, alice, 'Second thread')
    assert send(client, alice, first, 'Alpha question').status_code == 200
    assert send(client, alice, second, 'Beta question').status_code == 200
    assert 'Alpha question' not in prompts[-1]
    response = send(client, alice, first, 'What about that?')
    assert response.status_code == 200, response.text
    assert response.json()['answer'] == response.json()['assistant_message']['content']
    assert response.json()['citations'][0]['document_id'] == doc_id
    assert 'Alpha question' in prompts[-1] and 'Beta question' not in prompts[-1]
    assert response.json()['assistant_message']['citations'][0]['document_id'] == doc_id
    assert response.json()['assistant_message']['citations'][0]['current'] is True

    # A new API process can read the same DB, token key and owned messages.
    settings = Settings('g', 'p', 'test', tmp_path)
    fresh = TestClient(create_app(settings, Repository(tmp_path / 'application.sqlite3'),
        lambda settings, owner: setup_store[0](owner), chat_factory))
    assert {chat['id'] for chat in fresh.get('/api/v1/chats', headers=alice).json()} == {first, second}
    messages = fresh.get(f'/api/v1/chats/{first}/messages', headers=alice).json()
    assert [message['role'] for message in messages] == ['user', 'assistant', 'user', 'assistant']
    assert messages[1]['citations'][0]['source_name'] == 'sample.pdf'
    assert fresh.get(f'/api/v1/chats/{second}/messages', headers=alice).json()[0]['content'] == 'Beta question'
    assert fresh.get('/api/v1/chats', headers=bob).json() == []
    for path in (f'/api/v1/chats/{first}', f'/api/v1/chats/{first}/messages'):
        assert fresh.get(path, headers=bob).status_code == 404
        assert fresh.get(path, headers=auth('admin@example.test','admin-password-123')).status_code == 404
    assert fresh.patch(f'/api/v1/chats/{first}', headers=bob, json={'title': 'Stolen'}).status_code == 404
    assert fresh.delete(f'/api/v1/chats/{first}', headers=bob).status_code == 404
    assert send(fresh, bob, first, 'Read Alice history').status_code == 404

    assert fresh.patch(f'/api/v1/chats/{second}', headers=alice, json={'title':'Renamed'}).json()['title'] == 'Renamed'
    assert fresh.get(f'/api/v1/chats/{first}/messages', headers=alice,
                     params={'limit':2, 'offset':0}).json()[0]['content'] == 'What about that?'
    assert fresh.delete(f'/api/v1/chats/{first}', headers=alice).status_code == 204
    assert fresh.get(f'/api/v1/chats/{first}/messages', headers=alice).status_code == 404
    assert fresh.get('/api/v1/search', headers=alice, params={'q':'sample'}).json()
    assert fresh.get(f'/api/v1/chats/{second}/messages', headers=alice).status_code == 200
    assert any(fake.index.records.values())  # Deleting a chat never deletes shared vectors.


def test_retry_is_idempotent_and_failed_generation_writes_nothing(tmp_path, setup_store):
    calls = []
    def invoke(prompt):
        calls.append(prompt)
        if len(calls) == 1:
            raise RuntimeError('private provider failure')
        return SimpleNamespace(content='Full-time employees receive 20 days of paid annual leave [1].')
    client, repo, _, auth = stage1_client(tmp_path, setup_store,
        lambda settings: SimpleNamespace(invoke=invoke))
    upload_sample(client, auth)
    alice = auth('alice@example.test','alice-password-123')
    chat_id = new_chat(client, alice)
    request_id = str(uuid4())
    assert send(client, alice, chat_id, 'First request', request_id).status_code == 503
    assert client.get(f'/api/v1/chats/{chat_id}/messages', headers=alice).json() == []
    answer = send(client, alice, chat_id, 'First request', request_id)
    assert answer.status_code == 200
    replay = send(client, alice, chat_id, 'First request', request_id)
    assert replay.json() == answer.json() and len(calls) == 2
    assert len(client.get(f'/api/v1/chats/{chat_id}/messages', headers=alice).json()) == 2
    assert send(client, alice, chat_id, 'Different question', request_id).status_code == 409
    assert client.get(f'/api/v1/chats/{chat_id}', headers=alice).json()['title'] == 'First request'


def test_context_is_last_five_exchanges_of_this_chat(tmp_path, setup_store):
    prompts = []
    def invoke(prompt):
        prompts.append(prompt)
        return SimpleNamespace(content='Full-time employees receive 20 days of paid annual leave [1].')
    client, _, _, auth = stage1_client(tmp_path, setup_store,
        lambda settings: SimpleNamespace(invoke=invoke))
    upload_sample(client, auth)
    alice = auth('alice@example.test','alice-password-123')
    chat_id = new_chat(client, alice)
    for number in range(7):
        assert send(client, alice, chat_id, f'Question {number}').status_code == 200
    assert 'Question 0' not in prompts[-1]
    assert 'Question 1' in prompts[-1] and 'Question 5' in prompts[-1]
    assert 'Question 6' in prompts[-1]
    assert len(client.get(f'/api/v1/chats/{chat_id}/messages', headers=alice).json()) == 14


def test_citation_snapshot_survives_document_deletion(tmp_path, setup_store):
    client, _, _, auth = stage1_client(tmp_path, setup_store)
    doc_id = upload_sample(client, auth)
    alice = auth('alice@example.test','alice-password-123')
    chat_id = new_chat(client, alice)
    assert send(client, alice, chat_id, 'What is in the sample?').status_code == 200
    assert client.delete(f'/api/v1/documents/{doc_id}',
        headers=auth('admin@example.test','admin-password-123')).status_code == 204
    citations = client.get(f'/api/v1/chats/{chat_id}/messages', headers=alice).json()[1]['citations']
    assert citations[0]['current'] is False
    assert citations[0]['snippet']
    assert client.get('/api/v1/search', headers=alice, params={'q':'sample'}).json() == []


def test_upgrade_existing_stage1_database_in_place(tmp_path):
    path = tmp_path / 'old.sqlite3'
    with sqlite3.connect(path) as db:
        db.executescript(Path('docusense/migrations/001_initial.sql').read_text())
        db.execute('PRAGMA user_version=1')
        db.execute("INSERT INTO users VALUES ('old-user','old@example.test','hash','user',1,'2026-01-01')")
    repo = Repository(path)
    assert repo.user_by_id('old-user')['email'] == 'old@example.test'
    chat = repo.create_chat('old-user')
    assert repo.chat(chat['id'], 'old-user')
    assert Repository(path).chat(chat['id'], 'old-user')
