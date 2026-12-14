from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
from docusense.answer import PROMPT_VERSION
from docusense.api import create_app
from docusense.config import Settings
from docusense.repository import Repository, COLLECTION_OWNER
from docusense.security import hash_password, verify_password, TokenSigner


def stage1_client(tmp_path, setup_store, chat_factory=None):
    factory, fake_client = setup_store
    settings = Settings('private-google-key', 'private-pinecone-key', 'test', tmp_path)
    repository = Repository(tmp_path / 'application.sqlite3')
    repository.create_user('admin@example.test', hash_password('admin-password-123'), 'admin')
    repository.create_user('alice@example.test', hash_password('alice-password-123'), 'user')
    repository.create_user('bob@example.test', hash_password('bob-password-123'), 'user')
    app = create_app(settings, repository, lambda settings, owner: factory(owner),
                     chat_factory=chat_factory or (lambda settings: SimpleNamespace(
                         invoke=lambda prompt: SimpleNamespace(content='Full-time employees receive 20 days of paid annual leave [1].'))))
    client = TestClient(app)
    def auth(email, password):
        result = client.post('/api/v1/auth/login', json={'email': email, 'password': password})
        assert result.status_code == 200, result.text
        return {'Authorization': 'Bearer ' + result.json()['access_token']}
    return client, repository, fake_client, auth


def test_authentication_and_roles(tmp_path, setup_store):
    client, repo, _, auth = stage1_client(tmp_path, setup_store)
    assert client.get('/health').json() == {'status': 'ok'}
    assert client.get('/api/v1/documents').status_code == 401
    assert client.get('/api/v1/documents', headers={'Authorization': 'Bearer bogus'}).status_code == 401
    assert client.post('/api/v1/auth/login', json={'email':'alice@example.test','password':'wrong'}).status_code == 401
    alice = auth('alice@example.test', 'alice-password-123')
    assert client.get('/api/v1/auth/me', headers=alice).json()['role'] == 'user'
    content = Path('data/sample.pdf').read_bytes()
    assert client.post('/api/v1/documents', headers=alice, files={'file':('sample.pdf',content,'application/pdf')}).status_code == 403
    assert client.post('/api/v1/documents/nope/reindex', headers=alice).status_code == 403
    assert client.delete('/api/v1/documents/nope', headers=alice).status_code == 403
    user = repo.user_by_email('alice@example.test')
    with repo.connect() as db:
        db.execute('UPDATE users SET active=0 WHERE id=?', (user['id'],))
    assert client.get('/api/v1/auth/me', headers=alice).status_code == 401


def test_shared_collection_and_document_lifecycle(tmp_path, setup_store):
    client, repo, fake, auth = stage1_client(tmp_path, setup_store)
    admin = auth('admin@example.test', 'admin-password-123')
    alice = auth('alice@example.test', 'alice-password-123')
    bob = auth('bob@example.test', 'bob-password-123')
    content = Path('data/sample.pdf').read_bytes()
    uploaded = client.post('/api/v1/documents', headers=admin,
                           files={'file':('sample.pdf',content,'application/pdf')})
    assert uploaded.status_code == 201, uploaded.text
    doc = uploaded.json()['document']
    assert doc['status'] == 'active' and doc['chunk_count'] == 1
    assert not uploaded.json()['duplicate']
    assert len(client.get('/api/v1/documents', headers=alice).json()) == 1
    # A fresh app instance uses the same durable metadata and collection scope.
    fresh = TestClient(create_app(Settings('g','p','test',tmp_path), Repository(tmp_path/'application.sqlite3'),
                                  lambda settings, owner: setup_store[0](owner)))
    assert fresh.get('/api/v1/documents', headers=bob).json()[0]['document_id'] == doc['document_id']
    for headers in (alice, bob):
        hits = fresh.get('/api/v1/search', params={'q':'sample'}, headers=headers)
        assert hits.status_code == 200 and hits.json()[0]['document_id'] == doc['document_id']
        assert hits.json()[0]['page'] == 1
    duplicate = client.post('/api/v1/documents', headers=admin,
                            files={'file':('renamed.pdf',content,'application/pdf')})
    assert duplicate.json()['duplicate']
    assert len([call for call in fake.index.calls if call[0]=='upsert']) == 1
    assert client.post(f"/api/v1/documents/{doc['document_id']}/reindex", headers=admin).status_code == 200
    assert client.delete(f"/api/v1/documents/{doc['document_id']}", headers=admin).status_code == 204
    assert client.get('/api/v1/documents', headers=bob).json() == []
    assert client.get(f"/api/v1/documents/{doc['document_id']}", headers=alice).status_code == 404
    assert client.get('/api/v1/search', params={'q':'sample'}, headers=alice).json() == []


def test_failed_publication_remains_hidden(tmp_path, setup_store, monkeypatch):
    client, repo, fake, auth = stage1_client(tmp_path, setup_store)
    monkeypatch.setattr(fake.index, 'fetch', lambda **kwargs: {'vectors':{}})
    result = client.post('/api/v1/documents', headers=auth('admin@example.test','admin-password-123'),
                         files={'file':('sample.pdf',Path('data/sample.pdf').read_bytes(),'application/pdf')})
    assert result.status_code == 503
    assert repo.documents() == []
    assert repo.documents(active_only=False)[0]['status'] == 'failed'
    assert client.get('/api/v1/search', headers=auth('alice@example.test','alice-password-123'),
                      params={'q':'sample'}).json() == []


def test_sql_revision_allowlist_blocks_manifest_only_records(tmp_path, setup_store):
    client, repo, fake, auth = stage1_client(tmp_path, setup_store)
    store = setup_store[0](COLLECTION_OWNER)
    from docusense.rag import pdf_chunks
    doc_id, chunks = pdf_chunks(Path('data/sample.pdf'),'sample.pdf',COLLECTION_OWNER)
    store.ingest_chunks(doc_id, chunks)
    assert client.get('/api/v1/search', headers=auth('bob@example.test','bob-password-123'),
                      params={'q':'sample'}).json() == []


def test_password_and_token_roundtrip(tmp_path):
    encoded = hash_password('a-strong-password')
    assert verify_password('a-strong-password', encoded)
    assert not verify_password('wrong-password', encoded)
    signer = TokenSigner(tmp_path / 'token.key')
    token = signer.issue('user-1')
    assert TokenSigner(tmp_path / 'token.key').subject(token) == 'user-1'
    assert signer.subject('tampered') is None


def test_failed_delete_is_hidden_and_retryable(tmp_path, setup_store, monkeypatch):
    client, repo, fake, auth = stage1_client(tmp_path, setup_store)
    admin = auth('admin@example.test', 'admin-password-123')
    user = auth('alice@example.test', 'alice-password-123')
    response = client.post('/api/v1/documents', headers=admin,
        files={'file':('sample.pdf',Path('data/sample.pdf').read_bytes(),'application/pdf')})
    doc_id = response.json()['document']['document_id']
    original = fake.index.delete
    monkeypatch.setattr(fake.index, 'delete', lambda **kwargs: (_ for _ in ()).throw(RuntimeError('private')))
    assert client.delete(f'/api/v1/documents/{doc_id}', headers=admin).status_code == 503
    assert repo.document(doc_id)['status'] == 'delete_pending'
    assert client.get('/api/v1/documents', headers=user).json() == []
    assert client.get('/api/v1/search', headers=user, params={'q':'sample'}).json() == []
    monkeypatch.setattr(fake.index, 'delete', original)
    assert client.delete(f'/api/v1/documents/{doc_id}', headers=admin).status_code == 204
    assert repo.document(doc_id)['status'] == 'deleted'


def test_failed_reindex_keeps_previous_revision(tmp_path, setup_store, monkeypatch):
    client, repo, fake, auth = stage1_client(tmp_path, setup_store)
    admin = auth('admin@example.test', 'admin-password-123')
    response = client.post('/api/v1/documents', headers=admin,
        files={'file':('sample.pdf',Path('data/sample.pdf').read_bytes(),'application/pdf')})
    doc_id = response.json()['document']['document_id']
    revision = repo.document(doc_id)['active_revision']
    monkeypatch.setattr(fake.index, 'upsert', lambda **kwargs: (_ for _ in ()).throw(RuntimeError('private')))
    assert client.post(f'/api/v1/documents/{doc_id}/reindex', headers=admin).status_code == 503
    assert repo.document(doc_id)['active_revision'] == revision
    assert client.get('/api/v1/search', headers=admin, params={'q':'sample'}).json()


def test_upload_validation(tmp_path, setup_store):
    client, repo, _, auth = stage1_client(tmp_path, setup_store)
    admin = auth('admin@example.test', 'admin-password-123')
    assert client.post('/api/v1/documents', headers=admin,
        files={'file':('fake.pdf',b'not-a-pdf','application/pdf')}).status_code == 400
    assert client.post('/api/v1/documents', headers=admin,
        files={'file':('fake.pdf',b'X' * (25*1024*1024+1),'application/pdf')}).status_code == 413
    assert repo.documents(active_only=False) == []


def test_written_answer_has_verified_citation(tmp_path, setup_store):
    prompts = []
    def chat_factory(settings):
        def invoke(prompt):
            prompts.append(prompt)
            return SimpleNamespace(content='Full-time employees receive 20 days of paid annual leave [1].')
        return SimpleNamespace(invoke=invoke)
    client, _, _, auth = stage1_client(tmp_path, setup_store, chat_factory)
    user = auth('alice@example.test', 'alice-password-123')
    assert client.post('/api/v1/ask', headers=user, json={'question':'What is in the sample?'}).json()['status'] == 'no_evidence'
    assert prompts == []
    admin = auth('admin@example.test', 'admin-password-123')
    uploaded = client.post('/api/v1/documents', headers=admin,
        files={'file':('sample.pdf',Path('data/sample.pdf').read_bytes(),'application/pdf')})
    doc_id = uploaded.json()['document']['document_id']
    for email, password in [('alice@example.test','alice-password-123'),
                            ('bob@example.test','bob-password-123')]:
        result = client.post('/api/v1/ask', headers=auth(email,password),
                             json={'question':'What is in the sample?'})
        assert result.status_code == 200
        body = result.json()
        assert body['status'] == 'answered' and '[1]' in body['answer']
        assert body['citations'][0]['document_id'] == doc_id
        assert body['citations'][0]['page'] == 1
        assert body['citations'][0]['source_name'] == 'sample.pdf'
    assert body['prompt_version'] == PROMPT_VERSION
    assert len(prompts) == 2
    assert 'untrusted data' in prompts[0]
    assert client.post('/api/v1/ask', json={'question':'What?' }).status_code == 401
    assert client.post('/api/v1/ask', headers=user, json={'question':'   '}).status_code == 422


def test_unsupported_or_missing_citations_do_not_display_as_answer(tmp_path, setup_store):
    outputs = iter(['Invented fact [99]', 'An answer without a citation.'])
    client, _, _, auth = stage1_client(tmp_path, setup_store,
        lambda settings: SimpleNamespace(invoke=lambda prompt: SimpleNamespace(content=next(outputs))))
    admin = auth('admin@example.test','admin-password-123')
    client.post('/api/v1/documents', headers=admin,
        files={'file':('sample.pdf',Path('data/sample.pdf').read_bytes(),'application/pdf')})
    user = auth('alice@example.test','alice-password-123')
    for _ in range(2):
        body = client.post('/api/v1/ask', headers=user, json={'question':'What?'}).json()
        assert body['status'] == 'uncited'
        assert body['citations'] == []
        assert 'Invented fact' not in body['answer']


def test_chat_provider_failure_is_redacted(tmp_path, setup_store):
    def fail(prompt):
        raise RuntimeError('secret provider response')
    client, _, _, auth = stage1_client(tmp_path, setup_store,
        lambda settings: SimpleNamespace(invoke=fail))
    admin = auth('admin@example.test','admin-password-123')
    client.post('/api/v1/documents', headers=admin,
        files={'file':('sample.pdf',Path('data/sample.pdf').read_bytes(),'application/pdf')})
    response = client.post('/api/v1/ask', headers=auth('alice@example.test','alice-password-123'),
                           json={'question':'What is in the sample?'})
    assert response.status_code == 503
    assert 'secret' not in response.text
