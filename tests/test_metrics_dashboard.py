"""Admin-only persistent telemetry without request bodies or document content."""
import json
from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from docusense.api import create_app
from docusense.config import Settings
from docusense.metrics import MetricsStore
from docusense.repository import Repository
from docusense.security import hash_password


def test_dashboard_authentication_static_ui_and_persistent_summary(tmp_path):
    settings = Settings('unused-google', 'unused-pinecone', 'unused-index', tmp_path)
    repo = Repository(tmp_path / 'application.sqlite3')
    repo.create_user('admin@example.test', hash_password('a-strong-admin-password'), 'admin')
    repo.create_user('user@example.test', hash_password('a-strong-user-password'), 'user')
    client = TestClient(create_app(settings, repo))

    assert client.get('/').status_code == 200
    assert 'DocuSense' in client.get('/').text
    assert client.get('/assets/app.js').status_code == 200
    assert client.get('/api/v1/observability').status_code == 401
    user = client.post('/api/v1/auth/login', json={
        'email': 'user@example.test', 'password': 'a-strong-user-password'})
    admin = client.post('/api/v1/auth/login', json={
        'email': 'admin@example.test', 'password': 'a-strong-admin-password'})
    assert user.status_code == admin.status_code == 200
    user_headers = {'Authorization': 'Bearer ' + user.json()['access_token']}
    admin_headers = {'Authorization': 'Bearer ' + admin.json()['access_token']}
    assert client.get('/api/v1/observability', headers=user_headers).status_code == 403
    assert client.get('/api/v1/observability?days=2', headers=admin_headers).status_code == 422
    assert client.get('/api/v1/documents').status_code == 401
    assert client.get('/api/v1/chats/unknown', headers=user_headers).status_code == 404
    before = client.get('/api/v1/observability?days=7', headers=admin_headers).json()
    assert before['requests'] >= 4 and before['errors_4xx'] >= 2
    assert client.get('/api/v1/observability', headers=admin_headers).json()['requests'] == before['requests']
    assert 'a-strong-admin-password' not in json.dumps(before)
    assert 'a-strong-user-password' not in json.dumps(before)
    assert admin.json()['access_token'] not in json.dumps(before)
    assert user.json()['access_token'] not in json.dumps(before)
    # Recreating the API against the same state keeps the counters.
    restored = TestClient(create_app(settings, Repository(tmp_path / 'application.sqlite3')))
    assert restored.get('/api/v1/observability', headers=admin_headers).json()['requests'] == before['requests']


def test_content_free_answer_metrics_and_window(tmp_path):
    repo = Repository(tmp_path / 'application.sqlite3')
    metrics = MetricsStore(repo)
    now = datetime.now(timezone.utc)
    secret = 'PRIVATE_QUESTION_AND_PROVIDER_BODY'
    event = {'timestamp': now.isoformat(), 'request_id': 'request-1', 'method': 'POST',
             'route': '/api/v1/chats/{chat_id}/messages', 'status_code': 503,
             'duration_ms': 1200.4, 'timings_ms': {'retrieval': 200.0, 'model': 900.0,
                                                    secret: 1234},
             'failed_stages': ['model', secret], 'answer_status': 'partial',
             'retrieval_mode': 'vector', 'model_calls': 2,
             'model_error_kind': 'provider_error', 'retrieval_error_kind': None,
             'question': secret, 'provider_body': secret}
    metrics.record(event)
    metrics.record({**event, 'request_id': 'request-2', 'duration_ms': 200.5,
                    'status_code': 200, 'model_error_kind': None, 'answer_status': 'answered'})
    metrics.record({**event, 'request_id': 'history', 'method': 'GET',
                    'duration_ms': 25.0, 'status_code': 200, 'answer_status': None,
                    'model_calls': None, 'model_error_kind': None})
    metrics.record({**event, 'request_id': 'old',
                    'timestamp': (now - timedelta(days=9)).isoformat()})
    report = metrics.summary(days=7, now=now)
    assert report['requests'] == 3 and report['answer_requests'] == 2
    assert report['answer_p50_ms'] == 200.5 and report['answer_p95_ms'] == 1200.4
    assert report['errors_5xx'] == 1 and report['model_calls'] == 4
    assert report['model_errors'] == {'provider_error': 1}
    assert report['answer_outcomes'] == {'answered': 1, 'partial': 1}
    assert {stage['stage'] for stage in report['stages']} == {'retrieval', 'model'}
    assert secret not in json.dumps(report)
    assert metrics.summary(days=1, now=now)['requests'] == 3
    assert metrics.summary(days=30, now=now)['requests'] == 4


def test_metrics_storage_failure_does_not_break_api(tmp_path, monkeypatch):
    settings = Settings('unused-google', 'unused-pinecone', 'unused-index', tmp_path)
    app = create_app(settings)
    monkeypatch.setattr(app.state.metrics, 'record', lambda event: (_ for _ in ()).throw(OSError('private text')))
    assert TestClient(app).get('/api/v1/chats').status_code == 401
