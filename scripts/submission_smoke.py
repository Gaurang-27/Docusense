"""Isolated live check of the submitted app. Prints no secrets or answer text."""
import argparse
import json
import re
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from fastapi.testclient import TestClient

from docusense.api import create_app
from docusense.config import DocuSenseError, Settings
from docusense.repository import Repository
from docusense.security import hash_password


class CheckFailed(Exception):
    pass


def require(condition, stage):
    if not condition:
        raise CheckFailed(stage)


def diagnose_embedding(settings):
    """Repeat one minimal embedding call to identify status, without provider text."""
    try:
        from docusense.gemini_adapter import GeminiEmbeddings, make_client
        GeminiEmbeddings(make_client(settings.google_api_key)).embed_documents(['dimension check'])
        return {'result': 'document_embedding_ok; query_embedding_or_transient_failure'}
    except Exception as exc:
        code = getattr(exc, 'code', None) or getattr(exc, 'status_code', None)
        return {'result': 'failed', 'class': type(exc).__name__,
                'status': code if isinstance(code, int) else 'unavailable'}


def diagnose_index(settings):
    """Repeat index lookup and retain only exception class and HTTP status."""
    try:
        from pinecone import Pinecone
        Pinecone(api_key=settings.pinecone_api_key).describe_index(settings.index_name)
        return {'result': 'lookup_ok; transient_failure'}
    except Exception as exc:
        code = (getattr(exc, 'status', None) or getattr(exc, 'status_code', None)
                or getattr(exc, 'code', None))
        return {'result': 'failed', 'class': type(exc).__name__,
                'status': code if isinstance(code, int) else 'unavailable'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', required=True, help='Existing disposable Pinecone vector index')
    parser.add_argument('--output', default='results/submission-v7-smoke.json')
    args = parser.parse_args()
    result = {'index': args.index, 'isolation': 'temporary state and unique vector namespace',
              'checks': {}, 'cleanup': 'not_needed'}
    store = None
    with TemporaryDirectory(prefix='docusense-submission-smoke-') as directory:
        settings = None
        try:
            base = Settings.load()
            settings = replace(base, index_name=args.index, state_dir=Path(directory), rerank_enabled=False)
            result['provider'] = settings.llm_provider
            result['chat_model'] = settings.chat_model
            owner = 'submission-smoke-' + uuid4().hex
            repo = Repository(settings.state_dir / 'application.sqlite3', collection_owner=owner)
            password = uuid4().hex
            repo.create_user('smoke-admin@example.test', hash_password(password), 'admin')
            repo.create_user('smoke-user@example.test', hash_password(password), 'user')
            app = create_app(settings=settings, repository=repo, collection_owner=owner)
            client = TestClient(app)

            # This initializes Gemini embeddings and validates index shape before a remote write.
            store = app.state.documents.store
            require(store.dimension == 3072, 'provider_probe')
            result['checks']['provider_probe'] = True

            def login(email):
                response = client.post('/api/v1/auth/login', json={'email': email, 'password': password})
                require(response.status_code == 200, 'login')
                return {'Authorization': 'Bearer ' + response.json()['access_token']}

            admin = login('smoke-admin@example.test')
            user = login('smoke-user@example.test')
            result['checks']['login'] = True
            page = client.get('/')
            require(page.status_code == 200 and 'DocuSense' in page.text and 'Insights' in page.text,
                    'ui_page')
            result['checks']['ui_page'] = True

            content = Path('data/sample.pdf').read_bytes()
            upload = client.post('/api/v1/documents', headers=admin,
                                 files={'file': ('sample.pdf', content, 'application/pdf')})
            result['checks']['upload_http'] = upload.status_code
            require(upload.status_code == 201, 'upload')
            doc = upload.json()['document']
            require(doc['status'] == 'active' and doc['chunk_count'] > 0, 'publication')
            result['checks']['publication'] = True

            search = client.get('/api/v1/search', headers=user,
                                params={'q': 'paid annual leave for full-time employees'})
            require(search.status_code == 200 and any(hit['document_id'] == doc['document_id']
                    for hit in search.json()), 'retrieval')
            result['checks']['retrieval'] = True
            created = client.post('/api/v1/chats', headers=user, json={'title': 'Submission smoke'})
            require(created.status_code == 201, 'chat_create')
            chat_id = created.json()['id']

            answer = client.post(f'/api/v1/chats/{chat_id}/messages', headers=user,
                                 json={'question': 'How many paid annual leave days do full-time employees receive?'})
            result['checks']['answer_http'] = answer.status_code
            require(answer.status_code == 200, 'answer')
            body = answer.json()
            result['prompt_version'] = body['prompt_version']
            result['checks']['answer_status'] = body['status']
            citations = body['citations']
            matches = [c for c in citations if c['document_id'] == doc['document_id']]
            require(bool(matches), 'citation_present')
            citation = matches[0]
            preview = client.get(f"/api/v1/documents/{doc['document_id']}/preview", headers=user,
                                 params={'chunk_id': citation['chunk_id'], 'revision': citation['revision']})
            require(preview.status_code == 200 and
                    '20 days of paid annual leave' in preview.json()['excerpt'], 'citation_preview')
            result['checks']['citation_preview'] = True
            # The saved citation snippet is capped at 500 characters. The policy begins
            # after that cap in sample.pdf, so verify the linked source preview instead.
            answer_mentions_allowance = bool(re.search(r'\b(?:20|twenty)\s+days\b',
                                                       body['answer'], re.IGNORECASE))
            result['checks']['answer_mentions_allowance'] = answer_mentions_allowance
            require(body['status'] == 'answered' and answer_mentions_allowance, 'cited_answer')
            result['checks']['cited_answer'] = True

            unknown = client.post(f'/api/v1/chats/{chat_id}/messages', headers=user,
                                  json={'question': "What is the CEO's personal mobile phone number?"})
            result['checks']['unknown_http'] = unknown.status_code
            require(unknown.status_code == 200, 'unknown_question')
            result['checks']['unknown_status'] = unknown.json()['status']
            require(unknown.json()['status'] == 'no_evidence' and not unknown.json()['citations'],
                    'unknown_abstention')
            result['checks']['unknown_abstention'] = True

            insights = client.get('/api/v1/observability?days=1', headers=admin)
            require(insights.status_code == 200, 'insights')
            metrics = insights.json()
            result['checks']['insights'] = {
                'answer_requests': metrics['answer_requests'],
                'errors_5xx': metrics['errors_5xx'],
                'has_model_stage': any(s['stage'] == 'model' for s in metrics['stages']),
                'has_retrieval_stage': any(s['stage'] == 'retrieval' for s in metrics['stages']),
            }
            require(metrics['answer_requests'] >= 2 and metrics['errors_5xx'] == 0 and
                    result['checks']['insights']['has_model_stage'] and
                    result['checks']['insights']['has_retrieval_stage'], 'insights_counts')
            result['checks']['insights_counts'] = True
            result['status'] = 'passed'
        except Exception as exc:
            result['status'] = 'failed'
            result['failure_stage'] = str(exc) if isinstance(exc, CheckFailed) else 'setup_or_provider'
            result['error_class'] = type(exc).__name__
            if isinstance(exc, DocuSenseError):
                message = str(exc)
                if message.startswith('Gemini embedding probe failed'):
                    result['failure_stage'] = 'gemini_embedding_probe'
                    result['embedding_diagnostic'] = diagnose_embedding(settings)
                elif message.startswith('Cannot describe the Pinecone index'):
                    result['failure_stage'] = 'pinecone_index_describe'
                    result['index_diagnostic'] = diagnose_index(settings)
                elif message.startswith(('Pinecone ', 'Index ', 'Integrated embedding')):
                    result['failure_stage'] = 'pinecone_index_validation'
        finally:
            if store is not None:
                try:
                    # Delete only this run's randomly named namespace, including unpublished vectors.
                    store.index.delete(delete_all=True, namespace=store.namespace)
                    result['cleanup'] = 'completed'
                except Exception as exc:
                    result['cleanup'] = 'failed'
                    result['cleanup_error_class'] = type(exc).__name__

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    print('Report:', output)
    return 0 if result['status'] == 'passed' and result['cleanup'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
