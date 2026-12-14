"""HTTP facade for the shared document collection and private chats."""
from uuid import UUID, uuid4
import time
from pathlib import Path
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import DocuSenseError, Settings
from .chat_adapter import build_chat_model
from .answer import AnswerService
from .chat import ChatService
from .document_manager import connect_document_manager
from .repository import Repository, COLLECTION_OWNER
from .security import TokenSigner, verify_password
from .service import DocumentService, MAX_PDF_BYTES, public_document
from .observability import begin_request, configure_logging, end_request, log_request
from .metrics import MetricsStore

bearer = HTTPBearer(auto_error=False)


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(max_length=1024)


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = 'bearer'


class UserResponse(BaseModel):
    id: str
    email: str
    role: str


class DocumentResponse(BaseModel):
    document_id: str
    source_name: str
    mime_type: str
    status: str
    active_revision: str | None
    chunk_count: int
    created_at: str
    updated_at: str


class UploadResponse(BaseModel):
    document: DocumentResponse
    duplicate: bool


class SearchHit(BaseModel):
    text: str
    document_id: str
    source_name: str
    page: int
    locator_type: str = 'page'
    chunk_id: str
    score: float | None = None


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class CitationResponse(BaseModel):
    number: int
    document_id: str
    revision: str | None = None
    chunk_id: str
    source_name: str
    page: int
    locator_type: str = 'page'
    snippet: str
    current: bool = True


class AnswerResponse(BaseModel):
    answer: str
    citations: list[CitationResponse]
    status: str
    prompt_version: str


class PreviewResponse(BaseModel):
    document_id: str
    revision: str
    chunk_id: str
    source_name: str
    page: int
    locator_type: str
    excerpt: str


class ChatResponse(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str


class CreateChatRequest(BaseModel):
    title: str = Field(default='New chat', min_length=1, max_length=100)


class RenameChatRequest(BaseModel):
    title: str = Field(min_length=1, max_length=100)


class SendMessageRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    request_id: UUID = Field(default_factory=uuid4)


class MessageResponse(BaseModel):
    id: str
    chat_id: str
    role: str
    content: str
    created_at: str
    prompt_version: str | None
    retrieval_status: str | None
    answer_status: str | None
    model: str | None
    latency_ms: int | None
    citations: list[CitationResponse]


class ExchangeResponse(BaseModel):
    request_id: str
    answer: str
    citations: list[CitationResponse]
    retrieval_status: str
    status: str
    prompt_version: str
    user_message: MessageResponse
    assistant_message: MessageResponse


def current_user(request: Request, credentials: HTTPAuthorizationCredentials | None = Depends(bearer)):
    user_id = request.app.state.tokens.subject(credentials.credentials) if credentials else None
    user = request.app.state.repository.user_by_id(user_id) if user_id else None
    if not user or not user['active']:
        raise HTTPException(401, 'Authentication required.', headers={'WWW-Authenticate': 'Bearer'})
    return user


def admin_user(user=Depends(current_user)):
    if user['role'] != 'admin':
        raise HTTPException(403, 'Admin role required.')
    return user


def visible_document(request: Request, document_id: str, user):
    row = request.app.state.repository.document(document_id)
    if not row or (row['status'] != 'active' and user['role'] != 'admin'):
        raise HTTPException(404, 'Document not found.')
    return row


def owned_chat(request: Request, chat_id: str, user):
    chat = request.app.state.repository.chat(chat_id, user['id'])
    if not chat:
        raise HTTPException(404, 'Chat not found.')
    return chat


def create_app(settings=None, repository=None, store_factory=connect_document_manager,
               chat_factory=build_chat_model, *, prompt_variant='B',
               collection_owner=COLLECTION_OWNER):
    settings = settings or Settings.load()
    repository = repository or Repository(settings.state_dir / 'application.sqlite3')
    tokens = TokenSigner(settings.state_dir / 'token.key')
    app = FastAPI(title='DocuSense API', version='0.1.0')
    app.state.repository = repository
    app.state.tokens = tokens
    app.state.documents = DocumentService(repository, settings, store_factory,
                                          collection_owner=collection_owner)
    app.state.answers = AnswerService(app.state.documents, settings, chat_factory,
                                      prompt_variant=prompt_variant)
    app.state.chats = ChatService(repository, app.state.answers, settings)
    app.state.metrics = MetricsStore(repository)

    configure_logging()

    @app.middleware('http')
    async def request_telemetry(request: Request, call_next):
        state, token = begin_request()
        start = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers['X-Request-ID'] = state['request_id']
            return response
        finally:
            route = request.scope.get('route')
            method = request.method if request.method in {'GET', 'POST', 'PATCH', 'DELETE', 'PUT'} else 'OTHER'
            event = log_request(state, method=method, route=route.path if route else 'unmatched',
                                status_code=status_code, duration_ms=(time.perf_counter() - start) * 1000)
            try:
                request.app.state.metrics.record(event)
            except Exception:
                # Telemetry storage must not turn a successful chat into a 500.
                from .observability import LOGGER
                LOGGER.warning('{"event":"metrics_storage_unavailable"}')
            end_request(token)

    @app.get('/health')
    def health():
        return {'status': 'ok'}

    @app.post('/api/v1/auth/login', response_model=LoginResponse)
    def login(body: LoginRequest, request: Request):
        user = request.app.state.repository.user_by_email(body.email)
        if not user or not user['active'] or not verify_password(body.password, user['password_hash']):
            raise HTTPException(401, 'Invalid credentials.')
        return LoginResponse(access_token=request.app.state.tokens.issue(user['id']))

    @app.get('/api/v1/auth/me', response_model=UserResponse)
    def me(user=Depends(current_user)):
        return UserResponse(**user)

    @app.get('/api/v1/observability')
    def observability(request: Request, days: int = Query(default=7, ge=1, le=30),
                      user=Depends(admin_user)):
        if days not in (1, 7, 30):
            raise HTTPException(422, 'Choose 1, 7 or 30 days.')
        return request.app.state.metrics.summary(days)

    @app.get('/api/v1/documents', response_model=list[DocumentResponse])
    def list_documents(request: Request, user=Depends(current_user)):
        rows = request.app.state.repository.documents(active_only=user['role'] != 'admin')
        return [public_document(row) for row in rows]

    @app.get('/api/v1/documents/{document_id}', response_model=DocumentResponse)
    def get_document(document_id: str, request: Request, user=Depends(current_user)):
        return public_document(visible_document(request, document_id, user))

    @app.get('/api/v1/documents/{document_id}/preview', response_model=PreviewResponse)
    def preview_document(document_id: str, request: Request,
                         chunk_id: str = Query(min_length=1, max_length=200),
                         revision: str = Query(min_length=1, max_length=200),
                         user=Depends(current_user)):
        try:
            return request.app.state.documents.preview(document_id, chunk_id, revision)
        except KeyError:
            raise HTTPException(404, 'Source excerpt is no longer available.') from None
        except DocuSenseError as exc:
            raise HTTPException(503, str(exc)) from None

    @app.post('/api/v1/documents', response_model=UploadResponse, status_code=201)
    async def upload_document(request: Request, file: UploadFile = File(...), user=Depends(admin_user)):
        content = await file.read(MAX_PDF_BYTES + 1)
        if len(content) > MAX_PDF_BYTES:
            raise HTTPException(413, 'Document exceeds the upload size limit.')
        try:
            row, duplicate = request.app.state.documents.ingest(content, file.filename or '', user['id'])
        except ValueError as exc:
            raise HTTPException(413 if 'size limit' in str(exc) else 400, str(exc)) from None
        except DocuSenseError as exc:
            status = 400 if str(exc).startswith(('Invalid', 'No extractable text', 'Text documents')) else 503
            raise HTTPException(status, str(exc)) from None
        return UploadResponse(document=public_document(row), duplicate=duplicate)

    @app.post('/api/v1/documents/{document_id}/reindex', response_model=DocumentResponse)
    def reindex(document_id: str, request: Request, user=Depends(admin_user)):
        try:
            return public_document(request.app.state.documents.reindex(document_id))
        except KeyError:
            raise HTTPException(404, 'Document not found.') from None
        except DocuSenseError as exc:
            raise HTTPException(503, str(exc)) from None

    @app.delete('/api/v1/documents/{document_id}', status_code=204)
    def delete_document(document_id: str, request: Request, user=Depends(admin_user)):
        try:
            request.app.state.documents.delete(document_id)
        except KeyError:
            raise HTTPException(404, 'Document not found.') from None
        except DocuSenseError as exc:
            raise HTTPException(503, str(exc)) from None

    @app.get('/api/v1/search', response_model=list[SearchHit])
    def search(request: Request, q: str = Query(min_length=1, max_length=2000), user=Depends(current_user)):
        try:
            docs = request.app.state.documents.search(q)
        except DocuSenseError as exc:
            raise HTTPException(503, str(exc)) from None
        return [SearchHit(text=doc.page_content, document_id=doc.metadata['document_id'],
                          source_name=doc.metadata['source'], page=int(doc.metadata['page']) + 1,
                          locator_type=doc.metadata.get('locator_type', 'page'),
                          chunk_id=doc.metadata['chunk_id'], score=doc.metadata.get('vector_score'))
                for doc in docs]

    @app.post('/api/v1/ask', response_model=AnswerResponse)
    def ask(body: AskRequest, request: Request, user=Depends(current_user)):
        if not body.question.strip():
            raise HTTPException(422, 'Question cannot be blank.')
        try:
            answer = request.app.state.answers.ask(body.question)
        except DocuSenseError as exc:
            raise HTTPException(503, str(exc)) from None
        return AnswerResponse(answer=answer.text, citations=answer.citations,
                              status=answer.status, prompt_version=answer.prompt_version)

    @app.get('/api/v1/chats', response_model=list[ChatResponse])
    def list_chats(request: Request, user=Depends(current_user)):
        return request.app.state.repository.chats(user['id'])

    @app.post('/api/v1/chats', response_model=ChatResponse, status_code=201)
    def create_chat(body: CreateChatRequest, request: Request, user=Depends(current_user)):
        title = body.title.strip()
        if not title:
            raise HTTPException(422, 'Title cannot be blank.')
        return request.app.state.repository.create_chat(user['id'], title)

    @app.get('/api/v1/chats/{chat_id}', response_model=ChatResponse)
    def get_chat(chat_id: str, request: Request, user=Depends(current_user)):
        return owned_chat(request, chat_id, user)

    @app.patch('/api/v1/chats/{chat_id}', response_model=ChatResponse)
    def rename_chat(chat_id: str, body: RenameChatRequest, request: Request, user=Depends(current_user)):
        title = body.title.strip()
        if not title:
            raise HTTPException(422, 'Title cannot be blank.')
        chat = request.app.state.repository.rename_chat(chat_id, user['id'], title)
        if not chat:
            raise HTTPException(404, 'Chat not found.')
        return chat

    @app.delete('/api/v1/chats/{chat_id}', status_code=204)
    def delete_chat(chat_id: str, request: Request, user=Depends(current_user)):
        if not request.app.state.repository.delete_chat(chat_id, user['id']):
            raise HTTPException(404, 'Chat not found.')

    @app.get('/api/v1/chats/{chat_id}/messages', response_model=list[MessageResponse])
    def chat_messages(chat_id: str, request: Request,
                      limit: int = Query(default=50, ge=1, le=100),
                      offset: int = Query(default=0, ge=0), user=Depends(current_user)):
        messages = request.app.state.repository.messages(chat_id, user['id'], limit=limit, offset=offset)
        if messages is None:
            raise HTTPException(404, 'Chat not found.')
        return messages

    @app.post('/api/v1/chats/{chat_id}/messages', response_model=ExchangeResponse)
    def send_message(chat_id: str, body: SendMessageRequest, request: Request, user=Depends(current_user)):
        if not body.question.strip():
            raise HTTPException(422, 'Question cannot be blank.')
        try:
            result = request.app.state.chats.send(chat_id, user['id'], body.question,
                                                  str(body.request_id))
        except KeyError:
            raise HTTPException(404, 'Chat not found.') from None
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None
        except DocuSenseError as exc:
            raise HTTPException(503, str(exc)) from None
        assistant = result['assistant_message']
        return ExchangeResponse(**result, answer=assistant['content'],
                                citations=assistant['citations'],
                                retrieval_status=assistant['retrieval_status'],
                                status=assistant['answer_status'],
                                prompt_version=assistant['prompt_version'])

    web_dir = Path(__file__).with_name('web')
    app.mount('/assets', StaticFiles(directory=web_dir), name='assets')

    @app.get('/', include_in_schema=False)
    def browser_app():
        return FileResponse(web_dir / 'index.html', headers={'Cache-Control': 'no-store'})

    return app
