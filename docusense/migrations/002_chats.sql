CREATE TABLE chats (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id),
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    deleted_at TEXT
);
CREATE INDEX chats_owner_recent ON chats(user_id, deleted_at, updated_at DESC);

CREATE TABLE messages (
    id TEXT PRIMARY KEY,
    chat_id TEXT NOT NULL REFERENCES chats(id),
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    created_at TEXT NOT NULL,
    prompt_version TEXT,
    retrieval_status TEXT,
    answer_status TEXT,
    model TEXT,
    latency_ms INTEGER,
    request_id TEXT,
    reply_to TEXT REFERENCES messages(id)
);
CREATE INDEX messages_chat_order ON messages(chat_id, created_at, id);
CREATE UNIQUE INDEX messages_request_unique ON messages(chat_id, request_id) WHERE request_id IS NOT NULL;
CREATE UNIQUE INDEX messages_reply_unique ON messages(reply_to) WHERE reply_to IS NOT NULL;

CREATE TABLE citations (
    id TEXT PRIMARY KEY,
    message_id TEXT NOT NULL REFERENCES messages(id),
    document_id TEXT NOT NULL,
    revision TEXT,
    chunk_id TEXT NOT NULL,
    source_name TEXT NOT NULL,
    page INTEGER NOT NULL,
    quoted_snippet TEXT NOT NULL,
    ordinal INTEGER NOT NULL
);
CREATE INDEX citations_message_order ON citations(message_id, ordinal);
