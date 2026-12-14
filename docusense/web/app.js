/* Same-origin browser client. Tokens live only in this tab's memory. */
const state = {token: null, user: null, chats: [], activeChat: null, messages: [], offset: 0,
               pending: null, documents: [], view: 'chat'};
const $ = (id) => document.getElementById(id);
const make = (tag, className = '', value = '') => {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = value;
  return node;
};
let toastTimer;
function toast(message, error = false) {
  const node = $('toast');
  node.textContent = message;
  node.className = error ? 'visible error' : 'visible';
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => node.className = '', 4500);
}
function signOut() {
  state.token = null; state.user = null; state.activeChat = null; state.pending = null;
  state.chats = []; state.messages = [];
  $('workspace').hidden = true; $('signin').hidden = false;
  $('password').value = '';
  $('question').value = '';
  $('sidebar').classList.remove('open');
}
async function api(path, {method = 'GET', body, form} = {}) {
  const headers = state.token ? {Authorization: `Bearer ${state.token}`} : {};
  if (body !== undefined) headers['Content-Type'] = 'application/json';
  let response;
  try {
    response = await fetch(path, {method, headers,
      body: form || (body !== undefined ? JSON.stringify(body) : undefined), cache: 'no-store'});
  } catch (_) { throw new Error('Could not reach the API. Check your connection and retry.'); }
  if (response.status === 401 && state.token && path !== '/api/v1/auth/login') {
    signOut(); throw new Error('Your session expired. Sign in again.');
  }
  if (!response.ok) {
    let detail = `Request failed (${response.status}).`;
    try { const payload = await response.json(); if (typeof payload.detail === 'string') detail = payload.detail; }
    catch (_) { /* Keep the safe generic message. */ }
    throw new Error(detail);
  }
  return response.status === 204 ? null : response.json();
}
function setView(view) {
  if (view === 'insights' && state.user?.role !== 'admin') return;
  state.view = view;
  for (const name of ['chat', 'documents', 'insights']) {
    $(`view-${name}`).hidden = name !== view;
    document.querySelector(`[data-view="${name}"]`).classList.toggle('active', name === view);
  }
  const names = {chat: 'Conversations', documents: 'Documents', insights: 'Insights'};
  $('top-title').textContent = names[view];
  $('top-eyebrow').textContent = view === 'insights' ? 'ADMIN / OPERATIONS' : 'YOUR WORKSPACE';
  $('sidebar').classList.remove('open');
  if (view === 'documents') loadDocuments();
  if (view === 'insights') loadInsights();
}
async function login(event) {
  event.preventDefault();
  const button = event.submitter; button.disabled = true;
  $('login-error').hidden = true;
  try {
    const credentials = {email: $('email').value.trim(), password: $('password').value};
    const session = await api('/api/v1/auth/login', {method: 'POST', body: credentials});
    state.token = session.access_token;
    state.user = await api('/api/v1/auth/me');
    $('user-email').textContent = state.user.email;
    $('user-role').textContent = state.user.role;
    $('user-avatar').textContent = state.user.email[0].toUpperCase();
    $('insights-nav').hidden = state.user.role !== 'admin';
    $('upload-card').hidden = state.user.role !== 'admin';
    $('password').value = '';
    $('signin').hidden = true; $('workspace').hidden = false;
    setView('chat');
    await loadChats();
  } catch (error) {
    signOut(); $('login-error').textContent = error.message; $('login-error').hidden = false;
  } finally { button.disabled = false; }
}
function renderChats() {
  const list = $('chat-list'); list.replaceChildren();
  if (!state.chats.length) { list.append(make('div', 'rail-note', 'No conversations yet. Start one with +.')); return; }
  for (const chat of state.chats) {
    const button = make('button', `thread${chat.id === state.activeChat ? ' active' : ''}`);
    button.type = 'button';
    button.append(make('strong', '', chat.title), make('small', '', new Date(chat.updated_at).toLocaleDateString()));
    button.addEventListener('click', () => openChat(chat.id)); list.append(button);
  }
}
async function loadChats() {
  try { state.chats = await api('/api/v1/chats'); renderChats(); }
  catch (error) { toast(error.message, true); }
}
function resetChat() {
  state.activeChat = null; state.messages = []; state.offset = 0;
  $('chat-title').textContent = 'New conversation';
  $('rename-chat').hidden = true; $('delete-chat').hidden = true;
  $('messages').replaceChildren();
  const welcome = make('div', 'welcome');
  welcome.append(make('span', 'welcome-icon', '✳'), make('h3', '', 'Start with a question.'),
    make('p', '', 'Ask about a published document. Answers include evidence you can open and check.'));
  $('messages').append(welcome);
  renderChats(); $('question').focus();
}
async function openChat(id) {
  try {
    const rows = await api(`/api/v1/chats/${encodeURIComponent(id)}/messages?limit=50&offset=0`);
    state.activeChat = id; state.messages = rows; state.offset = rows.length;
    const chat = state.chats.find(c => c.id === id);
    $('chat-title').textContent = chat?.title || 'Conversation';
    $('rename-chat').hidden = false; $('delete-chat').hidden = false;
    renderChats(); renderMessages();
  } catch (error) { toast(error.message, true); }
}
async function loadOlder() {
  if (!state.activeChat) return;
  try {
    const older = await api(`/api/v1/chats/${encodeURIComponent(state.activeChat)}/messages?limit=50&offset=${state.offset}`);
    state.messages = [...older, ...state.messages]; state.offset += older.length;
    renderMessages(older.length === 50);
  } catch (error) { toast(error.message, true); }
}
function renderMessages(more = state.offset >= 50) {
  const container = $('messages'); container.replaceChildren();
  if (more) { const button = make('button', 'button outline load-more', 'Load earlier messages');
    button.type = 'button'; button.addEventListener('click', loadOlder); container.append(button); }
  for (const message of state.messages) {
    const card = make('div', `message ${message.role}`);
    if (message.role === 'assistant') card.append(make('div', 'message-avatar', 'D'));
    const body = make('div', 'message-body');
    body.append(make('div', 'message-label', message.role === 'assistant' ? 'DOCUSENSE' : 'YOU'));
    body.append(make('div', '', message.content));
    if (message.role === 'assistant') {
      if (message.answer_status === 'partial' || message.answer_status === 'uncited')
        body.append(make('div', 'message-status', message.answer_status === 'partial' ?
          'Partial answer — check the sources.' : 'Answer withheld: citation check failed.'));
      if (message.citations?.length) {
        const citations = make('div', 'citation-list');
        for (const citation of message.citations) citations.append(renderCitation(citation));
        body.append(citations);
      }
    }
    card.append(body); container.append(card);
  }
  container.scrollTop = container.scrollHeight;
}
function renderCitation(citation) {
  const card = make('div', 'citation-card');
  card.append(make('strong', '', `[${citation.number}] ${citation.source_name}`));
  card.append(make('span', '', `${citation.locator_type || 'page'} ${citation.page}`));
  if (!citation.current) card.append(make('span', 'historical', 'Historical snapshot · source changed or retired'));
  const button = make('button', '', citation.current ? 'Open source excerpt ↗' : 'Show saved snippet ↗');
  button.type = 'button'; button.addEventListener('click', () => openPreview(citation));
  card.append(button); return card;
}
async function openPreview(citation) {
  try {
    let data;
    if (citation.current === false) {
      data = {source_name: citation.source_name, locator_type: citation.locator_type,
              page: citation.page, excerpt: citation.snippet};
    } else {
      let revision = citation.revision;
      if (!revision) {
        const document = await api(`/api/v1/documents/${encodeURIComponent(citation.document_id)}`);
        revision = document.active_revision;
      }
      const params = new URLSearchParams({chunk_id: citation.chunk_id, revision});
      data = await api(`/api/v1/documents/${encodeURIComponent(citation.document_id)}/preview?${params}`);
    }
    $('preview-title').textContent = data.source_name;
    $('preview-meta').textContent = `${data.locator_type || 'page'} ${data.page}${citation.current === false ? ' · saved historical excerpt' : ' · current published revision'}`;
    $('preview-text').textContent = data.excerpt;
    $('preview-dialog').showModal();
  } catch (error) { toast(error.message, true); }
}
async function createChat() {
  try {
    const chat = await api('/api/v1/chats', {method: 'POST', body: {title: 'New chat'}});
    await loadChats(); await openChat(chat.id);
  } catch (error) { toast(error.message, true); }
}
async function sendMessage(event) {
  event.preventDefault();
  const question = $('question').value.trim(); if (!question) return;
  const button = $('send-button'); button.disabled = true; button.textContent = 'Thinking…';
  try {
    if (!state.activeChat) {
      const chat = await api('/api/v1/chats', {method: 'POST', body: {title: 'New chat'}});
      state.activeChat = chat.id;
    }
    const id = (state.pending?.chat === state.activeChat && state.pending.question === question)
      ? state.pending.id : crypto.randomUUID();
    state.pending = {chat: state.activeChat, question, id};
    await api(`/api/v1/chats/${encodeURIComponent(state.activeChat)}/messages`,
      {method: 'POST', body: {question, request_id: id}});
    state.pending = null; $('question').value = '';
    await loadChats(); await openChat(state.activeChat);
  } catch (error) { toast(error.message, true); }
  finally { button.disabled = false; button.textContent = 'Ask ↗'; }
}
async function renameChat() {
  const chat = state.chats.find(c => c.id === state.activeChat); if (!chat) return;
  const title = prompt('New conversation title', chat.title)?.trim();
  if (!title || title === chat.title) return;
  try { await api(`/api/v1/chats/${encodeURIComponent(chat.id)}`, {method: 'PATCH', body: {title}});
    await loadChats(); $('chat-title').textContent = title; }
  catch (error) { toast(error.message, true); }
}
async function deleteChat() {
  if (!state.activeChat || !confirm('Delete this conversation from your chat list?')) return;
  try { await api(`/api/v1/chats/${encodeURIComponent(state.activeChat)}`, {method: 'DELETE'});
    resetChat(); await loadChats(); toast('Conversation deleted.'); }
  catch (error) { toast(error.message, true); }
}
async function loadDocuments() {
  try { state.documents = await api('/api/v1/documents'); renderDocuments(); }
  catch (error) { toast(error.message, true); }
}
function renderDocuments() {
  const rows = $('document-list'); rows.replaceChildren();
  $('document-count').textContent = `${state.documents.filter(d => d.status === 'active').length} active`;
  if (!state.documents.length) { rows.append(make('div', 'empty-state', 'No documents have been published yet.')); return; }
  for (const doc of state.documents) {
    const card = make('div', 'document-row'); const description = make('div');
    description.append(make('strong', '', doc.source_name),
      make('small', '', `${doc.mime_type} · ${doc.chunk_count} chunks · Updated ${new Date(doc.updated_at).toLocaleDateString()}`));
    const actions = make('div', 'row-actions');
    actions.append(make('span', `pill ${doc.status === 'active' ? '' : 'draft'}`, doc.status));
    if (state.user.role === 'admin') {
      if (doc.status === 'active') {
        const reindex = make('button', 'text-button', 'Re-index'); reindex.type = 'button';
        reindex.addEventListener('click', () => mutateDocument(doc, 'reindex'));
        actions.append(reindex);
      }
      if (doc.status === 'active' || doc.status === 'delete_pending') {
        const label = doc.status === 'delete_pending' ? 'Retry retirement' : 'Retire';
        const remove = make('button', 'text-button danger', label); remove.type = 'button';
        remove.addEventListener('click', () => mutateDocument(doc, 'retire'));
        actions.append(remove);
      }
    }
    card.append(description, actions); rows.append(card);
  }
}
async function mutateDocument(doc, action) {
  if (!confirm(`${action === 'reindex' ? 'Re-index' : 'Retire'} ${doc.source_name}?`)) return;
  const path = `/api/v1/documents/${encodeURIComponent(doc.document_id)}`;
  try { await api(action === 'reindex' ? `${path}/reindex` : path,
    {method: action === 'reindex' ? 'POST' : 'DELETE'});
    await loadDocuments(); toast(action === 'reindex' ? 'Document re-indexed.' : 'Document retired.'); }
  catch (error) { toast(error.message, true); }
}
async function uploadDocument(event) {
  event.preventDefault(); const file = $('upload-file').files[0]; if (!file) return;
  const button = $('upload-button'); button.disabled = true; button.textContent = 'Publishing…';
  try { const form = new FormData(); form.append('file', file);
    const result = await api('/api/v1/documents', {method: 'POST', form});
    toast(result.duplicate ? 'This document is already published.' : 'Document published.');
    $('upload-form').reset(); $('selected-file').textContent = 'No file selected';
    await loadDocuments(); }
  catch (error) { toast(error.message, true); }
  finally { button.disabled = false; button.textContent = 'Upload'; }
}
async function searchDocuments(event) {
  event.preventDefault(); const query = $('search-query').value.trim(); if (!query) return;
  const results = $('search-results'); results.replaceChildren(make('p', 'muted', 'Searching…'));
  try {
    const hits = await api(`/api/v1/search?q=${encodeURIComponent(query)}`);
    results.replaceChildren();
    if (!hits.length) { results.append(make('p', 'muted', 'No published excerpts found.')); return; }
    for (const hit of hits) {
      const card = make('div', 'result-card');
      card.append(make('strong', '', `${hit.source_name} · ${hit.locator_type} ${hit.page}`),
                  make('p', '', hit.text.slice(0, 700)));
      const button = make('button', 'text-button', 'Open verified excerpt ↗'); button.type = 'button';
      button.addEventListener('click', () => openPreview({...hit, current: true}));
      card.append(button); results.append(card);
    }
  } catch (error) { results.replaceChildren(); toast(error.message, true); }
}
const fmt = (value, unit = '') => value == null ? '—' : `${Number(value).toLocaleString()}${unit}`;
function table(columns, rows) {
  const wrap = make('div', 'table-wrap'), tableNode = make('table'), head = make('thead'), header = make('tr');
  for (const [title] of columns) header.append(make('th', '', title)); head.append(header);
  const body = make('tbody');
  for (const row of rows) {
    const tr = make('tr');
    for (const [, key, render] of columns) {
      const td = make('td', key === 'route' ? 'wrap' : '');
      td.textContent = render ? render(row[key], row) : String(row[key] ?? '—'); tr.append(td);
    }
    body.append(tr);
  }
  tableNode.append(head, body); wrap.append(tableNode); return wrap;
}
function panel(title, content, full = false) {
  const node = make('section', `dashboard-panel${full ? ' full' : ''}`);
  node.append(make('h3', '', title), content); return node;
}
function breakdown(values) {
  const box = make('div', 'breakdown');
  const entries = Object.entries(values);
  if (!entries.length) box.append(make('p', 'muted', 'No events in this window.'));
  for (const [name, count] of entries) {
    const row = make('div', 'breakdown-row'); row.append(make('span', '', name), make('strong', '', String(count)));
    box.append(row);
  }
  return box;
}
function renderInsights(data) {
  const root = $('insight-content'); root.replaceChildren();
  const cards = make('div', 'metric-grid');
  for (const [label, value] of [['API requests', data.requests], ['Answer requests', data.answer_requests],
      ['Server errors', data.errors_5xx], ['Answer p50', fmt(data.answer_p50_ms, ' ms')],
      ['Answer p95', fmt(data.answer_p95_ms, ' ms')]]) {
    const card = make('div', 'metric-card'); card.append(make('span', '', label), make('strong', '', String(value)));
    cards.append(card);
  }
  root.append(cards);
  const grid = make('div', 'dashboard-grid');
  const trend = make('div'); const max = Math.max(1, ...data.trend.map(r => r.requests));
  if (!data.trend.length) trend.append(make('p', 'muted', 'No requests in this window.'));
  for (const point of data.trend) {
    const row = make('div', 'trend-row'), track = make('div', 'trend-track'),
      bar = make('div', 'trend-bar'); bar.style.width = `${100 * point.requests / max}%`;
    track.append(bar); row.append(make('span', '', point.period), track,
                                 make('strong', '', String(point.requests))); trend.append(row);
  }
  grid.append(panel('Request volume', trend));
  const outcomes = make('div', 'breakdown');
  outcomes.append(make('p', 'muted', `Model calls: ${data.model_calls} · Client errors: ${data.errors_4xx}`),
    make('h4', '', 'Answer outcomes'), breakdown(data.answer_outcomes),
    make('h4', '', 'Retrieval modes'), breakdown(data.retrieval_modes));
  grid.append(panel('Answer and retrieval', outcomes));
  const stages = table([['Stage', 'stage'], ['Samples', 'samples'],
    ['Mean', 'mean_ms', v => fmt(v, ' ms')], ['P95', 'p95_ms', v => fmt(v, ' ms')]], data.stages);
  grid.append(panel('Stage timings', stages));
  const errors = make('div'); errors.append(make('h4', '', 'Model errors'), breakdown(data.model_errors),
    make('h4', '', 'Retrieval errors'), breakdown(data.retrieval_errors));
  grid.append(panel('Provider error categories', errors));
  grid.append(panel('Routes', table([['Route', 'route'], ['Requests', 'requests'],
    ['5xx', 'errors_5xx'], ['P95', 'p95_ms', v => fmt(v, ' ms')]], data.routes), true));
  grid.append(panel('Recent requests · redacted', table([['Time (local)', 'timestamp', v => new Date(v).toLocaleString()],
    ['Request ID', 'request_id'], ['Method', 'method'], ['Route', 'route'],
    ['Status', 'status_code'], ['Duration', 'duration_ms', v => fmt(v, ' ms')],
    ['Answer', 'answer_status'], ['Retrieval', 'retrieval_mode'], ['Model calls', 'model_calls'],
    ['Model error', 'model_error_kind'], ['Retrieval error', 'retrieval_error_kind'],
    ['Failed stages', 'failed_stages', v => v.length ? v.join(', ') : '—'],
    ['Stage times', 'timings_ms', v => Object.entries(v).map(([stage, ms]) => `${stage}: ${ms} ms`).join(', ') || '—']], data.recent), true));
  root.append(grid);
}
async function loadInsights() {
  if (state.user?.role !== 'admin') return;
  $('insight-content').replaceChildren(make('div', 'empty-state', 'Loading metrics…'));
  try { const data = await api(`/api/v1/observability?days=${$('insight-window').value}`);
    renderInsights(data); }
  catch (error) { $('insight-content').replaceChildren(); toast(error.message, true); }
}
document.querySelectorAll('[data-view]').forEach(button => button.addEventListener('click', () => setView(button.dataset.view)));
$('login-form').addEventListener('submit', login);
$('signout').addEventListener('click', signOut);
$('menu-toggle').addEventListener('click', () => $('sidebar').classList.toggle('open'));
$('new-chat').addEventListener('click', createChat);
$('message-form').addEventListener('submit', sendMessage);
$('question').addEventListener('keydown', event => {
  if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); $('message-form').requestSubmit(); }
});
$('rename-chat').addEventListener('click', renameChat);
$('delete-chat').addEventListener('click', deleteChat);
$('search-form').addEventListener('submit', searchDocuments);
$('upload-form').addEventListener('submit', uploadDocument);
$('upload-file').addEventListener('change', () => $('selected-file').textContent = $('upload-file').files[0]?.name || 'No file selected');
$('refresh-docs').addEventListener('click', loadDocuments);
$('refresh-insights').addEventListener('click', loadInsights);
$('insight-window').addEventListener('change', loadInsights);
$('close-preview').addEventListener('click', () => $('preview-dialog').close());
