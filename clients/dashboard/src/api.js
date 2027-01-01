const BASE = '/api';

async function request(method, path, body) {
  const opts = { method, headers: { 'Content-Type': 'application/json' } };
  if (body !== undefined) opts.body = JSON.stringify(body);
  const res = await fetch(BASE + path, opts);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`${res.status} ${text}`);
  }
  const text = await res.text();
  return text ? JSON.parse(text) : null;
}

export const listProjects = () => request('GET', '/projects');
export const createProject = (name) => request('POST', '/projects', { name });
export const patchProject = (id, patch) => request('PATCH', `/projects/${id}`, patch);
export const deleteProject = (id) => request('DELETE', `/projects/${id}`);

// Rename hits the real PATCH /projects/{id} endpoint — not a stub.
export const renameProject = (id, name) => patchProject(id, { name });

// Normal chat (POST /chat/stream): answers from the project's documents and the
// conversation, and saves the turn. Its events are those of researchStream; step
// 0 is the first search of the documents. "done" carries reply and citations.
export const chatStream = (projectId, sessionId, message, onEvent, signal) =>
  agentStream('/chat/stream', { project_id: projectId, session_id: sessionId, message }, onEvent, signal);

// The research agent (POST /research/stream), behind the Web Search button. It
// searches the documents and the web, and saves the turn like chat does.
export const researchStream = (projectId, sessionId, message, onEvent, signal) =>
  agentStream('/research/stream', { project_id: projectId, session_id: sessionId, message, web_search: true }, onEvent, signal);

// Reads newline-delimited JSON events as they arrive and hands each one to
// onEvent, so the UI can show the agent's steps live: step_start, action (its thought and tool call),
// step_done, and for a question it splits up: parts, part_done and the steps
// of each part. Aborting `signal` closes the connection, which makes the
// server stop the run. Resolves with the final "done" event, which carries the
// answer, citations and token usage; rejects on an "error" event. Like pullModel
// below, a line can be split across network chunks, so a partial last line
// is carried over to the next read.
async function agentStream(path, payload, onEvent, signal) {
  const res = await fetch(BASE + path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`${res.status} ${text}`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let done = null;

  while (true) {
    const { done: finished, value } = await reader.read();
    if (finished) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop();
    for (const line of lines) {
      if (!line.trim()) continue;
      const event = JSON.parse(line);
      if (event.type === 'error') throw new Error(event.detail);
      if (event.type === 'done') done = event;
      else onEvent?.(event);
    }
  }
  if (!done) throw new Error('The stream ended before an answer arrived.');
  return done;
}

export const getHistory = (projectId, sessionId = 'default') =>
  request('GET', `/projects/${projectId}/history?session_id=${encodeURIComponent(sessionId)}`);

// "Check sources" under a reply. Only offered when a model for it is set up.
export const getSourceCheck = () => request('GET', '/source-check');

// Does each claim of a reply follow from the passages it was written from?
// `earlier` is the conversation before it. → { checked, reason, claims }
export const checkSources = (projectId, answer, citations, earlier) =>
  request('POST', `/projects/${projectId}/source-check`, {
    answer,
    citations,
    earlier: earlier.map(({ role, content }) => ({ role, content })),
  });

export const memorySearch = (projectId, q, k = 5) =>
  request('GET', `/memory/search?project_id=${encodeURIComponent(projectId)}&q=${encodeURIComponent(q)}&k=${k}`);

// Step 10: Transcript processing
export const ingestTranscript = (projectId, source, text) =>
  request('POST', '/ingest/transcript', { project_id: projectId, source, text });

export const listDecisions = (projectId) =>
  request('GET', `/projects/${projectId}/decisions`);

export const listRisks = (projectId) =>
  request('GET', `/projects/${projectId}/risks`);

// Step 11: Project briefing
export const getBriefing = (projectId) =>
  request('GET', `/projects/${projectId}/briefing`);

// Standup: daily Yesterday/Today/Blockers view
export const getStandup = (projectId) =>
  request('GET', `/projects/${projectId}/standup`);

export const listSources = (projectId) =>
  request('GET', `/projects/${projectId}/sources`);

export const setSourceEnabled = (projectId, source, enabled) =>
  request('PATCH', `/projects/${projectId}/sources/${encodeURIComponent(source)}`, { enabled });

export const deleteSource = (projectId, source) =>
  request('DELETE', `/projects/${projectId}/sources/${encodeURIComponent(source)}`);

// Flashcards + spaced repetition (issue #61). Generating is additive — it
// never touches or replaces cards already generated for a source.
export const generateFlashcards = (projectId, source) =>
  request('POST', `/projects/${projectId}/sources/${encodeURIComponent(source)}/flashcards/generate`);

export const listFlashcards = (projectId) =>
  request('GET', `/projects/${projectId}/flashcards`);

export const reviewFlashcard = (cardId, quality) =>
  request('POST', `/flashcards/${cardId}/review`, { quality });

export const updateFlashcard = (cardId, front, back) =>
  request('PATCH', `/flashcards/${cardId}`, { front, back });

export const deleteFlashcard = (cardId) =>
  request('DELETE', `/flashcards/${cardId}`);

// File upload (multipart) — kind is "document" or "transcript".
export async function ingestFile(projectId, file, kind) {
  const fd = new FormData();
  fd.append('project_id', projectId);
  fd.append('kind', kind);
  fd.append('file', file);
  const res = await fetch(BASE + '/ingest/file', { method: 'POST', body: fd });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`${res.status} ${text}`);
  }
  return res.json();
}

export const ingestUrl = (projectId, url, kind) =>
  request('POST', '/ingest/url', { project_id: projectId, url, kind });

// ─── Setup wizard / Settings — system health, models, config ────────────
// Backed by real endpoints added to chat-agent (health.py, ollama_models.py,
// GET /config).

export const checkSystemHealth = () => request('GET', '/health/detailed');

export const listLocalModels = () => request('GET', '/models');

// Streams progress from Ollama's own pull API (proxied by chat-agent's
// POST /models/pull) — not a stub. Reads newline-delimited JSON as it
// arrives and reports {downloaded, total} whenever the current line
// includes those fields; resolves when a line reports status "success",
// rejects if a line carries an "error" field (Ollama reports pull failures
// like an unknown model name this way, inside an otherwise-200 stream) or
// the stream ends without ever reporting success.
export async function pullModel(modelName, onProgress) {
  const res = await fetch(BASE + '/models/pull', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name: modelName }),
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`${res.status} ${text}`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let succeeded = false;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop(); // last element may be a partial line — carry into next chunk

    for (const line of lines) {
      if (!line.trim()) continue;
      const data = JSON.parse(line);
      if (data.error) throw new Error(data.error);
      if (data.completed !== undefined && data.total !== undefined) {
        onProgress?.({ downloaded: data.completed, total: data.total });
      }
      if (data.status === 'success') succeeded = true;
    }
  }

  if (!succeeded) throw new Error(`Model pull did not complete for "${modelName}".`);
  return { ok: true };
}

export const getLlmConfig = () => request('GET', '/config');

// Notion as an outside source. The tokens stay on the server.
export const getNotionConnection = () => request('GET', '/connections/notion');

// Resolves to {url}: the Notion page where the user approves the connection.
export const startNotionConnection = () => request('POST', '/connections/notion/connect');

export const disconnectNotion = () => request('DELETE', '/connections/notion');

// Lightweight reachability checks, both derived from the real aggregate
// health check rather than their own endpoints.
export async function testOllamaConnection() {
  const health = await checkSystemHealth();
  const ollama = health.ollama;
  return { ok: ollama.status === 'ok', message: ollama.detail };
}

// Embeddings run through the bundled embeddings service (see
// services/chat-agent/config.py's EMBEDDINGS_BASE_URL), not Ollama.
export async function testEmbeddingsConnection() {
  const health = await checkSystemHealth();
  const embeddings = health.embeddings;
  return { ok: embeddings.status === 'ok', message: embeddings.detail };
}

// Runs one real search with the saved engine; resolves to {ok, message}.
export const testWebSearch = () => request('POST', '/config/web-search/test');

// The env vars Settings may edit. Secret values are never returned in full —
// only `configured` + a masked `hint` (see services/chat-agent/env_config.py).
export async function listEnvVars() {
  return request('GET', '/config/env');
}

// Write-only: the server never echoes the value back. `value` is the new
// value to persist; secrets are forwarded and stored, never re-displayed.
// Resolves to {ok, live}: live means no restart is needed.
export async function updateEnvVar(key, value) {
  return request('PUT', `/config/env/${encodeURIComponent(key)}`, { value });
}
