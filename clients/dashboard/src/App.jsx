import { useState, useEffect, useRef, useCallback } from 'react';
import * as api from './api.js';
import { CitedMarkdown, CitationList, PassageDialog } from './Citations.jsx';
import {
  IconX, IconSettings, IconRefresh, IconUpload, IconLoader,
  IconSearch, IconBook, IconBot, IconClipboard, IconSun, IconCheck, IconAlert,
  IconTrash, IconChevronLeft, IconChevronRight, IconGlobe, IconSparkles, IconStop,
  IconNotion,
} from './icons.jsx';
import SetupWizard, { STATUS_KEY as WIZARD_STATUS_KEY } from './wizard/SetupWizard.jsx';
import SourceCheck from './SourceCheck.jsx';
import SettingsPage from './settings/SettingsPage.jsx';

// ─── Toast ────────────────────────────────────────────────────────────────

function Toast({ message, url, onDismiss }) {
  useEffect(() => {
    const t = setTimeout(onDismiss, 6000);
    return () => clearTimeout(t);
  }, [onDismiss]);

  return (
    <div className={`toast ${url ? 'success' : ''}`} data-testid="toast">
      <span className="toast-msg">{message}</span>
      {url && (
        <a href={url} target="_blank" rel="noreferrer" className="toast-link">
          open ↗
        </a>
      )}
      <button className="toast-close" onClick={onDismiss} aria-label="Dismiss notification">
        <IconX />
      </button>
    </div>
  );
}

// ─── TopBar ────────────────────────────────────────────────────────────────

function TopBar({ projects, activeId, onSelect, onRefresh, setToast, onboardingIncomplete, onOpenWizard, onOpenSettings }) {
  const [creating, setCreating] = useState(false);
  const [newName, setNewName] = useState('');
  const [showNewInput, setShowNewInput] = useState(false);

  function handleChange(e) {
    const val = e.target.value;
    if (val === '__new__') {
      setShowNewInput(true);
    } else if (val === '__delete__') {
      handleDelete();
    } else {
      onSelect(val);
    }
  }

  async function handleDelete() {
    const project = projects.find(p => p.id === activeId);
    if (!project) return;
    if (!window.confirm(`Delete project "${project.name}"? This removes all its messages and memory.`)) return;
    try {
      await api.deleteProject(activeId);
      await onRefresh();
    } catch (err) {
      setToast({ message: `Delete failed: ${err.message}` });
    }
  }

  async function handleCreate(e) {
    e.preventDefault();
    if (!newName.trim()) return;
    setCreating(true);
    try {
      await api.createProject(newName.trim());
      setNewName('');
      setShowNewInput(false);
      await onRefresh();
    } catch (err) {
      setToast({ message: `Create failed: ${err.message}` });
    } finally {
      setCreating(false);
    }
  }

  return (
    <header className="topbar">
      <span className="topbar-logo" aria-hidden="true"><IconBot /></span>
      <span className="topbar-title">Research Agent</span>

      <select
        className="project-select"
        data-testid="project-select"
        value={activeId || ''}
        onChange={handleChange}
      >
        {projects.length === 0 && (
          <option value="" disabled>No projects</option>
        )}
        {projects.map(p => (
          <option key={p.id} value={p.id}>{p.name}</option>
        ))}
        <option value="" disabled>──────</option>
        <option value="__new__">+ New project</option>
        {activeId && <option value="__delete__">- Delete project</option>}
      </select>

      {showNewInput && (
        <form onSubmit={handleCreate} className="row-gap-sm">
          <input
            className="input input-sm"
            value={newName}
            onChange={e => setNewName(e.target.value)}
            placeholder="Project name…"
            autoFocus
            data-testid="new-project-name"
          />
          <button type="submit" className="btn btn-primary btn-sm" disabled={creating || !newName.trim()} data-testid="create-project">
            Create
          </button>
          <button type="button" className="btn btn-secondary btn-sm" onClick={() => { setShowNewInput(false); setNewName(''); }}>
            Cancel
          </button>
        </form>
      )}

      <button className="icon-btn ml-auto" onClick={onOpenSettings} aria-label="Open settings" data-testid="open-settings">
        <IconSettings />
      </button>

      {onboardingIncomplete && (
        <button className="finish-setup-pill" onClick={onOpenWizard} data-testid="finish-setup-pill">
          Finish setup
        </button>
      )}
    </header>
  );
}

// ─── Left pane ─────────────────────────────────────────────────────────────

// Single drop zone — auto-routes by file extension / URL host.
const ALL_ACCEPT = '.txt,.md,.pdf,.docx,.mp3,.wav,.m4a';
const AUDIO_EXTS = ['.mp3', '.wav', '.m4a'];
const YT_HOST_RE = /(^|\.)((m|www)\.)?(youtube\.com|youtu\.be)$/i;

function kindForFile(file) {
  const name = (file.name || '').toLowerCase();
  return AUDIO_EXTS.some(ext => name.endsWith(ext)) ? 'transcript' : 'document';
}

function kindForUrl(url) {
  try {
    const host = new URL(url).hostname;
    return YT_HOST_RE.test(host) ? 'transcript' : 'document';
  } catch {
    return 'document';
  }
}

function DropZone({ busy, url, setUrl, onFile, onUrl }) {
  const [hover, setHover] = useState(false);
  const inputRef = useRef(null);

  function handleDrop(e) {
    e.preventDefault();
    setHover(false);
    if (busy) return;
    const file = e.dataTransfer.files?.[0];
    if (file) onFile(file);
  }

  function handlePick(e) {
    const file = e.target.files?.[0];
    if (file) onFile(file);
    e.target.value = '';
  }

  return (
    <div className="section">
      <div className="section-title"><IconUpload /> Add sources</div>

      <div
        className={`dropzone ${hover ? 'hover' : ''} ${busy ? 'busy' : ''}`}
        onClick={() => !busy && inputRef.current?.click()}
        onDragOver={e => { e.preventDefault(); if (!busy) setHover(true); }}
        onDragLeave={() => setHover(false)}
        onDrop={handleDrop}
      >
        <input
          ref={inputRef}
          type="file"
          accept={ALL_ACCEPT}
          onChange={handlePick}
          className="visually-hidden-input"
        />
        <div className="dropzone-icon">{busy ? <IconLoader className="spin" /> : <IconUpload />}</div>
        <div className="dropzone-text">
          {busy ? 'Processing…' : 'Click or drop file here'}
        </div>
        <div className="dropzone-hint">
          Documents: .txt .md .pdf .docx · Meetings: .mp3 .wav .m4a · URLs: articles, Wikipedia, YouTube
        </div>
      </div>

      <form
        onSubmit={e => { e.preventDefault(); onUrl(); }}
        className="row-gap-sm mt-8"
      >
        <input
          className="input flex-1"
          value={url}
          onChange={e => setUrl(e.target.value)}
          placeholder="…or paste URL"
          disabled={busy}
          data-testid="url-input"
        />
        <button
          type="submit"
          className="btn btn-secondary btn-sm"
          disabled={busy || !url.trim()}
          data-testid="url-add"
        >
          Add
        </button>
      </form>
    </div>
  );
}

// The user's Notion workspace: searched live, so there are no chunks to count.
// Once connected, every project uses it.
function NotionSource({ state, onOpenSettings }) {
  return (
    <div className="source-item" data-testid="notion-source">
      <IconNotion />
      <span className="source-name">Notion</span>
      {state === 'connected'
        ? <span className="source-chunks">whole workspace</span>
        : (
          <button type="button" className="link-btn" onClick={onOpenSettings}>
            {state === 'expired' ? 'Connect again' : 'Connect'}
          </button>
        )}
    </div>
  );
}

function LeftPane({ projectId, sourcesKey, onSourcesChange, onOpenNotionSettings, setToast }) {
  const [busy, setBusy] = useState(false);
  const [url, setUrl] = useState('');
  const [searchQ, setSearchQ] = useState('');
  const [searchResults, setSearchResults] = useState([]);
  const [searching, setSearching] = useState(false);
  const [sources, setSources] = useState([]);
  const [notion, setNotion] = useState(null); // its state; null = unknown
  const [flashcardSourceBusy, setFlashcardSourceBusy] = useState(null);

  useEffect(() => {
    if (!projectId) { setSources([]); return; }
  }, [projectId]);

  // Signing in to Notion happens in another tab, so look again on return.
  useEffect(() => {
    setNotion(null);
    if (!projectId) return;
    let current = true;
    const load = () => api.getNotionConnection()
      .then(n => { if (current) setNotion(n.state); })
      .catch(() => { if (current) setNotion(null); });
    load();
    window.addEventListener('focus', load);
    return () => { current = false; window.removeEventListener('focus', load); };
  }, [projectId, sourcesKey]);

  useEffect(() => {
    if (!projectId) { setSources([]); return; }
    api.listSources(projectId).then(setSources).catch(() => setSources([]));
  }, [projectId, sourcesKey]);

  useEffect(() => {
    setSearchResults([]);
    setSearchQ('');
  }, [projectId]);

  async function handleFile(file) {
    if (!file || busy) return;
    const kind = kindForFile(file);
    setBusy(true);
    try {
      const res = await api.ingestFile(projectId, file, kind);
      const extras = kind === 'transcript'
        ? ` · ${res.decisions} decisions, ${res.action_items} actions, ${res.risks} risks`
        : '';
      setToast({ message: `Ingested ${res.chunks} chunks from "${file.name}"${extras}.` });
      onSourcesChange();
    } catch (err) {
      setToast({ message: `Upload failed: ${err.message}` });
    } finally {
      setBusy(false);
    }
  }

  async function handleUrl() {
    const trimmed = url.trim();
    if (!trimmed || busy) return;
    const kind = kindForUrl(trimmed);
    setBusy(true);
    try {
      const res = await api.ingestUrl(projectId, trimmed, kind);
      const extras = kind === 'transcript'
        ? ` · ${res.decisions} decisions, ${res.action_items} actions, ${res.risks} risks`
        : '';
      setToast({ message: `Ingested ${res.chunks} chunks from URL${extras}.` });
      setUrl('');
      onSourcesChange();
    } catch (err) {
      setToast({ message: `URL ingest failed: ${err.message}` });
    } finally {
      setBusy(false);
    }
  }

  async function handleToggleSource(source, enabled) {
    try {
      await api.setSourceEnabled(projectId, source, enabled);
      onSourcesChange();
    } catch (err) {
      setToast({ message: `Update failed: ${err.message}` });
    }
  }

  async function handleGenerateFlashcards(s) {
    if (flashcardSourceBusy) return;
    setFlashcardSourceBusy(s.source);
    try {
      const created = await api.generateFlashcards(projectId, s.source);
      setToast({ message: `Generated ${created.length} flashcard(s) from "${s.source}" — see the Flashcards tab.` });
    } catch (err) {
      setToast({ message: `Flashcard generation failed: ${err.message}` });
    } finally {
      setFlashcardSourceBusy(null);
    }
  }

  async function handleDeleteSource(s) {
    if (!window.confirm(
      `Delete "${s.source}"? This removes its ${s.chunks} chunk(s) and any extracted decisions/action items/risks.`
    )) return;
    try {
      await api.deleteSource(projectId, s.source);
      onSourcesChange();
    } catch (err) {
      setToast({ message: `Delete failed: ${err.message}` });
    }
  }

  async function handleSearch(e) {
    e.preventDefault();
    if (!searchQ.trim()) return;
    setSearching(true);
    try {
      const res = await api.memorySearch(projectId, searchQ.trim(), 50);
      setSearchResults(res.results || []);
    } catch (err) {
      setToast({ message: `Search failed: ${err.message}` });
    } finally {
      setSearching(false);
    }
  }

  if (!projectId) return <aside className="left-pane" />;

  return (
    <aside className="left-pane">
      <div className="left-scroll">

        <DropZone
          busy={busy}
          url={url}
          setUrl={setUrl}
          onFile={handleFile}
          onUrl={handleUrl}
        />

        <div className="section">
          <div className="section-title"><IconSearch /> Memory Search</div>
          <form onSubmit={handleSearch} className="col-gap-sm">
            <input
              className="input"
              value={searchQ}
              onChange={e => setSearchQ(e.target.value)}
              placeholder="Search query…"
            />
            <button
              type="submit"
              className="btn btn-secondary btn-block"
              disabled={searching || !searchQ.trim()}
            >
              {searching ? 'Searching…' : 'Search'}
            </button>
          </form>

          {searchResults.length > 0 && (
            <div className="search-results">
              {searchResults.map((hit, i) => (
                <div key={i} className="search-hit">
                  <div className="search-hit-meta">{hit.source} · {hit.score?.toFixed(3)}</div>
                  <div className="search-hit-text">{hit.text}</div>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="section">
          <div className="section-title" data-testid="sources-count"><IconBook /> Sources ({sources.length})</div>
          {sources.length === 0 ? (
            <p className="no-data">No sources ingested yet.</p>
          ) : (
            sources.map(s => (
              <div
                key={s.source}
                className={`source-item${s.enabled === false ? ' source-item-disabled' : ''}`}
                data-testid="source-item"
              >
                <input
                  type="checkbox"
                  checked={s.enabled !== false}
                  onChange={e => handleToggleSource(s.source, e.target.checked)}
                  title={s.enabled === false ? 'Excluded from chat — click to include' : 'Included in chat — click to exclude'}
                  data-testid="source-enabled-toggle"
                />
                <span className="source-name" title={s.source}>{s.source}</span>
                <span className="source-chunks">{s.chunks} chunks</span>
                <button
                  type="button"
                  className="source-delete-btn"
                  onClick={() => handleGenerateFlashcards(s)}
                  disabled={flashcardSourceBusy === s.source}
                  title={`Generate flashcards from "${s.source}"`}
                  data-testid="source-generate-flashcards-btn"
                >
                  {flashcardSourceBusy === s.source ? <IconLoader className="spin" /> : <IconBook />}
                </button>
                <button
                  type="button"
                  className="source-delete-btn"
                  onClick={() => handleDeleteSource(s)}
                  title={`Delete "${s.source}"`}
                  data-testid="source-delete-btn"
                >
                  <IconTrash />
                </button>
              </div>
            ))
          )}
          {notion && (
            <NotionSource state={notion} onOpenSettings={onOpenNotionSettings} />
          )}
        </div>

      </div>
    </aside>
  );
}

// ─── Chat ─────────────────────────────────────────────────────────────────

const CHAT_SESSION_ID = 'default';

// ─── Agent trace ───────────────────────────────────────────────────────────
//
// Shows what the agent behind /chat or /research is doing, step by step, the
// way Claude Code shows its thinking and tool calls: each step's thought, the
// tool it called with its query, and (on click) what the tool returned.  Expanded while the
// agent works; folds into a one-line summary once the answer is in.
//
// For a question with many parts the agent can send out researchers, one per
// part (tool research_parts).  That step then has `parts`, each with a
// question and steps of its own.

const TOOL_ICONS = { search_documents: IconSearch, web_search: IconGlobe, read_page: IconGlobe, search_notion: IconSearch, read_notion_page: IconBook, research_parts: IconSparkles };

// Fold one streamed event into a message's steps array.
function applyAgentEvent(steps, event) {
  // The agent waits for its researchers, so they belong to its last step.
  if (event.type === 'parts') {
    const parts = event.questions.map(question => ({ question, steps: [], running: true }));
    return steps.with(-1, { ...steps.at(-1), parts });
  }
  if (event.part !== undefined) {
    const { part: index, ...own } = event;
    const step = steps.at(-1);
    const part = step.parts[index];
    const changed = event.type === 'part_done'
      ? { ...part, running: false, error: event.error }
      : { ...part, steps: applyAgentEvent(part.steps, own) };
    return steps.with(-1, { ...step, parts: step.parts.with(index, changed) });
  }
  if (event.type === 'step_start') {
    return [...steps, { step: event.step, status: 'thinking', final: event.final }];
  }
  return steps.map(s => {
    if (event.type === 'action' && s.step === event.step) {
      return { ...s, thought: event.thought, tool: event.tool, args: event.args,
               status: event.tool ? 'running' : 'answering' };
    }
    if (event.type === 'step_done' && s.step === event.step.step) {
      return { ...s, ...event.step, parts: s.parts, status: event.step.error ? 'error' : 'done' };
    }
    return s;
  });
}

const isWorking = step => ['thinking', 'running', 'answering'].includes(step.status);

// The run ended before these steps did: nothing is working on them any more.
const haltSteps = steps => steps.map(s => ({
  ...s,
  status: isWorking(s) ? 'halted' : s.status,
  parts: s.parts?.map(p => ({ ...p, running: false, halted: p.running, steps: haltSteps(p.steps) })),
}));

// Every step, including those of the researchers.
const allSteps = steps => steps.flatMap(s => [s, ...(s.parts ?? []).flatMap(p => allSteps(p.steps))]);

const countLabel = (n, one, many) => `${n} ${n === 1 ? one : many}`;

const STOP_LABELS = {
  max_steps: 'hit the step limit',
  budget: 'hit the token or cost limit',
  llm_error: 'the model call failed',
};

function AgentTrace({ steps, running, stats, research }) {
  const [open, setOpen] = useState(null);       // null = follow `running`
  const expanded = open ?? running;
  const every = allSteps(steps);
  const searches = every.filter(s => ['search_documents', 'web_search', 'search_notion'].includes(s.tool) && s.status !== 'error').length;
  const researchers = steps.reduce((n, s) => n + (s.parts?.length ?? 0), 0);

  let summary;
  if (running) {
    summary = `${research ? 'Researching' : 'Thinking'}… step ${every.length}`;
  } else {
    const verb = research ? 'Researched in' : 'Answered in';
    summary = `${stats?.stop_reason === 'user' ? 'Stopped after' : verb} ${countLabel(every.length, 'step', 'steps')}`;
    if (researchers) summary += ` · ${countLabel(researchers, 'researcher', 'researchers')}`;
    summary += ` · ${countLabel(searches, 'search', 'searches')}`;
    if (stats?.total_tokens) summary += ` · ${stats.total_tokens.toLocaleString()} tokens`;
    if (stats?.cost_usd != null) summary += ` · $${stats.cost_usd.toFixed(4)}`;
  }
  const stopLabel = !running && stats && STOP_LABELS[stats.stop_reason];

  return (
    <div className="agent-trace" data-testid="agent-trace">
      <button
        type="button"
        className="agent-trace-summary"
        onClick={() => setOpen(!expanded)}
        aria-expanded={expanded}
        data-testid="agent-trace-summary"
      >
        {running ? <IconLoader className="spin" /> : <IconSparkles />}
        <span>{summary}</span>
        {stopLabel && <span className="agent-trace-stop">· stopped: {stopLabel}</span>}
        {expanded ? <IconChevronLeft className="agent-trace-chevron open" /> : <IconChevronRight className="agent-trace-chevron" />}
      </button>
      {expanded && (
        <ol className="agent-steps">
          {steps.map(s => <AgentStepRow key={s.step} step={s} />)}
        </ol>
      )}
    </div>
  );
}

function AgentStepRow({ step }) {
  const ToolIcon = TOOL_ICONS[step.tool] ?? IconSearch;
  const working = isWorking(step);
  return (
    <li className={`agent-step ${step.status}`} data-testid="agent-step">
      <span className="agent-step-marker" aria-hidden="true" />
      <div className="agent-step-body">
        {step.thinking && (
          <details className="agent-observation" data-testid="agent-thinking">
            <summary>Thinking <span className="agent-thinking-note">· not checked against your sources</span></summary>
            <pre>{step.thinking}</pre>
          </details>
        )}
        {step.thought
          ? <div className="agent-thought" data-testid="agent-thought">{step.thought}</div>
          : step.status === 'thinking' && <div className="agent-thought muted">{step.final ? 'Writing the answer…' : 'Thinking…'}</div>}
        {step.tool && (
          <div className="agent-tool" data-testid="agent-tool">
            <ToolIcon />
            <code>{step.tool}</code>
            {step.args?.query && <span className="agent-tool-arg">“{step.args.query}”</span>}
            {step.args?.url && <span className="agent-tool-arg">{step.args.url}</span>}
            {working && <IconLoader className="spin" />}
          </div>
        )}
        {step.parts?.length > 0 && (
          <ul className="agent-parts">
            {step.parts.map((p, i) => <AgentPartRow key={i} part={p} />)}
          </ul>
        )}
        {!step.tool && step.status === 'answering' && <div className="agent-thought muted">Writing the answer…</div>}
        {step.observation && (
          <details className="agent-observation">
            <summary>Result</summary>
            <pre>{step.observation}</pre>
          </details>
        )}
        {step.error && <div className="agent-step-error">{step.error}</div>}
      </div>
    </li>
  );
}

const SpinningLoader = () => <IconLoader className="spin" />;

function AgentPartRow({ part }) {
  const last = part.steps.at(-1);
  const doing = last?.args?.query ?? last?.args?.url;
  let PartIcon = IconCheck;
  if (part.running) PartIcon = SpinningLoader;
  else if (part.halted) PartIcon = IconStop;
  else if (part.error) PartIcon = IconAlert;
  return (
    <li className="agent-part" data-testid="agent-part">
      <details>
        <summary>
          <PartIcon />
          <span className="agent-part-question">{part.question}</span>
          <span className="agent-part-count">{countLabel(part.steps.length, 'step', 'steps')}</span>
        </summary>
        <ol className="agent-steps">
          {part.steps.map(s => <AgentStepRow key={s.step} step={s} />)}
        </ol>
      </details>
      {part.running && doing && <div className="agent-part-doing">{doing}</div>}
      {part.error && <div className="agent-step-error">{part.error}</div>}
    </li>
  );
}

function ChatPane({ projectId }) {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [researchEnabled, setResearchEnabled] = useState(false);
  // The AbortController of the answer being worked on, if any.
  const [running, setRunning] = useState(null);
  const [openCitation, setOpenCitation] = useState(null);
  const [canCheckSources, setCanCheckSources] = useState(false);
  const bottomRef = useRef(null);

  useEffect(() => {
    api.getSourceCheck()
      .then(({ enabled }) => setCanCheckSources(enabled))
      .catch(() => setCanCheckSources(false));
  }, [projectId]);

  useEffect(() => {
    if (!projectId) { setMessages([]); return; }
    let cancelled = false;
    api.getHistory(projectId, CHAT_SESSION_ID)
      .then(history => { if (!cancelled) setMessages(history ?? []); })
      .catch(() => { if (!cancelled) setMessages([]); });
    return () => { cancelled = true; };
  }, [projectId]);

  // Leaving the project stops the work: nobody would see the answer.
  useEffect(() => () => running?.abort(), [projectId, running]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  // An assistant message that fills in as the agent streams its steps, then
  // gets the answer.  The server saves the question and the answer, but not the
  // steps, and nothing of a run that was stopped.
  async function send() {
    const text = input.trim();
    if (!text || running || !projectId) return;
    const research = researchEnabled;
    const id = Date.now();
    const controller = new AbortController();
    setInput('');
    setRunning(controller);
    setMessages(prev => [
      ...prev,
      { role: 'user', content: text },
      { id, role: 'assistant', content: '', steps: [], running: true, research },
    ]);
    const update = fn => setMessages(prev => prev.map(m => (m.id === id ? fn(m) : m)));
    const onEvent = event => update(m => ({ ...m, steps: applyAgentEvent(m.steps, event) }));
    try {
      const done = research
        ? await api.researchStream(projectId, CHAT_SESSION_ID, text, onEvent, controller.signal)
        : await api.chatStream(projectId, CHAT_SESSION_ID, text, onEvent, controller.signal);
      update(m => ({
        ...m,
        running: false,
        content: (research ? done.answer : done.reply) || 'I stopped before finding an answer.',
        citations: done.citations ?? [],
        stats: { total_tokens: done.total_tokens, cost_usd: done.cost_usd, stop_reason: done.stop_reason },
      }));
    } catch (err) {
      const stopped = controller.signal.aborted;
      update(m => ({
        ...m,
        running: false,
        steps: haltSteps(m.steps),
        content: stopped ? `You stopped this ${research ? 'search' : 'answer'}.` : `⚠ Error: ${err.message}`,
        stats: stopped && {
          stop_reason: 'user',
          // What the finished steps used.  A call that was cut off isn't in it.
          total_tokens: allSteps(m.steps).reduce((n, s) => n + (s.prompt_tokens ?? 0) + (s.completion_tokens ?? 0), 0),
        },
      }));
    } finally {
      setRunning(null);
    }
  }

  function handleKey(e) {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
  }

  if (!projectId) {
    return (
      <div className="chat-pane chat-empty-state">
        <div className="chat-empty-icon"><IconBot /></div>
        <div className="chat-empty-text">Select or create a project to start chatting.</div>
      </div>
    );
  }

  return (
    <div className="chat-pane">
      <div className="chat-messages">
        {messages.length === 0 && (
          <div className="chat-empty-state chat-empty-inline">
            <div className="chat-empty-icon"><IconBot /></div>
            <div className="chat-empty-text">Hey! Ask me anything about this project.</div>
            <div className="chat-empty-subtext">I can pull from your ingested docs and meeting notes.</div>
          </div>
        )}

        {messages.map((m, i) => (
          <div key={i} className={`message ${m.role === 'user' ? 'user' : ''}`}>
            <div className={`bubble ${m.role === 'user' ? 'user' : 'ai'}`} data-testid={m.role === 'user' ? 'chat-message-user' : 'chat-message'}>
              {m.steps && <AgentTrace steps={m.steps} running={m.running} stats={m.stats} research={m.research} />}
              {m.content && (
                <div className="prose">
                  <CitedMarkdown text={m.content} citations={m.citations} onOpen={setOpenCitation} />
                </div>
              )}
              {m.citations?.length > 0 && (
                <CitationList citations={m.citations} onOpen={setOpenCitation} />
              )}
              {canCheckSources && m.citations?.length > 0 && (
                <SourceCheck
                  key={m.content}       // another answer in this place starts unchecked
                  projectId={projectId}
                  answer={m.content}
                  citations={m.citations}
                  earlier={messages.slice(Math.max(0, i - 6), i)}
                />
              )}
            </div>
          </div>
        ))}
        <div ref={bottomRef} />
      </div>

      <div className="chat-input-area">
        <button
          type="button"
          className={`btn btn-sm research-toggle ${researchEnabled ? 'btn-primary' : 'btn-secondary'}`}
          onClick={() => setResearchEnabled(v => !v)}
          aria-pressed={researchEnabled}
          title={researchEnabled
            ? 'Web Search is on: an agent searches your documents and the web before it answers'
            : 'Web Search is off: answers come from your documents only'}
          data-testid="chat-research-toggle"
        >
          <IconGlobe /> Web Search
        </button>
        <textarea
          className="chat-textarea"
          value={input}
          onChange={e => setInput(e.target.value)}
          onKeyDown={handleKey}
          placeholder="Ask anything… (Enter to send, Shift+Enter for newline)"
          rows={1}
          data-testid="chat-input"
        />
        {running && !input.trim() ? (
          <button
            className="btn send-btn btn-secondary"
            onClick={() => running.abort()}
            title="Stop"
            data-testid="chat-stop"
          >
            <IconStop /> Stop
          </button>
        ) : (
          <button
            className={`btn send-btn ${running || !input.trim() ? 'btn-secondary' : 'btn-primary'}`}
            onClick={send}
            disabled={running || !input.trim()}
            title={running ? 'You can send this when this answer is done. Clear the text to stop it.' : undefined}
            data-testid="chat-send"
          >
            Send →
          </button>
        )}
      </div>

      {openCitation && (
        <PassageDialog citation={openCitation} onClose={() => setOpenCitation(null)} />
      )}
    </div>
  );
}

// ─── Studio pane ───────────────────────────────────────────────────────────

const STUDIO_TABS = [
  { label: 'Briefing', Icon: IconClipboard },
  { label: 'Standup', Icon: IconSun },
  { label: 'Decisions', Icon: IconCheck },
  { label: 'Risks', Icon: IconAlert },
  { label: 'Flashcards', Icon: IconBook },
];

// One card from a snapshotted review-session queue — front, "See answer"
// link, then reveal the back and rate Wrong/Correct (maps to SM-2 quality
// 1/4 under the hood — see StudioPane's handleRateFlashcard). Prev/Next are
// pure navigation within the queue, no rating side effect. Keyed by card.id
// by the caller so `revealed` resets automatically on navigation.
function FlashcardReview({ card, index, total, tally, onRate, onPrev, onNext, canGoPrev, canGoNext }) {
  const [revealed, setRevealed] = useState(false);

  return (
    <div>
      <div className="flashcard-counter">{index + 1}/{total}</div>
      <div className="flashcard">
        <div className="flashcard-source">{card.source}</div>
        <div className="flashcard-front">{card.front}</div>
        {revealed ? (
          <div className="flashcard-back">{card.back}</div>
        ) : (
          <button type="button" className="flashcard-reveal-link" onClick={() => setRevealed(true)}>
            See answer
          </button>
        )}
      </div>
      <div className="flashcard-nav">
        <button
          type="button"
          className="flashcard-nav-btn"
          onClick={onPrev}
          disabled={!canGoPrev}
          aria-label="Previous card"
        >
          <IconChevronLeft />
        </button>
        <button
          type="button"
          className="flashcard-nav-btn wrong"
          onClick={() => onRate(card, true)}
          disabled={!revealed}
          aria-label="Wrong"
        >
          <IconX /> {tally.wrong}
        </button>
        <button
          type="button"
          className="flashcard-nav-btn correct"
          onClick={() => onRate(card, false)}
          disabled={!revealed}
          aria-label="Correct"
        >
          <IconCheck /> {tally.correct}
        </button>
        <button
          type="button"
          className="flashcard-nav-btn"
          onClick={onNext}
          disabled={!canGoNext}
          aria-label="Next card"
        >
          <IconChevronRight />
        </button>
      </div>
    </div>
  );
}

function ProgressRing({ percent, size = 132, stroke = 10 }) {
  const radius = (size - stroke) / 2;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference - (percent / 100) * circumference;
  return (
    <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} aria-hidden="true">
      <circle
        cx={size / 2} cy={size / 2} r={radius} fill="none"
        strokeWidth={stroke} className="flashcard-ring-bg"
      />
      <circle
        cx={size / 2} cy={size / 2} r={radius} fill="none"
        strokeWidth={stroke} strokeLinecap="round" className="flashcard-ring-fg"
        strokeDasharray={circumference} strokeDashoffset={offset}
        transform={`rotate(-90 ${size / 2} ${size / 2})`}
      />
    </svg>
  );
}

function formatElapsed(ms) {
  const totalSecs = Math.round(ms / 1000);
  const mins = Math.floor(totalSecs / 60);
  const secs = totalSecs % 60;
  return mins > 0 ? `${mins} min${mins === 1 ? '' : 's'} ${secs} sec${secs === 1 ? '' : 's'}` : `${secs} sec${secs === 1 ? '' : 's'}`;
}

// End-of-session summary — shown once the review queue is exhausted.
// reviewLog/tally/elapsedMs are all session-scoped (see StudioPane's
// snapshotReviewQueue) — nothing here is persisted beyond the SM-2 fields
// already saved per-card as each rating happened.
function FlashcardSessionSummary({ tally, reviewLog, elapsedMs }) {
  const [showReport, setShowReport] = useState(false);
  const total = tally.correct + tally.wrong;
  const percent = total > 0 ? Math.round((tally.correct / total) * 100) : 0;

  return (
    <div className="flashcard-summary">
      <div className="flashcard-summary-title">Nicely done! 🎉</div>
      <div className="flashcard-summary-card">
        <div className="flashcard-ring-wrap">
          <ProgressRing percent={percent} />
          <div className="flashcard-ring-label">
            <div className="flashcard-ring-score">{tally.correct}/{total}</div>
            <div className="flashcard-ring-percent">{percent}%</div>
            <div className="flashcard-ring-time">{formatElapsed(elapsedMs)}</div>
          </div>
        </div>
        <div className="flashcard-summary-stats">
          <div className="flashcard-summary-stat">
            <span>Got it</span>
            <strong className="correct">{tally.correct}</strong>
          </div>
          <div className="flashcard-summary-stat">
            <span>Missed it</span>
            <strong className="wrong">{tally.wrong}</strong>
          </div>
        </div>
      </div>

      <button className="btn btn-primary mt-12" onClick={() => setShowReport(v => !v)}>
        {showReport ? 'Hide full report' : 'See full report'}
      </button>

      {showReport && (
        <div className="transcript-results mt-12">
          {reviewLog.map((entry, i) => (
            <div
              key={i}
              className={`transcript-item flashcard-report-item ${entry.wrong ? 'wrong' : 'correct'}`}
            >
              <div className="transcript-meta">
                {entry.wrong ? <><IconX /> Missed it</> : <><IconCheck /> Got it</>}
              </div>
              <div className="transcript-text"><strong>Q:</strong> {entry.card.front}</div>
              <div className="transcript-text"><strong>A:</strong> {entry.card.back}</div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

// A single row in "browse all cards" mode — inline edit, no modal.
function FlashcardItem({ card, onUpdate, onDelete }) {
  const [editing, setEditing] = useState(false);
  const [front, setFront] = useState(card.front);
  const [back, setBack] = useState(card.back);

  if (editing) {
    return (
      <div className="transcript-item">
        <div className="transcript-meta">{card.source}</div>
        <textarea className="input" rows={2} value={front} onChange={e => setFront(e.target.value)} />
        <textarea className="input mt-8" rows={2} value={back} onChange={e => setBack(e.target.value)} />
        <div className="row-gap-sm mt-8">
          <button
            className="btn btn-primary btn-sm"
            onClick={() => { onUpdate(card.id, front, back); setEditing(false); }}
          >
            Save
          </button>
          <button
            className="btn btn-secondary btn-sm"
            onClick={() => { setFront(card.front); setBack(card.back); setEditing(false); }}
          >
            Cancel
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="transcript-item">
      <div className="transcript-meta">{card.source}</div>
      <div className="transcript-text"><strong>Q:</strong> {card.front}</div>
      <div className="transcript-text"><strong>A:</strong> {card.back}</div>
      <div className="row-gap-sm mt-8">
        <button className="btn btn-secondary btn-sm" onClick={() => setEditing(true)}>Edit</button>
        <button className="btn btn-secondary btn-sm" onClick={() => onDelete(card.id)}><IconTrash /></button>
      </div>
    </div>
  );
}

function StudioPane({ projectId, setToast }) {
  const [tab, setTab] = useState(() => {
    const saved = localStorage.getItem('studioTab');
    return saved !== null ? +saved : 0;
  });
  const [briefing, setBriefing] = useState(null);
  const [briefingLoading, setBriefingLoading] = useState(false);
  const [standup, setStandup] = useState(null);
  const [standupLoading, setStandupLoading] = useState(false);
  const [decisions, setDecisions] = useState([]);
  const [risks, setRisks] = useState([]);
  const [flashcards, setFlashcards] = useState([]);
  const [flashcardsBrowseMode, setFlashcardsBrowseMode] = useState(false);
  const [reviewQueue, setReviewQueue] = useState([]);
  const [reviewIndex, setReviewIndex] = useState(0);
  const [reviewTally, setReviewTally] = useState({ wrong: 0, correct: 0 });
  const [reviewLog, setReviewLog] = useState([]); // [{ card, wrong }] in review order, this session
  const [reviewStartedAt, setReviewStartedAt] = useState(null);
  const [reviewEndedAt, setReviewEndedAt] = useState(null);

  function selectTab(i) {
    setTab(i);
    localStorage.setItem('studioTab', String(i));
  }

  useEffect(() => {
    if (!projectId) { setBriefing(null); setStandup(null); return; }
  }, [projectId]);

  useEffect(() => {
    if (!projectId) { setDecisions([]); setRisks([]); setFlashcards([]); return; }
    api.listDecisions(projectId).then(setDecisions).catch(() => setDecisions([]));
    api.listRisks(projectId).then(setRisks).catch(() => setRisks([]));
    loadFlashcards();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId]);

  // Snapshotting the queue is an explicit action (initial load, tab click,
  // Refresh, or switching back from browse mode) — NOT a reaction to
  // `flashcards` changing, because rating a card also updates `flashcards`
  // (so browse mode stays in sync), which would otherwise re-trigger this
  // and wipe the in-progress counter/tally/log back to zero every review.
  function snapshotReviewQueue(list) {
    setReviewQueue(list.filter(c => new Date(c.due_at) <= new Date()));
    setReviewIndex(0);
    setReviewTally({ wrong: 0, correct: 0 });
    setReviewLog([]);
    setReviewStartedAt(Date.now());
    setReviewEndedAt(null);
  }

  function loadFlashcards() {
    if (!projectId) { setFlashcards([]); snapshotReviewQueue([]); return; }
    api.listFlashcards(projectId).then(rows => {
      setFlashcards(rows);
      snapshotReviewQueue(rows);
    }).catch(() => setFlashcards([]));
  }

  function toggleFlashcardsBrowseMode() {
    setFlashcardsBrowseMode(v => {
      const next = !v;
      if (!next) snapshotReviewQueue(flashcards); // switching back to review mode
      return next;
    });
  }

  function goPrevFlashcard() {
    setReviewIndex(i => Math.max(0, i - 1));
  }

  function goNextFlashcard() {
    setReviewIndex(i => {
      const next = Math.min(reviewQueue.length, i + 1);
      if (next === reviewQueue.length) setReviewEndedAt(Date.now());
      return next;
    });
  }

  async function handleRateFlashcard(card, wrong) {
    try {
      const updated = await api.reviewFlashcard(card.id, wrong ? 1 : 4);
      setFlashcards(prev => prev.map(c => (c.id === card.id ? updated : c)));
      setReviewTally(t => (wrong ? { ...t, wrong: t.wrong + 1 } : { ...t, correct: t.correct + 1 }));
      setReviewLog(prev => [...prev, { card, wrong }]);
      setReviewIndex(i => {
        const next = Math.min(reviewQueue.length, i + 1);
        if (next === reviewQueue.length) setReviewEndedAt(Date.now());
        return next;
      });
    } catch (err) {
      setToast({ message: `Review failed: ${err.message}` });
    }
  }

  async function handleUpdateFlashcard(cardId, front, back) {
    try {
      const updated = await api.updateFlashcard(cardId, front, back);
      setFlashcards(prev => prev.map(c => (c.id === cardId ? updated : c)));
    } catch (err) {
      setToast({ message: `Update failed: ${err.message}` });
    }
  }

  async function handleDeleteFlashcard(cardId) {
    if (!window.confirm('Delete this flashcard?')) return;
    try {
      await api.deleteFlashcard(cardId);
      setFlashcards(prev => prev.filter(c => c.id !== cardId));
    } catch (err) {
      setToast({ message: `Delete failed: ${err.message}` });
    }
  }

  const remainingDue = Math.max(reviewQueue.length - reviewIndex, 0);

  async function loadBriefing() {
    if (!projectId || briefingLoading) return;
    setBriefingLoading(true);
    try {
      const b = await api.getBriefing(projectId);
      setBriefing(b);
    } catch (err) {
      setToast({ message: `Briefing failed: ${err.message}` });
    } finally {
      setBriefingLoading(false);
    }
  }

  async function loadStandup() {
    if (!projectId || standupLoading) return;
    setStandupLoading(true);
    try {
      const s = await api.getStandup(projectId);
      setStandup(s);
    } catch (err) {
      setToast({ message: `Standup failed: ${err.message}` });
    } finally {
      setStandupLoading(false);
    }
  }

  if (!projectId) return <aside className="studio-pane" />;

  return (
    <aside className="studio-pane">
      <div className="studio-tabs">
        {STUDIO_TABS.map((tabInfo, i) => {
          const { label, Icon } = tabInfo;
          return (
          <button
            key={label}
            className={`studio-tab ${tab === i ? 'active' : ''}`}
            onClick={() => {
              selectTab(i);
              if (i === 0 && !briefing) loadBriefing();
              if (i === 1 && !standup) loadStandup();
              if (i === 5) loadFlashcards();
            }}
          >
            <Icon /> {label}
            {i === 5 && remainingDue > 0 && (
              <span className="section-badge ml-4">{remainingDue}</span>
            )}
          </button>
          );
        })}
      </div>

      <div className="studio-scroll">

        {tab === 0 && (
          <div>
            {!briefing && !briefingLoading && (
              <button className="btn btn-secondary btn-block" onClick={loadBriefing}>
                Generate Briefing
              </button>
            )}
            {briefingLoading && <p className="no-data">Generating…</p>}
            {briefing && (
              <div>
                <div className="briefing-summary">{briefing.summary}</div>

                {briefing.open_actions.length > 0 && (
                  <details className="briefing-section" open>
                    <summary>Open Actions ({briefing.open_actions.length})</summary>
                    {briefing.open_actions.map(a => (
                      <div key={a.id} className="briefing-item">
                        <span className="briefing-item-text">{a.text}</span>
                        {a.owner && <span className="briefing-item-meta">@{a.owner}</span>}
                        {a.due_date && <span className="briefing-item-due">due {a.due_date}</span>}
                      </div>
                    ))}
                  </details>
                )}

                {briefing.recent_decisions.length > 0 && (
                  <details className="briefing-section">
                    <summary>Recent Decisions ({briefing.recent_decisions.length})</summary>
                    {briefing.recent_decisions.map(d => (
                      <div key={d.id} className="briefing-item">
                        <span className="briefing-item-text">{d.text}</span>
                        <span className="briefing-item-meta">{d.source}</span>
                      </div>
                    ))}
                  </details>
                )}

                {briefing.active_risks.length > 0 && (
                  <details className="briefing-section">
                    <summary>Active Risks ({briefing.active_risks.length})</summary>
                    {briefing.active_risks.map(r => (
                      <div key={r.id} className="briefing-item">
                        <span className="briefing-item-text">{r.text}</span>
                        <span className="briefing-item-meta">{r.source}</span>
                      </div>
                    ))}
                  </details>
                )}

                <div className="briefing-meta">Generated: {new Date(briefing.generated_at).toLocaleString()}</div>
                <button
                  className="btn btn-secondary btn-sm mt-12"
                  onClick={() => { setBriefing(null); loadBriefing(); }}
                >
                  Refresh
                </button>
              </div>
            )}
          </div>
        )}

        {tab === 1 && (
          <div>
            {!standup && !standupLoading && (
              <button className="btn btn-secondary btn-block" onClick={loadStandup}>
                Generate Standup
              </button>
            )}
            {standupLoading && <p className="no-data">Generating…</p>}
            {standup && (
              <div>
                <div className="briefing-summary">{standup.summary}</div>

                {standup.done.length > 0 && (
                  <details className="briefing-section" open>
                    <summary>Done ({standup.done.length})</summary>
                    {standup.done.map((item, i) => (
                      <div key={i} className="briefing-item">
                        <span className="briefing-item-text">{item}</span>
                      </div>
                    ))}
                  </details>
                )}

                {standup.today.length > 0 && (
                  <details className="briefing-section" open>
                    <summary>Today / Next ({standup.today.length})</summary>
                    {standup.today.map((item, i) => (
                      <div key={i} className="briefing-item">
                        <span className="briefing-item-text">{item}</span>
                      </div>
                    ))}
                  </details>
                )}

                {standup.blockers.length > 0 && (
                  <details className="briefing-section" open>
                    <summary>Blockers ({standup.blockers.length})</summary>
                    {standup.blockers.map((item, i) => (
                      <div key={i} className="briefing-item">
                        <span className="briefing-item-text">{item}</span>
                      </div>
                    ))}
                  </details>
                )}

                {standup.done.length === 0 && standup.today.length === 0 && standup.blockers.length === 0 && (
                  <p className="no-data">Nothing logged in the last 24h.</p>
                )}

                <div className="briefing-meta">Generated: {new Date(standup.generated_at).toLocaleString()}</div>
                <button
                  className="btn btn-secondary btn-sm mt-12"
                  onClick={() => { setStandup(null); loadStandup(); }}
                >
                  Refresh
                </button>
              </div>
            )}
          </div>
        )}

        {tab === 2 && (
          <div className="transcript-results">
            {decisions.length === 0 ? (
              <p className="no-data">No decisions extracted yet.</p>
            ) : (
              decisions.map(d => (
                <div key={d.id} className="transcript-item">
                  <div className="transcript-meta">{d.source}</div>
                  <div className="transcript-text">{d.text}</div>
                </div>
              ))
            )}
          </div>
        )}

        {tab === 3 && (
          <div className="transcript-results">
            {risks.length === 0 ? (
              <p className="no-data">No risks extracted yet.</p>
            ) : (
              risks.map(r => (
                <div key={r.id} className="transcript-item">
                  <div className="transcript-meta">{r.source}</div>
                  <div className="transcript-text">{r.text}</div>
                </div>
              ))
            )}
          </div>
        )}

        {tab === 5 && (
          <div>
            <div className="row-gap-sm mb-8">
              <button className="btn btn-secondary btn-sm" onClick={loadFlashcards}>
                <IconRefresh /> Refresh
              </button>
              {flashcards.length > 0 && (
                <button
                  className="btn btn-secondary btn-sm"
                  onClick={toggleFlashcardsBrowseMode}
                >
                  {flashcardsBrowseMode ? 'Review due cards' : 'Browse all cards'}
                </button>
              )}
            </div>

            {flashcards.length === 0 ? (
              <p className="no-data">
                No flashcards yet — generate some from a source in the left panel.
              </p>
            ) : !flashcardsBrowseMode && reviewQueue.length === 0 ? (
              <p className="no-data">No cards due right now — nice work. Check back later, or browse all cards below.</p>
            ) : !flashcardsBrowseMode && reviewIndex >= reviewQueue.length ? (
              <FlashcardSessionSummary
                tally={reviewTally}
                reviewLog={reviewLog}
                elapsedMs={Math.max((reviewEndedAt ?? Date.now()) - (reviewStartedAt ?? Date.now()), 0)}
              />
            ) : !flashcardsBrowseMode ? (
              <FlashcardReview
                key={reviewQueue[reviewIndex].id}
                card={reviewQueue[reviewIndex]}
                index={reviewIndex}
                total={reviewQueue.length}
                tally={reviewTally}
                onRate={handleRateFlashcard}
                onPrev={goPrevFlashcard}
                onNext={goNextFlashcard}
                canGoPrev={reviewIndex > 0}
                canGoNext={reviewIndex < reviewQueue.length}
              />
            ) : (
              <div className="transcript-results">
                {flashcards.map(c => (
                  <FlashcardItem
                    key={c.id}
                    card={c}
                    onUpdate={handleUpdateFlashcard}
                    onDelete={handleDeleteFlashcard}
                  />
                ))}
              </div>
            )}
          </div>
        )}

      </div>
    </aside>
  );
}

// ─── Pane resizer ───────────────────────────────────────────────────────────

const PANE_MIN_WIDTH = 220;
const PANE_MAX_WIDTH = 560;
const DEFAULT_LEFT_WIDTH = 320;
const DEFAULT_RIGHT_WIDTH = 360;

function clampPaneWidth(w) {
  return Math.min(PANE_MAX_WIDTH, Math.max(PANE_MIN_WIDTH, w));
}

function PaneResizer({ side, onResize, onResizeEnd, active }) {
  function handleMouseDown(e) {
    e.preventDefault();
    document.body.classList.add('pane-resizing');

    function handleMouseMove(ev) {
      const width = side === 'left' ? ev.clientX : window.innerWidth - ev.clientX;
      onResize(clampPaneWidth(width));
    }
    function handleMouseUp() {
      document.body.classList.remove('pane-resizing');
      window.removeEventListener('mousemove', handleMouseMove);
      window.removeEventListener('mouseup', handleMouseUp);
      onResizeEnd();
    }
    window.addEventListener('mousemove', handleMouseMove);
    window.addEventListener('mouseup', handleMouseUp);
  }

  return (
    <div
      className={`pane-resizer ${side === 'left' ? 'pane-resizer-left' : 'pane-resizer-right'} ${active ? 'dragging' : ''}`}
      onMouseDown={handleMouseDown}
      role="separator"
      aria-orientation="vertical"
      aria-label={side === 'left' ? 'Resize sources panel' : 'Resize studio panel'}
    />
  );
}

// ─── App ──────────────────────────────────────────────────────────────────

export default function App() {
  const [projects, setProjects] = useState([]);
  const [activeId, setActiveId] = useState(() => {
    // Prefer the "default project" set in Settings (JSON-encoded, via
    // useLocalStorageState) over the last-selected project, if one is set.
    try {
      const raw = localStorage.getItem('defaultProjectId');
      const defaultId = raw ? JSON.parse(raw) : null;
      if (defaultId) return defaultId;
    } catch {
      // ignore — fall through to last-selected project
    }
    return localStorage.getItem('projectId') || null;
  });
  const [toast, setToast] = useState(null);
  const [sourcesKey, setSourcesKey] = useState(0);

  const [showWizard, setShowWizard] = useState(() => localStorage.getItem(WIZARD_STATUS_KEY) === null);
  const [onboardingStatus, setOnboardingStatus] = useState(() => localStorage.getItem(WIZARD_STATUS_KEY));
  const [showSettings, setShowSettings] = useState(false);

  function handleWizardExit() {
    setShowWizard(false);
    setOnboardingStatus(localStorage.getItem(WIZARD_STATUS_KEY));
  }

  const [leftWidth, setLeftWidth] = useState(() => {
    const saved = Number(localStorage.getItem('leftPaneWidth'));
    return saved ? clampPaneWidth(saved) : DEFAULT_LEFT_WIDTH;
  });
  const [rightWidth, setRightWidth] = useState(() => {
    const saved = Number(localStorage.getItem('rightPaneWidth'));
    return saved ? clampPaneWidth(saved) : DEFAULT_RIGHT_WIDTH;
  });
  const [resizingSide, setResizingSide] = useState(null);
  const leftWidthRef = useRef(leftWidth);
  const rightWidthRef = useRef(rightWidth);
  useEffect(() => { leftWidthRef.current = leftWidth; }, [leftWidth]);
  useEffect(() => { rightWidthRef.current = rightWidth; }, [rightWidth]);

  const refreshProjects = useCallback(async () => {
    const list = await api.listProjects();
    setProjects(list);
    if (activeId && !list.find(p => p.id === activeId)) {
      setActiveId(null);
      localStorage.removeItem('projectId');
    }
  }, [activeId]);

  // eslint-disable-next-line react-hooks/set-state-in-effect
  useEffect(() => { refreshProjects(); }, [refreshProjects]);

  function selectProject(id) {
    setActiveId(id);
    localStorage.setItem('projectId', id);
  }

  function handleLeftResizeEnd() {
    localStorage.setItem('leftPaneWidth', String(leftWidthRef.current));
    setResizingSide(null);
  }

  function handleRightResizeEnd() {
    localStorage.setItem('rightPaneWidth', String(rightWidthRef.current));
    setResizingSide(null);
  }

  return (
    <div className="app" style={{ '--left-w': `${leftWidth}px`, '--right-w': `${rightWidth}px` }}>
      <TopBar
        projects={projects}
        activeId={activeId}
        onSelect={selectProject}
        onRefresh={refreshProjects}
        setToast={setToast}
        onboardingIncomplete={onboardingStatus !== 'completed'}
        onOpenWizard={() => setShowWizard(true)}
        onOpenSettings={() => setShowSettings(true)}
      />
      <LeftPane
        projectId={activeId}
        sourcesKey={sourcesKey}
        onSourcesChange={() => setSourcesKey(k => k + 1)}
        onOpenNotionSettings={() => {
          localStorage.setItem('settingsTab', JSON.stringify('notion'));
          setShowSettings(true);
        }}
        setToast={setToast}
      />
      <PaneResizer
        side="left"
        active={resizingSide === 'left'}
        onResize={w => { setResizingSide('left'); setLeftWidth(w); }}
        onResizeEnd={handleLeftResizeEnd}
      />
      <ChatPane
        projectId={activeId}
      />
      <PaneResizer
        side="right"
        active={resizingSide === 'right'}
        onResize={w => { setResizingSide('right'); setRightWidth(w); }}
        onResizeEnd={handleRightResizeEnd}
      />
      <StudioPane
        projectId={activeId}
        setToast={setToast}
      />

      {toast && (
        <Toast
          message={toast.message}
          url={toast.url}
          onDismiss={() => setToast(null)}
        />
      )}

      {showWizard && (
        <SetupWizard onExit={handleWizardExit} onProjectCreated={refreshProjects} />
      )}

      {showSettings && (
        <SettingsPage
          onClose={() => { setShowSettings(false); setSourcesKey(k => k + 1); }}
          projects={projects}
          activeId={activeId}
          onSelectProject={selectProject}
          onRefreshProjects={refreshProjects}
          setToast={setToast}
        />
      )}
    </div>
  );
}
