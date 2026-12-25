import { useEffect, useState } from 'react';
import * as api from '../../api.js';
import { IconCheck, IconAlert, IconLoader, IconRefresh } from '../../icons.jsx';
import { SEARCH_ENGINES } from '../../shared/searchEngines.js';

export default function WebSearchTab() {
  const [saved, setSaved] = useState(null); // { [env var]: {configured, hint} }
  const [loadError, setLoadError] = useState(null);
  const [engineId, setEngineId] = useState(null);
  const [draft, setDraft] = useState(null); // null = field untouched
  const [busy, setBusy] = useState(null); // null | 'saving' | 'testing'
  const [message, setMessage] = useState(null); // { ok, text }

  async function load() {
    setLoadError(null);
    try {
      const { vars } = await api.listEnvVars();
      const byKey = Object.fromEntries(vars.map((v) => [v.key, v]));
      setSaved(byKey);
      setEngineId(byKey.SEARCH_PROVIDER?.hint ?? 'searxng');
      setDraft(null);
    } catch (err) {
      setLoadError(err.message);
    }
  }

  useEffect(() => { load(); }, []);

  if (loadError) {
    return (
      <div>
        <p className="no-data">Failed to load: {loadError}</p>
        <button className="btn btn-secondary btn-sm mt-8" onClick={load}>
          <IconRefresh /> Retry
        </button>
      </div>
    );
  }
  if (!saved) return <p className="no-data">Loading...</p>;

  const activeId = saved.SEARCH_PROVIDER?.hint;
  const engine = SEARCH_ENGINES.find((e) => e.id === engineId) ?? SEARCH_ENGINES[0];
  const current = saved[engine.field];
  // A saved key is never sent back, so its field starts out blank.
  const value = draft ?? (engine.secret ? '' : (current?.hint ?? ''));
  const typed = value.trim();
  const fieldChanged = engine.secret ? typed !== '' : typed !== (current?.hint ?? '');
  const changed = engine.id !== activeId || fieldChanged;

  function handlePick(id) {
    setEngineId(id);
    setDraft(null);
    setMessage(null);
  }

  async function handleSave() {
    if (!typed && !(engine.secret && current?.configured)) {
      setMessage({ ok: false, text: `${engine.fieldLabel} is required.` });
      return;
    }
    setBusy('saving');
    setMessage(null);
    try {
      if (fieldChanged) await api.updateEnvVar(engine.field, typed);
      await api.updateEnvVar('SEARCH_PROVIDER', engine.id);
      await load();
      setMessage({ ok: true, text: `Saved. Web search now uses ${engine.label}.` });
    } catch (err) {
      setMessage({ ok: false, text: `Save failed: ${err.message}` });
    } finally {
      setBusy(null);
    }
  }

  async function handleTest() {
    setBusy('testing');
    setMessage(null);
    try {
      const result = await api.testWebSearch();
      setMessage({ ok: result.ok, text: result.message });
    } catch (err) {
      setMessage({ ok: false, text: `Test failed: ${err.message}` });
    } finally {
      setBusy(null);
    }
  }

  return (
    <div className="settings-section">
      <div className="wizard-step-desc">
        The search engine used when you turn on web search for a message. Only the active one
        is used: if it fails, you see the error. Changes work right away.
      </div>

      <div className="llm-provider-chips">
        {SEARCH_ENGINES.map((e) => (
          <button
            key={e.id}
            type="button"
            className={`tab ${engine.id === e.id ? 'active' : ''}`}
            aria-pressed={engine.id === e.id}
            onClick={() => handlePick(e.id)}
            disabled={busy !== null}
            data-testid={`settings-search-${e.id}`}
          >
            {e.label}
            {activeId === e.id && <span className="wizard-status-badge active ml-4">Active</span>}
          </button>
        ))}
      </div>

      <div className="wizard-step-desc">
        {engine.description}
        {engine.keyUrl && (
          <>
            {' '}
            <a href={engine.keyUrl} target="_blank" rel="noreferrer" className="wizard-link">Get an API key</a>
          </>
        )}
      </div>

      <label className="field-label" htmlFor="search-engine-field">{engine.fieldLabel}</label>
      <input
        id="search-engine-field"
        className="input"
        type={engine.secret ? 'password' : 'text'}
        autoComplete="off"
        value={value}
        onChange={(e) => setDraft(e.target.value)}
        placeholder={engine.placeholder ?? (current?.configured ? 'Leave blank to keep current key' : '')}
      />
      {engine.secret && (
        <div className="wizard-status-detail mt-8">
          {current?.configured ? `Configured — ${current.hint}` : 'Not set'}
        </div>
      )}

      <div className="row-gap-sm mt-12">
        <button className="btn btn-primary" onClick={handleSave} disabled={!changed || busy !== null}>
          {busy === 'saving' ? <><IconLoader className="spin" /> Saving...</> : 'Save & use this engine'}
        </button>
        <button
          className="btn btn-secondary"
          onClick={handleTest}
          disabled={changed || busy !== null}
          title={changed ? 'Save first: the test uses the saved settings' : 'Runs one real search'}
        >
          {busy === 'testing' ? <><IconLoader className="spin" /> Testing...</> : 'Test search'}
        </button>
      </div>

      {message && (
        <div className={`wizard-status-detail mt-8 ${message.ok ? '' : 'error'}`} role="status">
          {message.ok ? <IconCheck /> : <IconAlert />} {message.text}
        </div>
      )}
    </div>
  );
}
