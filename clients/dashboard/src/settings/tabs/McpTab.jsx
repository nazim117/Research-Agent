import { useEffect, useState } from 'react';
import * as api from '../../api.js';
import { IconAlert, IconCheck, IconLoader } from '../../icons.jsx';

const STATUS = {
  not_connected: 'Not connected',
  connected: 'Connected',
  expired: 'Notion no longer accepts the connection. Connect it again.',
};

function NotionService() {
  const [connection, setConnection] = useState(null); // { state, workspace }
  const [busy, setBusy] = useState(false);
  const [waiting, setWaiting] = useState(false); // approval is open in another tab
  const [error, setError] = useState(null);

  function load() {
    return api.getNotionConnection()
      .then((c) => { setConnection(c); setError(null); })
      .catch((err) => setError(`Failed to load: ${err.message}`));
  }

  // The user approves in another tab, so look again when they come back.
  useEffect(() => {
    load();
    window.addEventListener('focus', load);
    return () => window.removeEventListener('focus', load);
  }, []);

  async function handleConnect() {
    // Open the tab now: after the request, the browser would block it as a pop-up.
    const tab = window.open('', '_blank');
    setBusy(true);
    setError(null);
    try {
      const { url } = await api.startNotionConnection();
      if (!tab) {
        window.location.assign(url);
        return;
      }
      tab.opener = null;
      tab.location = url;
      setWaiting(true);
    } catch (err) {
      tab?.close();
      setError(`Could not start: ${err.message}`);
    } finally {
      setBusy(false);
    }
  }

  async function handleDisconnect() {
    if (!window.confirm('Disconnect Notion? It is then turned off in every project.')) return;
    setBusy(true);
    setWaiting(false);
    try {
      await api.disconnectNotion();
      await load();
    } catch (err) {
      setError(`Disconnect failed: ${err.message}`);
    } finally {
      setBusy(false);
    }
  }

  const connected = connection?.state === 'connected';
  return (
    <div className="wizard-status-row" data-testid="mcp-service-notion">
      <div className="wizard-status-main">
        <div className="wizard-status-name">Notion</div>
        <div className="wizard-status-detail">
          Searches and reads the pages of your workspace. It never changes anything in Notion.
        </div>
        <div className={`wizard-status-detail ${connection?.state === 'expired' ? 'error' : ''}`} role="status">
          {connected && <IconCheck />} {connection ? STATUS[connection.state] : !error && 'Loading...'}
          {connected && connection.workspace && ` to ${connection.workspace}`}
          {waiting && !connected && '. Approve it in the tab that opened, then come back here.'}
        </div>
        {error && (
          <div className="wizard-status-detail error" role="alert"><IconAlert /> {error}</div>
        )}
      </div>
      {connected ? (
        <button className="btn btn-secondary btn-sm" onClick={handleDisconnect} disabled={busy} aria-label="Disconnect Notion">
          Disconnect
        </button>
      ) : (
        <button className="btn btn-primary btn-sm" onClick={handleConnect} disabled={busy || !connection} aria-label="Connect Notion">
          {busy ? <><IconLoader className="spin" /> Opening...</> : 'Connect'}
        </button>
      )}
    </div>
  );
}

export default function McpTab() {
  return (
    <div className="settings-section">
      <div className="wizard-step-desc">
        Connect outside services through MCP (Model Context Protocol), so the
        assistant can use them as sources and cite them. What it reads there is
        sent to your language model, like your documents.
      </div>
      <div className="wizard-step-desc">
        After connecting a service, turn it on in the Sources panel of each
        project that may use it.
      </div>
      <NotionService />
    </div>
  );
}
