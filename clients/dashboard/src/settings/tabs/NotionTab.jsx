import { useEffect, useState } from 'react';
import * as api from '../../api.js';
import { IconAlert, IconCheck, IconLoader } from '../../icons.jsx';

const STATUS = {
  not_connected: 'Not connected',
  connected: 'Connected',
  expired: 'Notion no longer accepts the connection. Connect it again.',
};

export default function NotionTab() {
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
    if (!window.confirm('Disconnect Notion? No project can use it after that.')) return;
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

  if (!connection && !error) return <p className="no-data">Loading...</p>;

  const connected = connection?.state === 'connected';
  return (
    <div className="settings-section">
      <div className="wizard-step-desc">
        Let the assistant search and read your Notion workspace, and cite its
        pages. It can only read: it never changes anything in Notion. The parts
        it reads are sent to your language model, like your documents.
      </div>
      <div className="wizard-step-desc">
        Once connected, every project uses it: the assistant searches Notion
        when your documents don&apos;t have the answer.
      </div>

      {connection && (
        <div className={`wizard-status-detail ${connection.state === 'expired' ? 'error' : ''}`} role="status">
          {connected && <IconCheck />} {STATUS[connection.state]}
          {connected && connection.workspace && ` to ${connection.workspace}`}
          {waiting && !connected && '. Approve it in the tab that opened, then come back here.'}
        </div>
      )}

      <div className="row-gap-sm mt-12">
        {connected ? (
          <button className="btn btn-secondary" onClick={handleDisconnect} disabled={busy}>Disconnect</button>
        ) : (
          <button className="btn btn-primary" onClick={handleConnect} disabled={busy}>
            {busy ? <><IconLoader className="spin" /> Opening Notion...</> : 'Connect Notion'}
          </button>
        )}
      </div>

      {error && (
        <div className="wizard-status-detail mt-8 error" role="alert"><IconAlert /> {error}</div>
      )}
    </div>
  );
}
