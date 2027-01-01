import { useState } from 'react';
import * as api from './api.js';
import { IconAlert, IconCheck, IconLoader } from './icons.jsx';

const count = n => `${n} ${n === 1 ? 'claim' : 'claims'}`;

// The "Check sources" button under a reply, then what it found. A claim that
// isn't in the sources may still be right, so nothing here says "wrong".
// The result is not saved: it is gone after a reload.
export default function SourceCheck({ projectId, answer, citations, earlier }) {
  const [state, setState] = useState('idle');      // idle | checking | done
  const [result, setResult] = useState(null);

  async function check() {
    setState('checking');
    try {
      setResult(await api.checkSources(projectId, answer, citations, earlier));
    } catch (err) {
      setResult({ checked: false, reason: err.message, claims: [] });
    }
    setState('done');
  }

  if (state !== 'done') {
    return (
      <div className="source-check">
        <button
          type="button"
          className="btn btn-secondary btn-sm"
          onClick={check}
          disabled={state === 'checking'}
          title="Check whether the sources support each claim in this answer"
          data-testid="source-check-button"
        >
          {state === 'checking' ? <><IconLoader className="spin" /> Checking…</> : 'Check sources'}
        </button>
      </div>
    );
  }

  return (
    <div className="source-check" role="status" data-testid="source-check-result">
      <Result result={result} />
      {!result.checked && (
        <button type="button" className="link-btn" onClick={check}>Try again</button>
      )}
    </div>
  );
}

function Result({ result }) {
  if (!result.checked) {
    return <div className="source-check-line"><IconAlert /> Couldn&apos;t check this answer. {result.reason}</div>;
  }
  const total = result.claims.length;
  const missing = result.claims.filter(c => c.found === 'nowhere');
  const onlySaid = result.claims.filter(c => c.found === 'conversation');
  if (missing.length + onlySaid.length === 0) {
    return (
      <div className="source-check-line ok">
        <IconCheck /> {total === 1 ? 'The 1 claim was' : `All ${count(total)} were`} found in the sources.
      </div>
    );
  }
  return (
    <>
      {missing.length > 0 && (
        <>
          <div className="source-check-line missing">
            <IconAlert /> {missing.length} of {count(total)} not found in the sources:
          </div>
          <ClaimList claims={missing} />
          <div className="source-check-note">
            That doesn&apos;t have to mean wrong. It can be a conclusion the sources don&apos;t spell out.
          </div>
        </>
      )}
      {onlySaid.length > 0 && (
        <>
          <div className="source-check-line missing">
            <IconAlert /> {onlySaid.length} of {count(total)} only said earlier in this chat, not in the sources:
          </div>
          <ClaimList claims={onlySaid} />
        </>
      )}
    </>
  );
}

function ClaimList({ claims }) {
  return (
    <ul className="source-check-claims">
      {claims.map((c, i) => <li key={i}>{c.claim}</li>)}
    </ul>
  );
}
