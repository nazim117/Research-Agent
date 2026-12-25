import { useEffect, useMemo, useRef } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { IconX } from './icons.jsx';
import remarkCitations from './remarkCitations.js';
import remarkTableEnd from './remarkTableEnd.js';

// Citations — { ref, source, chunk_index, text } as returned by /chat, /research
// and /history. `text` is the passage the model was given.

const isWeb = citation => /^https?:\/\//.test(citation.source);
const isNotion = citation => /^https:\/\/((app|www)\.)?notion\.(com|so)\//.test(citation.source);

// What to call a source in a list. Notion URLs are only an ID, so use the
// page's title, which is the first line of the passage.
function sourceName(citation) {
  if (isNotion(citation)) return `${citation.text?.split('\n')[0] || citation.source} · Notion`;
  return isWeb(citation) ? citation.source : `${citation.source} · chunk ${citation.chunk_index}`;
}

function sourceKind(citation) {
  if (isNotion(citation)) return 'Notion page';
  return isWeb(citation) ? 'Web result' : citation.source;
}

// A reply whose [N] markers open the passage they cite.
export function CitedMarkdown({ text, citations, onOpen }) {
  const { plugins, components } = useMemo(() => {
    const byRef = new Map((citations ?? []).map(c => [c.ref, c]));
    return {
      // GFM adds tables.  Without singleTilde, "~5 to ~10" would be struck through.
      plugins: [[remarkGfm, { singleTilde: false }], remarkTableEnd, [remarkCitations, { refs: [...byRef.keys()] }]],
      components: {
        // In a box of its own, so that a wide table scrolls instead of the page.
        table: ({ children }) => (
          <div className="table-scroll" tabIndex={0} role="region" aria-label="Table">
            <table>{children}</table>
          </div>
        ),
        'citation-ref': ({ node }) => {
          const citation = byRef.get(node.properties.refNumber);
          return (
            <button
              type="button"
              className="citation-ref"
              onClick={() => onOpen(citation)}
              title={citation.source}
              aria-label={`Show source ${citation.ref}: ${citation.source}`}
              data-testid="citation-ref"
            >
              {citation.ref}
            </button>
          );
        },
      },
    };
  }, [citations, onOpen]);

  return <ReactMarkdown remarkPlugins={plugins} components={components}>{text}</ReactMarkdown>;
}

// The collapsed "Sources (N)" list under a reply.
export function CitationList({ citations, onOpen }) {
  return (
    <details className="sources-panel" data-testid="citations">
      <summary className="sources-summary">Sources ({citations.length})</summary>
      <ul className="sources-list">
        {citations.map(c => (
          <li key={c.ref} className="sources-item" data-testid="citation-item">
            <button type="button" className="link-btn" onClick={() => onOpen(c)}>
              [{c.ref}] {sourceName(c)}
            </button>
          </li>
        ))}
      </ul>
    </details>
  );
}

// Native <dialog>: the browser handles Escape, keeps focus inside, and gives
// focus back to the marker that opened it.
export function PassageDialog({ citation, onClose }) {
  const dialogRef = useRef(null);

  useEffect(() => {
    // No close() on cleanup: StrictMode runs effects twice in dev, and the
    // extra close event would shut the dialog as soon as it opened.
    if (!dialogRef.current.open) dialogRef.current.showModal();
  }, []);

  return (
    <dialog
      ref={dialogRef}
      className="modal passage-dialog"
      aria-labelledby="passage-title"
      onClose={onClose}
      onClick={e => { if (e.target === dialogRef.current) dialogRef.current.close(); }}
      data-testid="passage-dialog"
    >
      <div className="modal-header">
        <div className="modal-title" id="passage-title">
          [{citation.ref}] {sourceKind(citation)}
        </div>
        <button
          type="button"
          className="modal-close"
          onClick={() => dialogRef.current.close()}
          aria-label="Close passage"
        >
          <IconX />
        </button>
      </div>
      <div className="modal-body">
        <div className="passage-meta">
          {isWeb(citation)
            ? <a href={citation.source} target="_blank" rel="noreferrer">{citation.source}</a>
            : `Chunk ${citation.chunk_index}, as the assistant read it`}
        </div>
        <blockquote className="passage-text" data-testid="passage-text">
          {citation.text || 'No passage text was returned for this source.'}
        </blockquote>
      </div>
    </dialog>
  );
}
