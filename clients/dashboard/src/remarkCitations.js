// remarkCitations.js — turns the [1] markers in a reply into citation nodes.
//
// Works on the parsed markdown tree rather than the raw string, so "[1]"
// inside code (e.g. `items[1]`) or inside a link's text is left alone.

const MARKER = /\[(\d+(?:\s*,\s*\d+)*)\]/g; // [1] or [1, 2]
const SKIP = new Set(['link', 'linkReference', 'definition']);

function citationNode(ref) {
  return {
    type: 'citation',
    data: {
      hName: 'citation-ref',
      hProperties: { refNumber: ref },
      hChildren: [{ type: 'text', value: String(ref) }],
    },
  };
}

function splitText(value, known) {
  const nodes = [];
  let last = 0;
  for (const match of value.matchAll(MARKER)) {
    const refs = match[1].split(',').map(Number);
    // A number with no source behind it stays plain text: a button that
    // opens nothing would suggest the claim can be checked.
    if (!refs.every(ref => known.has(ref))) continue;
    if (match.index > last) nodes.push({ type: 'text', value: value.slice(last, match.index) });
    nodes.push(...refs.map(citationNode));
    last = match.index + match[0].length;
  }
  if (last < value.length) nodes.push({ type: 'text', value: value.slice(last) });
  return nodes;
}

export default function remarkCitations({ refs }) {
  const known = new Set(refs);

  function transform(node) {
    if (!node.children) return;
    node.children = node.children.flatMap(child => {
      if (child.type === 'text') return splitText(child.value, known);
      // If the model ends with its own "[1]: notes.md" list, markdown reads
      // every [1] as a link to "notes.md". It is still a citation.
      if (child.type === 'linkReference' && known.has(Number(child.label))) {
        return [citationNode(Number(child.label))];
      }
      if (!SKIP.has(child.type)) transform(child);
      return [child];
    });
  }

  return transform;
}
