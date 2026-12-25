// remarkTableEnd.js — ends a table where its author did.
//
// In GFM a table runs until an empty line, so text right below it becomes one
// more row, with all of it in the first cell.  Models often leave that empty
// line out.  A last row that doesn't start with "|" was meant as text.

export default function remarkTableEnd() {
  return (tree, file) => {
    const source = String(file);
    const isText = row => row.children.length === 1 && source[row.position.start.offset] !== '|';

    tree.children = tree.children.flatMap(node => {
      if (node.type !== 'table' || node.children[0].children.length < 2) return [node];
      let end = node.children.length;
      while (end > 1 && isText(node.children[end - 1])) end--;
      const text = node.children.slice(end).map(row => ({ type: 'paragraph', children: row.children[0].children }));
      return [{ ...node, children: node.children.slice(0, end) }, ...text];
    });
  };
}
