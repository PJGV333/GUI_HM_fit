// SPDX-License-Identifier: GPL-3.0-or-later
// Layout of the PDF: when a figure does not fit in what is left of the page, the text that follows it goes first,
// as in a typeset book. Figures keep their order and never leave their chapter or tutorial.
(function () {
  const PAGE = 257 * 96 / 25.4, SLACK = 10;                 // printable height in px
  const label = e => e.tagName === "P" && e.children.length === 1 && /STRONG|B/.test(e.firstElementChild.tagName) && e.textContent.trim() === e.firstElementChild.textContent.trim();
  const isHead = e => /^H[1-6]$/.test(e.tagName) || label(e);
  function flow(root, out) {                                // blocks in reading order, sections opened
    for (const e of root.children) {
      if (e.tagName === "SECTION" || e.tagName === "DIV" && /pdf-flow|compound/.test(e.className)) flow(e, out);
      else if (!["SCRIPT", "STYLE", "SPAN"].includes(e.tagName) && e.getBoundingClientRect().height > 0) out.push(e);
    }
    return out;
  }
  const outer = e => { const s = getComputedStyle(e); return e.getBoundingClientRect().height + Math.max(parseFloat(s.marginTop), 0) * .5 + Math.max(parseFloat(s.marginBottom), 0) * .5 + 4; };
  const keep = e => e.tagName === "FIGURE" || isHead(e) || e.matches("table.keep, .admonition, div.math, pre") || !!e.querySelector("table.keep");
  function layout(blocks) {
    let y = 0, pages = 0;
    for (const e of blocks) if (e.tagName === "FIGURE") e.style.breakBefore = "";
    const put = (e, h) => {                                  // moves the pen; true if a page was begun
      if (y + h <= PAGE - SLACK) { y += h; return; }
      pages++;
      if (keep(e)) { y = h; return; }
      const lines = Math.max(PAGE - y, 0);                   // text is divided between two pages
      y = (h - lines) % PAGE;
    };
    const queue = blocks.slice();
    const waiting = [];
    let last = null;                                         // last block placed
    const place = e => { if (last) last.after(e); put(e, e._h); last = e; };
    for (const e of queue) { e._h = outer(e); if (label(e)) e.style.breakAfter = "avoid"; }
    while (queue.length || waiting.length) {
      if (waiting.length && (y + waiting[0]._h <= PAGE - SLACK || !queue.length)) {
        const f = waiting.shift(); place(f); continue;
      }
      const e = queue.shift();
      if (e.tagName === "FIGURE") {
        const free = PAGE - SLACK - y;
        if (!waiting.length && e._h <= free) { put(e, e._h); last = e; continue; }
        const img = e.querySelector("img"), h = img ? img.getBoundingClientRect().height : 0;
        if (!waiting.length && img && (h - (e._h - free)) / h > .8) {   // a little smaller, and it fits
          img.style.maxHeight = (h - (e._h - free) - 2) + "px"; e._h = outer(e); put(e, e._h); last = e; continue;
        }
        waiting.push(e); continue;
      }
      // a heading needs its first lines on the same page
      const need = isHead(e) ? e._h + Math.min(queue[0] ? queue[0]._h : 0, queue[0] && keep(queue[0]) ? 1e9 : 45) : keep(e) ? e._h : 30;
      if (waiting.length && y + need > PAGE - SLACK) {       // page full: the figure opens the next one
        y = 0; pages++; const f = waiting.shift(); f.style.breakBefore = "page"; place(f); queue.unshift(e); continue;
      }
      if (isHead(e) && y + need > PAGE - SLACK) { y = 0; pages++; }
      put(e, e._h); last = e;
    }
    return pages > 0 && y < PAGE * .2;                       // a last page with a few lines
  }
  window.floatFigures = function () {
    const body = document.body, groups = [];
    for (const e of flow(body, [])) {
      const first = e.tagName === "H1" || isHead(e) && e.parentElement.classList.contains("tutorial");
      if (first || !groups.length) groups.push([]);
      groups[groups.length - 1].push(e);
    }
    for (const g of groups) {
      for (let i = 0; layout(g) && i < 3; i++) {               // figures a little smaller, to save that page
        const figs = g.filter(e => e.tagName === "FIGURE");
        if (!figs.length) break;
        for (const f of figs) { const im = f.querySelector("img"); if (im) im.style.maxHeight = im.getBoundingClientRect().height * .93 + "px"; }
        g.sort((a, b) => a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING ? -1 : 1);
      }
    }
  };
})();
