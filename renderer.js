/* 共享 Markdown 渲染器（ui.html 与 viewer.html 共用）。
   合并了两处实现：ui 版的搜索词高亮 + 内联样式表格；viewer 版防死循环 + 页码过滤。
   用法：mdToHtml(text) 或 mdToHtml(text, ['关键词', ...]) */
function escMD(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}
function mdToHtml(src, terms) {
  const HL = '\u0001', HLE = '\u0002';
  let s = String(src || '');
  // 高亮词先占位（避免与 markdown 符号冲突）
  if (terms && terms.length) {
    for (const t of terms) {
      if (!t) continue;
      s = s.split(t).join(HL + t + HLE);
    }
  }
  s = escMD(s);
  const lines = s.split('\n');
  const inline = t => t
    .replace(new RegExp(HL + '([^' + HLE + ']*)' + HLE, 'g'), '<mark>$1</mark>')
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    .replace(/\*([^*]+)\*/g, '<em>$1</em>')
    .replace(/`([^`]+)`/g, '<code style="background:var(--code-bg, #f4f1ea);padding:1px 5px;border-radius:4px">$1</code>');
  let html = '', i = 0;
  while (i < lines.length) {
    const tr = lines[i].trim();
    if (!tr) { i++; continue; }
    if (/^\d{1,4}$/.test(tr)) { i++; continue; } // 页码行
    const bq = tr.match(/^>\s?(.*)$/);
    if (bq) {
      const items = [];
      while (i < lines.length && /^>\s?/.test(lines[i].trim())) { items.push(lines[i].trim().replace(/^>\s?/, '')); i++; }
      html += `<blockquote>${inline(items.join(' '))}</blockquote>`;
      continue;
    }
    const h = tr.match(/^(#{1,3})\s+(.*)$/);
    if (h) { html += `<h${h[1].length}>${inline(h[2])}</h${h[1].length}>`; i++; continue; }
    if (/^\|.*\|$/.test(tr)) {
      const rows = [];
      while (i < lines.length && /^\|.*\|$/.test(lines[i].trim())) { rows.push(lines[i].trim()); i++; }
      const cells = r => r.replace(/^\||\|$/g, '').split('|').map(c => c.trim());
      let head = null, body = [];
      for (const r of rows) {
        if (/^\|[\s\-:|]+\|$/.test(r)) continue;
        if (head === null) head = cells(r); else body.push(cells(r));
      }
      const th = (head || []).map(c => `<th style="text-align:left;padding:4px 8px;border-bottom:1px solid var(--line);font-weight:600;white-space:nowrap">${inline(c)}</th>`).join('');
      const trs = body.map(row => '<tr>' + row.map(c => `<td style="padding:4px 8px;border-bottom:1px solid #f1eadd">${inline(c)}</td>`).join('') + '</tr>').join('');
      html += `<table style="width:100%;border-collapse:collapse;margin:8px 0;font-size:13px"><thead><tr>${th}</tr></thead><tbody>${trs}</tbody></table>`;
      continue;
    }
    const li = tr.match(/^[-*•]\s+(.*)$/);
    if (li) {
      const items = [];
      while (i < lines.length && /^[-*•]\s+/.test(lines[i].trim())) { items.push(lines[i].trim().replace(/^[-*•]\s+/, '')); i++; }
      html += '<ul>' + items.map(x => `<li>${inline(x)}</li>`).join('') + '</ul>';
      continue;
    }
    const num = tr.match(/^\d+[.、)]\s*(.*)$/);
    if (num) {
      const items = [];
      while (i < lines.length && /^\d+[.、)]\s*/.test(lines[i].trim())) { items.push(lines[i].trim().replace(/^\d+[.、)]\s*/, '')); i++; }
      html += '<ol>' + items.map(x => `<li>${inline(x)}</li>`).join('') + '</ol>';
      continue;
    }
    // 普通行：连续行合并为一个段落；防死循环（孤立符号行强制前进）
    let para = [];
    while (i < lines.length) {
      const s = lines[i].trim();
      if (!s) { i++; break; }
      if (/^\d{1,4}$/.test(s)) { i++; continue; }
      if (/^[#>|*\-]/.test(s) || /^\d+[.、)]/.test(s) || /^(-{3,}|\*{3,})$/.test(s) || /^\|.*\|$/.test(s)) {
        if (!para.length) { i++; }
        break;
      }
      para.push(s); i++;
    }
    html += `<p>${inline(para.join(''))}</p>`;
  }
  return html;
}
