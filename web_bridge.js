/* 棱镜书库 Web 版 — pywebview 桥接兼容层
 * 在 Web 模式下注入 window.pywebview.api，把前端对桥方法的调用
 * 翻译成 HTTP 请求（同源 /api/*）。
 * 这样 ui.html / viewer.html 无需大改即可跑在浏览器/手机里。
 *
 * 对齐约束（tests/test_web_bridge_parity.py 自动守护）：
 * ui.html / viewer.html 里出现的每个 api.<method> 调用，这里必须实现。
 */
(function () {
  if (window.__prismWebBridgeLoaded) return;
  window.__prismWebBridgeLoaded = true;

  const TOKEN_KEY = '***';

  function getToken() {
    return localStorage.getItem(TOKEN_KEY) || '';
  }

  async function http(method, path, body, isForm) {
    const headers = {};
    const token = getToken();
    if (token) headers['Authorization'] = 'Bearer ' + token;
    let payload = body;
    if (body && !isForm) {
      headers['Content-Type'] = 'application/json';
      payload = JSON.stringify(body);
    }
    const res = await fetch(path, { method, headers, body: payload });
    if (res.status === 401) {
      localStorage.removeItem(TOKEN_KEY);
      location.href = '/login';
      throw new Error('未登录');
    }
    const ct = res.headers.get('Content-Type') || '';
    if (ct.includes('application/json')) {
      const j = await res.json();
      if (!res.ok && !j.ok) throw new Error(j.message || ('请求失败 ' + res.status));
      return j;
    }
    if (!res.ok) throw new Error('请求失败 ' + res.status);
    return res;
  }

  function esc(s) {
    const div = document.createElement('div');
    div.textContent = s == null ? '' : String(s);
    return div.innerHTML;
  }

  const api = {
    // ── 书库 ───────────────────────────────
    async list_library() {
      const r = await http('GET', '/api/books');
      return { ok: true, folders: r.data.folders, root_books: r.data.root_books };
    },

    async search(q, limit, scope) {
      const params = new URLSearchParams({ q: q || '', limit: String(limit || 8) });
      if (scope && scope.type === 'book') params.set('book_id', scope.id);
      if (scope && scope.type === 'folder') params.set('folder_id', scope.id);
      const r = await http('GET', '/api/search?' + params.toString());
      // 统一返回 { count, results }（ui.html 期望 results 字段）
      return { ok: true, count: r.count, results: r.data || [] };
    },

    async get_search_suggestion(book_id) {
      const r = await http('GET', '/api/suggestion?book_id=' + encodeURIComponent(book_id));
      return { ok: true, suggestion: r.suggestion || '' };
    },

    // ── 书本详情 / 页码校准 ─────────────────
    async book_detail(document_id) {
      const r = await http('GET', '/api/books/' + encodeURIComponent(document_id));
      return r.data; // 前端直接用 d.calib_points 等字段
    },

    async calibrate_page(document_id, pdf_page, book_page) {
      return http('POST', '/api/calibrate', {
        document_id: document_id,
        pdf_page: pdf_page,
        book_page: book_page,
      });
    },

    async clear_calibration(document_id) {
      return http('POST', '/api/calibrate', { document_id: document_id, clear: true });
    },

    // ── 文件夹 / 书本管理 ──────────────────
    async create_folder(name) {
      return http('POST', '/api/books', { name });
    },
    async rename_folder(folder_id, name) {
      return http('POST', '/api/folders/' + encodeURIComponent(folder_id) + '/rename', { name });
    },
    async rename_book(document_id, name) {
      return http('POST', '/api/books/' + encodeURIComponent(document_id) + '/rename', { name });
    },
    async move_book(document_id, folder_id) {
      return http('POST', '/api/books/' + encodeURIComponent(document_id) + '/move', { folder_id: folder_id || null });
    },
    async delete_book(document_id) {
      return http('POST', '/api/books/' + encodeURIComponent(document_id) + '/delete');
    },

    // ── 上传（engine 必须透传，否则用户在 UI 选的引擎被忽略）──
    async upload_by_path(_path, folder_id, engine) {
      // Web 无本地路径（签名与桌面桥一致：path, folder_id, engine），弹出文件选择
      return this.choose_and_upload(folder_id, engine);
    },
    async choose_and_upload(folder_id, engine) {
      const file = await new Promise((resolve, reject) => {
        const input = document.createElement('input');
        input.type = 'file';
        input.accept = 'application/pdf,.pdf';
        input.onchange = () => resolve(input.files && input.files[0]);
        input.onerror = reject;
        input.click();
      });
      if (!file) return { ok: false, message: '未选择文件' };
      const form = new FormData();
      form.append('file', file);
      if (folder_id) form.append('folder_id', String(folder_id));
      form.append('engine', (engine || 'fast').trim() || 'fast');
      return http('POST', '/api/web/upload', form, true);
    },

    // ── 查看器 ─────────────────────────────
    async open_viewer(book_id, target) {
      // Web 版直接在同一标签页进入阅读器（或新标签页）
      const base = location.origin;
      const q = new URLSearchParams({ book_id: String(book_id) });
      if (target && target.page) q.set('page', target.page);
      if (target && target.mode) q.set('mode', target.mode);
      window.open(base + '/viewer.html?' + q.toString(), '_blank');
      return { ok: true };
    },

    async get_viewer_data(_book_id) {
      // 从当前 URL 参数解析 book_id / page / mode
      const params = new URLSearchParams(location.search);
      const book_id = params.get('book_id') || _book_id;
      if (!book_id) return { ok: false, message: 'no book' };
      const r = await http('GET', '/api/books/' + encodeURIComponent(book_id));
      if (!r.ok || !r.data) return { ok: false, message: '书本不存在' };
      const detail = r.data;
      const sectionsRes = await http('GET', '/api/suggestion?book_id=' + encodeURIComponent(book_id))
        .catch(() => null);
      // 章节树：用 /api/books/{id} 无 sections 字段时，从详情接口扩展——这里用 suggestion 兼容
      let sections = [];
      try {
        const sec = await http('GET', '/api/sections?book_id=' + encodeURIComponent(book_id));
        if (sec && sec.ok && sec.data) sections = sec.data;
      } catch (e) { /* 老接口无 sections 则留空 */ }
      const page = params.get('page') ? parseInt(params.get('page'), 10) : null;
      const mode = params.get('mode') || '';
      return {
        ok: true,
        book_id: detail.id,
        title: detail.title,
        pages: detail.pages,
        chunks: detail.chunks || 0,
        pdf_url: '/api/pdf/' + encodeURIComponent(detail.id),
        pdf_exists: true,
        sections,
        target: { page, mode },
        api_url: location.origin,
        api_token: getToken(),
      };
    },

    async get_pages_text(book_id, from_page, count) {
      const r = await http('GET', '/api/pages-text?book_id=' + encodeURIComponent(book_id) +
        '&from=' + encodeURIComponent(from_page || 1) + '&count=' + encodeURIComponent(count || 8));
      return r;
    },

    // ── 标注（marks.json 经后端保存）───────
    async get_marks(book_id) {
      const r = await http('GET', '/api/marks' + (book_id ? '?book_id=' + encodeURIComponent(book_id) : ''));
      return { ok: true, data: r.data || {} };
    },
    async save_marks(book_id, page, key, rects) {
      return http('POST', '/api/marks', { book_id, page, key, rects: rects || [] });
    },

    // ── 设置 / AI / 拆书引擎（全部后端真实可用，与桌面版同配置）──
    async get_settings() {
      return http('GET', '/api/settings');
    },
    async save_settings(api_key, system_prompt, provider, base_url, model) {
      return http('POST', '/api/settings', { api_key, system_prompt, provider, base_url, model });
    },
    async save_parse_settings(engine, vendor, api_key) {
      // engine 原样透传：空串 = 「不修改当前引擎，只存 key」（后端语义），勿强制 fast
      return http('POST', '/api/parse-settings', {
        engine: engine == null ? '' : String(engine),
        vendor: vendor || '',
        api_key: api_key || '',
      });
    },
    async get_engine_status() {
      return http('GET', '/api/engine-status');
    },
    async save_api_key(key) {
      return http('POST', '/api/save-api-key', { key: key || '' });
    },
    // 本地 API 端口/Token 是桌面版给 127.0.0.1 服务用的，Web 版无此概念
    async save_api_token() { return { ok: false, message: 'Web 版不支持本地 API Token 设置' }; },
    async save_api_port() { return { ok: false, message: 'Web 版不支持本地 API 端口设置' }; },
    async get_api_status() { return { ok: false }; },

    // ── MinerU 本地引擎管理（与桌面桥同语义，后端 /api/mineru/*）──
    async install_mineru() {
      return http('POST', '/api/mineru/install');
    },
    async get_mineru_install_status() {
      return http('GET', '/api/mineru/status');
    },
    async update_mineru_models() {
      return http('POST', '/api/mineru/update-models');
    },
    async check_mineru_model_update() {
      return http('GET', '/api/mineru/model-update');
    },
    async record_mineru_model_baseline() {
      return http('POST', '/api/mineru/model-baseline');
    },
    async uninstall_mineru(purge_python) {
      return http('POST', '/api/mineru/uninstall', { purge_python: !!purge_python });
    },
    async selfcheck_engines() {
      return http('POST', '/api/engines/selfcheck');
    },

    // ── 自适应伴学 ──────────────────────────
    async get_learning_profile(book_id) {
      const params = new URLSearchParams();
      if (book_id !== null && book_id !== undefined && book_id !== '') params.set('book_id', book_id);
      const suffix = params.toString() ? ('?' + params.toString()) : '';
      return http('GET', '/api/learning/profile' + suffix);
    },
    async get_learning_path(book_id) {
      const params = new URLSearchParams();
      if (book_id !== null && book_id !== undefined && book_id !== '') params.set('book_id', book_id);
      const suffix = params.toString() ? ('?' + params.toString()) : '';
      return http('GET', '/api/learning/path' + suffix);
    },
    async generate_learning_quiz(concept_key, lang) {
      return http('POST', '/api/learning/quiz/generate', {
        concept_key: concept_key || '', lang: lang || 'zh'
      });
    },
    async submit_learning_quiz(quiz_id, answer) {
      return http('POST', '/api/learning/quiz/submit', {
        quiz_id: quiz_id, answer: answer || ''
      });
    },
    async get_active_quiz() {
      return http('GET', '/api/learning/quiz/active');
    },
    async complete_plan_item(item_id) {
      return http('POST', '/api/learning/plan/complete', { item_id: item_id });
    },

    // ── AI 问答（后端调 LLM，BYOK）───
    async answer(q, limit, scope, qtype, lang) {
      return http('POST', '/api/answer', { q: q || '', limit: limit || 6, scope: scope || null, qtype: qtype || 'knowledge', lang: lang || 'zh' });
    },
    // ── 界面语言持久化（config.json，WKWebView localStorage 不跨启动）───
    async get_language() {
      return http('POST', '/api/language', { action: 'get' });
    },
    async save_language(lang) {
      return http('POST', '/api/language', { action: 'save', lang: lang || 'zh' });
    },
  };

  window.pywebview = window.pywebview || {};
  window.pywebview.api = api;

  // 标记 Web 模式，UI 据此隐藏桌面专属功能（拆书引擎 / AI 回答 / 本地 API 等）
  document.body.classList.add('web-mode');

  // 通知前端“桥已就绪”（与 pywebviewready 事件同语义）
  window.dispatchEvent(new Event('pywebviewready'));
})();
