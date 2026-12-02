(() => {
  "use strict";

  const tokenMeta = document.querySelector('meta[name="app-token"]');
  const APP_TOKEN = tokenMeta ? tokenMeta.getAttribute("content") || "" : "";

  const state = {
    sidebarTab: "db",
    workspace: null,
    workspaces: [],
    sources: [],
    chats: [],
    activeChatId: null,
    coverage: null,
    activeModels: null,
    indexingActive: false,
    indexingLimits: { max_workers: 4, default_workers: 2 },
    workersInitialized: false,
    fileProgress: {},
    chatAbort: null,
    indexAbort: null,
    downloadAbort: null,
    chatAutoScroll: true,
    isPointerDownInChat: false,
    activeStreamFlush: null,
    settings: {
      n_ctx: 4096,
      max_tokens: null,
      reasoning_budget: 512,
      temperature: 0.05,
      response_style: "coherent",
    },
    draftSettings: null,
    hwRamMb: 0,
    ramGb: 0,
    lowRamWarning: false,
    ramWarningText: "",
    settingsSaving: false,
  };

  let programmaticScroll = false;
  let programmaticScrollRaf = 0;
  let smoothScrollingToBottom = false;
  let smoothScrollTimer = 0;
  let lastChatScrollTop = 0;
  let userScrolledUpUntil = 0;
  let handledCiteChunkId = "";
  let handledCiteAt = 0;

  const md =
    typeof window.markdownit === "function"
      ? window.markdownit({ html: false, linkify: false, breaks: true })
      : null;

  const el = {
    sourcesPanel: document.getElementById("sources-panel"),
    leftResizer: document.getElementById("left-resizer"),
    previewResizer: document.getElementById("preview-resizer"),
    btnSidebarDb: document.getElementById("btn-sidebar-db"),
    btnSidebarChats: document.getElementById("btn-sidebar-chats"),
    sidebarDbPane: document.getElementById("sidebar-db-pane"),
    sidebarChatsPane: document.getElementById("sidebar-chats-pane"),
    btnNewChat: document.getElementById("btn-new-chat"),
    chatsList: document.getElementById("chats-list"),
    activeModelsLabel: document.getElementById("active-models-label"),
    sourcesCoveragePill: document.getElementById("sources-coverage-pill"),
    btnModeGlobal: document.getElementById("btn-mode-global"),
    btnModeCustom: document.getElementById("btn-mode-custom"),
    globalUploadSection: document.getElementById("global-upload-section"),
    dropzone: document.getElementById("dropzone"),
    btnAddFiles: document.getElementById("btn-add-files"),
    fileUploadInput: document.getElementById("file-upload-input"),
    foldersSection: document.getElementById("folders-section"),
    foldersList: document.getElementById("folders-list"),
    workspacePathLabel: document.getElementById("workspace-path-label"),
    btnPickFolder: document.getElementById("btn-pick-folder"),
    btnIndex: document.getElementById("btn-index"),
    btnCancelIndex: document.getElementById("btn-cancel-index"),
    indexWorkersSelect: document.getElementById("index-workers-select"),
    btnClearIndex: document.getElementById("btn-clear-index"),
    indexProgressBox: document.getElementById("index-progress-box"),
    indexProgressLabel: document.getElementById("index-progress-label"),
    indexProgressPercent: document.getElementById("index-progress-percent"),
    indexProgressFill: document.getElementById("index-progress-fill"),
    sourcesList: document.getElementById("sources-list"),
    coverageBanner: document.getElementById("coverage-banner"),
    uncalibratedBanner: document.getElementById("uncalibrated-banner"),
    chatWsBadge: document.getElementById("chat-ws-badge"),
    chatWsMeta: document.getElementById("chat-ws-meta"),
    chatMessages: document.getElementById("chat-messages"),
    chatEmptyState: document.getElementById("chat-empty-state"),
    btnScrollBottom: document.getElementById("btn-scroll-bottom"),
    chatForm: document.getElementById("chat-form"),
    chatInput: document.getElementById("chat-input"),
    btnComposerAdd: document.getElementById("btn-composer-add"),
    toggleReactMode: document.getElementById("toggle-react-mode"),
    toggleThinkingMode: document.getElementById("toggle-thinking-mode"),
    btnSend: document.getElementById("btn-send"),
    btnCancelChat: document.getElementById("btn-cancel-chat"),
    citationPreview: document.getElementById("citation-preview"),
    previewFile: document.getElementById("preview-file"),
    previewMeta: document.getElementById("preview-meta"),
    previewCropWrap: document.getElementById("preview-crop-wrap"),
    previewCropImg: document.getElementById("preview-crop-img"),
    previewCropCaption: document.getElementById("preview-crop-caption"),
    previewText: document.getElementById("preview-text"),
    previewModeSwitch: document.getElementById("preview-mode-switch"),
    btnPreviewPdf: document.getElementById("btn-preview-pdf"),
    btnPreviewText: document.getElementById("btn-preview-text"),
    pdfToolbar: document.getElementById("pdf-toolbar"),
    btnPdfPrev: document.getElementById("btn-pdf-prev"),
    btnPdfNext: document.getElementById("btn-pdf-next"),
    btnPdfJumpCite: document.getElementById("btn-pdf-jump-cite"),
    pdfPageIndicator: document.getElementById("pdf-page-indicator"),
    pdfViewer: document.getElementById("pdf-viewer"),
    btnClosePreview: document.getElementById("btn-close-preview"),
    btnOpenDb: document.getElementById("btn-open-db"),
    btnOpenModels: document.getElementById("btn-open-models"),
    dbDrawerBackdrop: document.getElementById("db-drawer-backdrop"),
    dbDrawerBody: document.getElementById("db-drawer-body"),
    modelsDrawerBackdrop: document.getElementById("models-drawer-backdrop"),
    hwGrid: document.getElementById("hw-grid"),
    presetsList: document.getElementById("presets-list"),
    hfUrlInput: document.getElementById("hf-url-input"),
    hfRoleSelect: document.getElementById("hf-role-select"),
    hfTokenInput: document.getElementById("hf-token-input"),
    btnHfInspect: document.getElementById("btn-hf-inspect"),
    hfQuantsBox: document.getElementById("hf-quants-box"),
    hfQuantSelect: document.getElementById("hf-quant-select"),
    hfCompatInfo: document.getElementById("hf-compat-info"),
    btnHfDownload: document.getElementById("btn-hf-download"),
    hfDownloadProgress: document.getElementById("hf-download-progress"),
    hfDlLabel: document.getElementById("hf-dl-label"),
    hfDlStats: document.getElementById("hf-dl-stats"),
    hfDlFill: document.getElementById("hf-dl-fill"),
    btnHfCancel: document.getElementById("btn-hf-cancel"),
    btnDbPrune: document.getElementById("btn-db-prune"),
    pruneResultLabel: document.getElementById("prune-result-label"),
    btnOpenSettings: document.getElementById("btn-open-settings"),
    settingsModalBackdrop: document.getElementById("settings-modal-backdrop"),
    btnCloseSettings: document.getElementById("btn-close-settings"),
    settingNCtx: document.getElementById("setting-n-ctx"),
    settingRamWarning: document.getElementById("setting-ram-warning"),
    settingMaxTokens: document.getElementById("setting-max-tokens"),
    settingReasoningBudget: document.getElementById("setting-reasoning-budget"),
    settingTemperature: document.getElementById("setting-temperature"),
    settingResponseStyle: document.getElementById("setting-response-style"),
    settingsStatusMsg: document.getElementById("settings-status-msg"),
    btnResetSettings: document.getElementById("btn-reset-settings"),
    btnSaveSettings: document.getElementById("btn-save-settings"),
  };

  async function apiFetch(url, options = {}) {
    const headers = Object.assign({}, options.headers || {}, {
      "X-App-Token": APP_TOKEN,
    });
    if (options.body && typeof options.body === "string" && !headers["Content-Type"]) {
      headers["Content-Type"] = "application/json";
    }
    const resp = await fetch(url, Object.assign({}, options, { headers }));
    if (!resp.ok) {
      let detail = `HTTP ${resp.status}`;
      try {
        const err = await resp.json();
        detail = err.detail || err.message || detail;
      } catch (_) {
        // ignore JSON parse errors
      }
      throw new Error(detail);
    }
    return resp;
  }

  async function streamSSE(url, options, onEvent) {
    const resp = await apiFetch(url, options);
    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split("\n\n");
      buffer = blocks.pop() || "";
      for (const block of blocks) {
        if (!block.trim()) continue;
        let eventType = "message";
        const dataLines = [];
        for (const line of block.split("\n")) {
          if (line.startsWith("event:")) {
            eventType = line.slice(6).trim();
          } else if (line.startsWith("data:")) {
            dataLines.push(line.slice(5).trim());
          }
        }
        if (dataLines.length === 0) continue;
        try {
          const payload = JSON.parse(dataLines.join("\n"));
          onEvent(eventType, payload);
        } catch (_) {
          onEvent(eventType, { raw: dataLines.join("\n") });
        }
      }
    }
  }

  function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text == null ? "" : String(text);
    return div.innerHTML;
  }

  function formatFragmentsCount(count) {
    const n = Math.abs(Number(count) || 0);
    const mod100 = n % 100;
    const mod10 = n % 10;
    let word = "фрагментов";
    if (mod100 < 11 || mod100 > 14) {
      if (mod10 === 1) word = "фрагмент";
      else if (mod10 >= 2 && mod10 <= 4) word = "фрагмента";
    }
    return `${n} ${word}`;
  }

  function formatMessagesCount(count) {
    const n = Math.abs(Number(count) || 0);
    const mod100 = n % 100;
    const mod10 = n % 10;
    let word = "сообщений";
    if (mod100 < 11 || mod100 > 14) {
      if (mod10 === 1) word = "сообщение";
      else if (mod10 >= 2 && mod10 <= 4) word = "сообщения";
    }
    return `${n} ${word}`;
  }

  function formatMessageTime(value = null) {
    const date = value ? new Date(value) : new Date();
    if (Number.isNaN(date.getTime())) return "";
    const now = new Date();
    const sameDay =
      date.getFullYear() === now.getFullYear() &&
      date.getMonth() === now.getMonth() &&
      date.getDate() === now.getDate();
    if (sameDay) {
      return date.toLocaleTimeString("ru-RU", { hour: "2-digit", minute: "2-digit" });
    }
    return date.toLocaleString("ru-RU", {
      day: "2-digit",
      month: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
    });
  }

  async function copyTextToClipboard(text) {
    const content = text == null ? "" : String(text);
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      try {
        await navigator.clipboard.writeText(content);
        return true;
      } catch (_) {
        // fallback below
      }
    }
    const ta = document.createElement("textarea");
    ta.value = content;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    let ok = false;
    try {
      ok = document.execCommand("copy");
    } catch (_) {
      ok = false;
    }
    document.body.removeChild(ta);
    return ok;
  }

  function isChatNearBottom(threshold = 60) {
    if (!el.chatMessages) return true;
    const dist =
      el.chatMessages.scrollHeight - el.chatMessages.scrollTop - el.chatMessages.clientHeight;
    return dist <= threshold;
  }

  function updateScrollBottomButton() {
    if (!el.btnScrollBottom || !el.chatMessages) return;
    const distFromBottom =
      el.chatMessages.scrollHeight - el.chatMessages.scrollTop - el.chatMessages.clientHeight;
    el.btnScrollBottom.classList.toggle("hidden", distFromBottom <= 120);
  }

  function scrollChatIfPinned() {
    if (!el.chatMessages || !state.chatAutoScroll) return;
    if (Date.now() < userScrolledUpUntil) return;
    programmaticScroll = true;
    if (programmaticScrollRaf) {
      window.cancelAnimationFrame(programmaticScrollRaf);
    }
    if (typeof el.chatMessages.scrollTo === "function") {
      el.chatMessages.scrollTo({ top: el.chatMessages.scrollHeight, behavior: "instant" });
    } else {
      el.chatMessages.scrollTop = el.chatMessages.scrollHeight;
    }
    lastChatScrollTop = el.chatMessages.scrollTop;
    programmaticScrollRaf = window.requestAnimationFrame(() => {
      programmaticScroll = false;
      programmaticScrollRaf = 0;
      if (el.chatMessages) {
        lastChatScrollTop = el.chatMessages.scrollTop;
      }
    });
  }

  function hasActiveSelectionIn(container) {
    if (!container || typeof window.getSelection !== "function") return false;
    const sel = window.getSelection();
    if (!sel || sel.isCollapsed || !sel.toString()) return false;
    const anchor = sel.anchorNode;
    const focus = sel.focusNode;
    return Boolean((anchor && container.contains(anchor)) || (focus && container.contains(focus)));
  }

  function isPointerSelecting(streamNode) {
    return state.isPointerDownInChat || hasActiveSelectionIn(streamNode);
  }

  function autoResizeChatInput() {
    if (!el.chatInput) return;
    el.chatInput.style.height = "auto";
    const nextH = Math.min(180, Math.max(44, el.chatInput.scrollHeight));
    el.chatInput.style.height = `${nextH}px`;
  }

  function linkifyInlineCitations(container, citations = []) {
    const numToChunkId = new Map();
    for (const c of citations || []) {
      if (c && c.citation_number != null && c.chunk_id != null) {
        numToChunkId.set(String(c.citation_number), String(c.chunk_id));
      }
    }
    const walker = document.createTreeWalker(container, NodeFilter.SHOW_TEXT);
    const textNodes = [];
    let current = walker.nextNode();
    while (current) {
      const parent = current.parentElement;
      if (parent && !parent.closest("code, pre, .katex, button")) {
        if (/\[\d+(?:\s*,\s*\d+)*\]/.test(current.nodeValue || "")) {
          textNodes.push(current);
        }
      }
      current = walker.nextNode();
    }
    for (const node of textNodes) {
      const text = node.nodeValue || "";
      const frag = document.createDocumentFragment();
      let lastIdx = 0;
      const re = /\[(\d+(?:\s*,\s*\d+)*)\]/g;
      let match = re.exec(text);
      while (match) {
        if (match.index > lastIdx) {
          frag.appendChild(document.createTextNode(text.slice(lastIdx, match.index)));
        }
        const ids = match[1].split(",").map((s) => s.trim()).filter(Boolean);
        ids.forEach((rawNum) => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "inline-cite";
          const targetChunkId = numToChunkId.get(rawNum) || rawNum;
          btn.dataset.chunkId = targetChunkId;
          btn.title = `Открыть источник [${rawNum}]`;
          btn.textContent = `[${rawNum}]`;
          frag.appendChild(btn);
        });
        lastIdx = match.index + match[0].length;
        match = re.exec(text);
      }
      if (lastIdx < text.length) {
        frag.appendChild(document.createTextNode(text.slice(lastIdx)));
      }
      node.parentNode.replaceChild(frag, node);
    }
  }

  function renderRichMarkdown(container, rawText, citations = []) {
    const text = rawText == null ? "" : String(rawText);
    const mathBlocks = [];

    // Protect LaTeX math expressions BEFORE markdown-it so '_' and '\\' are never mangled.
    let protectedText = text;
    if (window.katex && typeof window.katex.renderToString === "function") {
      const stash = (expr, displayMode) => {
        const idx = mathBlocks.length;
        mathBlocks.push({ expr: String(expr || "").trim(), displayMode });
        return `@@AISEARCH_MATH_${idx}@@`;
      };
      protectedText = protectedText
        .replace(/\$\$([\s\S]+?)\$\$/g, (_, e) => stash(e, true))
        .replace(/\\\[([\s\S]+?)\\\]/g, (_, e) => stash(e, true))
        .replace(/\\\((.+?)\\\)/g, (_, e) => stash(e, false))
        .replace(/(^|[^\\$])\$([^\n$]+?)\$/g, (full, pre, e) => `${pre}${stash(e, false)}`);
    }

    let html = md ? md.render(protectedText) : escapeHtml(protectedText);
    if (mathBlocks.length > 0 && window.katex) {
      html = html.replace(/@@AISEARCH_MATH_(\d+)@@/g, (_, idxStr) => {
        const item = mathBlocks[Number(idxStr)];
        if (!item) return "";
        try {
          return window.katex.renderToString(item.expr, {
            displayMode: item.displayMode,
            throwOnError: false,
            strict: false,
          });
        } catch (_) {
          return escapeHtml(item.expr);
        }
      });
    }
    container.innerHTML = html;
    linkifyInlineCitations(container, citations);
  }

  function statusBadge(source) {
    const st = source.status;
    if (st === "INDEXED") return '<span class="badge badge-ok">Готово</span>';
    if (st === "OCR_RUNNING") {
      const cur = source.ocr_current_page || 0;
      const tot = source.ocr_total_pages || "?";
      return `<span class="badge badge-info">OCR стр. ${cur}/${tot}</span>`;
    }
    if (st === "OCR_QUEUED" || st === "INDEXING_TEXT") {
      return '<span class="badge badge-info">Обработка...</span>';
    }
    if (st === "STALE") return '<span class="badge badge-warn">Устарел</span>';
    if (st === "FAILED") {
      const msg = escapeHtml(source.error_message || "Ошибка чтения");
      return `<span class="badge badge-err" title="${msg}">Ошибка</span>`;
    }
    return '<span class="badge">Новый</span>';
  }

  function formatWorkspaceLabel(ws) {
    if (!ws || ws.mode === "GLOBAL") {
      return { text: "Глобальная база", title: "Общая база загруженных файлов" };
    }
    const name = ws.name || ws.root_path || "Папка";
    return { text: `Папка: ${name}`, title: ws.root_path || name };
  }

  function renderCoverageAndControls() {
    const cov = state.coverage || {
      indexed_count: 0,
      total_enabled_count: 0,
      chat_unlocked: false,
      banner_text: "",
    };
    el.sourcesCoveragePill.textContent = `${cov.indexed_count} / ${cov.total_enabled_count}`;
    if (el.chatWsBadge) {
      const wsInfo = formatWorkspaceLabel(state.workspace);
      el.chatWsBadge.textContent = wsInfo.text;
      el.chatWsBadge.title = wsInfo.title;
    }
    if (el.chatWsMeta) {
      el.chatWsMeta.textContent = `Активных источников: ${cov.indexed_count} из ${cov.total_enabled_count}`;
    }

    el.chatInput.disabled = !cov.chat_unlocked;
    el.btnSend.disabled = !cov.chat_unlocked || Boolean(state.chatAbort);
    if (!cov.chat_unlocked) {
      el.chatInput.placeholder =
        "Проиндексируйте хотя бы один включённый документ для разблокировки чата...";
    } else {
      el.chatInput.placeholder = "Задайте вопрос по включённым документам...";
    }

    if (cov.banner_text) {
      el.coverageBanner.textContent = cov.banner_text;
      el.coverageBanner.classList.remove("hidden");
    } else {
      el.coverageBanner.classList.add("hidden");
    }

    el.btnIndex.classList.toggle("hidden", state.indexingActive);
    el.btnCancelIndex.classList.toggle("hidden", !state.indexingActive);
    if (el.indexWorkersSelect) {
      el.indexWorkersSelect.disabled = state.indexingActive;
    }
    if (el.btnClearIndex) {
      el.btnClearIndex.disabled = state.indexingActive;
    }
  }

  function syncWorkersOptions() {
    if (!el.indexWorkersSelect || state.workersInitialized) return;
    const maxW = Math.max(1, Number(state.indexingLimits.max_workers || 4));
    const defW = Math.min(maxW, Math.max(1, Number(state.indexingLimits.default_workers || 2)));
    const opts = [];
    for (let i = 1; i <= maxW; i += 1) {
      opts.push(`<option value="${i}"${i === defW ? " selected" : ""}>${i}</option>`);
    }
    el.indexWorkersSelect.innerHTML = opts.join("");
    state.workersInitialized = true;
  }

  function renderFolders() {
    if (!el.foldersList) return;
    const activeId = state.workspace ? state.workspace.workspace_id : null;
    if (!state.workspaces || state.workspaces.length === 0) {
      el.foldersList.innerHTML =
        '<div class="muted-text" style="padding: 4px 2px;">Добавленных папок пока нет. Нажмите «+ Папка...».</div>';
      return;
    }
    el.foldersList.innerHTML = state.workspaces
      .map((w) => {
        const activeCls = w.workspace_id === activeId ? " active" : "";
        return `
          <div class="folder-chip${activeCls}" data-ws-id="${escapeHtml(w.workspace_id)}" title="${escapeHtml(w.root_path)}">
            <span class="folder-chip-name">${escapeHtml(w.name)}</span>
            <span class="coverage-pill">${w.indexed_count ?? 0}/${w.total_sources ?? 0}</span>
            <button type="button" class="btn-icon-del btn-delete-folder" data-ws-id="${escapeHtml(w.workspace_id)}" title="Удалить папку и её индекс">✕</button>
          </div>
        `;
      })
      .join("");
  }

  function renderState() {
    const ws = state.workspace;
    const isGlobal = !ws || ws.mode === "GLOBAL";
    if (ws) {
      el.btnModeGlobal.classList.toggle("active", isGlobal);
      el.btnModeCustom.classList.toggle("active", !isGlobal);
      el.workspacePathLabel.textContent = ws.root_path || "—";
      el.workspacePathLabel.title = ws.root_path || "";
    }
    if (el.globalUploadSection) {
      el.globalUploadSection.classList.toggle("hidden", !isGlobal);
    }
    if (el.foldersSection) {
      el.foldersSection.classList.toggle("hidden", isGlobal);
    }
    if (el.btnComposerAdd) {
      el.btnComposerAdd.disabled = !isGlobal;
      el.btnComposerAdd.title = isGlobal
        ? "Добавить файлы в глобальную базу"
        : "Добавление файлов доступно в режиме «Глобальная база»";
    }

    const models = state.activeModels || {};
    const llmName = models.llm ? models.llm.display_name : "LLM не выбрана";
    const embName = models.embedding ? models.embedding.display_name : "Embedder не выбран";
    const llmVision = models.llm && models.llm.supports_vision ? " · Vision" : "";
    const embVision = models.embedding && models.embedding.supports_vision ? " · Vision" : "";
    el.activeModelsLabel.textContent = `${llmName}${llmVision} · ${embName}${embVision}`;

    if (models.embedding && models.embedding.is_calibrated === false) {
      el.uncalibratedBanner.textContent =
        "Внимание: активный эмбеддер не имеет калиброванных порогов Abstention Gate.";
      el.uncalibratedBanner.classList.remove("hidden");
    } else {
      el.uncalibratedBanner.classList.add("hidden");
    }

    syncWorkersOptions();
    renderCoverageAndControls();
    renderFolders();
    renderSources();
    renderChats();
  }

  function renderChats() {
    if (!el.chatsList) return;
    if (!state.chats || state.chats.length === 0) {
      el.chatsList.innerHTML =
        '<div class="empty-state-sm">Сохранённых чатов пока нет. Задайте первый вопрос.</div>';
      return;
    }
    el.chatsList.innerHTML = state.chats
      .map((chat) => {
        const activeCls = chat.chat_id === state.activeChatId ? " active" : "";
        const dateStr = chat.updated_at ? new Date(chat.updated_at).toLocaleString("ru-RU", {
          day: "2-digit",
          month: "2-digit",
          hour: "2-digit",
          minute: "2-digit",
        }) : "";
        const wsLabel =
          chat.workspace_mode === "CUSTOM_FOLDER"
            ? `Папка: ${chat.workspace_name || "папка"}`
            : "Глобальная база";
        const wsTitle = chat.workspace_root_path || wsLabel;
        return `
          <div class="chat-item${activeCls}" data-chat-id="${escapeHtml(chat.chat_id)}">
            <div class="chat-item-info">
              <div class="chat-item-title" title="${escapeHtml(chat.title)}">${escapeHtml(chat.title)}</div>
              <div class="chat-item-meta">${formatMessagesCount(chat.message_count)} · ${escapeHtml(dateStr)}</div>
              <div class="chat-ws-badge" title="${escapeHtml(wsTitle)}">${escapeHtml(wsLabel)}</div>
            </div>
            <button type="button" class="btn-icon-del btn-delete-chat" data-chat-id="${escapeHtml(chat.chat_id)}" title="Удалить чат">✕</button>
          </div>
        `;
      })
      .join("");
  }

  function renderFileProgressHtml(sourceId) {
    const prog = state.fileProgress[sourceId];
    if (!prog) return "";
    const pct = Math.max(0, Math.min(100, Math.round(prog.percent || 0)));
    return `
      <div class="file-progress-wrap">
        <div class="file-progress-track">
          <div class="file-progress-fill" style="width: ${pct}%"></div>
        </div>
        <div class="file-progress-text">${escapeHtml(prog.label || "")} (${pct}%)</div>
      </div>
    `;
  }

  function updateSingleSourceCard(sourceId) {
    const item = el.sourcesList.querySelector(
      `.source-item[data-source-id="${CSS.escape(sourceId)}"]`
    );
    const src = state.sources.find((s) => s.source_id === sourceId);
    if (!item || !src) return;
    const metaEl = item.querySelector(".source-meta");
    if (metaEl) {
      const fragText = formatFragmentsCount(src.chunk_count);
      const chunksInfo = src.chunk_count
        ? `<span class="muted-text" title="Документ разбит на ${escapeHtml(fragText)} для поиска">${escapeHtml(fragText)}</span>`
        : "";
      metaEl.innerHTML = `${statusBadge(src)}${chunksInfo}`;
    }
    const existingProg = item.querySelector(".file-progress-wrap");
    const progHtml = renderFileProgressHtml(sourceId);
    if (progHtml) {
      if (existingProg) {
        existingProg.outerHTML = progHtml;
      } else {
        const infoEl = item.querySelector(".source-info");
        if (infoEl) infoEl.insertAdjacentHTML("beforeend", progHtml);
      }
    } else if (existingProg) {
      existingProg.remove();
    }
  }

  function renderSources() {
    const isGlobal = !state.workspace || state.workspace.mode === "GLOBAL";
    if (!state.sources || state.sources.length === 0) {
      const hint = isGlobal
        ? "Перетащите файлы выше или нажмите «+ Добавить файлы»."
        : "Файлы не найдены. Выберите папку или нажмите «Проиндексировать».";
      el.sourcesList.innerHTML = `<div class="empty-state-sm">${hint}</div>`;
      return;
    }
    el.sourcesList.innerHTML = state.sources
      .map((src) => {
        const checked = src.enabled ? "checked" : "";
        const fragText = formatFragmentsCount(src.chunk_count);
        const chunksInfo = src.chunk_count
          ? `<span class="muted-text" title="Документ разбит на ${escapeHtml(fragText)} для поиска">${escapeHtml(fragText)}</span>`
          : "";
        const delBtn = isGlobal
          ? `<button type="button" class="btn-icon-del btn-delete-source" data-id="${escapeHtml(
              src.source_id
            )}" title="Удалить файл из базы">✕</button>`
          : "";
        return `
          <div class="source-item" data-source-id="${escapeHtml(src.source_id)}">
            <label class="toggle-switch" title="Включить/исключить из поиска">
              <input type="checkbox" class="source-toggle" data-id="${escapeHtml(src.source_id)}" ${checked} />
              <span class="toggle-slider"></span>
            </label>
            <div class="source-info">
              <div class="source-name" title="${escapeHtml(src.relative_path || src.file_name)}">${escapeHtml(
          src.file_name
        )}</div>
              <div class="source-meta">
                ${statusBadge(src)}
                ${chunksInfo}
              </div>
              ${renderFileProgressHtml(src.source_id)}
            </div>
            ${delBtn}
          </div>
        `;
      })
      .join("");
  }

  function applyStatePayload(data) {
    const prevWsId = state.workspace ? state.workspace.workspace_id : null;
    state.workspace = data.workspace;
    state.workspaces = data.workspaces || [];
    state.sources = data.sources || [];
    state.chats = data.chats || [];
    if (prevWsId && state.workspace && prevWsId !== state.workspace.workspace_id) {
      state.activeChatId = null;
      clearChatMessagesView();
    }
    state.coverage = data.coverage;
    state.activeModels = data.active_models;
    state.indexingActive = Boolean(data.indexing_active);
    if (data.indexing_limits) {
      state.indexingLimits = data.indexing_limits;
    }
    if (data.settings) {
      hydrateRuntimeSettings(data.settings);
    }
    renderState();
  }

  async function refreshState() {
    const resp = await apiFetch("/api/state");
    const data = await resp.json();
    applyStatePayload(data);
  }

  async function selectWorkspace(mode, path = null, workspaceId = null) {
    const resp = await apiFetch("/api/workspace/select", {
      method: "POST",
      body: JSON.stringify({ mode, path, workspace_id: workspaceId }),
    });
    const data = await resp.json();
    state.fileProgress = {};
    applyStatePayload(data);
  }

  async function pickFolderAndSelect() {
    const resp = await apiFetch("/api/workspace/pick-folder", { method: "POST" });
    const data = await resp.json();
    if (!data.cancelled && data.path) {
      await selectWorkspace("CUSTOM_FOLDER", data.path);
    }
  }

  async function switchToCustomFoldersTab() {
    if (state.workspace && state.workspace.mode === "CUSTOM_FOLDER") return;
    if (state.workspaces && state.workspaces.length > 0) {
      await selectWorkspace("WORKSPACE_ID", null, state.workspaces[0].workspace_id);
    } else {
      await pickFolderAndSelect();
    }
  }

  async function uploadFilesList(fileList) {
    const files = Array.from(fileList || []);
    if (files.length === 0) return;
    let lastState = null;
    const errors = [];
    for (const file of files) {
      try {
        const resp = await apiFetch("/api/sources/upload", {
          method: "POST",
          headers: { "X-File-Name": encodeURIComponent(file.name) },
          body: file,
        });
        lastState = await resp.json();
      } catch (err) {
        errors.push(`${file.name}: ${err.message}`);
      }
    }
    if (lastState) {
      applyStatePayload(lastState);
    }
    if (errors.length > 0) {
      alert(`Не удалось загрузить часть файлов:\n${errors.join("\n")}`);
    }
  }

  async function deleteSource(sourceId) {
    const resp = await apiFetch(`/api/sources/${encodeURIComponent(sourceId)}`, {
      method: "DELETE",
    });
    const data = await resp.json();
    delete state.fileProgress[sourceId];
    applyStatePayload(data);
  }

  async function clearWorkspaceIndex() {
    if (!confirm("Удалить индекс текущей базы? Сами файлы на диске останутся нетронутыми.")) {
      return;
    }
    const resp = await apiFetch("/api/workspace/clear-index", { method: "POST" });
    const data = await resp.json();
    state.fileProgress = {};
    if (data.state) {
      applyStatePayload(data.state);
    } else {
      await refreshState();
    }
  }

  async function deleteWorkspace(workspaceId) {
    if (
      !confirm(
        "Удалить эту папку и все её индексы из приложения? Оригинальные файлы на диске не удалятся."
      )
    ) {
      return;
    }
    const resp = await apiFetch(`/api/workspace/${encodeURIComponent(workspaceId)}`, {
      method: "DELETE",
    });
    const data = await resp.json();
    state.fileProgress = {};
    applyStatePayload(data);
  }

  async function startIndexing() {
    if (state.indexAbort) return;
    state.indexingActive = true;
    state.fileProgress = {};
    state.indexAbort = new AbortController();
    const workers = el.indexWorkersSelect ? Number(el.indexWorkersSelect.value || 2) : 2;
    el.indexProgressBox.classList.remove("hidden");
    el.indexProgressLabel.textContent = `Сканирование файлов (потоков: ${workers})...`;
    el.indexProgressPercent.textContent = "0%";
    el.indexProgressFill.style.width = "0%";
    renderCoverageAndControls();

    try {
      await streamSSE(
        "/api/sources/index",
        {
          method: "POST",
          body: JSON.stringify({ workers }),
          signal: state.indexAbort.signal,
        },
        (event, payload) => {
          if (event === "file_progress" || event === "page_ocr_progress") {
            const pct =
              payload.percent > 0
                ? payload.percent
                : payload.total_chunks > 0
                ? Math.round(((payload.processed_chunks || 0) / payload.total_chunks) * 100)
                : payload.total_pages
                ? Math.round((payload.current_page / payload.total_pages) * 100)
                : 15;
            const stageLabel =
              event === "page_ocr_progress"
                ? `OCR стр. ${payload.current_page}/${payload.total_pages}`
                : payload.stage === "embedding"
                ? (payload.total_chunks > 0
                    ? `Векторы ${payload.processed_chunks || 0}/${payload.total_chunks}`
                    : "Векторы...")
                : "Чтение текста...";
            state.fileProgress[payload.source_id] = {
              percent: pct,
              label: stageLabel,
            };
            const idx = state.sources.findIndex((s) => s.source_id === payload.source_id);
            if (idx >= 0) {
              state.sources[idx].status = payload.status;
              if (event === "page_ocr_progress" || payload.total_pages > 0) {
                state.sources[idx].ocr_current_page = payload.current_page;
                state.sources[idx].ocr_total_pages = payload.total_pages;
              }
              updateSingleSourceCard(payload.source_id);
            }
          } else if (event === "coverage_update") {
            state.coverage = payload;
            renderCoverageAndControls();
            const total = payload.total_enabled_count || 0;
            const done = payload.indexed_count || 0;
            const totalPct = total > 0 ? Math.round((done / total) * 100) : 0;
            el.indexProgressLabel.textContent = `Проиндексировано ${done} из ${total} (потоков: ${workers})`;
            el.indexProgressPercent.textContent = `${totalPct}%`;
            el.indexProgressFill.style.width = `${totalPct}%`;
          } else if (event === "file_done") {
            delete state.fileProgress[payload.source_id];
            const idx = state.sources.findIndex((s) => s.source_id === payload.source_id);
            if (idx >= 0) {
              state.sources[idx].status = payload.status;
              state.sources[idx].error_message = payload.error_message;
              updateSingleSourceCard(payload.source_id);
            }
          } else if (event === "error") {
            el.indexProgressLabel.textContent = `Ошибка: ${payload.message || "сбой индексации"}`;
          }
        }
      );
    } catch (err) {
      if (err.name !== "AbortError") {
        el.indexProgressLabel.textContent = `Ошибка: ${err.message}`;
      }
    } finally {
      state.indexingActive = false;
      state.fileProgress = {};
      state.indexAbort = null;
      await refreshState();
      setTimeout(() => {
        if (!state.indexingActive) {
          el.indexProgressBox.classList.add("hidden");
        }
      }, 1500);
    }
  }

  async function cancelIndexing() {
    if (state.indexAbort) {
      await apiFetch("/api/sources/index/cancel", { method: "POST" }).catch(() => {});
      state.indexAbort.abort();
    }
  }

  function clearChatMessagesView() {
    el.chatMessages.innerHTML = "";
    el.chatMessages.appendChild(el.chatEmptyState);
    el.chatEmptyState.classList.remove("hidden");
    updateScrollBottomButton();
  }

  function switchSidebarTab(tab) {
    state.sidebarTab = tab === "chats" ? "chats" : "db";
    const isChats = state.sidebarTab === "chats";
    if (el.btnSidebarDb) el.btnSidebarDb.classList.toggle("active", !isChats);
    if (el.btnSidebarChats) el.btnSidebarChats.classList.toggle("active", isChats);
    if (el.sidebarDbPane) el.sidebarDbPane.classList.toggle("hidden", isChats);
    if (el.sidebarChatsPane) el.sidebarChatsPane.classList.toggle("hidden", !isChats);
    if (isChats) {
      refreshChats().catch(() => {});
    }
  }

  async function refreshChats() {
    const resp = await apiFetch("/api/chats");
    const data = await resp.json();
    state.chats = data.chats || [];
    renderChats();
  }

  async function startNewChat() {
    state.activeChatId = null;
    state.chatAutoScroll = true;
    clearChatMessagesView();
    renderChats();
    if (!el.chatInput.disabled) {
      el.chatInput.focus();
    }
  }

  async function loadChatSession(chatId) {
    const resp = await apiFetch(`/api/chats/${encodeURIComponent(chatId)}`);
    const data = await resp.json();
    if (data.state) {
      applyStatePayload(data.state);
    }
    state.activeChatId = data.chat ? data.chat.chat_id : chatId;
    state.chatAutoScroll = true;
    clearChatMessagesView();
    const messages = data.messages || [];
    if (messages.length > 0) {
      el.chatEmptyState.classList.add("hidden");
      for (const m of messages) {
        if (m.role === "user") {
          appendUserMessage(m.content, m.created_at || null);
        } else {
          const uiMsg = createAssistantMessage(m.created_at || null);
          uiMsg.rawText = m.content || "";
          uiMsg.reasoningText = m.reasoning_text || "";
          uiMsg.citations = m.citations || [];
          uiMsg.node.dataset.copyText = uiMsg.rawText;
          applyStatusBadge(uiMsg.statusEl, m.status_stage || "verified", m.status_label || "");
          if (uiMsg.reasoningText) {
            renderThinkingBlock(uiMsg, uiMsg.reasoningText, false, uiMsg.citations);
          }
          renderRichMarkdown(uiMsg.bodyEl, uiMsg.rawText, uiMsg.citations);
          renderAssistantMeta(uiMsg, {
            citations: uiMsg.citations,
            coverage: m.coverage || null,
            retrieval_debug: m.retrieval_debug || null,
            trace_id: m.trace_id || null,
          });
        }
      }
      scrollChatIfPinned();
      updateScrollBottomButton();
    }
    renderChats();
  }

  async function deleteChatSession(chatId) {
    const resp = await apiFetch(`/api/chats/${encodeURIComponent(chatId)}`, { method: "DELETE" });
    const data = await resp.json();
    state.chats = data.chats || [];
    if (state.activeChatId === chatId) {
      state.activeChatId = null;
      clearChatMessagesView();
    }
    renderChats();
  }

  function appendUserMessage(text, createdAt = null) {
    el.chatEmptyState.classList.add("hidden");
    const wrap = document.createElement("div");
    wrap.className = "msg-user-wrap";
    wrap.dataset.copyText = text == null ? "" : String(text);

    const bubble = document.createElement("div");
    bubble.className = "msg msg-user";
    bubble.textContent = text;

    const actions = document.createElement("div");
    actions.className = "msg-actions msg-actions-user";
    const timeStr = formatMessageTime(createdAt);
    actions.innerHTML = `
      ${timeStr ? `<span class="msg-time">${escapeHtml(timeStr)}</span>` : ""}
      <button type="button" class="msg-action-btn btn-copy-msg" title="Скопировать вопрос">Копировать</button>
    `;

    wrap.appendChild(bubble);
    wrap.appendChild(actions);
    el.chatMessages.appendChild(wrap);
    scrollChatIfPinned();
    updateScrollBottomButton();
  }

  function applyStatusBadge(statusEl, stage, label) {
    if (stage === "verified" || stage === "partial_mismatch") {
      statusEl.textContent = "";
      statusEl.className = "badge msg-status hidden";
      return;
    }
    statusEl.textContent = label || stage;
    statusEl.className = "badge msg-status";
    if (stage === "extractive_fallback") statusEl.classList.add("badge-warn");
    else if (stage === "abstained" || stage === "unverified_retract" || stage === "error")
      statusEl.classList.add("badge-err");
    else statusEl.classList.add("badge-info");
  }

  function renderThinkingBlock(uiMsg, text, open = false, citations = null) {
    if (!uiMsg.thinkingEl) return;
    if (!text) {
      uiMsg.thinkingEl.innerHTML = "";
      return;
    }
    const resolvedCitations = citations != null ? citations : uiMsg.citations || [];
    const existing = uiMsg.thinkingEl.querySelector("details");
    const bodyEl = uiMsg.thinkingEl.querySelector(".thinking-body");
    if (existing && bodyEl) {
      if (existing.dataset.userToggled !== "true") {
        existing.open = Boolean(open);
      }
      const nearBottom = bodyEl.scrollHeight - bodyEl.scrollTop - bodyEl.clientHeight <= 24;
      const prevTop = bodyEl.scrollTop;
      renderRichMarkdown(bodyEl, text, resolvedCitations);
      bodyEl.scrollTop = nearBottom ? bodyEl.scrollHeight : prevTop;
      return;
    }
    uiMsg.thinkingEl.innerHTML = `
      <details class="harness-row thinking-details"${open ? " open" : ""}>
        <summary class="harness-summary"><span>Размышления модели</span><span class="harness-chevron" aria-hidden="true">›</span></summary>
        <div class="harness-body thinking-body thinking-text"></div>
      </details>
    `;
    const details = uiMsg.thinkingEl.querySelector("details");
    const summary = details ? details.querySelector("summary") : null;
    const newBodyEl = uiMsg.thinkingEl.querySelector(".thinking-body");
    if (summary && details) {
      summary.addEventListener("click", () => {
        details.dataset.userToggled = "true";
      });
    }
    if (newBodyEl) {
      renderRichMarkdown(newBodyEl, text, resolvedCitations);
    }
  }

  function renderRetrievalDebugHtml(debug) {
    if (!debug) return "";
    const steps = debug.steps || [];
    const stepsHtml =
      steps.length > 1
        ? `<div class="react-steps-list">
            <div class="retrieval-label">Шаги агентного поиска (${steps.length}):</div>
            ${steps
              .map(
                (s) =>
                  `<div class="retrieval-query-box react-step-item">Шаг ${s.step_index}${
                    s.rationale ? ` (${escapeHtml(s.rationale)})` : ""
                  }: ${escapeHtml(s.query)} → найдено ${s.found_count}, max Dense ${Number(
                    s.max_dense_score || 0
                  ).toFixed(3)}</div>`
              )
              .join("")}
          </div>`
        : "";
    const adaptiveNote =
      debug.selected_count > 0
        ? ` · отобрано ${formatFragmentsCount(debug.selected_count)}`
        : "";
    const cands = (debug.candidates || [])
      .map(
        (c) => `
          <tr>
            <td>
              <button type="button" class="inline-cite" data-chunk-id="${escapeHtml(c.chunk_id)}">#${escapeHtml(c.chunk_id)}</button>
              ${escapeHtml(c.file_name)}${c.page_number != null ? `, стр. ${c.page_number}` : ""}
            </td>
            <td>${Number(c.dense_score || 0).toFixed(3)}</td>
            <td>${Number(c.bm25_score || 0).toFixed(2)}</td>
            <td>${Number(c.rrf_score || 0).toFixed(4)}</td>
          </tr>`
      )
      .join("");
    return `
      <details class="harness-row retrieval-details">
        <summary class="harness-summary"><span>Запросы в базу${debug.react_mode ? " (ReAct)" : ""} · Dense max: ${Number(
      debug.max_dense_score || 0
    ).toFixed(3)}${adaptiveNote}</span><span class="harness-chevron" aria-hidden="true">›</span></summary>
        <div class="harness-body retrieval-body">
          ${stepsHtml}
          <div>
            <div class="retrieval-label">Запрос в эмбеддинг-модель (${escapeHtml(debug.embedding_model_id || "—")}):</div>
            <div class="retrieval-query-box">${escapeHtml(debug.embedding_query || debug.raw_query || "")}</div>
          </div>
          <div>
            <div class="retrieval-label">Полнотекстовый запрос (FTS5 / BM25):</div>
            <div class="retrieval-query-box">${escapeHtml(debug.fts_query || "—")}</div>
          </div>
          ${
            cands
              ? `<table class="diag-table">
                  <thead><tr><th>Фрагмент</th><th>Dense</th><th>BM25</th><th>RRF</th></tr></thead>
                  <tbody>${cands}</tbody>
                </table>`
              : ""
          }
        </div>
      </details>
    `;
  }

  function renderAssistantMeta(uiMsg, payload) {
    if (payload.coverage && payload.coverage.total_enabled_count != null && uiMsg.coverageEl) {
      const wsInfo = formatWorkspaceLabel(state.workspace);
      uiMsg.coverageEl.textContent = `${wsInfo.text} · ${payload.coverage.indexed_count} из ${payload.coverage.total_enabled_count}`;
      uiMsg.coverageEl.title = wsInfo.title;
    }
    const cites = payload.citations || [];
    uiMsg.citationsEl.innerHTML = cites
      .map((c, i) => {
        const num = c.citation_number != null ? c.citation_number : i + 1;
        const loc = c.page_number != null ? `, стр. ${c.page_number}` : c.sheet_name ? `, ${c.sheet_name}` : "";
        return `<button type="button" class="citation-chip" data-chunk-id="${escapeHtml(
          c.chunk_id
        )}">[${num}] ${escapeHtml(c.file_name)}${escapeHtml(loc)}</button>`;
      })
      .join("");
    if (payload.retrieval_debug && uiMsg.retrievalEl) {
      uiMsg.retrievalEl.innerHTML = renderRetrievalDebugHtml(payload.retrieval_debug);
    }
    if (uiMsg.abstentionEl) {
      if (payload.abstention_reason) {
        uiMsg.abstentionEl.textContent = payload.abstention_reason;
        uiMsg.abstentionEl.classList.remove("hidden");
      } else {
        uiMsg.abstentionEl.textContent = "";
        uiMsg.abstentionEl.classList.add("hidden");
      }
    }
  }

  function createAssistantMessage(createdAt = null) {
    el.chatEmptyState.classList.add("hidden");
    const node = document.createElement("div");
    node.className = "msg msg-assistant";
    node.dataset.copyText = "";
    const timeStr = formatMessageTime(createdAt);
    node.innerHTML = `
      <div class="harness-rows">
        <div class="msg-retrieval"></div>
        <div class="msg-thinking"></div>
        <div class="msg-top-status">
          <span class="badge badge-info msg-status">Поиск по источникам...</span>
          <span class="muted-text msg-coverage"></span>
        </div>
      </div>
      <div class="msg-body"></div>
      <div class="citations-row"></div>
      <div class="msg-actions msg-actions-assistant">
        <button type="button" class="msg-action-btn btn-copy-msg" title="Скопировать ответ">Копировать</button>
        ${timeStr ? `<span class="msg-time">${escapeHtml(timeStr)}</span>` : ""}
        <span class="msg-abstention-note muted-text hidden"></span>
        <button type="button" class="msg-action-link btn-why-db">Что в базе?</button>
      </div>
    `;
    el.chatMessages.appendChild(node);
    scrollChatIfPinned();
    updateScrollBottomButton();
    return {
      node,
      rawText: "",
      reasoningText: "",
      citations: [],
      statusEl: node.querySelector(".msg-status"),
      coverageEl: node.querySelector(".msg-coverage"),
      bodyEl: node.querySelector(".msg-body"),
      citationsEl: node.querySelector(".citations-row"),
      retrievalEl: node.querySelector(".msg-retrieval"),
      thinkingEl: node.querySelector(".msg-thinking"),
      abstentionEl: node.querySelector(".msg-abstention-note"),
      footerEl: node.querySelector(".msg-actions-assistant"),
    };
  }

  const pdfState = {
    sourceId: null,
    totalPages: 0,
    currentPage: 1,
    targetPage: 1,
    mode: "pdf",
    observer: null,
    urlCache: new Map(),
    activeChunkId: null,
    hasVisualCrop: false,
    cropUrlCache: new Map(),
  };

  function setPreviewMode(mode) {
    pdfState.mode = mode === "text" ? "text" : "pdf";
    const showPdf = pdfState.mode === "pdf" && Boolean(pdfState.sourceId);
    if (el.btnPreviewPdf) el.btnPreviewPdf.classList.toggle("active", showPdf);
    if (el.btnPreviewText) el.btnPreviewText.classList.toggle("active", !showPdf);
    if (el.pdfToolbar) el.pdfToolbar.classList.toggle("hidden", !showPdf);
    if (el.pdfViewer) el.pdfViewer.classList.toggle("hidden", !showPdf);
    if (el.previewCropWrap) {
      el.previewCropWrap.classList.toggle("hidden", showPdf || !pdfState.hasVisualCrop);
    }
    if (el.previewText) el.previewText.classList.toggle("hidden", showPdf);
  }

  function updatePdfIndicator(pageNum) {
    pdfState.currentPage = pageNum;
    if (el.pdfPageIndicator) {
      el.pdfPageIndicator.textContent = `Стр. ${pageNum} / ${pdfState.totalPages}`;
    }
  }

  async function loadPdfPageImage(card, sourceId, pageNum) {
    if (card.dataset.loaded === "1" || card.dataset.loading === "1") return;
    card.dataset.loading = "1";
    const key = `${sourceId}:${pageNum}`;
    try {
      let objUrl = pdfState.urlCache.get(key);
      if (!objUrl) {
        const resp = await apiFetch(
          `/api/sources/${encodeURIComponent(sourceId)}/pdf-page/${pageNum}?dpi=144`
        );
        const blob = await resp.blob();
        objUrl = URL.createObjectURL(blob);
        pdfState.urlCache.set(key, objUrl);
      }
      const img = card.querySelector("img");
      if (img) img.src = objUrl;
      card.dataset.loaded = "1";
    } catch (_) {
      // ignore transient cancel
    } finally {
      card.dataset.loading = "0";
    }
  }

  function scrollToPdfPage(pageNum, preferHighlight = false) {
    if (!el.pdfViewer) return;
    const clamped = Math.max(1, Math.min(pdfState.totalPages || 1, pageNum));
    const card = el.pdfViewer.querySelector(`.pdf-page-card[data-page="${clamped}"]`);
    if (!card) return;
    updatePdfIndicator(clamped);
    loadPdfPageImage(card, pdfState.sourceId, clamped);
    const hl = preferHighlight ? card.querySelector(".pdf-highlight-box") : null;
    if (hl) {
      hl.scrollIntoView({ behavior: "smooth", block: "center" });
    } else {
      card.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  function renderFullPdfViewer(data) {
    if (!el.pdfViewer) return;
    const sourceId = data.source_id;
    const pages = data.pdf_pages || [];
    const targetPage = Math.max(1, Number(data.page_number || 1));
    const highlightsByPage = data.highlights_by_page || {};

    pdfState.targetPage = targetPage;
    pdfState.totalPages = pages.length || Number(data.pdf_total_pages || 1);

    const sameDoc = pdfState.sourceId === sourceId && el.pdfViewer.children.length === pages.length;
    pdfState.sourceId = sourceId;

    if (!sameDoc) {
      if (pdfState.observer) pdfState.observer.disconnect();
      el.pdfViewer.innerHTML = pages
        .map((p) => {
          const ratio = p.width && p.height ? `${p.width} / ${p.height}` : "595 / 842";
          return `
            <div class="pdf-page-card" data-page="${p.page}" style="aspect-ratio: ${ratio};">
              <img alt="Страница ${p.page}" />
              <div class="pdf-highlight-layer"></div>
              <span class="pdf-page-num-badge">${p.page}</span>
            </div>
          `;
        })
        .join("");

      pdfState.observer = new IntersectionObserver(
        (entries) => {
          for (const entry of entries) {
            if (!entry.isIntersecting) continue;
            const pg = Number(entry.target.dataset.page || 1);
            loadPdfPageImage(entry.target, sourceId, pg);
            if (entry.intersectionRatio >= 0.35) {
              updatePdfIndicator(pg);
            }
          }
        },
        { root: el.pdfViewer, rootMargin: "350px 0px", threshold: [0.01, 0.4] }
      );
      el.pdfViewer.querySelectorAll(".pdf-page-card").forEach((c) => pdfState.observer.observe(c));
    }

    el.pdfViewer.querySelectorAll(".pdf-page-card").forEach((card) => {
      const pg = String(card.dataset.page);
      const layer = card.querySelector(".pdf-highlight-layer");
      if (!layer) return;
      const rects = highlightsByPage[pg] || [];
      layer.innerHTML = rects
        .map(
          (r) =>
            `<div class="pdf-highlight-box" style="left:${r.x}%;top:${r.y}%;width:${r.w}%;height:${r.h}%;"></div>`
        )
        .join("");
    });

    if (el.previewModeSwitch) el.previewModeSwitch.classList.remove("hidden");
    setPreviewMode("pdf");
    window.requestAnimationFrame(() => scrollToPdfPage(targetPage, true));
  }

  async function loadChunkCropImage(chunkId, caption) {
    if (!el.previewCropWrap || !el.previewCropImg) return;
    const key = String(chunkId);
    if (el.previewCropCaption) {
      if (caption) {
        el.previewCropCaption.textContent = caption;
        el.previewCropCaption.classList.remove("hidden");
      } else {
        el.previewCropCaption.textContent = "";
        el.previewCropCaption.classList.add("hidden");
      }
    }
    try {
      let objUrl = pdfState.cropUrlCache.get(key);
      if (!objUrl) {
        const resp = await apiFetch(`/api/chunks/${encodeURIComponent(chunkId)}/crop`);
        const blob = await resp.blob();
        objUrl = URL.createObjectURL(blob);
        pdfState.cropUrlCache.set(key, objUrl);
      }
      if (String(pdfState.activeChunkId) !== key) return;
      el.previewCropImg.src = objUrl;
      pdfState.hasVisualCrop = true;
      setPreviewMode(pdfState.mode);
    } catch (_) {
      if (String(pdfState.activeChunkId) === key) {
        pdfState.hasVisualCrop = false;
        setPreviewMode(pdfState.mode);
      }
    }
  }

  async function openCitationPreview(chunkId) {
    const resp = await apiFetch(`/api/chunks/${encodeURIComponent(chunkId)}`);
    const data = await resp.json();
    pdfState.activeChunkId = chunkId;
    pdfState.hasVisualCrop = Boolean(data.has_visual_crop);
    el.previewFile.textContent = data.file_name || "Фрагмент";
    const locParts = [];
    if (data.page_number != null) locParts.push(`стр. ${data.page_number}`);
    if (data.sheet_name) locParts.push(`лист «${data.sheet_name}»`);
    if (data.extraction_method) locParts.push(data.extraction_method.toUpperCase());
    if (data.ocr_confidence != null) locParts.push(`OCR ${Math.round(data.ocr_confidence * 100)}%`);
    el.previewMeta.textContent = locParts.join(" · ");
    el.previewText.textContent = data.text || "";
    if (!data.has_visual_crop && el.previewCropImg) {
      el.previewCropImg.removeAttribute("src");
    }
    if (!data.has_visual_crop && el.previewCropCaption) {
      el.previewCropCaption.textContent = "";
      el.previewCropCaption.classList.add("hidden");
    }
    el.citationPreview.classList.remove("hidden");
    if (el.previewResizer) el.previewResizer.classList.remove("hidden");

    if (data.is_pdf && data.pdf_pages && data.pdf_pages.length > 0) {
      renderFullPdfViewer(data);
    } else {
      pdfState.sourceId = null;
      if (el.previewModeSwitch) el.previewModeSwitch.classList.add("hidden");
      setPreviewMode("text");
    }

    if (data.has_visual_crop) {
      loadChunkCropImage(chunkId, data.visual_caption || "");
    }
  }

  async function askQuestion(question) {
    userScrolledUpUntil = 0;
    state.chatAutoScroll = true;
    appendUserMessage(question);
    const uiMsg = createAssistantMessage();
    state.chatAbort = new AbortController();
    el.btnSend.classList.add("hidden");
    el.btnCancelChat.classList.remove("hidden");

    const STREAM_RENDER_INTERVAL_MS = 140;
    let renderTimerId = null;
    let lastRenderAt = 0;
    let pendingThinking = false;
    let pendingBody = false;
    let thinkingOpen = true;
    let streamErrored = false;

    const flushStreamRender = (force = false) => {
      if (!force && isPointerSelecting(uiMsg.node)) return false;
      if (renderTimerId !== null) {
        window.clearTimeout(renderTimerId);
        renderTimerId = null;
      }
      if (pendingThinking || (force && uiMsg.reasoningText)) {
        pendingThinking = false;
        renderThinkingBlock(uiMsg, uiMsg.reasoningText, thinkingOpen, uiMsg.citations);
      }
      if (pendingBody || (force && uiMsg.rawText)) {
        pendingBody = false;
        renderRichMarkdown(uiMsg.bodyEl, uiMsg.rawText, uiMsg.citations);
      }
      lastRenderAt = Date.now();
      scrollChatIfPinned();
      updateScrollBottomButton();
      return true;
    };

    const scheduleStreamRender = (part = null) => {
      if (part === "thinking") pendingThinking = true;
      else if (part === "body") pendingBody = true;
      if (!pendingThinking && !pendingBody) return;
      if (isPointerSelecting(uiMsg.node)) return;
      if (renderTimerId !== null) return;
      const elapsed = Date.now() - lastRenderAt;
      const delay =
        lastRenderAt === 0 || elapsed >= STREAM_RENDER_INTERVAL_MS
          ? 0
          : STREAM_RENDER_INTERVAL_MS - elapsed;
      renderTimerId = window.setTimeout(() => {
        renderTimerId = null;
        flushStreamRender(false);
      }, delay);
    };

    state.activeStreamFlush = () => scheduleStreamRender();

    try {
      const reactMode = Boolean(el.toggleReactMode && el.toggleReactMode.checked);
      const enableThinking = Boolean(el.toggleThinkingMode && el.toggleThinkingMode.checked);
      const askBody = {
        question,
        chat_id: state.activeChatId,
        react_mode: reactMode,
        enable_thinking: enableThinking,
        response_style: state.settings.response_style,
        temperature: state.settings.temperature,
        reasoning_budget: state.settings.reasoning_budget,
      };
      if (state.settings.max_tokens !== null && state.settings.max_tokens !== undefined) {
        askBody.max_tokens = state.settings.max_tokens;
      }
      await streamSSE(
        "/api/chat/ask",
        {
          method: "POST",
          body: JSON.stringify(askBody),
          signal: state.chatAbort.signal,
        },
        (event, payload) => {
          if (event === "chat_meta" && payload.chat_id) {
            state.activeChatId = payload.chat_id;
          } else if (event === "status") {
            applyStatusBadge(uiMsg.statusEl, payload.stage, payload.label);
            if (payload.retrieval_debug && uiMsg.retrievalEl) {
              uiMsg.retrievalEl.innerHTML = renderRetrievalDebugHtml(payload.retrieval_debug);
              scrollChatIfPinned();
              updateScrollBottomButton();
            }
          } else if (event === "thinking") {
            uiMsg.reasoningText += payload.delta || "";
            thinkingOpen = true;
            scheduleStreamRender("thinking");
          } else if (event === "token") {
            uiMsg.rawText += payload.delta || "";
            uiMsg.node.dataset.copyText = uiMsg.rawText;
            scheduleStreamRender("body");
          } else if (event === "citations") {
            if (payload.chat_id) {
              state.activeChatId = payload.chat_id;
            }
            uiMsg.citations = payload.citations || [];
            if (payload.reasoning_text) {
              uiMsg.reasoningText = payload.reasoning_text;
            }
            if (payload.answer_text != null && payload.replace_text) {
              uiMsg.rawText = payload.answer_text;
            }
            uiMsg.node.dataset.copyText = uiMsg.rawText;
            thinkingOpen = false;
            pendingThinking = Boolean(uiMsg.reasoningText);
            pendingBody = true;
            flushStreamRender(true);
            renderAssistantMeta(uiMsg, payload);
            scrollChatIfPinned();
            updateScrollBottomButton();
          } else if (event === "error") {
            streamErrored = true;
            if (renderTimerId !== null) {
              window.clearTimeout(renderTimerId);
              renderTimerId = null;
            }
            pendingThinking = false;
            pendingBody = false;
            applyStatusBadge(uiMsg.statusEl, "error", "Ошибка");
            uiMsg.bodyEl.textContent = payload.message || "Сбой генерации";
            uiMsg.node.dataset.copyText = uiMsg.bodyEl.textContent;
            scrollChatIfPinned();
            updateScrollBottomButton();
          }
        }
      );
      refreshChats().catch(() => {});
    } catch (err) {
      if (err.name !== "AbortError") {
        streamErrored = true;
        applyStatusBadge(uiMsg.statusEl, "error", "Ошибка");
        uiMsg.bodyEl.textContent = err.message;
      }
    } finally {
      if (renderTimerId !== null) {
        window.clearTimeout(renderTimerId);
        renderTimerId = null;
      }
      if (!streamErrored && (pendingThinking || pendingBody)) {
        flushStreamRender(true);
      }
      state.activeStreamFlush = null;
      state.chatAbort = null;
      el.btnSend.classList.remove("hidden");
      el.btnCancelChat.classList.add("hidden");
      renderCoverageAndControls();
    }
  }

  async function openDbInspector() {
    el.dbDrawerBackdrop.classList.remove("hidden");
    el.dbDrawerBody.innerHTML = '<div class="empty-state-sm">Загрузка диагностики...</div>';
    try {
      const resp = await apiFetch("/api/db/summary");
      const data = await resp.json();
      const rows = (data.sources || [])
        .map(
          (s) => `
          <tr>
            <td>${escapeHtml(s.file_name)}</td>
            <td>${escapeHtml(s.status)}</td>
            <td>${s.enabled ? "Да" : "Нет"}</td>
            <td>${s.chunk_count ?? 0}</td>
          </tr>`
        )
        .join("");

      let traceHtml = '<p class="muted-text">Запросов пока не было.</p>';
      if (data.latest_trace) {
        const t = data.latest_trace;
        const cands = (t.candidates || [])
          .map(
            (c) => `
            <tr>
              <td>${escapeHtml(c.file_name)}</td>
              <td>${Number(c.dense_score || 0).toFixed(3)}</td>
              <td>${Number(c.bm25_score || 0).toFixed(3)}</td>
              <td>${Number(c.rrf_score || 0).toFixed(3)}</td>
            </tr>`
          )
          .join("");
        traceHtml = `
          <p class="muted-text">
            Trace: <code>${escapeHtml(t.trace_id)}</code> · Вердикт: <b>${escapeHtml(
          t.verification_verdict || t.gate_decision || "—"
        )}</b> · Max Dense: <b>${Number(t.max_dense_score || 0).toFixed(3)}</b> · Порог: <b>${Number(
          t.abstention_threshold || 0
        ).toFixed(3)}</b>
          </p>
          <table class="diag-table">
            <thead><tr><th>Файл</th><th>Dense</th><th>BM25</th><th>RRF</th></tr></thead>
            <tbody>${cands}</tbody>
          </table>
        `;
      }

      el.dbDrawerBody.innerHTML = `
        <section class="card-section">
          <h3>Индекс рабочего пространства</h3>
          <p class="muted-text">
            Всего источников: <b>${data.total_sources}</b> · Активных готовых: <b>${
        data.indexed_enabled_sources
      }</b> · Фрагментов: <b>${data.total_chunks}</b> · Эмбеддер: <code>${escapeHtml(
        data.embedding_model_id || "—"
      )}</code>
          </p>
          <table class="diag-table">
            <thead><tr><th>Файл</th><th>Статус</th><th>В поиске</th><th>Фрагментов</th></tr></thead>
            <tbody>${rows || '<tr><td colspan="4">Пусто</td></tr>'}</tbody>
          </table>
        </section>
        <section class="card-section">
          <h3>Последний поиск (Что найдено / почему отказ)</h3>
          ${traceHtml}
        </section>
      `;
    } catch (err) {
      el.dbDrawerBody.innerHTML = `<div class="empty-state-sm">Ошибка: ${escapeHtml(err.message)}</div>`;
    }
  }

  async function openModelsManager() {
    el.modelsDrawerBackdrop.classList.remove("hidden");
    const resp = await apiFetch("/api/models");
    const data = await resp.json();
    const hw = data.hardware || {};
    el.hwGrid.innerHTML = `
      <div>ОЗУ всего: <b>${hw.total_ram_mb || 0} МБ</b></div>
      <div>ОЗУ доступно: <b>${hw.available_ram_mb || 0} МБ</b></div>
      <div>Бюджет модели: <b>${hw.effective_ram_budget_mb || 0} МБ</b></div>
      <div>P-ядер CPU: <b>${hw.physical_cores || 0}</b></div>
      <div>AVX2 (llama-server): <b>${hw.avx2_llama ? "Да" : "Нет"}</b></div>
      <div>AVX2 (onnxruntime): <b>${hw.avx2_onnx ? "Да" : "Нет"}</b></div>
    `;

    el.presetsList.innerHTML = (data.models || [])
      .map((m) => {
        const compatBadge = m.compatible
          ? '<span class="badge badge-ok">Совместима</span>'
          : `<span class="badge badge-err">${escapeHtml(m.compatibility_reason || "Нехватка ОЗУ/AVX2")}</span>`;
        const activeLabel = m.is_active ? '<span class="badge badge-info">Активна</span>' : "";
        const visionBadge = m.supports_vision
          ? '<span class="badge badge-vision">Vision</span>'
          : "";
        const mmprojBtn =
          m.mmproj_filename && !m.mmproj_downloaded && m.is_downloaded
            ? `<button type="button" class="btn btn-secondary btn-sm btn-download-mmproj" data-id="${escapeHtml(
                m.model_id
              )}" title="Скачать модуль зрения (mmproj)">+ Vision</button>`
            : "";
        const actionBtn = m.is_downloaded
          ? `<button type="button" class="btn btn-secondary btn-sm btn-select-model" data-id="${escapeHtml(
              m.model_id
            )}" data-role="${escapeHtml(m.role)}" ${m.is_active ? "disabled" : ""}>Выбрать</button>`
          : `<button type="button" class="btn btn-primary btn-sm btn-download-preset" data-id="${escapeHtml(
              m.model_id
            )}" data-repo="${escapeHtml(m.repo_id || "")}" data-quant="${escapeHtml(
              m.quantization || ""
            )}" data-role="${escapeHtml(m.role)}">Скачать</button>`;
        return `
          <div class="preset-card">
            <div>
              <div><b>${escapeHtml(m.display_name)}</b> <span class="badge">${escapeHtml(m.role)}</span> ${visionBadge} ${activeLabel}</div>
              <div class="muted-text">~${m.estimated_ram_mb} МБ ОЗУ · ${compatBadge}</div>
            </div>
            <div style="display:flex;gap:6px;align-items:center;">${mmprojBtn}${actionBtn}</div>
          </div>
        `;
      })
      .join("");
  }

  async function inspectHF() {
    const url = el.hfUrlInput.value.trim();
    if (!url) return;
    el.btnHfInspect.disabled = true;
    try {
      const resp = await apiFetch("/api/models/inspect-hf", {
        method: "POST",
        body: JSON.stringify({
          url_or_repo: url,
          role: el.hfRoleSelect.value,
          hf_token: el.hfTokenInput.value.trim() || null,
        }),
      });
      const data = await resp.json();
      const quants = data.quantizations || [];
      el.hfQuantSelect.innerHTML = quants
        .map(
          (q) =>
            `<option value="${escapeHtml(q.filename)}" data-quant="${escapeHtml(q.name)}">${escapeHtml(
              q.name
            )} (${q.size_gb} ГБ${q.is_split ? `, ${q.shard_count} шард.` : ""})</option>`
        )
        .join("");
      el.hfCompatInfo.textContent = data.compatibility_summary || "";
      el.hfQuantsBox.classList.remove("hidden");
    } catch (err) {
      el.hfCompatInfo.textContent = `Ошибка проверки: ${err.message}`;
      el.hfQuantsBox.classList.remove("hidden");
    } finally {
      el.btnHfInspect.disabled = false;
    }
  }

  async function downloadModel(urlOrRepo, filenameOrQuant, role, quantName = "") {
    if (state.downloadAbort) return;
    state.downloadAbort = new AbortController();
    el.hfDownloadProgress.classList.remove("hidden");
    el.hfDlLabel.textContent = `Загрузка ${quantName || filenameOrQuant || urlOrRepo}...`;
    el.hfDlStats.textContent = "0%";
    el.hfDlFill.style.width = "0%";

    const isFilename = Boolean(filenameOrQuant && filenameOrQuant.toLowerCase().endsWith(".gguf"));
    try {
      await streamSSE(
        "/api/models/download",
        {
          method: "POST",
          body: JSON.stringify({
            url_or_repo: urlOrRepo,
            filename: isFilename ? filenameOrQuant : null,
            quantization: isFilename ? quantName || null : filenameOrQuant || null,
            role,
            hf_token: el.hfTokenInput.value.trim() || null,
          }),
          signal: state.downloadAbort.signal,
        },
        (event, payload) => {
          if (event === "progress") {
            const pct = Math.round(payload.percent || 0);
            el.hfDlFill.style.width = `${pct}%`;
            el.hfDlStats.textContent = `${pct}% · ${Number(payload.speed_mb_s || 0).toFixed(1)} МБ/с`;
            if (payload.shard_total > 1) {
              el.hfDlLabel.textContent = `Шард ${payload.shard_index}/${payload.shard_total}`;
            }
          } else if (event === "error") {
            el.hfDlLabel.textContent = `Ошибка: ${payload.message}`;
          } else if (event === "done") {
            el.hfDlLabel.textContent = "Загрузка завершена";
          }
        }
      );
      await refreshState();
      await openModelsManager();
    } catch (err) {
      if (err.name !== "AbortError") {
        el.hfDlLabel.textContent = `Ошибка: ${err.message}`;
      }
    } finally {
      state.downloadAbort = null;
    }
  }

  async function downloadMmproj(modelId) {
    if (state.downloadAbort) return;
    state.downloadAbort = new AbortController();
    el.hfDownloadProgress.classList.remove("hidden");
    el.hfDlLabel.textContent = `Загрузка Vision (mmproj) для ${modelId}...`;
    el.hfDlStats.textContent = "0%";
    el.hfDlFill.style.width = "0%";
    try {
      await streamSSE(
        "/api/models/download-mmproj",
        {
          method: "POST",
          body: JSON.stringify({
            model_id: modelId,
            hf_token: el.hfTokenInput.value.trim() || null,
          }),
          signal: state.downloadAbort.signal,
        },
        (event, payload) => {
          if (event === "progress") {
            const pct = Math.round(payload.percent || 0);
            el.hfDlFill.style.width = `${pct}%`;
            el.hfDlStats.textContent = `${pct}% · ${Number(payload.speed_mb_s || 0).toFixed(1)} МБ/с`;
          } else if (event === "error") {
            el.hfDlLabel.textContent = `Ошибка: ${payload.message}`;
          } else if (event === "done") {
            el.hfDlLabel.textContent = "Vision (mmproj) загружен";
          }
        }
      );
      await refreshState();
      await openModelsManager();
    } catch (err) {
      if (err.name !== "AbortError") {
        el.hfDlLabel.textContent = `Ошибка: ${err.message}`;
      }
    } finally {
      state.downloadAbort = null;
    }
  }

  function hydrateRuntimeSettings(raw) {
    if (!raw || typeof raw !== "object") return;
    state.settings = {
      n_ctx: Number(raw.n_ctx || 4096),
      max_tokens: raw.max_tokens === null || raw.max_tokens === undefined ? null : Number(raw.max_tokens),
      reasoning_budget: Number(raw.reasoning_budget != null ? raw.reasoning_budget : 512),
      temperature: Number(raw.temperature != null ? raw.temperature : 0.05),
      response_style: raw.response_style || "coherent",
    };
    if (raw.limits && raw.limits.ram_gb != null) {
      state.ramGb = Number(raw.limits.ram_gb);
    }
  }

  function setSettingsStatus(text, kind = "") {
    if (!el.settingsStatusMsg) return;
    el.settingsStatusMsg.textContent = text || "";
    el.settingsStatusMsg.className = "settings-status-msg";
    if (kind === "success") el.settingsStatusMsg.classList.add("is-success");
    else if (kind === "error") el.settingsStatusMsg.classList.add("is-error");
  }

  function setPillGroupValue(groupEl, targetVal, numeric = false) {
    if (!groupEl) return;
    groupEl.querySelectorAll(".settings-pill").forEach((btn) => {
      const rawVal = btn.dataset.value || "";
      let matched = false;
      if (targetVal === null || targetVal === undefined || targetVal === "") {
        matched = rawVal === "";
      } else if (numeric && rawVal !== "") {
        matched = Math.abs(Number(rawVal) - Number(targetVal)) < 1e-6;
      } else {
        matched = rawVal === String(targetVal);
      }
      btn.classList.toggle("active", matched);
    });
  }

  function updateRamWarningVisibility(nCtx) {
    if (!el.settingRamWarning) return;
    const isLowRam = state.lowRamWarning || (state.ramGb > 0 && state.ramGb <= 18);
    const show = Number(nCtx) >= 6144 && isLowRam;
    if (state.ramWarningText) {
      el.settingRamWarning.textContent = state.ramWarningText;
    }
    el.settingRamWarning.classList.toggle("hidden", !show);
  }

  function populateSettingsModal(settingsObj) {
    state.draftSettings = Object.assign({}, settingsObj);
    setPillGroupValue(el.settingNCtx, state.draftSettings.n_ctx, true);
    setPillGroupValue(el.settingMaxTokens, state.draftSettings.max_tokens, true);
    setPillGroupValue(el.settingReasoningBudget, state.draftSettings.reasoning_budget, true);
    setPillGroupValue(el.settingTemperature, state.draftSettings.temperature, true);
    setPillGroupValue(el.settingResponseStyle, state.draftSettings.response_style, false);
    updateRamWarningVisibility(state.draftSettings.n_ctx);
  }

  function setSettingsControlsDisabled(disabled) {
    state.settingsSaving = Boolean(disabled);
    if (el.btnSaveSettings) el.btnSaveSettings.disabled = Boolean(disabled);
    if (el.btnResetSettings) el.btnResetSettings.disabled = Boolean(disabled);
    if (el.btnCloseSettings) el.btnCloseSettings.disabled = Boolean(disabled);
    document.querySelectorAll("#settings-modal-backdrop .settings-pill").forEach((btn) => {
      btn.disabled = Boolean(disabled);
    });
  }

  async function openSettingsModal() {
    if (!el.settingsModalBackdrop) return;
    setSettingsStatus("");
    populateSettingsModal(state.settings);
    el.settingsModalBackdrop.classList.remove("hidden");
    try {
      const resp = await apiFetch("/api/settings");
      const data = await resp.json();
      if (data.hw_ram_mb != null) state.hwRamMb = Number(data.hw_ram_mb);
      if (data.low_ram_warning != null) state.lowRamWarning = Boolean(data.low_ram_warning);
      if (data.ram_warning_text) state.ramWarningText = data.ram_warning_text;
      if (data.settings) {
        hydrateRuntimeSettings(data.settings);
      }
      populateSettingsModal(state.settings);
    } catch (err) {
      setSettingsStatus(`Не удалось обновить параметры: ${err.message}`, "error");
    }
  }

  function closeSettingsModal() {
    if (state.settingsSaving || !el.settingsModalBackdrop) return;
    el.settingsModalBackdrop.classList.add("hidden");
  }

  async function saveSettings() {
    if (state.settingsSaving) return;
    const draft = state.draftSettings || state.settings;
    const nCtxChanged = Number(draft.n_ctx) !== Number(state.settings.n_ctx);
    setSettingsControlsDisabled(true);
    setSettingsStatus(nCtxChanged ? "Перезапуск LLM-сервера..." : "Сохранение настроек...");
    try {
      const resp = await apiFetch("/api/settings", {
        method: "POST",
        body: JSON.stringify({
          n_ctx: Number(draft.n_ctx),
          max_tokens: draft.max_tokens === null ? null : Number(draft.max_tokens),
          max_tokens_auto: draft.max_tokens === null,
          reasoning_budget: Number(draft.reasoning_budget),
          temperature: Number(draft.temperature),
          response_style: draft.response_style,
        }),
      });
      const data = await resp.json();
      if (data.settings) {
        hydrateRuntimeSettings(data.settings);
        populateSettingsModal(state.settings);
      }
      const msg =
        data.message ||
        (data.restarted_llm
          ? "Настройки сохранены. LLM-сервер перезапущен."
          : "Настройки сохранены.");
      setSettingsStatus(msg, "success");
    } catch (err) {
      setSettingsStatus(err.message || "Ошибка сохранения настроек.", "error");
    } finally {
      setSettingsControlsDisabled(false);
    }
  }

  function resetSettingsDraft() {
    if (state.settingsSaving) return;
    populateSettingsModal({
      n_ctx: 4096,
      max_tokens: null,
      reasoning_budget: 512,
      temperature: 0.05,
      response_style: "coherent",
    });
    setSettingsStatus("Сброшено к значениям по умолчанию. Нажмите «Сохранить».");
  }

  function bindPillGroup(groupEl, onSelect) {
    if (!groupEl) return;
    groupEl.addEventListener("click", (e) => {
      const btn = e.target.closest(".settings-pill");
      if (!btn || btn.disabled) return;
      const val = btn.dataset.value ?? "";
      onSelect(val);
    });
  }

  // Event Listeners
  el.btnModeGlobal.addEventListener("click", () => selectWorkspace("GLOBAL"));
  el.btnModeCustom.addEventListener("click", switchToCustomFoldersTab);
  el.btnPickFolder.addEventListener("click", pickFolderAndSelect);
  el.btnIndex.addEventListener("click", startIndexing);
  el.btnCancelIndex.addEventListener("click", cancelIndexing);
  if (el.btnClearIndex) {
    el.btnClearIndex.addEventListener("click", () => {
      clearWorkspaceIndex().catch((err) => alert(`Ошибка: ${err.message}`));
    });
  }

  if (el.btnAddFiles && el.fileUploadInput) {
    el.btnAddFiles.addEventListener("click", (e) => {
      e.stopPropagation();
      el.fileUploadInput.click();
    });
    el.fileUploadInput.addEventListener("change", async () => {
      const files = el.fileUploadInput.files;
      if (files && files.length > 0) {
        await uploadFilesList(files);
      }
      el.fileUploadInput.value = "";
    });
  }

  if (el.dropzone) {
    el.dropzone.addEventListener("click", () => {
      if (el.fileUploadInput) el.fileUploadInput.click();
    });
  }

  if (el.sourcesPanel) {
    const onDragOver = (e) => {
      e.preventDefault();
      e.stopPropagation();
      el.sourcesPanel.classList.add("drag-over");
      if (el.dropzone) el.dropzone.classList.add("drag-over");
    };
    const onDragLeave = (e) => {
      e.preventDefault();
      e.stopPropagation();
      if (!el.sourcesPanel.contains(e.relatedTarget)) {
        el.sourcesPanel.classList.remove("drag-over");
        if (el.dropzone) el.dropzone.classList.remove("drag-over");
      }
    };
    el.sourcesPanel.addEventListener("dragenter", onDragOver);
    el.sourcesPanel.addEventListener("dragover", onDragOver);
    el.sourcesPanel.addEventListener("dragleave", onDragLeave);
    el.sourcesPanel.addEventListener("drop", async (e) => {
      e.preventDefault();
      e.stopPropagation();
      el.sourcesPanel.classList.remove("drag-over");
      if (el.dropzone) el.dropzone.classList.remove("drag-over");
      const files = e.dataTransfer && e.dataTransfer.files;
      if (files && files.length > 0) {
        await uploadFilesList(files);
      }
    });
  }

  if (el.foldersList) {
    el.foldersList.addEventListener("click", async (e) => {
      const delBtn = e.target.closest(".btn-delete-folder");
      if (delBtn) {
        e.stopPropagation();
        await deleteWorkspace(delBtn.dataset.wsId).catch((err) => alert(`Ошибка: ${err.message}`));
        return;
      }
      const chip = e.target.closest(".folder-chip");
      if (chip) {
        await selectWorkspace("WORKSPACE_ID", null, chip.dataset.wsId);
      }
    });
  }

  el.sourcesList.addEventListener("click", async (e) => {
    const delBtn = e.target.closest(".btn-delete-source");
    if (delBtn) {
      e.stopPropagation();
      await deleteSource(delBtn.dataset.id).catch((err) => alert(`Ошибка: ${err.message}`));
    }
  });

  el.sourcesList.addEventListener("change", async (e) => {
    const toggle = e.target.closest(".source-toggle");
    if (!toggle) return;
    const sourceId = toggle.dataset.id;
    const desired = Boolean(toggle.checked);
    const idx = state.sources.findIndex((s) => s.source_id === sourceId);
    if (idx >= 0) {
      state.sources[idx].enabled = desired;
    }
    try {
      const resp = await apiFetch(`/api/sources/${encodeURIComponent(sourceId)}/toggle`, {
        method: "POST",
        body: JSON.stringify({ enabled: desired }),
      });
      const data = await resp.json();
      if (idx >= 0 && data.source) {
        state.sources[idx].enabled = Boolean(data.source.enabled);
      }
      if (data.coverage) {
        state.coverage = data.coverage;
        renderCoverageAndControls();
      }
    } catch (err) {
      toggle.checked = !desired;
      if (idx >= 0) {
        state.sources[idx].enabled = !desired;
      }
      console.error("Toggle source failed:", err);
    }
  });

  if (el.btnComposerAdd && el.fileUploadInput) {
    el.btnComposerAdd.addEventListener("click", () => {
      const isGlobal = !state.workspace || state.workspace.mode === "GLOBAL";
      if (!isGlobal) return;
      el.fileUploadInput.click();
    });
  }

  el.chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const q = el.chatInput.value.trim();
    if (!q || state.chatAbort) return;
    el.chatInput.value = "";
    el.chatInput.style.height = "";
    askQuestion(q);
  });

  el.chatInput.addEventListener("input", autoResizeChatInput);

  el.chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      el.chatForm.requestSubmit();
    }
  });

  el.btnCancelChat.addEventListener("click", async () => {
    if (state.chatAbort) {
      await apiFetch("/api/chat/cancel", { method: "POST" }).catch(() => {});
      state.chatAbort.abort();
    }
  });

  el.chatMessages.addEventListener(
    "wheel",
    (e) => {
      if (e.deltaY < 0) {
        state.chatAutoScroll = false;
        programmaticScroll = false;
        smoothScrollingToBottom = false;
        userScrolledUpUntil = Date.now() + 500;
      } else if (e.deltaY > 0) {
        userScrolledUpUntil = 0;
      }
    },
    { passive: true }
  );

  el.chatMessages.addEventListener(
    "touchmove",
    () => {
      programmaticScroll = false;
      smoothScrollingToBottom = false;
      if (el.chatMessages.scrollTop < lastChatScrollTop - 1) {
        state.chatAutoScroll = false;
        userScrolledUpUntil = Date.now() + 400;
      } else if (Date.now() >= userScrolledUpUntil && isChatNearBottom(20)) {
        state.chatAutoScroll = true;
      }
    },
    { passive: true }
  );

  el.chatMessages.addEventListener(
    "scroll",
    () => {
      const curTop = el.chatMessages.scrollTop;
      const scrolledUp = curTop < lastChatScrollTop - 1;
      lastChatScrollTop = curTop;

      if (smoothScrollingToBottom) {
        if (isChatNearBottom(12)) {
          smoothScrollingToBottom = false;
          window.clearTimeout(smoothScrollTimer);
        }
        updateScrollBottomButton();
        return;
      }
      if (programmaticScroll) {
        programmaticScroll = false;
        updateScrollBottomButton();
        return;
      }
      if (scrolledUp) {
        state.chatAutoScroll = false;
        userScrolledUpUntil = Date.now() + 300;
      } else if (Date.now() >= userScrolledUpUntil && isChatNearBottom(20)) {
        state.chatAutoScroll = true;
      } else if (!isChatNearBottom(60)) {
        state.chatAutoScroll = false;
      }
      updateScrollBottomButton();
    },
    { passive: true }
  );

  el.chatMessages.addEventListener(
    "pointerdown",
    (e) => {
      if (e.pointerType === "mouse" && e.button !== 0) return;
      const chip = e.target.closest(".citation-chip, .inline-cite");
      if (chip) {
        e.preventDefault();
        handledCiteChunkId = chip.dataset.chunkId || "";
        handledCiteAt = Date.now();
        openCitationPreview(chip.dataset.chunkId);
        return;
      }
      smoothScrollingToBottom = false;
      state.isPointerDownInChat = true;
    },
    true
  );

  const releaseChatPointer = () => {
    if (state.isPointerDownInChat) {
      state.isPointerDownInChat = false;
      if (typeof state.activeStreamFlush === "function") {
        state.activeStreamFlush();
      }
    }
  };

  window.addEventListener("mouseup", releaseChatPointer);
  window.addEventListener("pointerup", (e) => {
    if (e.pointerType !== "mouse") {
      releaseChatPointer();
    }
  });
  window.addEventListener("pointercancel", releaseChatPointer);
  window.addEventListener("blur", releaseChatPointer);
  document.addEventListener("selectionchange", () => {
    if (!state.isPointerDownInChat && typeof state.activeStreamFlush === "function") {
      state.activeStreamFlush();
    }
  });

  if (el.btnScrollBottom) {
    el.btnScrollBottom.addEventListener("click", () => {
      userScrolledUpUntil = 0;
      state.chatAutoScroll = true;
      smoothScrollingToBottom = true;
      window.clearTimeout(smoothScrollTimer);
      smoothScrollTimer = window.setTimeout(() => {
        smoothScrollingToBottom = false;
      }, 700);
      el.chatMessages.scrollTo({ top: el.chatMessages.scrollHeight, behavior: "smooth" });
    });
  }

  el.chatMessages.addEventListener("click", async (e) => {
    const copyBtn = e.target.closest(".btn-copy-msg");
    if (copyBtn) {
      const host = copyBtn.closest(".msg-user-wrap, .msg-assistant");
      const textToCopy =
        (host && host.dataset.copyText) ||
        (host && host.querySelector(".msg-body, .msg-user")?.innerText) ||
        "";
      if (!textToCopy) return;
      const ok = await copyTextToClipboard(textToCopy);
      if (ok) {
        const origText = copyBtn.dataset.origLabel || copyBtn.textContent;
        copyBtn.dataset.origLabel = origText;
        copyBtn.textContent = "Скопировано";
        copyBtn.classList.add("copied");
        window.clearTimeout(Number(copyBtn.dataset.copyTimer || 0));
        copyBtn.dataset.copyTimer = String(
          window.setTimeout(() => {
            copyBtn.textContent = origText;
            copyBtn.classList.remove("copied");
          }, 1500)
        );
      }
      return;
    }
    const chip = e.target.closest(".citation-chip, .inline-cite");
    if (chip) {
      const chunkId = chip.dataset.chunkId || "";
      if (handledCiteChunkId === chunkId && Date.now() - handledCiteAt < 500) {
        handledCiteChunkId = "";
        return;
      }
      openCitationPreview(chunkId);
      return;
    }
    if (e.target.closest(".btn-why-db")) {
      openDbInspector();
    }
  });

  el.btnClosePreview.addEventListener("click", () => {
    el.citationPreview.classList.add("hidden");
    if (el.previewResizer) el.previewResizer.classList.add("hidden");
  });

  if (el.btnPreviewPdf) {
    el.btnPreviewPdf.addEventListener("click", () => setPreviewMode("pdf"));
  }
  if (el.btnPreviewText) {
    el.btnPreviewText.addEventListener("click", () => setPreviewMode("text"));
  }
  if (el.btnPdfPrev) {
    el.btnPdfPrev.addEventListener("click", () => scrollToPdfPage(pdfState.currentPage - 1, false));
  }
  if (el.btnPdfNext) {
    el.btnPdfNext.addEventListener("click", () => scrollToPdfPage(pdfState.currentPage + 1, false));
  }
  if (el.btnPdfJumpCite) {
    el.btnPdfJumpCite.addEventListener("click", () => scrollToPdfPage(pdfState.targetPage, true));
  }

  if (el.btnSidebarDb) {
    el.btnSidebarDb.addEventListener("click", () => switchSidebarTab("db"));
  }
  if (el.btnSidebarChats) {
    el.btnSidebarChats.addEventListener("click", () => switchSidebarTab("chats"));
  }
  if (el.btnNewChat) {
    el.btnNewChat.addEventListener("click", () => startNewChat());
  }
  if (el.chatsList) {
    el.chatsList.addEventListener("click", async (e) => {
      const delBtn = e.target.closest(".btn-delete-chat");
      if (delBtn) {
        e.stopPropagation();
        await deleteChatSession(delBtn.dataset.chatId).catch((err) => alert(`Ошибка: ${err.message}`));
        return;
      }
      const item = e.target.closest(".chat-item");
      if (item) {
        await loadChatSession(item.dataset.chatId).catch((err) => alert(`Ошибка: ${err.message}`));
      }
    });
  }

  function initPanelResizer(handleEl, targetEl, side, storageKey, minW, maxW) {
    if (!handleEl || !targetEl) return;
    try {
      const saved = Number(window.localStorage.getItem(storageKey));
      if (saved >= minW && saved <= maxW) {
        targetEl.style.width = `${saved}px`;
      }
    } catch (_) {
      // ignore storage errors
    }
    handleEl.addEventListener("mousedown", (e) => {
      e.preventDefault();
      const startX = e.clientX;
      const startW = targetEl.getBoundingClientRect().width;
      handleEl.classList.add("dragging");
      document.body.style.cursor = "col-resize";

      const onMove = (ev) => {
        const dx = ev.clientX - startX;
        const rawW = side === "left" ? startW + dx : startW - dx;
        const clamped = Math.max(minW, Math.min(maxW, Math.round(rawW)));
        targetEl.style.width = `${clamped}px`;
      };
      const onUp = () => {
        handleEl.classList.remove("dragging");
        document.body.style.cursor = "";
        window.removeEventListener("mousemove", onMove);
        window.removeEventListener("mouseup", onUp);
        try {
          window.localStorage.setItem(storageKey, String(Math.round(targetEl.getBoundingClientRect().width)));
        } catch (_) {
          // ignore
        }
      };
      window.addEventListener("mousemove", onMove);
      window.addEventListener("mouseup", onUp);
    });
  }

  initPanelResizer(el.leftResizer, el.sourcesPanel, "left", "aisearch.leftWidth", 240, 560);
  initPanelResizer(el.previewResizer, el.citationPreview, "right", "aisearch.previewWidth", 260, 1100);

  el.btnOpenDb.addEventListener("click", openDbInspector);
  el.btnOpenModels.addEventListener("click", openModelsManager);
  if (el.btnOpenSettings) {
    el.btnOpenSettings.addEventListener("click", openSettingsModal);
  }
  if (el.btnCloseSettings) {
    el.btnCloseSettings.addEventListener("click", closeSettingsModal);
  }
  if (el.settingsModalBackdrop) {
    el.settingsModalBackdrop.addEventListener("click", (e) => {
      if (e.target === el.settingsModalBackdrop) {
        closeSettingsModal();
      }
    });
  }
  document.addEventListener("keydown", (e) => {
    if (
      e.key === "Escape" &&
      el.settingsModalBackdrop &&
      !el.settingsModalBackdrop.classList.contains("hidden")
    ) {
      closeSettingsModal();
    }
  });
  if (el.btnSaveSettings) {
    el.btnSaveSettings.addEventListener("click", saveSettings);
  }
  if (el.btnResetSettings) {
    el.btnResetSettings.addEventListener("click", resetSettingsDraft);
  }
  bindPillGroup(el.settingNCtx, (val) => {
    if (!state.draftSettings) state.draftSettings = Object.assign({}, state.settings);
    state.draftSettings.n_ctx = Number(val);
    setPillGroupValue(el.settingNCtx, state.draftSettings.n_ctx, true);
    updateRamWarningVisibility(state.draftSettings.n_ctx);
  });
  bindPillGroup(el.settingMaxTokens, (val) => {
    if (!state.draftSettings) state.draftSettings = Object.assign({}, state.settings);
    state.draftSettings.max_tokens = val === "" ? null : Number(val);
    setPillGroupValue(el.settingMaxTokens, state.draftSettings.max_tokens, true);
  });
  bindPillGroup(el.settingReasoningBudget, (val) => {
    if (!state.draftSettings) state.draftSettings = Object.assign({}, state.settings);
    state.draftSettings.reasoning_budget = Number(val);
    setPillGroupValue(el.settingReasoningBudget, state.draftSettings.reasoning_budget, true);
  });
  bindPillGroup(el.settingTemperature, (val) => {
    if (!state.draftSettings) state.draftSettings = Object.assign({}, state.settings);
    state.draftSettings.temperature = Number(val);
    setPillGroupValue(el.settingTemperature, state.draftSettings.temperature, true);
  });
  bindPillGroup(el.settingResponseStyle, (val) => {
    if (!state.draftSettings) state.draftSettings = Object.assign({}, state.settings);
    state.draftSettings.response_style = val || "coherent";
    setPillGroupValue(el.settingResponseStyle, state.draftSettings.response_style, false);
  });

  document.querySelectorAll("[data-close-drawer]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById(btn.dataset.closeDrawer).classList.add("hidden");
    });
  });

  el.presetsList.addEventListener("click", async (e) => {
    const sel = e.target.closest(".btn-select-model");
    if (sel) {
      const resp = await apiFetch("/api/models/select", {
        method: "POST",
        body: JSON.stringify({ model_id: sel.dataset.id, role: sel.dataset.role }),
      });
      const res = await resp.json();
      if (res.warning) {
        alert(res.warning);
      }
      await refreshState();
      await openModelsManager();
      return;
    }
    const dl = e.target.closest(".btn-download-preset");
    if (dl) {
      await downloadModel(dl.dataset.id, "", dl.dataset.role, dl.dataset.quant || "");
      return;
    }
    const dlMmproj = e.target.closest(".btn-download-mmproj");
    if (dlMmproj) {
      await downloadMmproj(dlMmproj.dataset.id);
    }
  });

  el.btnHfInspect.addEventListener("click", inspectHF);
  el.btnHfDownload.addEventListener("click", () => {
    const selectedOpt = el.hfQuantSelect.selectedOptions[0];
    const quantName = selectedOpt ? selectedOpt.dataset.quant || "" : "";
    downloadModel(el.hfUrlInput.value.trim(), el.hfQuantSelect.value, el.hfRoleSelect.value, quantName);
  });
  el.btnHfCancel.addEventListener("click", async () => {
    if (state.downloadAbort) {
      await apiFetch("/api/models/download/cancel", { method: "POST" }).catch(() => {});
      state.downloadAbort.abort();
    }
  });

  el.btnDbPrune.addEventListener("click", async () => {
    const resp = await apiFetch("/api/db/prune", { method: "POST" });
    const data = await resp.json();
    el.pruneResultLabel.textContent = `Удалено индексов: ${(data.dropped_indexes || []).length}`;
  });

  refreshState().catch((err) => {
    console.error("Failed to load initial state:", err);
  });
})();
