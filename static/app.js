const state = {
  sessionId: localStorage.getItem("rag_sabz_session") || null,
};

const log = document.querySelector("#log");
const banner = document.querySelector("#banner");
const sessionsEl = document.querySelector("#sessions");
const docsEl = document.querySelector("#docs");
const message = document.querySelector("#message");

function esc(value) {
  return String(value).replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[ch]));
}

function showError(text) {
  banner.hidden = !text;
  banner.textContent = text || "";
}

async function readJson(response) {
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = data.detail || response.statusText;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return data;
}

function renderMessages(items) {
  if (!items.length) {
    log.innerHTML = '<div class="empty">سؤال خود را بنویسید.</div>';
    return;
  }
  log.innerHTML = items.map((item) => {
    const sources = (item.sources || []).map((source) => (
      `<span>${esc(source.article_id)} · ${esc(source.title)}</span>`
    )).join("");
    return `<article class="bubble ${esc(item.role)}">${esc(item.content)}${sources ? `<div class="sources">${sources}</div>` : ""}</article>`;
  }).join("");
  log.scrollTop = log.scrollHeight;
}

async function refreshDocs() {
  const docs = await readJson(await fetch("/api/documents"));
  docsEl.innerHTML = docs.map((doc) => `
    <div class="doc">
      <div>
        <strong>${esc(doc.filename)}</strong>
        <small>${doc.chunks} قطعه، ${doc.embedded} بردار</small>
      </div>
      <button type="button" data-doc="${doc.id}" aria-label="حذف">×</button>
    </div>
  `).join("") || '<p class="hint">هنوز فایلی نیست.</p>';
}

async function refreshSessions() {
  const sessions = await readJson(await fetch("/api/sessions"));
  sessionsEl.innerHTML = sessions.map((session) => `
    <div class="session ${session.id === state.sessionId ? "active" : ""}" data-session="${esc(session.id)}">
      <div>${esc(session.title)}</div>
      <small>${esc(session.updated_at)}</small>
    </div>
  `).join("") || '<p class="hint">گفتگویی نیست.</p>';
}

async function openSession(sessionId) {
  state.sessionId = sessionId;
  localStorage.setItem("rag_sabz_session", sessionId);
  const items = await readJson(await fetch(`/api/sessions/${sessionId}/messages`));
  renderMessages(items);
  refreshSessions();
}

document.querySelector("#new-chat").addEventListener("click", () => {
  state.sessionId = null;
  localStorage.removeItem("rag_sabz_session");
  renderMessages([]);
  refreshSessions();
  message.focus();
});

sessionsEl.addEventListener("click", (event) => {
  const node = event.target.closest("[data-session]");
  if (node) openSession(node.dataset.session);
});

docsEl.addEventListener("click", async (event) => {
  const button = event.target.closest("[data-doc]");
  if (!button) return;
  await readJson(await fetch(`/api/documents/${button.dataset.doc}`, { method: "DELETE" }));
  refreshDocs();
});

document.querySelector("#files").addEventListener("change", async (event) => {
  const files = event.target.files;
  if (!files.length) return;
  const body = new FormData();
  for (const file of files) body.append("files", file);
  showError("");
  try {
    const saved = await readJson(await fetch("/api/documents", { method: "POST", body }));
    const warning = saved.map((item) => item.warning).filter(Boolean).join(" ");
    showError(warning);
    await refreshDocs();
  } catch (error) {
    showError(error.message);
  }
  event.target.value = "";
});

let sending = false;

document.querySelector("#composer").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (sending) return;
  const text = message.value.trim();
  if (!text) return;
  sending = true;
  message.value = "";
  showError("");
  const hadBubbles = log.querySelector(".bubble");
  if (!hadBubbles) renderMessages([{ role: "user", content: text, sources: [] }]);
  else log.insertAdjacentHTML("beforeend", `<article class="bubble user">${esc(text)}</article>`);
  log.scrollTop = log.scrollHeight;
  try {
    const data = await readJson(await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, session_id: state.sessionId }),
    }));
    state.sessionId = data.session_id;
    localStorage.setItem("rag_sabz_session", data.session_id);
    await openSession(data.session_id);
  } catch (error) {
    showError(error.message);
  } finally {
    sending = false;
  }
});

message.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    document.querySelector("#composer").requestSubmit();
  }
});

refreshDocs().catch((error) => showError(error.message));
refreshSessions().catch((error) => showError(error.message));
if (state.sessionId) {
  openSession(state.sessionId).catch(() => {
    state.sessionId = null;
    localStorage.removeItem("rag_sabz_session");
  });
}
