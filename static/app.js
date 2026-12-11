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

async function loadHistory() {
  const items = await readJson(await fetch("/api/history"));
  renderMessages(items);
}

document.querySelector("#new-chat").addEventListener("click", async () => {
  await fetch("/api/history", { method: "DELETE" });
  renderMessages([]);
  message.focus();
});

if (sessionsEl) {
  sessionsEl.innerHTML = '<p class="hint">همین یک گفتگو روی سرور می‌ماند.</p>';
}

docsEl.addEventListener("click", async (event) => {
  const button = event.target.closest("[data-doc]");
  if (!button) return;
  await readJson(await fetch(`/api/documents/${button.dataset.doc}`, { method: "DELETE" }));
  refreshDocs();
});

document.querySelector("#files").addEventListener("change", async (event) => {
  const files = event.target.files;
  if (!files.length) return;
  showError("");
  try {
    for (const file of files) {
      const body = new FormData();
      body.append("file", file);
      const saved = await readJson(await fetch("/api/documents", { method: "POST", body }));
      if (saved.warning) showError(saved.warning);
      else if (saved.replaced) showError(`${saved.filename} جایگزین شد.`);
    }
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
      body: JSON.stringify({ message: text }),
    }));
    renderMessages(data.history);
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
loadHistory().catch((error) => showError(error.message));
