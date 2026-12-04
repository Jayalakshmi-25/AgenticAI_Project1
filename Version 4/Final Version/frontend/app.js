const API = "http://127.0.0.1:8000";
let token = localStorage.getItem("northstar_token");
let activeSession = null;
let sessions = [];

const root = document.getElementById("root");

root.innerHTML = `
  <main class="app">
    <header class="topbar">
      <div class="brand">
        <div class="brand-mark">N</div>
        <span>Northstar</span>
      </div>
      <nav class="top-nav" aria-label="Workspace pages">
        <button class="nav-button" data-view="overview">Overview</button>
        <button class="nav-button active" data-view="chat">Support chat</button>
        <button class="nav-button" data-view="agents">Agent workspace</button>
      </nav>
    </header>
    <div class="workspace">
      <aside class="sidebar">
        <section class="sidebar-section">
          <div class="conversations-head">
            <h3>Conversations</h3>
            <button class="new-button" id="newConversation">+ New</button>
          </div>
          <div class="conversation-list" id="conversationList"></div>
        </section>

        <section class="sidebar-section pipeline">
          <div class="progress-head">
            <span class="section-title">LangGraph pipeline</span>
            <span class="progress-percent" id="progressPercent">0%</span>
          </div>
            <div class="progress-track"><div class="progress-bar" id="progressBar" style="width: 0%"></div></div>
            <div id="pipelineSteps"><small class="step-status">Waiting for your next question</small></div>
        </section>

        <section class="quick-section">
          <h3 class="section-title">Quick questions</h3>
          <div class="quick-list" id="quickList">
            ${["Can you check my latest order?", "Where is order #1?", "Do you have wireless headphones?", "How do I return a damaged item?", "How many loyalty points do I have?"].map(q => `<button class="quick-button" data-question="${q}">${q}</button>`).join("")}
          </div>
        </section>
        <button class="signout" id="signout">Sign out</button>
      </aside>

      <section class="chat-panel" id="chatPanel">
        <header class="chat-header">
          <div class="chat-title">
            <h1 id="chatTitle">Where is order #1?</h1>
            <p id="chatMeta">Session</p>
          </div>
          <span class="message-count" id="messageCount">0 messages</span>
        </header>
        <div class="messages" id="messages"></div>
        <footer class="composer-wrap">
          <form class="composer" id="composer">
            <input id="messageInput" maxlength="2000" autocomplete="off" placeholder="Ask about an order, product, return, loyalty, or store policy..." />
            <button class="send-button" type="submit">Send</button>
          </form>
          <div class="composer-meta"><span>Press Enter to send</span><span id="charCount">0/2000</span></div>
        </footer>
      </section>

      <section class="view-panel" id="overviewPanel" hidden>
        <header class="view-header">
          <div>
            <h1>Overview</h1>
            <p>Your Northstar support workspace at a glance.</p>
          </div>
          <span class="mode-badge" id="overviewMode">Checking service...</span>
        </header>
        <div class="overview-content">
          <p class="welcome-line">Welcome back, <strong id="overviewEmail">Customer</strong></p>
          <div class="stat-grid">
            <article class="stat-card"><span>Conversations</span><strong id="overviewSessions">0</strong></article>
            <article class="stat-card"><span>Messages</span><strong id="overviewMessages">0</strong></article>
            <article class="stat-card"><span>Customers</span><strong id="overviewCustomers">0</strong></article>
            <article class="stat-card"><span>Products</span><strong id="overviewProducts">0</strong></article>
          </div>
          <h2>Recent conversations</h2>
          <div class="recent-list" id="overviewRecent"></div>
        </div>
      </section>

      <section class="view-panel agent-panel" id="agentsPanel" hidden>
        <header class="view-header">
          <div>
            <h1>Agent workspace</h1>
            <p>Run a specialist directly and inspect its grounded response.</p>
          </div>
        </header>
        <div class="agent-content">
          <form id="agentForm" class="agent-form">
            <label for="agentSelect">Specialist</label>
            <select id="agentSelect"></select>
            <label for="agentQuestion">Question</label>
            <textarea id="agentQuestion" maxlength="2000" rows="4" required placeholder="Ask a question for the selected specialist..."></textarea>
            <button class="send-button agent-run" type="submit">Run specialist</button>
          </form>
          <div class="agent-result" id="agentResult" aria-live="polite">
            <h2>Response</h2>
            <p class="empty-result">Choose a specialist and ask a question to see its response and sources.</p>
          </div>
        </div>
      </section>
    </div>
  </main>
`;

async function api(path, options = {}) {
  const headers = { "Content-Type": "application/json", ...(options.headers || {}) };
  if (token) headers.Authorization = `Bearer ${token}`;
  const response = await fetch(API + path, { ...options, headers });
  if (!response.ok) {
    const body = await response.text();
    let message = body;
    try {
      message = JSON.parse(body).detail || body;
    } catch (error) {
      if (!(error instanceof SyntaxError)) throw error;
    }
    const apiError = new Error(message);
    apiError.status = response.status;
    throw apiError;
  }
  return response.json();
}

async function ensureSession() {
  if (token) {
    try {
      await api("/auth/me");
    } catch (error) {
      if (error.status !== 401) throw error;
      localStorage.removeItem("northstar_token");
      token = null;
    }
  }
  if (!token) {
    const login = await api("/auth/login", {
      method: "POST",
      body: JSON.stringify({ email: "demo@retail.test", password: "Demo123!" }),
    });
    token = login.access_token;
    localStorage.setItem("northstar_token", token);
  }
  const sessionData = await api("/chat/sessions");
  sessions = sessionData.sessions;
  if (!activeSession && sessions.length) activeSession = sessions[0].session_id;
  if (!activeSession) {
    const created = await api("/chat/sessions", {
      method: "POST",
      body: JSON.stringify({ title: "New conversation" }),
    });
    sessions.unshift(created);
    activeSession = created.session_id;
  }
  await renderConversation();
}

async function renderConversation() {
  const session = sessions.find(item => item.session_id === activeSession);
  document.getElementById("chatTitle").textContent = session?.title || "New conversation";
  document.getElementById("chatMeta").textContent = activeSession ? "Session " + activeSession.slice(0, 8) : "Session";
  renderSessionList();

  if (!activeSession) {
    document.getElementById("messages").innerHTML = "";
    document.getElementById("messageCount").textContent = "0 messages";
    return;
  }
  const data = await api(`/chat/sessions/${activeSession}/messages`);
  renderMessages(data.messages || []);
}

let activeView = "chat";

async function setActiveView(view) {
  activeView = view;
  document.getElementById("chatPanel").hidden = view !== "chat";
  document.getElementById("overviewPanel").hidden = view !== "overview";
  document.getElementById("agentsPanel").hidden = view !== "agents";
  document.querySelectorAll(".nav-button").forEach(button => {
    button.classList.toggle("active", button.dataset.view === view);
  });

  if (view === "overview") await loadOverview();
  if (view === "agents") await loadAgentOptions();
}

async function loadOverview() {
  const [user, health, sessionData, history] = await Promise.all([
    api("/auth/me"),
    api("/health"),
    api("/chat/sessions"),
    api("/chat/history"),
  ]);
  const recent = sessionData.sessions;
  document.getElementById("overviewEmail").textContent = user.email;
  document.getElementById("overviewMode").textContent = health.llm_mode;
  document.getElementById("overviewSessions").textContent = recent.length;
  document.getElementById("overviewMessages").textContent = history.messages.length;
  document.getElementById("overviewCustomers").textContent = health.data.customers;
  document.getElementById("overviewProducts").textContent = health.data.products;
  document.getElementById("overviewRecent").innerHTML = recent.length
    ? recent.slice(0, 6).map(session => `
      <button class="recent-item" data-open-session="${session.session_id}">
        <span>${escapeHtml(session.title)}</span>
        <small>${formatTime(session.updated_at)}</small>
      </button>
    `).join("")
    : '<p class="empty-result">No saved conversations yet.</p>';
}

async function loadAgentOptions() {
  const data = await api("/agents");
  const select = document.getElementById("agentSelect");
  const selected = select.value;
  select.innerHTML = data.agents.map(agent =>
    `<option value="${escapeHtml(agent.id)}">${escapeHtml(agent.name)}</option>`
  ).join("");
  if (data.agents.some(agent => agent.id === selected)) select.value = selected;
}

function showAgentResult(result) {
  const sources = (result.sources || []).map(source => `
    <article class="source-card">
      <strong>${escapeHtml(source.title || source.topic || source.id || "Source")}</strong>
      <p>${escapeHtml(source.details || source.content || "")}</p>
    </article>
  `).join("");
  document.getElementById("agentResult").innerHTML = `
    <h2>${escapeHtml(result.agent || "Response")}</h2>
    <p class="agent-answer">${escapeHtml(result.answer)}</p>
    <small class="mode-badge">${escapeHtml(result.llm_mode || "local-demo")}</small>
    <h3>Sources</h3>
    ${sources || '<p class="empty-result">No source documents were returned.</p>'}
  `;
}

function renderSessionList() {
  const list = document.getElementById("conversationList");
  list.innerHTML = sessions.map(session => `
    <button class="conversation ${session.session_id === activeSession ? "active" : ""}" data-session="${session.session_id}">
      <span>
        <span class="conversation-name">${escapeHtml(session.title)}</span>
        <span class="conversation-meta">${formatTime(session.updated_at)}</span>
      </span>
      <span class="close-conversation" data-close="${session.session_id}">×</span>
    </button>
  `).join("");
}

function renderMessages(messages) {
  const container = document.getElementById("messages");
  container.innerHTML = messages.map(item => `
    <div class="message-row user"><div class="bubble">${escapeHtml(item.question)}</div></div>
    <div class="message-row assistant"><div class="bubble">${escapeHtml(item.answer)}</div></div>
  `).join("");
  document.getElementById("messageCount").textContent = `${messages.length * 2} messages`;
  container.scrollTop = container.scrollHeight;
}

function escapeHtml(value) {
  const div = document.createElement("div");
  div.textContent = value || "";
  return div.innerHTML;
}

function formatTime(value) {
  if (!value) return "";
  const date = new Date(value);
  return date.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
}

document.querySelector(".top-nav").addEventListener("click", async event => {
  const button = event.target.closest("[data-view]");
  if (!button) return;
  try {
    await setActiveView(button.dataset.view);
  } catch (error) {
    const target = activeView === "overview" ? "overviewRecent" : "agentResult";
    document.getElementById(target).textContent = error.message;
  }
});

document.getElementById("overviewRecent").addEventListener("click", async event => {
  const button = event.target.closest("[data-open-session]");
  if (!button) return;
  activeSession = button.dataset.openSession;
  await renderConversation();
  await setActiveView("chat");
});

document.getElementById("agentForm").addEventListener("submit", async event => {
  event.preventDefault();
  const button = event.currentTarget.querySelector("button[type=submit]");
  button.disabled = true;
  button.textContent = "Running...";
  try {
    const result = await api(`/agents/${document.getElementById("agentSelect").value}`, {
      method: "POST",
      body: JSON.stringify({ question: document.getElementById("agentQuestion").value.trim() }),
    });
    showAgentResult(result);
  } catch (error) {
    document.getElementById("agentResult").textContent = error.message;
  } finally {
    button.disabled = false;
    button.textContent = "Run specialist";
  }
});

document.getElementById("newConversation").addEventListener("click", async () => {
  const created = await api("/chat/sessions", {
    method: "POST",
    body: JSON.stringify({ title: "New conversation" }),
  });
  sessions.unshift(created);
  activeSession = created.session_id;
  await setActiveView("chat");
  await renderConversation();
});

document.getElementById("conversationList").addEventListener("click", async event => {
  const close = event.target.dataset.close;
  if (close) {
    await api(`/chat/sessions/${close}`, { method: "DELETE" });
    sessions = sessions.filter(session => session.session_id !== close);
    activeSession = sessions[0]?.session_id || null;
    await renderConversation();
    return;
  }
  const button = event.target.closest("[data-session]");
  if (button) {
    activeSession = button.dataset.session;
    await renderConversation();
  }
});

document.getElementById("quickList").addEventListener("click", event => {
  const button = event.target.closest("[data-question]");
  if (button) {
    setActiveView("chat");
    document.getElementById("messageInput").value = button.dataset.question;
    document.getElementById("messageInput").dispatchEvent(new Event("input"));
  }
});

document.getElementById("messageInput").addEventListener("input", event => {
  document.getElementById("charCount").textContent = `${event.target.value.length}/2000`;
});

document.getElementById("composer").addEventListener("submit", async event => {
  event.preventDefault();
  const input = document.getElementById("messageInput");
  const question = input.value.trim();
  if (!question) return;
  input.value = "";
  document.getElementById("charCount").textContent = "0/2000";
  const container = document.getElementById("messages");
  container.insertAdjacentHTML("beforeend", `<div class="message-row user"><div class="bubble">${escapeHtml(question)}</div></div>`);
  container.scrollTop = container.scrollHeight;
  renderPipeline([]);

  try {
    const result = await streamChat(question);
    container.insertAdjacentHTML("beforeend", `<div class="message-row assistant"><div class="bubble">${escapeHtml(result.answer)}</div></div>`);
    container.scrollTop = container.scrollHeight;
    await ensureSessionTitle(question);
  } catch (error) {
    container.insertAdjacentHTML("beforeend", `<div class="message-row assistant"><div class="bubble">${escapeHtml(error.message)}</div></div>`);
  }
});

async function streamChat(question) {
  const response = await fetch(`${API}/chat/stream`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${token}`,
    },
    body: JSON.stringify({ message: question, session_id: activeSession }),
  });
  if (!response.ok) {
    const body = await response.text();
    let message = body;
    try {
      message = JSON.parse(body).detail || body;
    } catch (error) {
      if (!(error instanceof SyntaxError)) throw error;
    }
    throw new Error(message);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let answer = null;
  let progressEvents = [];
  while (true) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
    const blocks = buffer.split(/\r?\n\r?\n/);
    buffer = blocks.pop();
    for (const block of blocks) {
      const line = block.split(/\r?\n/).find(item => item.startsWith("data: "));
      if (!line) continue;
      const event = JSON.parse(line.slice(6));
      if (event.type === "progress") {
        progressEvents.push(event);
        renderPipeline(progressEvents);
      } else if (event.type === "answer") {
        answer = event;
      } else if (event.type === "error") {
        throw new Error(event.detail);
      }
    }
    if (done) break;
  }
  if (!answer) throw new Error("The chat stream ended without a final answer.");
  return answer;
}

async function ensureSessionTitle(question) {
  const session = sessions.find(item => item.session_id === activeSession);
  if (session?.title === "New conversation") {
    const updated = await api(`/chat/sessions/${activeSession}`, {
      method: "PATCH",
      body: JSON.stringify({ title: question.slice(0, 80) }),
    });
    Object.assign(session, updated);
  }
  await renderConversation();
}

function renderPipeline(events) {
  const percent = Math.min(100, Math.round((events.length / 3) * 100));
  document.getElementById("progressPercent").textContent = `${percent}%`;
  document.getElementById("progressBar").style.width = `${percent}%`;
  document.getElementById("pipelineSteps").innerHTML = events.length
    ? events.map((event, index) => `
      <div class="pipeline-step">
        <span class="step-dot"></span>
        <span>
          <b class="step-name">${index + 1}. ${escapeHtml(event.label)}</b>
          <small class="step-status">${escapeHtml(event.status)}</small>
        </span>
      </div>
    `).join("")
    : '<small class="step-status">Waiting for your next question</small>';
}

document.getElementById("signout").addEventListener("click", () => {
  localStorage.removeItem("northstar_token");
  token = null;
  ensureSession();
});

setActiveView("chat");
ensureSession().catch(error => {
  document.getElementById("messages").innerHTML = `<div class="bubble">${escapeHtml(error.message)}</div>`;
});
