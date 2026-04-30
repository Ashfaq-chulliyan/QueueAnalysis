const API_BASE = "http://localhost:8000";
const USER_ID  = "user_001";

const messagesEl    = document.getElementById("messages");
const messageInput  = document.getElementById("messageInput");
const sendBtn       = document.getElementById("sendBtn");
const locationBtn   = document.getElementById("locationBtn");
const resetBtn      = document.getElementById("resetBtn");

let history      = [];
let context      = {};
let userLocation = null;
let isSending    = false;

// Helper: current time
function getTime() {
  return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

// Convert plain URLs to clickable <a> tags (keeps existing HTML safe)
function linkify(text) {
  // Match http://, https:// (simple but robust)
  const urlRegex = /(https?:\/\/[^\s]+)/g;
  return text.replace(urlRegex, (url) => {
    // prevent double wrapping if already a link (unlikely)
    if (url.startsWith('<a')) return url;
    return `<a href="${url}" target="_blank" rel="noopener noreferrer">${url}</a>`;
  });
}

// Add message to DOM
function addMessage(text, role) {
  const msgDiv = document.createElement("div");
  msgDiv.className = `message ${role}`;
  
  let displayText = text;
  if (role === "bot") {
    displayText = linkify(text);
  }
  msgDiv.innerHTML = `
    <div class="bubble">${displayText}</div>
    <span class="timestamp">${getTime()}</span>
  `;
  messagesEl.appendChild(msgDiv);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

// Typing indicator
function showTyping() {
  const typingDiv = document.createElement("div");
  typingDiv.className = "message bot typing";
  typingDiv.id = "typing";
  typingDiv.innerHTML = `
    <div class="bubble">
      <span class="dot"></span><span class="dot"></span><span class="dot"></span>
    </div>
  `;
  messagesEl.appendChild(typingDiv);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function removeTyping() {
  const el = document.getElementById("typing");
  if (el) el.remove();
}

function setInputLock(locked) {
  isSending = locked;
  messageInput.disabled = locked;
  sendBtn.disabled = locked;
  locationBtn.disabled = locked;
}

// Reset conversation (new session)
function resetConversation() {
  if (isSending) return;
  history = [];
  context = {};
  userLocation = null;
  locationBtn.classList.remove("active");
  
  // clear messages except the first bot greeting
  while (messagesEl.children.length > 1) {
    messagesEl.removeChild(messagesEl.lastChild);
  }
  // optionally re-add greeting? it's already there, but ensure it's there
  if (messagesEl.children.length === 0) {
    addMessage("Hello! I'm your banking assistant. How can I help you today?", "bot");
  }
  messageInput.value = "";
  messageInput.focus();
}

// Send message to backend
async function sendMessage(text, location = null) {
  if (!text || isSending) return;
  setInputLock(true);
  addMessage(text, "user");
  history.push({ role: "user", content: text });
  showTyping();

  try {
    const body = {
      user_id:  USER_ID,
      message:  text,
      history:  history,
      context:  context,
      location: location || userLocation || null
    };
    const res = await fetch(`${API_BASE}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body)
    });
    const data = await res.json();
    removeTyping();
    if (res.ok) {
      addMessage(data.reply, "bot");
      history.push({ role: "bot", content: data.reply });
      // update context for follow‑up (pending entity, etc.)
      context = data.pending_entity ? { intent: data.intent, entities: data.entities } : {};
    } else {
      addMessage(data.detail || "Something went wrong. Please try again.", "bot");
    }
  } catch (err) {
    removeTyping();
    console.error(err);
    addMessage("Cannot reach server. Is it running?", "bot");
  } finally {
    setInputLock(false);
    messageInput.focus();
  }
}

// Event listeners
sendBtn.addEventListener("click", () => {
  const text = messageInput.value.trim();
  if (!text) return;
  messageInput.value = "";
  sendMessage(text);
});

messageInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendBtn.click();
  }
});

// Location sharing
locationBtn.addEventListener("click", () => {
  if (!navigator.geolocation) {
    addMessage("Geolocation not supported by your browser.", "bot");
    return;
  }
  locationBtn.disabled = true;
  navigator.geolocation.getCurrentPosition(
    (pos) => {
      userLocation = { lat: pos.coords.latitude, lng: pos.coords.longitude };
      locationBtn.classList.add("active");
      locationBtn.disabled = false;
      sendMessage("Find the nearest branch", userLocation);
    },
    (err) => {
      locationBtn.disabled = false;
      addMessage("Location access denied or unavailable. Please enable location and try again.", "bot");
    }
  );
});

// Reset button
resetBtn.addEventListener("click", resetConversation);

// Suggestion buttons (dynamic)
document.querySelectorAll(".suggestion-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    const msg = btn.getAttribute("data-msg");
    if (msg) {
      messageInput.value = "";
      sendMessage(msg);
    }
  });
});

// Initial focus
messageInput.focus();