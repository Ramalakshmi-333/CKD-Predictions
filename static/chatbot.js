(() => {
  const root = document.querySelector(".help-chat");
  if (!root) return;

  const panel = root.querySelector("#help-chat-panel");
  const launcher = root.querySelector(".help-chat__launcher");
  const closeButton = root.querySelector(".help-chat__close");
  const form = root.querySelector("#help-chat-form");
  const input = root.querySelector("#help-chat-input");
  const messages = root.querySelector("#help-chat-messages");
  const sendButton = form.querySelector('button[type="submit"]');
  let isSending = false;

  function setOpen(open) {
    panel.hidden = !open;
    panel.setAttribute("aria-hidden", String(!open));
    launcher.setAttribute("aria-expanded", String(open));
    if (open) input.focus();
    else launcher.focus();
  }

  function addMessage(text, sender) {
    const message = document.createElement("p");
    message.className = `help-chat__message help-chat__message--${sender}`;
    message.textContent = text;
    messages.appendChild(message);
    messages.scrollTop = messages.scrollHeight;
  }

  async function sendQuestion(question) {
    if (isSending || !question) return;
    isSending = true;
    sendButton.disabled = true;
    input.disabled = true;
    const pending = document.createElement("p");
    pending.className = "help-chat__message help-chat__message--bot help-chat__message--pending";
    pending.textContent = "Thinking…";
    messages.appendChild(pending);
    messages.scrollTop = messages.scrollHeight;

    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify({ question })
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "The assistant could not answer right now.");
      addMessage(data.answer, "bot");
    } catch (error) {
      addMessage(error.message || "Unable to reach the assistant. Please try again.", "bot");
    } finally {
      pending.remove();
      isSending = false;
      sendButton.disabled = false;
      input.disabled = false;
      input.focus();
    }
  }

  launcher.addEventListener("click", () => setOpen(panel.hidden));
  closeButton.addEventListener("click", () => setOpen(false));
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !panel.hidden) setOpen(false);
  });

  root.querySelectorAll(".help-chat__suggestions button").forEach((button) => {
    button.addEventListener("click", () => {
      if (isSending) return;
      const question = button.textContent.trim();
      addMessage(question, "user");
      sendQuestion(question);
    });
  });

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const question = input.value.trim();
    if (!question) return;
    addMessage(question, "user");
    form.reset();
    sendQuestion(question);
  });
})();
