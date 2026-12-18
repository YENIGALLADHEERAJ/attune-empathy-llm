/* Page choreography + the demo. Text from the model is only ever inserted with textContent. */
(() => {
  const $ = (id) => document.getElementById(id);
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const labels = window.Orb ? window.Orb.labels : [];

  // ---- listening scene: chips light up as you scroll, and the orb takes on each feeling ----
  const list = $("emotions");
  const chips = labels.map((l) => {
    const li = document.createElement("li");
    li.textContent = l;
    list.appendChild(li);
    return li;
  });
  function highlight(i) {
    chips.forEach((c, k) => c.setAttribute("aria-current", k === i ? "true" : "false"));
    if (labels[i] && window.Orb) window.Orb.setEmotion(labels[i]);
  }

  if (window.gsap && window.ScrollTrigger && !reduced) {
    gsap.registerPlugin(ScrollTrigger);
    gsap.from("[data-split]", { yPercent: 115, duration: 1.4, ease: "expo.out", stagger: 0.12, delay: 0.15 });
    gsap.from("[data-reveal]", { y: 24, opacity: 0, duration: 1.1, ease: "expo.out", stagger: 0.1, delay: 0.7 });
    // Failsafe: on a slow device never leave the hero hidden; snap to the final state after 4 s.
    setTimeout(() => gsap.set("[data-split], [data-reveal]", { clearProps: "transform,opacity" }), 4000);
    let lastIdx = -1;
    ScrollTrigger.create({
      trigger: ".listen", start: "top 60%", end: "bottom bottom",
      onUpdate: (self) => {
        const i = Math.min(labels.length - 1, Math.floor(self.progress * labels.length));
        if (i !== lastIdx) { lastIdx = i; highlight(i); }
      },
      onLeaveBack: () => { lastIdx = -1; chips.forEach((c) => c.setAttribute("aria-current", "false")); window.Orb && window.Orb.setEmotion("joy"); },
    });
    // once past the listening scene the orb settles, so it never competes with the text you're reading
    ScrollTrigger.create({ trigger: ".try", start: "top 70%", onEnter: () => window.Orb && window.Orb.setEmotion("neutral") });
    gsap.from(".grid article", { y: 40, opacity: 0, duration: 1, ease: "expo.out", stagger: 0.1, scrollTrigger: { trigger: ".grid", start: "top 85%" } });
    addEventListener("pointermove", (e) => {
      if (!window.Orb || e.pointerType === "touch") return;
      window.Orb.setPos((e.clientX / innerWidth - 0.5) * 0.06, -(e.clientY / innerHeight - 0.5) * 0.06);
    });
  }

  // ---- demo: live model if a server answers, otherwise recorded samples ----
  const form = $("form"), msg = $("msg"), send = $("send"), status = $("status");
  const answer = $("answer"), felt = $("felt"), reply = $("reply"), chipBox = $("chips");
  let api = "";            // "" = same origin
  let samples = [];
  let mode = "none";       // live | recorded | none

  function backendUrl() {
    const q = new URLSearchParams(location.search).get("api");
    if (!q) return "";
    try {
      const u = new URL(q);
      // only a local backend: a crafted link must not send what you type to someone else's server
      return ["localhost", "127.0.0.1"].includes(u.hostname) ? u.origin : "";
    } catch { return ""; }
  }

  async function probe() {
    api = backendUrl();
    // A static host (GitHub Pages) has no /api: only probe when served from localhost or pointed at a local backend.
    const local = ["localhost", "127.0.0.1"].includes(location.hostname);
    if (local || api) {
      try {
        const r = await fetch(api + "/api/health", { cache: "no-store" });
        if (r.ok && (await r.json()).status === "ok") return "live";
      } catch { /* no server */ }
    }
    try {
      const r = await fetch("samples.json", { cache: "no-store" });
      if (r.ok) { samples = await r.json(); if (samples.length) return "recorded"; }
    } catch { /* no samples */ }
    return "none";
  }

  function setMode(m) {
    mode = m;
    const text = {
      live: "Live model, running on your machine.",
      recorded: "Recorded replies from the model. Run the local server to type your own message.",
      none: "No model is connected. Start the local server (see the README) to talk to it.",
    }[m];
    status.textContent = text;
    const typing = m === "live";
    msg.disabled = !typing; send.disabled = !typing;
    if (!typing) msg.placeholder = m === "recorded" ? "Pick an example below…" : "Model offline";
    chipBox.replaceChildren();
    if (m === "recorded") {
      samples.forEach((s) => {
        const b = document.createElement("button");
        b.type = "button"; b.textContent = s.text;
        b.addEventListener("click", () => show(s));
        chipBox.appendChild(b);
      });
    }
  }

  let typingTimer = 0;
  function show(r) {
    answer.hidden = false;
    felt.textContent = r.blocked ? "that this is heavy" : (r.emotion || "—");
    if (window.Orb) window.Orb.setEmotion(r.blocked ? "caring" : (r.emotion || "neutral"));
    clearInterval(typingTimer);
    const words = r.reply.split(/(\s+)/);
    if (reduced) { reply.textContent = r.reply; return; }
    reply.textContent = "";
    let i = 0;
    typingTimer = setInterval(() => {
      reply.textContent += words[i++] ?? "";
      if (i >= words.length) clearInterval(typingTimer);
    }, 28);
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const text = msg.value.trim();
    if (!text || mode !== "live") return;
    send.disabled = true; status.textContent = "Listening…";
    try {
      const r = await fetch(api + "/api/respond", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ text }) });
      if (!r.ok) throw new Error(String(r.status));
      show(await r.json());
      status.textContent = "Live model, running on your machine.";
    } catch {
      status.textContent = "The model didn't answer. Is the local server still running?";
    } finally { send.disabled = false; }
  });
  msg.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); } });

  probe().then(setMode);

  // ---- measured results, shown only when results.json exists ----
  fetch("results.json", { cache: "no-store" })
    .then((r) => (r.ok ? r.json() : null))
    .then((d) => { if (d && Array.isArray(d.rows) && d.rows.length) $("metrics").textContent = d.rows.map((x) => `${x[0]}: ${x[1]}`).join("\n"); })
    .catch(() => {});
})();
