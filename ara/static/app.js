"use strict";
// Everything from the server is put on the page as text, never as HTML.
const $ = (id) => document.getElementById(id);
let runId = null;

function el(tag, text, className) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options, headers: { "X-API-Key": $("key").value.trim(), ...options.headers },
  });
  if (response.ok) return response;
  let detail = `Error ${response.status}`;
  try {
    const body = await response.json();
    detail = typeof body.detail === "string" ? body.detail : body.detail.map((d) => d.msg).join("; ");
  } catch { /* not JSON: keep the status */ }
  throw new Error(response.status === 401 ? "Enter a valid API key at the top of the page." : detail);
}

const STEPS = {
  plan: (d) => `Plan: ${d.sub_questions.map((q) => q.question).join(" / ")}`,
  tool_result: (d) => `${d.name}: ${d.status}, ${d.evidence_ids.length} result(s)`,
  sufficiency: (d) => (d.sufficient ? "The evidence is enough" : "More evidence is needed"),
  requery: () => "Searching again with other words",
  verification: (d) => `Checked ${d.verdicts.length} statement(s) against their sources`,
};

function showAnswer(answer) {
  $("answer-text").textContent = answer.text;
  $("sources").replaceChildren(...answer.citations.map((c) => {
    const item = el("li", c.title);
    const where = c.url || [c.doc_id || c.api_function, c.location].filter(Boolean).join(", ");
    item.append(el("div", where, "detail"), el("div", c.snippet.slice(0, 300), "detail"));
    return item;
  }));
  $("rating").hidden = false;
  $("answer").hidden = false;
}

$("ask").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = event.submitter;
  button.disabled = true;
  runId = null;
  $("answer").hidden = true;
  $("steps").replaceChildren();
  $("ask-status").textContent = "Working...";
  try {
    const response = await api("/v1/ask", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: $("question").value, stream: true }),
    });
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "", finished = false;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += value;
      const messages = buffer.split("\n\n");
      buffer = messages.pop();
      for (const message of messages) {
        const line = message.split("\n").find((l) => l.startsWith("data: "));
        if (!line) continue;
        const step = JSON.parse(line.slice(6));
        runId = step.run_id;
        if (STEPS[step.type]) $("steps").append(el("li", STEPS[step.type](step.data)));
        if (step.type === "answer") { showAnswer(step.data); finished = true; }
      }
    }
    $("ask-status").textContent = finished ? "" : "The connection ended before the answer. Please ask again.";
  } catch (error) {
    $("ask-status").textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

$("rating").addEventListener("click", async (event) => {
  const helpful = event.target.dataset.helpful;
  if (!helpful || !runId) return;
  try {
    await api(`/v1/runs/${runId}/feedback`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ helpful: helpful === "true" }),
    });
    $("rating").hidden = true;
    $("ask-status").textContent = "Thank you for the feedback.";
  } catch (error) {
    $("ask-status").textContent = error.message;
  }
});

async function listDocuments() {
  const documents = await (await api("/v1/documents")).json();
  $("documents").replaceChildren(...documents.map((d) => {
    const item = el("li", d.title);
    const remove = el("button", "Delete");
    remove.type = "button";
    remove.addEventListener("click", () => run("doc-status", async () => {
      if (!confirm(`Delete "${d.title}"? This cannot be undone.`)) return;
      await api(`/v1/documents/${encodeURIComponent(d.id)}`, { method: "DELETE" });
      await listDocuments();
      $("doc-status").textContent = `Deleted ${d.title}.`;
    }));
    item.append(el("div", `${d.id}, version ${d.version}, readers: ${d.acl_groups.join(", ")}`, "detail"), remove);
    return item;
  }));
  if (!documents.length) $("documents").append(el("li", "No documents yet."));
}

async function run(statusId, action) {
  try {
    await action();
  } catch (error) {
    $(statusId).textContent = error.message;
  }
}

$("refresh").addEventListener("click", () => run("doc-status", async () => {
  $("doc-status").textContent = "";
  await listDocuments();
}));

$("upload").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = event.submitter;
  button.disabled = true;
  $("doc-status").textContent = "Uploading...";
  await run("doc-status", async () => {
    const form = new FormData();
    form.append("file", $("file").files[0]);
    if ($("groups").value.trim()) form.append("acl_groups", $("groups").value);
    const result = await (await api("/v1/documents/upload", { method: "POST", body: form })).json();
    const { title, version, acl_groups } = result.document;
    $("doc-status").textContent =
      (result.status === "unchanged" ? `${title} has not changed.`
        : `${title}: version ${version} is ready. Readers: ${acl_groups.join(", ")}.`)
      + (result.warning ? ` ${result.warning}` : "");
    $("upload").reset();
    await listDocuments();
  });
  button.disabled = false;
});
