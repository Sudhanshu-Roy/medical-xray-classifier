const form = document.querySelector("#screen-form");
const fileInput = document.querySelector("#file");
const dropzone = document.querySelector("#dropzone");
const submitButton = document.querySelector("#submit");
const preview = document.querySelector("#preview");
const previewImage = document.querySelector("#preview-image");
const fileName = document.querySelector("#file-name");
const result = document.querySelector("#result");

let selectedFile = null;
let previewUrl = "";
let apiUrl = "";

function setResult(html, className = "") {
  result.className = `result${className ? ` ${className}` : ""}`;
  result.innerHTML = html;
}

function percent(value) {
  return `${Math.round(value * 1000) / 10}%`;
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

async function resolveApiUrl() {
  try {
    const response = await fetch("/api/config");
    if (response.ok) {
      const data = await response.json();
      if (data.apiUrl) return data.apiUrl;
    }
  } catch {
    // Vite dev server has no /api/config route.
  }

  const fromBuild = (import.meta.env.VITE_API_URL || "").replace(/\/$/, "");
  if (fromBuild) return fromBuild;
  if (["localhost", "127.0.0.1"].includes(location.hostname)) return "http://localhost:8000";
  throw new Error("Set API_URL on Vercel to the Render backend URL, then redeploy.");
}

function useFile(file) {
  if (!file) return;
  selectedFile = file;
  submitButton.disabled = false;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  previewImage.src = previewUrl;
  fileName.textContent = file.name;
  preview.hidden = false;
  setResult(
    `<p class="result-kicker">Ready</p><p class="result-copy">${escapeHtml(file.name)} is loaded. Screen it when you are ready.</p>`
  );
}

const sampleSelect = document.querySelector("#samples");

fileInput.addEventListener("change", () => {
  sampleSelect.value = "";
  useFile(fileInput.files[0]);
});

["dragover", "dragenter"].forEach((eventName) => {
  dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropzone.classList.add("is-hot");
  });
});

["dragleave", "drop"].forEach((eventName) => {
  dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropzone.classList.remove("is-hot");
  });
});

dropzone.addEventListener("drop", (event) => {
  const file = event.dataTransfer.files[0];
  if (!file) return;
  sampleSelect.value = "";
  useFile(file);
});

let screening = false;

function setBusy(busy) {
  screening = busy;
  submitButton.disabled = busy || !selectedFile;
  sampleSelect.disabled = busy;
}

async function screenSelected() {
  if (!selectedFile || screening) return;

  setBusy(true);
  setResult(
    `<p class="result-kicker">Screening</p><p class="result-copy">Reading the film.</p>`
  );

  const body = new FormData();
  body.append("file", selectedFile);
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 90000);

  try {
    if (!apiUrl) apiUrl = await resolveApiUrl();
    const response = await fetch(`${apiUrl}/predict`, {
      method: "POST",
      body,
      signal: controller.signal,
    });
    const payload = await response.json().catch(() => ({}));
    if (response.status === 403) {
      throw new Error("This site is not in ALLOWED_ORIGINS on the backend.");
    }
    if (!response.ok) {
      throw new Error(payload.detail || "The backend could not screen this image.");
    }
    renderPrediction(payload);
  } catch (error) {
    const message = error.name === "AbortError"
      ? "The backend took too long to answer. Wait a moment and try again."
      : error.message;
    setResult(`<p class="result-kicker">Not screened</p><p class="result-copy">${escapeHtml(message)}</p>`);
  } finally {
    clearTimeout(timer);
    setBusy(false);
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  screenSelected();
});

sampleSelect.addEventListener("change", async () => {
  const option = sampleSelect.selectedOptions[0];
  if (!option?.value || screening) return;
  setBusy(true);
  try {
    const response = await fetch(option.value);
    if (!response.ok) throw new Error("This sample film could not be loaded.");
    const blob = await response.blob();
    const file = new File([blob], option.dataset.name, { type: blob.type || "image/jpeg" });
    useFile(file);
    setBusy(false);
    await screenSelected();
  } catch (error) {
    setResult(`<p class="result-kicker">Not screened</p><p class="result-copy">${escapeHtml(error.message)}</p>`);
    setBusy(false);
  }
});

function renderPrediction(payload) {
  const className = payload.label === "PNEUMONIA" ? "is-pneumonia" : "is-normal";
  const confidence = Number(payload.confidence);
  const safeConfidence = Number.isFinite(confidence) ? Math.min(Math.max(confidence, 0), 1) : 0;
  const scores = Object.entries(payload.probabilities)
    .map(([label, score]) => `<li><span>${escapeHtml(label)}</span><strong>${percent(Number(score) || 0)}</strong></li>`)
    .join("");

  setResult(
    `<p class="result-kicker">Screening result</p>
     <h2>${escapeHtml(payload.label)}</h2>
     <p class="result-copy">Confidence ${percent(safeConfidence)}</p>
     <div class="meter" aria-hidden="true"><span style="width:${safeConfidence * 100}%"></span></div>
     <ul class="scores">${scores}</ul>`,
    className
  );
}

const boot = document.querySelector("#boot");
const app = document.querySelector("#app");
const bootNote = document.querySelector("#boot-note");

function showApp() {
  boot.hidden = true;
  app.hidden = false;
}

function waitForService() {
  let cancelled = false;
  let retryTimer;
  const stop = new AbortController();

  async function ping() {
    const attempt = new AbortController();
    const timeout = setTimeout(() => attempt.abort(), 8000);
    const cancelAttempt = () => attempt.abort();
    stop.signal.addEventListener("abort", cancelAttempt);
    try {
      const response = await fetch(`${apiUrl}/health`, { signal: attempt.signal, cache: "no-store" });
      if (!cancelled && response.ok) {
        clearTimeout(patientTimer);
        showApp();
        return;
      }
    } catch {
      // The service is still starting. Keep the loading screen up.
    } finally {
      clearTimeout(timeout);
      stop.signal.removeEventListener("abort", cancelAttempt);
    }
    if (!cancelled) retryTimer = setTimeout(ping, 3000);
  }

  const patientTimer = setTimeout(() => {
    if (!cancelled) bootNote.hidden = false;
  }, 8000);

  ping();
  window.addEventListener("pagehide", () => {
    cancelled = true;
    stop.abort();
    clearTimeout(retryTimer);
    clearTimeout(patientTimer);
  }, { once: true });
}

resolveApiUrl()
  .then((url) => {
    apiUrl = url;
    waitForService();
  })
  .catch((error) => {
    bootNote.hidden = false;
    bootNote.textContent = error.message;
  });
