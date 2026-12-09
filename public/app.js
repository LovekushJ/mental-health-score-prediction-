const PRESETS = {
  low: {
    Age: 34,
    Gender: "Male",
    Country: "United States",
    tech_company: "Yes",
    no_employees: "26-100",
    work_interfere: "Never",
    leave: "Very easy",
    benefits: "Yes",
    care_options: "Yes",
    seek_help: "Yes",
    anonymity: "Yes",
    supervisor: "Yes",
    coworkers: "Yes",
    phys_health_consequence: "No",
    mental_health_interview: "Maybe",
    phys_health_interview: "Yes",
  },
  medium: {
    Age: 29,
    Gender: "Male",
    Country: "United Kingdom",
    tech_company: "Yes",
    no_employees: "100-500",
    work_interfere: "Rarely",
    leave: "Somewhat easy",
    benefits: "Don't know",
    care_options: "Not sure",
    seek_help: "Don't know",
    anonymity: "Don't know",
    supervisor: "Some of them",
    coworkers: "Some of them",
    phys_health_consequence: "No",
    mental_health_interview: "No",
    phys_health_interview: "Maybe",
  },
  high: {
    Age: 27,
    Gender: "Female",
    Country: "United States",
    tech_company: "No",
    no_employees: "More than 1000",
    work_interfere: "Often",
    leave: "Very difficult",
    benefits: "Yes",
    care_options: "No",
    seek_help: "No",
    anonymity: "No",
    supervisor: "No",
    coworkers: "No",
    phys_health_consequence: "Yes",
    mental_health_interview: "No",
    phys_health_interview: "No",
  },
};

const form = document.getElementById("prediction-form");
const submitBtn = document.getElementById("submit-btn");
const statusMsg = document.getElementById("status-msg");
const placeholder = document.getElementById("result-placeholder");
const resultContent = document.getElementById("result-content");

document.querySelectorAll("[data-preset]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const preset = PRESETS[btn.dataset.preset];
    if (!preset) return;
    Object.entries(preset).forEach(([key, val]) => {
      const el = form.elements.namedItem(key);
      if (el) el.value = String(val);
    });
    statusMsg.textContent = `Loaded ${btn.dataset.preset}-risk preset.`;
  });
});

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  submitBtn.disabled = true;
  statusMsg.textContent = "Computing prediction...";

  const formData = new FormData(form);
  const payload = {};
  for (const [k, v] of formData.entries()) {
    payload[k] = k === "Age" ? Number(v) : v;
  }

  try {
    const apiBase = (window.API_BASE_URL || "").replace(/\/+$/, "");
    const res = await fetch(`${apiBase}/api/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    const data = await res.json();
    renderResult(data);
    statusMsg.textContent = "Assessment updated.";
  } catch (err) {
    statusMsg.textContent = `Prediction failed: ${err.message}`;
  } finally {
    submitBtn.disabled = false;
  }
});

function renderResult(data) {
  placeholder.classList.add("hidden");
  resultContent.classList.remove("hidden");

  const level = data.risk_level || "Medium";
  const levelLower = level.toLowerCase();
  const score = Number(data.risk_score ?? 0);

  document.getElementById("score-value").textContent = score.toFixed(2);

  const badge = document.getElementById("risk-badge");
  badge.textContent = `${level} Risk`;
  badge.className = `badge ${levelLower}`;

  const circumference = 314.16;
  const ratio = Math.max(0, Math.min(1, score / 10));
  const gaugeFill = document.getElementById("gauge-fill");
  gaugeFill.style.strokeDashoffset = String(circumference * (1 - ratio));
  gaugeFill.style.stroke =
    levelLower === "low" ? "#1f8a5b" : levelLower === "medium" ? "#d97706" : "#c83232";

  const probs = data.class_probabilities || {};
  ["Low", "Medium", "High"].forEach((lbl) => {
    const pct = Math.round((Number(probs[lbl] || 0) * 1000)) / 10;
    document.getElementById(`bar-${lbl}`).style.width = `${pct}%`;
    document.getElementById(`pct-${lbl}`).textContent = `${pct.toFixed(1)}%`;
  });

  document.getElementById("suggestion-text").textContent = data.wellness_suggestion || "";
  document.getElementById("disclaimer-text").textContent = data.disclaimer || "";
  if (data.models_used) {
    document.getElementById("model-caption").textContent =
      `Classifier: ${data.models_used.classifier} · Regressor: ${data.models_used.regressor}`;
  }
}
