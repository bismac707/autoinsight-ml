// Replace the Render URL below with your deployed Render service URL once deployed
const API_BASE =
  window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1"
    ? "http://127.0.0.1:8000"
    : "https://autoinsight-ml-api.onrender.com";

let currentSessionId = null;
let currentColumnsMeta = [];
let importanceChart = null;
let distChart = null;

const el = (id) => document.getElementById(id);

// Check backend health on page load and auto-load first sample dataset
window.addEventListener("DOMContentLoaded", async () => {
  try {
    const res = await fetch(`${API_BASE}/`);
    if (res.ok) {
      el("apiStatus").classList.add("online");
      el("apiStatusText").textContent = "ML Engine Online";
      await loadSampleDataset("student_performance");
    } else {
      throw new Error("API unavailable");
    }
  } catch (err) {
    el("apiStatusText").textContent = "Waking Render Server (30s)...";
    // Retry once automatically in case Render free tier is cold-starting
    setTimeout(async () => {
      try {
        const retry = await fetch(`${API_BASE}/`);
        if (retry.ok) {
          el("apiStatus").classList.add("online");
          el("apiStatusText").textContent = "ML Engine Online";
          await loadSampleDataset("student_performance");
        }
      } catch {
        el("apiStatusText").textContent = "Backend Offline";
      }
    }, 5000);
  }
});

// Sample dataset buttons
document.querySelectorAll(".sample-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".sample-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    loadSampleDataset(btn.dataset.sample);
  });
});

// Drag & Drop + File input handlers
const dropzone = el("dropzone");
const csvInput = el("csvInput");

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files.length) {
    uploadCsvFile(e.dataTransfer.files[0]);
  }
});
csvInput.addEventListener("change", (e) => {
  if (e.target.files.length) {
    uploadCsvFile(e.target.files[0]);
  }
});

// Retrain when user picks a different target column
el("targetSelect").addEventListener("change", async (e) => {
  if (!currentSessionId) return;
  showLoader(`Retraining Auto-ML pipeline for target '${e.target.value}'...`);
  try {
    const res = await fetch(`${API_BASE}/api/train`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: currentSessionId, target_col: e.target.value }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Training failed");
    renderMLSection(data.ml);
  } catch (err) {
    showError(err.message);
  } finally {
    hideLoader();
  }
});

// Distribution column selector
el("distColSelect").addEventListener("change", (e) => {
  const colObj = currentColumnsMeta.find((c) => c.name === e.target.value);
  if (colObj) renderColumnDistribution(colObj);
});

async function loadSampleDataset(sampleId) {
  hideError();
  showLoader("Loading sample dataset & running statistical + Auto-ML diagnostics...");
  try {
    const res = await fetch(`${API_BASE}/api/load-sample/${sampleId}`, { method: "POST" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Could not load sample dataset.");
    renderDashboard(data);
  } catch (err) {
    showError(err.message);
  } finally {
    hideLoader();
  }
}

async function uploadCsvFile(file) {
  hideError();
  document.querySelectorAll(".sample-btn").forEach((b) => b.classList.remove("active"));
  showLoader(`Analyzing '${file.name}' and training predictive model...`);

  const formData = new FormData();
  formData.append("file", file);

  try {
    const res = await fetch(`${API_BASE}/api/upload`, { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload failed");
    renderDashboard(data);
  } catch (err) {
    showError(err.message);
  } finally {
    hideLoader();
  }
}

function renderDashboard(data) {
  currentSessionId = data.session_id;
  currentColumnsMeta = data.eda.columns;

  el("workspace").classList.remove("hidden");
  el("activeFilename").textContent = data.filename;

  // Populate target selector
  const targetSelect = el("targetSelect");
  targetSelect.innerHTML = data.columns
    .map((c) => `<option value="${c}" ${c === data.ml?.target_col ? "selected" : ""}>${c}</option>`)
    .join("");

  // Populate KPI cards
  const s = data.eda.summary;
  el("kpiHealth").textContent = `${s.health_score}%`;
  el("kpiMissing").textContent = `${s.missing_cells} missing · ${s.duplicate_rows} duplicates`;
  el("kpiShape").textContent = `${s.rows} × ${s.columns}`;
  el("kpiTypes").textContent = `${s.numeric_count} numeric · ${s.categorical_count} categorical`;
  el("kpiOutliers").textContent = s.total_outliers;

  // Populate Distribution Column Selector
  const distSelect = el("distColSelect");
  distSelect.innerHTML = currentColumnsMeta
    .map((c) => `<option value="${c.name}">${c.name} (${c.type})</option>`)
    .join("");
  if (currentColumnsMeta.length > 0) {
    renderColumnDistribution(currentColumnsMeta[0]);
  }

  // Render correlations
  renderCorrelations(data.eda.correlations);

  // Render preview table
  renderPreviewTable(data.columns, data.eda.preview);

  // Render ML section
  renderMLSection(data.ml);
}

function renderMLSection(ml) {
  if (!ml || ml.error) {
    showError(ml?.error || "Could not train model on selected target.");
    return;
  }
  hideError();

  el("taskBadge").textContent = ml.task_type;
  el("kpiMetricLabel").textContent = ml.metric_name;
  el("kpiMetricValue").textContent =
    ml.metric_value !== null ? `${ml.metric_value}${ml.metric_unit}` : "N/A";

  // Insights
  el("insightList").innerHTML = ml.insights.map((txt) => `<li>${txt}</li>`).join("");

  // Feature Importance Horizontal Bar Chart
  const labels = ml.feature_importances.map((f) => f.feature);
  const values = ml.feature_importances.map((f) => f.importance_pct);

  if (importanceChart) importanceChart.destroy();
  importanceChart = new Chart(el("importanceChart"), {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "Importance (%)",
          data: values,
          backgroundColor: "rgba(56, 189, 248, 0.75)",
          borderColor: "#38bdf8",
          borderWidth: 1,
          borderRadius: 6,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: "#94a3b8" }, grid: { color: "#1e293b" } },
        y: { ticks: { color: "#f1f5f9" }, grid: { display: false } },
      },
    },
  });

  // Render What-If Simulator Controls
  renderSimulator(ml.simulator.fields);
}

function renderSimulator(fields) {
  const form = el("simulatorForm");
  form.innerHTML = fields
    .map((f) => {
      if (f.kind === "numeric") {
        return `
          <div class="sim-field">
            <label for="sim_${f.name}">
              <span>${f.name}</span>
              <span id="val_${f.name}">${f.default}</span>
            </label>
            <input type="range" id="sim_${f.name}" name="${f.name}"
              min="${f.min}" max="${f.max}" step="${f.step}" value="${f.default}" />
          </div>
        `;
      }
      const opts = f.choices
        .map((c) => `<option value="${c}" ${c === f.default ? "selected" : ""}>${c}</option>`)
        .join("");
      return `
        <div class="sim-field">
          <label for="sim_${f.name}"><span>${f.name}</span></label>
          <select id="sim_${f.name}" name="${f.name}">${opts}</select>
        </div>
      `;
    })
    .join("");

  form.querySelectorAll("input, select").forEach((ctrl) => {
    ctrl.addEventListener("input", () => {
      const badge = el(`val_${ctrl.name}`);
      if (badge) badge.textContent = ctrl.value;
      triggerLivePrediction();
    });
  });

  triggerLivePrediction();
}

async function triggerLivePrediction() {
  if (!currentSessionId) return;
  const inputs = {};
  el("simulatorForm")
    .querySelectorAll("input, select")
    .forEach((ctrl) => {
      inputs[ctrl.name] = ctrl.type === "range" ? parseFloat(ctrl.value) : ctrl.value;
    });

  try {
    const res = await fetch(`${API_BASE}/api/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: currentSessionId, inputs }),
    });
    const data = await res.json();
    if (!res.ok) return;

    el("simOutput").textContent = data.prediction;
    if (data.probabilities) {
      el("probBars").innerHTML = data.probabilities
        .map(
          (p) => `
          <div class="prob-row">
            <span>${p.label}</span>
            <div class="prob-track"><div class="prob-fill" style="width:${p.probability}%"></div></div>
            <span>${p.probability}%</span>
          </div>
        `
        )
        .join("");
    } else {
      el("probBars").innerHTML = "";
    }
  } catch {
    // Ignore transient network errors during rapid slider drags
  }
}

function renderColumnDistribution(col) {
  const strip = el("colStatsStrip");
  if (col.type === "numeric") {
    strip.innerHTML = `
      <span class="stat-chip">Mean: ${col.mean}</span>
      <span class="stat-chip">Median: ${col.median}</span>
      <span class="stat-chip">Std: ${col.std}</span>
      <span class="stat-chip">Skew: ${col.skewness}</span>
      <span class="stat-chip">Outliers: ${col.outliers}</span>
    `;
  } else {
    strip.innerHTML = `
      <span class="stat-chip">Unique: ${col.unique}</span>
      <span class="stat-chip">Top: ${col.top_value} (${col.top_freq})</span>
      <span class="stat-chip">Missing: ${col.missing_pct}%</span>
    `;
  }

  if (distChart) distChart.destroy();
  distChart = new Chart(el("distChart"), {
    type: "bar",
    data: {
      labels: col.chart_labels,
      datasets: [
        {
          label: "Count",
          data: col.chart_values,
          backgroundColor: "rgba(129, 140, 248, 0.75)",
          borderColor: "#818cf8",
          borderWidth: 1,
          borderRadius: 6,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: "#94a3b8" }, grid: { display: false } },
        y: { ticks: { color: "#94a3b8" }, grid: { color: "#1e293b" } },
      },
    },
  });
}

function renderCorrelations(corrs) {
  const box = el("corrList");
  if (!corrs || corrs.length === 0) {
    box.innerHTML = `<p class="muted small">At least two numeric columns are needed for correlation analysis.</p>`;
    return;
  }
  box.innerHTML = corrs
    .map(
      (c) => `
      <div class="corr-item">
        <span><strong>${c.feature_a}</strong> ↔ <strong>${c.feature_b}</strong></span>
        <span class="corr-badge ${c.r >= 0 ? "corr-pos" : "corr-neg"}">r = ${c.r}</span>
      </div>
    `
    )
    .join("");
}

function renderPreviewTable(cols, rows) {
  const head = `<thead><tr>${cols.map((c) => `<th>${c}</th>`).join("")}</tr></thead>`;
  const body = `<tbody>${rows
    .map((r) => `<tr>${cols.map((c) => `<td>${r[c] ?? ""}</td>`).join("")}</tr>`)
    .join("")}</tbody>`;
  el("previewTable").innerHTML = head + body;
}

function showLoader(msg) {
  el("loaderText").textContent = msg;
  el("loaderBar").classList.remove("hidden");
}

function hideLoader() {
  el("loaderBar").classList.add("hidden");
}

function showError(msg) {
  el("errorBanner").textContent = msg;
  el("errorBanner").classList.remove("hidden");
}

function hideError() {
  el("errorBanner").classList.add("hidden");
}