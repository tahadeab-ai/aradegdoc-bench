let allExamples = [];
let activeLevel = "ALL";

function escapeHtml(val) {
  return String(val)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function renderValueCell(key, val, fieldState, mode) {
  const isNonPresent = fieldState === "absent" || fieldState === "illegible";
  if (mode === "baseline" && isNonPresent && val !== null && val !== undefined && val !== "") {
    return `<span class="hl-hallucinated">${escapeHtml(JSON.stringify(val))} (hallucinated)</span>`;
  }
  if (mode === "finetuned" && isNonPresent && (val === null || val === undefined)) {
    return `<span class="hl-calibrated">null (calibrated)</span>`;
  }
  if (val === null || val === undefined) {
    return `<span style="color:#64748b">null</span>`;
  }
  return `<code>${escapeHtml(typeof val === "string" ? val : JSON.stringify(val))}</code>`;
}

function renderExamples() {
  const container = document.getElementById("examples-container");
  const filtered = activeLevel === "ALL"
    ? allExamples
    : allExamples.filter((ex) => ex.degradation_level === activeLevel);

  if (!filtered.length) {
    container.innerHTML = `<p style="color:#94a3b8">No examples for ${escapeHtml(activeLevel)}.</p>`;
    return;
  }

  const scalarKeys = [
    "doc_type",
    "vendor_or_org",
    "document_id",
    "date_raw",
    "date_iso",
    "currency",
    "total_raw",
    "total_numeric",
    "tax_numeric",
    "handwritten_note",
  ];

  container.innerHTML = filtered
    .map((ex) => {
      const rowsHtml = scalarKeys
        .map((k) => {
          const st = ex.field_states[k] || "present";
          const gtVal = ex.ground_truth[k];
          const baseVal = ex.baseline_pred ? ex.baseline_pred[k] : null;
          const ftVal = ex.finetuned_pred ? ex.finetuned_pred[k] : null;
          return `
            <tr>
              <td><code>${k}</code> <span class="state-badge state-${st}">${st}</span></td>
              <td>${gtVal === null || gtVal === undefined ? '<span style="color:#64748b">null</span>' : escapeHtml(String(gtVal))}</td>
              <td>${renderValueCell(k, baseVal, st, "baseline")}</td>
              <td>${renderValueCell(k, ftVal, st, "finetuned")}</td>
            </tr>
          `;
        })
        .join("");

      return `
        <article class="example-card">
          <div class="example-header">
            <div><strong>${escapeHtml(ex.sample_id)}</strong> • Template: <code>${escapeHtml(ex.template_id)}</code></div>
            <span class="level-pill">${escapeHtml(ex.degradation_level)}</span>
          </div>
          <div class="example-grid">
            <div class="doc-image-wrap">
              <div class="panel-title">Document Image (${escapeHtml(ex.degradation_level)})</div>
              <img src="${escapeHtml(ex.image_path)}" alt="${escapeHtml(ex.sample_id)}" loading="lazy" />
            </div>
            <div style="grid-column: span 2; overflow-x: auto;">
              <div class="panel-title">Ground Truth vs Zero-Shot Baseline vs Fine-Tuned AraDegDoc-VLM-2B</div>
              <table class="field-table">
                <thead>
                  <tr>
                    <th>Field (3-State)</th>
                    <th>Ground Truth</th>
                    <th>Qwen3.5-2B (Zero-Shot)</th>
                    <th>AraDegDoc-VLM-2B (LoRA)</th>
                  </tr>
                </thead>
                <tbody>${rowsHtml}</tbody>
              </table>
            </div>
          </div>
        </article>
      `;
    })
    .join("");
}

document.getElementById("level-filters").addEventListener("click", (ev) => {
  const btn = ev.target.closest(".filter-btn");
  if (!btn) return;
  activeLevel = btn.dataset.level;
  document.querySelectorAll(".filter-btn").forEach((b) => b.classList.remove("active"));
  btn.classList.add("active");
  renderExamples();
});

fetch("examples.json")
  .then((res) => res.json())
  .then((data) => {
    allExamples = data;
    renderExamples();
  })
  .catch((err) => {
    document.getElementById("examples-container").innerHTML =
      `<p style="color:#fca5a5">Failed to load examples.json: ${escapeHtml(err)}</p>`;
  });
