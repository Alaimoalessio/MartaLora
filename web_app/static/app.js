document.addEventListener("DOMContentLoaded", () => {
  // Navigation tabs
  const tabBtns = document.querySelectorAll(".tab-btn");
  const tabPanes = document.querySelectorAll(".tab-pane");

  // Mode switcher inside Demo Tab
  const modeCatalogBtn = document.getElementById("modeCatalogBtn");
  const modePairBtn = document.getElementById("modePairBtn");
  const catalogModeView = document.getElementById("catalogModeView");
  const pairModeView = document.getElementById("pairModeView");
  const visionLlmToggle = document.getElementById("visionLlmToggle");

  // Soglia controls
  const sogliaSlider = document.getElementById("sogliaSlider");
  const sogliaVal = document.getElementById("sogliaVal");
  const sogliaDesc = document.getElementById("sogliaDesc");
  const presetBtns = document.querySelectorAll(".preset-btn");
  const pairThresholdDisplay = document.getElementById("pairThresholdDisplay");

  // Mode A: 1-vs-N elements
  const queryDropzone = document.getElementById("queryDropzone");
  const queryFileInput = document.getElementById("queryFileInput");
  const queryPreviewBox = document.getElementById("queryPreviewBox");
  const queryPreviewImg = document.getElementById("queryPreviewImg");
  const queryPreviewName = document.getElementById("queryPreviewName");
  const queryPreviewMeta = document.getElementById("queryPreviewMeta");
  const oodPillsContainer = document.getElementById("oodPillsContainer");
  const knownPillsContainer = document.getElementById("knownPillsContainer");
  const evalCountTag = document.getElementById("evalCountTag");
  const catalogResultArea = document.getElementById("catalogResultArea");
  const latencyBadge = document.getElementById("latencyBadge");

  // Mode B: 1-vs-1 elements
  const pairRefDropzone = document.getElementById("pairRefDropzone");
  const pairRefInput = document.getElementById("pairRefInput");
  const pairRefPreview = document.getElementById("pairRefPreview");
  const pairGenDropzone = document.getElementById("pairGenDropzone");
  const pairGenInput = document.getElementById("pairGenInput");
  const pairGenPreview = document.getElementById("pairGenPreview");
  const pairSubjectLabel = document.getElementById("pairSubjectLabel");
  const runPairCompareBtn = document.getElementById("runPairCompareBtn");
  const pairResultArea = document.getElementById("pairResultArea");
  const pairLatencyBadge = document.getElementById("pairLatencyBadge");

  // Tab 2: Catalog Live elements
  const addSubjectForm = document.getElementById("addSubjectForm");
  const newSubjectName = document.getElementById("newSubjectName");
  const newSubjectNotes = document.getElementById("newSubjectNotes");
  const newSubjectDropzone = document.getElementById("newSubjectDropzone");
  const newSubjectFiles = document.getElementById("newSubjectFiles");
  const newSubjectFilesLabel = document.getElementById("newSubjectFilesLabel");
  const saveSubjectBtn = document.getElementById("saveSubjectBtn");
  const addSubjectStatus = document.getElementById("addSubjectStatus");
  const catalogSubjectsGrid = document.getElementById("catalogSubjectsGrid");
  const catalogSummaryBadge = document.getElementById("catalogSummaryBadge");
  const catalogLatentMapBox = document.getElementById("catalogLatentMapBox");

  // null => Auto-Routing (0.44 Face Identity + ArcFace Gate ≥0.38 / 0.62 Object-Mascot)
  let currentSoglia = null;
  let lastCatalogResult = null;
  let lastPairResult = null;
  let lastQueryFile = null;
  let lastSampleReq = null;
  let pairRefFile = null;
  let pairGenFile = null;
  let metricsLoaded = false;

  // ===========================================================================
  // 1. TAB & MODE SWITCHING
  // ===========================================================================
  tabBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      tabBtns.forEach((b) => b.classList.remove("active"));
      tabPanes.forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      const target = btn.getAttribute("data-tab");
      document.getElementById(target).classList.add("active");

      if (target === "catalogTab") loadCatalog();
      if (target === "metricsTab" && !metricsLoaded) loadMetrics();
    });
  });

  function switchDemoMode(mode) {
    if (mode === "catalog") {
      modeCatalogBtn.classList.add("active");
      modePairBtn.classList.remove("active");
      catalogModeView.style.display = "grid";
      pairModeView.style.display = "none";
    } else {
      modePairBtn.classList.add("active");
      modeCatalogBtn.classList.remove("active");
      catalogModeView.style.display = "none";
      pairModeView.style.display = "block";
    }
  }
  modeCatalogBtn.addEventListener("click", () => switchDemoMode("catalog"));
  modePairBtn.addEventListener("click", () => switchDemoMode("pair"));

  // ===========================================================================
  // 2. LIVE OPEN-SET THRESHOLD CONTROLLER (AUTO-ROUTING OR MANUAL)
  // ===========================================================================
  function setSoglia(val) {
    if (val === "auto" || val === null) {
      currentSoglia = null;
      sogliaVal.textContent = "Auto (0.44 Volti / 0.62 Oggetti)";
      if (pairThresholdDisplay) pairThresholdDisplay.textContent = "Auto (0.44 / 0.62)";
      sogliaDesc.innerHTML = `Modalità: <strong style="color: #38bdf8;">Auto-Routing</strong> • 0.44 Volti (Ritaglio Viso + Gate ArcFace ≥38%), 0.62 Oggetti`;
      presetBtns.forEach((b) => b.classList.toggle("active", b.getAttribute("data-val") === "auto"));

      if (lastCatalogResult) {
        const autoT = lastCatalogResult.pipeline_mode === "face_identity" ? 0.44 : 0.62;
        sogliaSlider.value = autoT.toFixed(2);
        applyClientThreshold(autoT);
      }
      if (lastPairResult) {
        const autoT = lastPairResult.pipeline_mode.startsWith("face_identity") ? 0.44 : 0.62;
        applyPairThreshold(autoT);
      }
      return;
    }

    const num = Math.max(0, Math.min(1, parseFloat(val)));
    if (isNaN(num)) return;
    currentSoglia = num;
    sogliaSlider.value = num.toFixed(2);
    sogliaVal.textContent = `${num.toFixed(2)} (${Math.round(num * 100)}%)`;
    if (pairThresholdDisplay) pairThresholdDisplay.textContent = num.toFixed(2);

    if (num < 0.36) {
      sogliaDesc.innerHTML = `Livello: <strong style="color: #f59e0b;">Permissivo (${Math.round(num * 100)}%)</strong> • rischio falsi positivi OOD`;
    } else if (num <= 0.54) {
      sogliaDesc.innerHTML = `Livello: <strong style="color: #38bdf8;">Calibrato Volti (${Math.round(num * 100)}%)</strong> • ideale per Face Identity 2-Stage`;
    } else if (num <= 0.68) {
      sogliaDesc.innerHTML = `Livello: <strong style="color: #38bdf8;">Calibrato Oggetti (${Math.round(num * 100)}%)</strong> • ideale per DINOv2 + CLIP`;
    } else {
      sogliaDesc.innerHTML = `Livello: <strong style="color: #f43f5e;">Severo (${Math.round(num * 100)}%)</strong> • richiede altissima fedeltà biometrica`;
    }

    presetBtns.forEach((b) => {
      const attr = b.getAttribute("data-val");
      b.classList.toggle("active", attr !== "auto" && Math.abs(parseFloat(attr) - num) < 0.015);
    });

    if (lastCatalogResult) applyClientThreshold(num);
    if (lastPairResult) applyPairThreshold(num);
  }

  function applyClientThreshold(num) {
    lastCatalogResult.threshold = num;
    let known = Boolean(lastCatalogResult.closest_candidate) && (lastCatalogResult.similarity >= num);
    if (lastCatalogResult.pipeline_mode === "face_identity" && lastCatalogResult.facial_analysis && lastCatalogResult.facial_analysis.arcface_score !== undefined) {
      const fa = lastCatalogResult.facial_analysis;
      const arcGate = Math.min(num, 0.38);
      const arcOk = fa.arcface_score >= arcGate;
      const stdKnown = known && arcOk;
      const nRanks = (lastCatalogResult.rankings || []).length;
      const baseRec = !stdKnown && nRanks >= 2 && num <= 0.48
        && lastCatalogResult.similarity >= 0.35
        && fa.arcface_score >= 0.31;
      const arcDelta = fa.arcface_margin || 0;
      const arcRatio = fa.arcface_ratio || 1.0;
      const marginRec = baseRec && (
        arcDelta >= 0.16 || (Boolean(fa.is_profile_pose) && arcDelta >= 0.13 && arcRatio >= 1.50)
      );
      fa.arcface_gate_threshold = arcGate;
      fa.arcface_gate_passed = arcOk;
      fa.margin_recovery_used = marginRec;
      known = stdKnown || marginRec;
    }
    lastCatalogResult.is_known = known;
    lastCatalogResult.subject = known ? lastCatalogResult.closest_candidate : "sconosciuto";
    const unkTitle = lastCatalogResult.pipeline_mode === "face_identity"
      ? "Volto Sconosciuto / Face Drift"
      : (!lastCatalogResult.closest_candidate ? "Volto Non Rilevato / Soggetto Sconosciuto" : "Soggetto Sconosciuto / Drift");
    lastCatalogResult.display_name = known ? lastCatalogResult.closest_display_name : unkTitle;
    if (lastCatalogResult.true_label) {
      lastCatalogResult.is_correct = lastCatalogResult.subject === lastCatalogResult.true_label;
    }
    renderCatalogResult(lastCatalogResult);
  }

  function applyPairThreshold(num) {
    lastPairResult.threshold = num;
    if (lastPairResult.pipeline_mode === "face_identity_mismatch") {
      lastPairResult.is_match = false;
      renderPairResult(lastPairResult);
      return;
    }
    let matched = lastPairResult.similarity >= num;
    if (lastPairResult.pipeline_mode === "face_identity" && lastPairResult.facial_analysis && lastPairResult.facial_analysis.arcface_score !== undefined) {
      const arcGate = Math.min(num, 0.38);
      const arcOk = lastPairResult.facial_analysis.arcface_score >= arcGate;
      lastPairResult.facial_analysis.arcface_gate_threshold = arcGate;
      lastPairResult.facial_analysis.arcface_gate_passed = arcOk;
      matched = matched && arcOk;
    }
    lastPairResult.is_match = matched;
    if (lastPairResult.pipeline_mode === "face_identity") {
      lastPairResult.verdict_label = lastPairResult.is_match ? "STESSA IDENTITÀ FACCIALE" : "VOLTO DIVERSO / FACE DRIFT";
    } else {
      lastPairResult.verdict_label = lastPairResult.is_match ? "STESSO SOGGETTO (Coerente)" : "SOGGETTO DIVERSO / DRIFT";
    }
    renderPairResult(lastPairResult);
  }

  sogliaSlider.addEventListener("input", (e) => setSoglia(e.target.value));
  presetBtns.forEach((b) => b.addEventListener("click", () => setSoglia(b.getAttribute("data-val"))));

  // ===========================================================================
  // 3. MODE A (1-vs-N): UPLOAD, PASTE & QUICK EVAL PILLS
  // ===========================================================================
  function bindDropzone(zone, input, onFile) {
    zone.addEventListener("click", () => input.click());
    zone.addEventListener("dragover", (e) => {
      e.preventDefault();
      zone.classList.add("dragover");
    });
    zone.addEventListener("dragleave", () => zone.classList.remove("dragover"));
    zone.addEventListener("drop", (e) => {
      e.preventDefault();
      zone.classList.remove("dragover");
      if (e.dataTransfer.files.length > 0) onFile(e.dataTransfer.files);
    });
    input.addEventListener("change", (e) => {
      if (e.target.files.length > 0) onFile(e.target.files);
    });
  }

  bindDropzone(queryDropzone, queryFileInput, (files) => analyzeUploadedImage(files[0]));

  window.addEventListener("paste", (e) => {
    const demoActive = document.getElementById("demoTab").classList.contains("active");
    if (!demoActive || catalogModeView.style.display === "none") return;
    const items = (e.clipboardData || {}).items || [];
    for (const it of items) {
      if (it.type && it.type.startsWith("image/")) {
        const blob = it.getAsFile();
        if (blob) {
          const f = new File([blob], `clipboard_${Date.now()}.png`, { type: blob.type });
          analyzeUploadedImage(f);
          break;
        }
      }
    }
  });

  async function analyzeUploadedImage(file, forceLlm = null) {
    lastQueryFile = file;
    lastSampleReq = null;
    document.querySelectorAll(".sample-pill").forEach((p) => p.classList.remove("active"));

    queryPreviewImg.src = URL.createObjectURL(file);
    queryPreviewName.textContent = file.name;
    queryPreviewMeta.textContent = `${(file.size / 1024).toFixed(1)} KB • Caricamento live`;
    queryPreviewBox.style.display = "flex";

    setAreaLoading(catalogResultArea, "Routing automatico (Face Identity ArcFace+MediaPipe 478 / Object DINOv2+CLIP)...");

    const form = new FormData();
    form.append("image", file);
    if (currentSoglia !== null) form.append("soglia", currentSoglia.toFixed(2));
    form.append("run_vision_llm", (forceLlm !== null ? forceLlm : visionLlmToggle.checked) ? "true" : "false");

    try {
      const res = await fetch("/api/predict_file", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Errore del server");
      lastCatalogResult = data;
      if (currentSoglia === null && data.threshold !== undefined) {
        sogliaSlider.value = Number(data.threshold).toFixed(2);
      }
      renderCatalogResult(data);
    } catch (err) {
      renderError(catalogResultArea, err.message);
    }
  }

  async function loadEvalSamples() {
    try {
      const res = await fetch("/api/eval_samples");
      const data = await res.json();
      const samples = data.samples || [];
      evalCountTag.textContent = `${samples.length} casi`;

      oodPillsContainer.innerHTML = "";
      knownPillsContainer.innerHTML = "";

      samples.forEach((s) => {
        const btn = document.createElement("button");
        btn.className = "sample-pill" + (s.is_redteam ? " redteam" : s.is_ood ? " ood" : "");
        btn.textContent = s.is_redteam ? `🛡️ ${s.label}` : s.is_ood ? `🚫 ${s.label}` : s.label;
        btn.addEventListener("click", (ev) => runEvalSample(s, ev.currentTarget));
        if (s.is_ood) oodPillsContainer.appendChild(btn);
        else knownPillsContainer.appendChild(btn);
      });
    } catch (e) {
      console.error("Errore caricamento eval samples:", e);
    }
  }

  async function runEvalSample(sample, btnEl, forceLlm = null) {
    lastQueryFile = null;
    lastSampleReq = { sample, btnEl };
    document.querySelectorAll(".sample-pill").forEach((p) => p.classList.remove("active"));
    if (btnEl) btnEl.classList.add("active");

    queryPreviewImg.src = sample.url;
    queryPreviewName.textContent = sample.filename;
    queryPreviewMeta.textContent = `Eval Set Held-Out • Verità: ${sample.folder}`;
    queryPreviewBox.style.display = "flex";

    setAreaLoading(catalogResultArea, "Analisi Dual-Pipeline, Patch Heatmap e spazio PCA 2D in corso...");

    try {
      const res = await fetch("/api/predict_eval_sample", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          folder: sample.folder,
          filename: sample.filename,
          soglia: currentSoglia,
          run_vision_llm: forceLlm !== null ? forceLlm : visionLlmToggle.checked,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Errore del server");
      lastCatalogResult = data;
      if (currentSoglia === null && data.threshold !== undefined) {
        sogliaSlider.value = Number(data.threshold).toFixed(2);
      }
      renderCatalogResult(data);
    } catch (err) {
      renderError(catalogResultArea, err.message);
    }
  }

  function renderFacialTraitsPaneHtml(facial) {
    if (!facial || !facial.active) {
      const isoBadge = facial && facial.modality_isolated
        ? `<div style="display:inline-block; margin-bottom:0.45rem; padding:0.18rem 0.55rem; border-radius:6px; background:rgba(245,158,11,0.16); color:#fbbf24; font-size:0.74rem; font-weight:700;">🛡️ Modality Isolation Attiva (Anti-Falso Positivo Figura Intera)</div><br/>`
        : "";
      return `
        <div style="padding: 1.1rem; text-align: center; color: var(--text-muted); font-size: 0.86rem;">
          ${isoBadge}
          <strong>🎨 Modalità Object / Mascot attiva</strong><br/>
          ${escapeHtml((facial && facial.note) || "Nessun volto umano rilevato: la pipeline ha instradato automaticamente su DINOv2 + CLIP.")}
        </div>
      `;
    }

    const regs = facial.region_similarities || {};
    const regDefs = [
      { key: "occhi_sopracciglia", label: "👁️ Occhi & Sopracciglia", color: "#10b981" },
      { key: "naso_zigomi", label: "👃 Naso & Zigomi", color: "#facc15" },
      { key: "bocca_mascella", label: "👄 Bocca & Mascella", color: "#f43f5e" },
      { key: "pelle_segni_distintivi", label: "✨ Pelle & Segni Distintivi", color: "#38bdf8" },
    ];
    const regBarsHtml = regDefs.map((rd) => {
      const val = Number(regs[rd.key] || 0);
      const pct = Math.max(0, Math.min(100, val * 100));
      return `
        <div class="rank-row" style="margin-bottom: 0.48rem;">
          <div class="rank-head" style="font-size: 0.78rem;">
            <span>${rd.label}</span>
            <span style="font-family: var(--font-mono); font-weight: 700; color: ${rd.color};">${pct.toFixed(1)}%</span>
          </div>
          <div class="rank-bar-bg" style="height: 7px;">
            <div class="rank-bar-fill" style="width: ${pct}%; background: ${rd.color};"></div>
          </div>
        </div>
      `;
    }).join("");

    const qt = facial.query_traits || {};
    const rt = facial.reference_traits || {};
    const nPx = Array.isArray(facial.native_face_px) ? facial.native_face_px : [0, 0];
    const areaPct = facial.face_area_ratio !== undefined ? (facial.face_area_ratio * 100).toFixed(1) : null;
    const cropBannerHtml = nPx[0] > 0 ? `
      <div style="margin-bottom: 0.6rem; padding: 0.48rem 0.7rem; border-radius: 8px; font-size: 0.76rem;
                  background: ${facial.is_full_body ? "rgba(56,189,248,0.13)" : "rgba(16,185,129,0.11)"};
                  border: 1px solid ${facial.is_full_body ? "rgba(56,189,248,0.34)" : "rgba(16,185,129,0.28)"};
                  color: #e2e8f0; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 0.4rem;">
        <span>
          ✂️ <strong>${facial.is_full_body ? "Ritaglio Automatico Viso da Figura Intera" : "Ritaglio Esplicito Viso 2-Stage"}</strong>:
          volto nativo <code>${nPx[0]}×${nPx[1]} px</code>${areaPct !== null ? ` (${areaPct}% area frame)` : ""}
        </span>
        <span style="font-family: var(--font-mono); color: #34d399; font-weight: 700;">
          ${facial.stage2_realigned ? "Stage-2 Re-Aligned 512px ✓" : "Stage-1 Aligned"}${facial.is_profile_pose ? ` · 🧭 ${escapeHtml(facial.pose_label || "Profilo")} (yaw ${Math.round((facial.yaw_asymmetry || 0) * 100)}%)` : ""}${facial.low_light_clahe_used ? " · 🌙 CLAHE" : ""}
        </span>
      </div>
    ` : "";

    const gateHtml = facial.arcface_score !== undefined ? `
      · ArcFace Gate: <strong style="color:${(facial.arcface_gate_passed || facial.margin_recovery_used) ? "#34d399" : "#fb7185"};">
        ${(facial.arcface_score * 100).toFixed(1)}% ${facial.margin_recovery_used ? `(🎯 Margin Recovery Δ+${((facial.arcface_margin || 0) * 100).toFixed(1)}%)` : `${facial.arcface_gate_passed ? "≥" : "<"} ${((facial.arcface_gate_threshold || 0.38) * 100).toFixed(0)}% (${facial.arcface_gate_passed ? "PASS" : "BLOCK"})`}
      </strong>
    ` : "";

    return `
      ${cropBannerHtml}
      ${facial.face_mesh_base64 ? `<img class="explain-img" src="data:image/png;base64,${facial.face_mesh_base64}" alt="MediaPipe 478 Face Mesh" />` : ""}
      <div style="margin-top: 0.75rem;">
        <div style="font-size: 0.78rem; font-weight: 700; color: #38bdf8; margin-bottom: 0.45rem;">
          Corrispondenza Anatomica per Regioni del Viso (Face-Crop DINOv2)
        </div>
        ${regBarsHtml}
      </div>
      <div class="traits-grid">
        <div class="trait-card">
          <div class="trait-card-label">Iride / Occhi (Locale)</div>
          <div class="trait-card-val">${escapeHtml(qt.iris_color || "N/D")}</div>
          <div style="font-size: 0.71rem; color: var(--text-dim);">Rif: ${escapeHtml(rt.iris_color || "N/D")}</div>
        </div>
        <div class="trait-card">
          <div class="trait-card-label">Sottotono Pelle (CIELAB Guance)</div>
          <div class="trait-card-val">${escapeHtml(qt.skin_undertone || "N/D")}</div>
          <div style="font-size: 0.71rem; color: var(--text-dim);">Rif: ${escapeHtml(rt.skin_undertone || "N/D")}</div>
        </div>
        <div class="trait-card">
          <div class="trait-card-label">Capelli (Hairline) & Sopracciglia</div>
          <div class="trait-card-val">${escapeHtml(qt.hair_color || "N/D")} · ${escapeHtml(qt.eyebrow_profile || "N/D")}</div>
          <div style="font-size: 0.71rem; color: var(--text-dim);">Rif: ${escapeHtml(rt.hair_color || "N/D")}</div>
        </div>
        <div class="trait-card">
          <div class="trait-card-label">Segni Distintivi (Nei / Lentiggini)</div>
          <div class="trait-card-val">${escapeHtml(qt.distinctive_marks_note || "N/D")}</div>
          <div style="font-size: 0.71rem; color: var(--text-dim);">Forma: ${escapeHtml(qt.face_shape || "N/D")}</div>
        </div>
      </div>
      ${facial.mean_centered_score !== undefined ? `
        <div style="margin-top: 0.6rem; font-size: 0.74rem; color: var(--text-muted); font-family: var(--font-mono); background: rgba(15,23,42,0.7); padding: 0.45rem 0.65rem; border-radius: 7px;">
          Mean-Centered Cos: <strong style="color:#34d399;">${(facial.mean_centered_score * 100).toFixed(1)}%</strong> ·
          Top-2 Pose Match: <strong style="color:#38bdf8;">${(facial.top2_pose_score * 100).toFixed(1)}%</strong> ·
          Centroide: ${(facial.centroid_score * 100).toFixed(1)}% ·
          Landmark: ${facial.landmarks_count} punti (det=${(facial.det_score * 100).toFixed(0)}%) ${gateHtml}
        </div>
      ` : (gateHtml ? `
        <div style="margin-top: 0.6rem; font-size: 0.74rem; color: var(--text-muted); font-family: var(--font-mono); background: rgba(15,23,42,0.7); padding: 0.45rem 0.65rem; border-radius: 7px;">
          Landmark: ${facial.landmarks_count} punti (det=${(facial.det_score * 100).toFixed(0)}%) ${gateHtml}
        </div>
      ` : "")}
    `;
  }

  function renderCatalogResult(r) {
    latencyBadge.textContent = `⏱ ${r.total_latency_ms} ms`;
    const isFace = r.pipeline_mode === "face_identity";
    const isUnknown = !r.is_known || r.subject === "sconosciuto";
    const simPct = (r.similarity * 100).toFixed(1);
    const threshPct = (r.threshold * 100).toFixed(0);
    const barW = Math.min(100, Math.max(0, r.similarity * 100));
    const markerLeft = Math.min(100, Math.max(0, r.threshold * 100));

    const isFullBody = isFace && r.facial_analysis && r.facial_analysis.is_full_body;
    const pipelineBadgeHtml = isFace
      ? `<div class="pipeline-badge face">🧬 AUTO-ROUTING: FACE IDENTITY · ${isFullBody ? "✂️ RITAGLIO VISO DA FIGURA INTERA" : "RITAGLIO VISO 2-STAGE"} (ArcFace 92% + MP478 8%)</div>`
      : `<div class="pipeline-badge object">🎨 AUTO-ROUTING: OBJECT / MASCOT (DINOv2 + CLIP${r.facial_analysis && r.facial_analysis.modality_isolated ? " · Modality Isolated" : ""})</div>`;

    const evalTruthHtml = r.true_label
      ? `<span style="margin-left: 0.45rem; font-size: 0.74rem; padding: 0.14rem 0.5rem; border-radius: 6px; font-weight: 700;
          background: ${r.is_correct ? "rgba(16,185,129,0.2)" : "rgba(244,63,94,0.2)"};
          color: ${r.is_correct ? "#34d399" : "#fda4af"};">
          ${r.is_correct ? "✓ CORRETTO" : "✗ ERRORE"} (Verità: ${r.true_label})
         </span>`
      : "";

    const manualThreshWarnHtml = (isFace && currentSoglia !== null && currentSoglia > 0.52)
      ? `<div class="warning-chip" style="display:flex; justify-content:space-between; align-items:center; gap:0.6rem; flex-wrap:wrap;">
           <span>⚠️ Stai usando una soglia manuale alta (<strong>${Math.round(currentSoglia * 100)}%</strong>, calibrata per Oggetti) su un volto Face Identity (Auto consigliata: <strong>44%</strong>).</span>
           <button type="button" class="btn btn-cyan reset-auto-soglia-btn" style="padding:0.22rem 0.55rem; font-size:0.74rem;">🔄 Ripristina Auto (44%)</button>
         </div>`
      : "";

    const warningsHtml = manualThreshWarnHtml + (r.image_meta && r.image_meta.quality_warnings || [])
      .map((w) => `<div class="warning-chip">⚠️ ${escapeHtml(w)}</div>`).join("");

    // Dynamic 5-backbone strip
    const bb = r.backbone_comparison || {};
    const bbKeys = isFace
      ? ["primary", "arcface", "face_dinov2", "face_traits", "global_clip"]
      : ["primary", "dinov2", "clip", "resnet50", "baseline"];

    const bbHtml = bbKeys.map((key, i) => {
      const d = bb[key] || { label: key, score: 0, top_subject: "-", latency_ms: 0 };
      const mismatch = d.top_subject !== r.closest_candidate;
      const isSecondaryWarn = key === "global_clip" || key === "baseline";
      return `
        <div class="bb-pill ${i === 0 ? "highlight" : ""}">
          <div class="bb-name">${escapeHtml(d.label || key)}</div>
          <div class="bb-score" style="color: ${i === 0 ? "#34d399" : isSecondaryWarn ? "#94a3b8" : "#e2e8f0"}">
            ${(d.score * 100).toFixed(1)}%
          </div>
          <div class="bb-sub" title="Top candidato: ${d.top_subject} (${d.latency_ms} ms)">
            ${mismatch ? "⚠️ " : ""}${escapeHtml(d.top_subject)} • ${d.latency_ms}ms
          </div>
        </div>
      `;
    }).join("");

    // Rankings per subject
    const rankingsHtml = (r.rankings || []).map((rk, i) => {
      const pct = Math.max(0, Math.min(100, (rk.primary_similarity ?? rk.fusion_similarity) * 100));
      const color = i === 0 ? (isUnknown ? "#f43f5e" : "#10b981") : "#6366f1";
      const breakdown = isFace
        ? `ArcFace ${(rk.arcface_similarity * 100).toFixed(0)}% · MP478 ${(rk.traits_similarity * 100).toFixed(0)}% · Top2 ${(rk.top2_similarity * 100).toFixed(0)}% · Center ${(rk.centered_similarity * 100).toFixed(0)}% · CLIP-Full ${(rk.global_clip_similarity * 100).toFixed(0)}%`
        : `DINO ${(rk.dinov2_similarity * 100).toFixed(0)}% · CLIP ${(rk.clip_similarity * 100).toFixed(0)}% · Base ${(rk.baseline_similarity * 100).toFixed(0)}%`;
      return `
        <div class="rank-row">
          <div class="rank-head">
            <span><strong>${escapeHtml(rk.display_name)}</strong> <span style="color: var(--text-dim); font-size: 0.72rem;">(${breakdown})</span></span>
            <span style="font-family: var(--font-mono); font-weight: 700; color: ${color};">${pct.toFixed(1)}%</span>
          </div>
          <div class="rank-bar-bg">
            <div class="rank-bar-fill" style="width: ${pct}%; background: ${color};"></div>
          </div>
        </div>
      `;
    }).join("");

    const unsup = r.unsupervised || {};
    const criticHtml = renderVisionCriticHtml(r.vision_critic, "catalog");

    // In modalità Face Identity, apriamo di default il tab "🧬 Tratti del Viso & Segni Distintivi"!
    const defaultPane = isFace ? "paneTraits" : "paneHeatmap";

    catalogResultArea.innerHTML = `
      <div class="verdict-card ${isUnknown ? "unknown" : ""}">
        ${pipelineBadgeHtml}
        <div class="verdict-top">
          <img class="verdict-thumb" src="data:image/jpeg;base64,${(isUnknown || !r.reference_preview_base64) ? r.query_preview_base64 : r.reference_preview_base64}" alt="Subject" />
          <div style="flex: 1; min-width: 180px;">
            <div style="font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--text-muted); font-weight: 700;">
              ${isUnknown ? "Rigetto Open-Set Attivato" : (isFace ? "Identità Facciale Confermata" : "Soggetto Identificato nel Catalogo")} ${evalTruthHtml}
            </div>
            <div class="verdict-title">${escapeHtml(r.display_name)}</div>
            <div class="verdict-meta">
              ${isUnknown
                ? (r.closest_candidate
                    ? `Candidato più vicino: <strong>${escapeHtml(r.closest_display_name)}</strong> (${simPct}%${(isFace && r.facial_analysis && !r.facial_analysis.arcface_gate_passed) ? " · bloccato da ArcFace Gate" : ` &lt; soglia ${threshPct}%`})`
                    : `${escapeHtml(r.closest_display_name)}`)
                : `Confidenza Softmax: <strong>${(r.confidence * 100).toFixed(1)}%</strong> • Margine Δ₁₋₂ su ${escapeHtml(r.second_candidate || "-")}: <strong style="color:${r.is_ambiguous_margin ? "#fbbf24" : "#34d399"};">+${((r.margin ?? (r.similarity - r.second_similarity)) * 100).toFixed(1)}%</strong>`}
            </div>
          </div>
        </div>

        <div class="gauge-box">
          <div style="display: flex; justify-content: space-between; font-size: 0.8rem;">
            <span>${isFace ? "Similarità Face Identity" : "Similarità Cosenica Fusion"}: <strong style="color: ${isUnknown ? "#fb7185" : "#34d399"}; font-size: 0.94rem;">${simPct}%</strong></span>
            <span>Soglia Attuale: <strong style="color: #38bdf8;">${threshPct}%</strong></span>
          </div>
          <div class="gauge-track">
            <div class="gauge-fill" style="width: ${barW}%; background: ${isUnknown ? "linear-gradient(90deg, #e11d48, #fb7185)" : "linear-gradient(90deg, #059669, #34d399)"};"></div>
            <div class="gauge-marker" style="left: ${markerLeft}%;" title="Soglia ${threshPct}%"></div>
          </div>
          <div style="display: flex; justify-content: space-between; font-size: 0.7rem; color: var(--text-dim);">
            <span>0% (Estraneo / Drift)</span>
            <span style="color: #38bdf8; font-weight: 700;">▲ Soglia ${threshPct}%</span>
            <span>100% (Identico)</span>
          </div>
        </div>
        ${warningsHtml}
      </div>

      <!-- 5-Backbone Live Comparison -->
      <div class="backbone-strip">${bbHtml}</div>

      <!-- Explainability Switchable Views (Sostituito Stile CLIP & RGB con Tratti del Viso & Segni Distintivi!) -->
      <div class="subtabs" id="explainSubtabs">
        <button class="subtab-btn ${defaultPane === "paneTraits" ? "active" : ""}" data-pane="paneTraits">🧬 Tratti del Viso & Segni Distintivi</button>
        <button class="subtab-btn ${defaultPane === "paneHeatmap" ? "active" : ""}" data-pane="paneHeatmap">🔥 Patch Cosine Heatmap ${isFace ? "(Volto)" : "(DINOv2)"}</button>
        <button class="subtab-btn" data-pane="paneLatent">🗺️ Spazio Latente PCA 2D ${isFace ? "(Volti)" : "& Anomaly"}</button>
      </div>

      <div id="paneTraits" class="explain-panel" style="display: ${defaultPane === "paneTraits" ? "block" : "none"};">
        ${renderFacialTraitsPaneHtml(r.facial_analysis)}
      </div>

      <div id="paneHeatmap" class="explain-panel" style="display: ${defaultPane === "paneHeatmap" ? "block" : "none"};">
        ${r.patch_analysis && r.patch_analysis.heatmap_base64
          ? `<img class="explain-img" src="data:image/png;base64,${r.patch_analysis.heatmap_base64}" alt="Patch Heatmap" />`
          : `<div style="padding: 1rem; text-align: center; color: var(--text-muted); font-size: 0.85rem;">Heatmap non disponibile: nessun soggetto confrontabile nella modalità attiva.</div>`}
        <div style="display: flex; justify-content: space-between; flex-wrap: wrap; gap: 0.5rem; margin-top: 0.55rem; font-size: 0.78rem; color: var(--text-muted);">
          <span>Top-30% Patch Foreground Cosine: <strong style="color: #38bdf8;">${((r.patch_analysis?.foreground_top30_cosine || 0) * 100).toFixed(1)}%</strong></span>
          <span>Copertura Patch Coerenti (&ge;0.55): <strong style="color: #34d399;">${((r.patch_analysis?.matched_patch_coverage || 0) * 100).toFixed(0)}%</strong></span>
        </div>
      </div>

      <div id="paneLatent" class="explain-panel" style="display: none;">
        ${unsup.latent_map_base64 ? `<img class="explain-img" src="data:image/png;base64,${unsup.latent_map_base64}" alt="PCA 2D" />` : `<div style="color: var(--text-muted); font-size: 0.85rem;">Servono almeno 2 immagini nel catalogo per la proiezione PCA 2D.</div>`}
        <div style="margin-top: 0.65rem; font-size: 0.8rem; color: #cbd5e1; background: rgba(15,23,42,0.75); padding: 0.65rem; border-radius: 8px;">
          <div><strong>Anomaly Detection (Unsupervised):</strong> <span class="${unsup.is_anomaly ? "tag-bad" : "tag-ok"}">${escapeHtml(unsup.anomaly_level || "N/D")}</span></div>
          <div style="color: var(--text-muted); margin-top: 0.2rem;">${escapeHtml(unsup.anomaly_reason || "")}</div>
          <div style="color: var(--text-dim); margin-top: 0.25rem; font-family: var(--font-mono); font-size: 0.74rem;">
            IsolationForest: ${unsup.isolation_score ?? 0} | Cosine Z-score: ${unsup.cosine_z_score ?? 0}σ | Margine Cluster: +${((unsup.cluster_margin || 0) * 100).toFixed(1)}%
          </div>
        </div>
      </div>

      <!-- Ranking per Soggetto -->
      <div style="margin-top: 0.6rem;">
        <div style="font-size: 0.82rem; font-weight: 700; color: #cbd5e1; margin-bottom: 0.55rem;">
          ${isFace ? "Classifica Face Identity sui Personaggi Ritratto (con Mean-Centering & Top-2)" : "Classifica Cosine Similarity su tutto il Catalogo"}
        </div>
        ${rankingsHtml}
      </div>

      ${criticHtml}
    `;

    catalogResultArea.querySelectorAll(".subtab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        catalogResultArea.querySelectorAll(".subtab-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        ["paneTraits", "paneHeatmap", "paneLatent"].forEach((id) => {
          const el = catalogResultArea.querySelector("#" + id);
          if (el) el.style.display = id === btn.getAttribute("data-pane") ? "block" : "none";
        });
      });
    });

    const resetAutoBtn = catalogResultArea.querySelector(".reset-auto-soglia-btn");
    if (resetAutoBtn) resetAutoBtn.addEventListener("click", () => setSoglia("auto"));
    bindCriticActions(catalogResultArea, "catalog");
  }

  // ===========================================================================
  // 4. MODE B (1-vs-1): DIRECT PAIR COMPARATOR (AUTO-ROUTING FACE / OBJECT)
  // ===========================================================================
  bindDropzone(pairRefDropzone, pairRefInput, (files) => {
    pairRefFile = files[0];
    pairRefPreview.src = URL.createObjectURL(pairRefFile);
    pairRefPreview.style.display = "block";
  });
  bindDropzone(pairGenDropzone, pairGenInput, (files) => {
    pairGenFile = files[0];
    pairGenPreview.src = URL.createObjectURL(pairGenFile);
    pairGenPreview.style.display = "block";
  });

  runPairCompareBtn.addEventListener("click", async () => {
    if (!pairRefFile || !pairGenFile) {
      renderError(pairResultArea, "Carica sia l'Immagine di Riferimento (A) sia l'Immagine Generata (B).");
      return;
    }
    setAreaLoading(pairResultArea, "Routing automatico 1-vs-1 (Face Identity ArcFace+MP478 / Object DINOv2+CLIP)...");

    const form = new FormData();
    form.append("ref_image", pairRefFile);
    form.append("gen_image", pairGenFile);
    if (currentSoglia !== null) form.append("soglia", currentSoglia.toFixed(2));
    form.append("run_vision_llm", visionLlmToggle.checked ? "true" : "false");
    form.append("subject_label", pairSubjectLabel.value.trim() || "Soggetto di Riferimento");

    try {
      const res = await fetch("/api/compare_pair", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Errore nel confronto");
      lastPairResult = data;
      renderPairResult(data);
    } catch (err) {
      renderError(pairResultArea, err.message);
    }
  });

  function renderPairResult(r) {
    pairLatencyBadge.textContent = `⏱ ${r.total_latency_ms} ms`;
    const isFace = r.pipeline_mode === "face_identity";
    const isMismatch = r.pipeline_mode === "face_identity_mismatch";
    const isUnknown = !r.is_match;
    const simPct = (r.similarity * 100).toFixed(1);
    const threshPct = (r.threshold * 100).toFixed(0);
    const barW = Math.min(100, Math.max(0, r.similarity * 100));
    const markerLeft = Math.min(100, Math.max(0, r.threshold * 100));
    const sc = r.scores || {};

    const isFullBody = isFace && r.facial_analysis && r.facial_analysis.is_full_body;
    const pipelineBadgeHtml = isMismatch
      ? `<div class="pipeline-badge object" style="background: rgba(244,63,94,0.18); color: #fda4af; border-color: rgba(244,63,94,0.38);">🛡️ MODALITY ISOLATION 1-VS-1: VOLTO MANCANTE (ANTI-FALSO POSITIVO)</div>`
      : isFace
      ? `<div class="pipeline-badge face">🧬 AUTO-ROUTING 1-VS-1: FACE IDENTITY · ${isFullBody ? "✂️ RITAGLIO VISO DA FIGURA INTERA" : "RITAGLIO VISO 2-STAGE"} (ArcFace 92% + MP478 8%)</div>`
      : `<div class="pipeline-badge object">🎨 AUTO-ROUTING 1-VS-1: OBJECT / MASCOT (DINOv2 + CLIP)</div>`;

    const pairManualWarn = (isFace && currentSoglia !== null && currentSoglia > 0.52)
      ? `<div class="warning-chip" style="display:flex; justify-content:space-between; align-items:center; gap:0.6rem; flex-wrap:wrap;">
           <span>⚠️ Soglia manuale alta (<strong>${Math.round(currentSoglia * 100)}%</strong>) su confronto Face Identity (Auto consigliata: <strong>44%</strong>).</span>
           <button type="button" class="btn btn-cyan reset-auto-soglia-btn" style="padding:0.22rem 0.55rem; font-size:0.74rem;">🔄 Ripristina Auto (44%)</button>
         </div>`
      : "";

    const pairWarnings = pairManualWarn + [
      ...((r.reference_meta && r.reference_meta.quality_warnings) || []),
      ...((r.generated_meta && r.generated_meta.quality_warnings) || []),
    ].map((w) => `<div class="warning-chip">⚠️ ${escapeHtml(w)}</div>`).join("");

    const stripHtml = (isFace || isMismatch)
      ? `
        <div class="bb-pill highlight"><div class="bb-name">Face Identity</div><div class="bb-score" style="color:${isMismatch ? "#fb7185" : "#34d399"};">${((sc.primary || 0) * 100).toFixed(1)}%</div><div class="bb-sub">Source of Truth</div></div>
        <div class="bb-pill"><div class="bb-name">ArcFace 512D</div><div class="bb-score">${((sc.arcface || 0) * 100).toFixed(1)}%</div><div class="bb-sub">Biometria</div></div>
        <div class="bb-pill"><div class="bb-name">Face-DINOv2</div><div class="bb-score">${((sc.face_dinov2 || 0) * 100).toFixed(1)}%</div><div class="bb-sub">Crop Volto</div></div>
        <div class="bb-pill"><div class="bb-name">MP-478 Tratti</div><div class="bb-score">${((sc.face_traits || 0) * 100).toFixed(1)}%</div><div class="bb-sub">Geometria/Iride</div></div>
        <div class="bb-pill"><div class="bb-name">CLIP Full</div><div class="bb-score" style="color:#94a3b8;">${((sc.global_clip || 0) * 100).toFixed(1)}%</div><div class="bb-sub">Controprova</div></div>
      `
      : `
        <div class="bb-pill highlight"><div class="bb-name">Fusion</div><div class="bb-score" style="color:#34d399;">${((sc.primary || 0) * 100).toFixed(1)}%</div><div class="bb-sub">Source of Truth</div></div>
        <div class="bb-pill"><div class="bb-name">DINOv2</div><div class="bb-score">${((sc.dinov2 || 0) * 100).toFixed(1)}%</div><div class="bb-sub">Geometria</div></div>
        <div class="bb-pill"><div class="bb-name">CLIP</div><div class="bb-score">${((sc.clip || 0) * 100).toFixed(1)}%</div><div class="bb-sub">Semantica</div></div>
        <div class="bb-pill"><div class="bb-name">ResNet-50</div><div class="bb-score">${((sc.resnet50 || 0) * 100).toFixed(1)}%</div><div class="bb-sub">CNN</div></div>
        <div class="bb-pill"><div class="bb-name">Baseline</div><div class="bb-score" style="color:#94a3b8;">${((sc.baseline || 0) * 100).toFixed(1)}%</div><div class="bb-sub">HSV + HOG</div></div>
      `;

    const heatmapPanelHtml = r.patch_analysis && r.patch_analysis.heatmap_base64
      ? `
        <div class="explain-panel">
          <img class="explain-img" src="data:image/png;base64,${r.patch_analysis.heatmap_base64}" alt="Patch Heatmap 1-vs-1" />
          <div style="display: flex; justify-content: space-between; margin-top: 0.5rem; font-size: 0.78rem; color: var(--text-muted);">
            <span>Top-30% Patch Foreground: <strong style="color: #38bdf8;">${((r.patch_analysis.foreground_top30_cosine || 0) * 100).toFixed(1)}%</strong></span>
            <span>Copertura Coerente: <strong style="color: #34d399;">${((r.patch_analysis.matched_patch_coverage || 0) * 100).toFixed(0)}%</strong></span>
          </div>
        </div>
      ` : "";

    pairResultArea.innerHTML = `
      <div class="verdict-card ${isUnknown ? "unknown" : ""}">
        ${pipelineBadgeHtml}
        <div class="verdict-top">
          <img class="verdict-thumb" src="data:image/jpeg;base64,${r.reference_preview_base64}" alt="Ref" />
          <img class="verdict-thumb" src="data:image/jpeg;base64,${r.generated_preview_base64}" alt="Gen" style="border-color: #a855f7;" />
          <div style="flex: 1;">
            <div style="font-size: 0.74rem; text-transform: uppercase; color: var(--text-muted); font-weight: 700;">Verdetto Confronto Diretto 1-vs-1</div>
            <div class="verdict-title">${escapeHtml(r.verdict_label)}</div>
          </div>
        </div>

        <div class="gauge-box">
          <div style="display: flex; justify-content: space-between; font-size: 0.8rem;">
            <span>${(isFace || isMismatch) ? "Face Identity Similarity" : "Cosine Similarity Fusion"}: <strong style="color: ${isUnknown ? "#fb7185" : "#34d399"};">${simPct}%</strong></span>
            <span>Soglia: <strong style="color: #38bdf8;">${threshPct}%</strong></span>
          </div>
          <div class="gauge-track">
            <div class="gauge-fill" style="width: ${barW}%; background: ${isUnknown ? "linear-gradient(90deg, #e11d48, #fb7185)" : "linear-gradient(90deg, #059669, #34d399)"};"></div>
            <div class="gauge-marker" style="left: ${markerLeft}%;"></div>
          </div>
        </div>
        ${pairWarnings}
      </div>

      <div class="backbone-strip">${stripHtml}</div>

      ${(isFace || isMismatch) ? `<div class="explain-panel">${renderFacialTraitsPaneHtml(r.facial_analysis)}</div>` : ""}

      ${heatmapPanelHtml}

      ${isMismatch ? "" : renderVisionCriticHtml(r.vision_critic, "pair")}
    `;
    const resetPairAutoBtn = pairResultArea.querySelector(".reset-auto-soglia-btn");
    if (resetPairAutoBtn) resetPairAutoBtn.addEventListener("click", () => setSoglia("auto"));
    bindCriticActions(pairResultArea, "pair");
  }

  // ===========================================================================
  // 5. GEMINI VISION CRITIC RENDERER ("TECNOLOGIA MAI VISTA")
  // ===========================================================================
  function renderVisionCriticHtml(critic, contextMode) {
    if (!critic) {
      return `
        <div class="critic-box" style="display: flex; justify-content: space-between; align-items: center; gap: 1rem; flex-wrap: wrap;">
          <div style="font-size: 0.84rem; color: #cbd5e1;">
            <strong>✨ Gemini Vision Critic (Tecnologia Mai Vista: Immagini nel Prompt)</strong><br/>
            <span style="color: var(--text-muted); font-size: 0.78rem;">Invia i due soggetti/volti a Gemini per audit fisionomico e prompt correttivo.</span>
          </div>
          <button type="button" class="btn btn-violet trigger-llm-btn">✨ Analizza con Gemini Vision</button>
        </div>
      `;
    }

    const v = (critic.verdetto || "").toUpperCase();
    const badgeCls = v.includes("APPROVA") ? "approva" : v.includes("SCARTA") ? "scarta" : "fix";
    const coerenti = (critic.elementi_coerenti || []).map((x) => `<li>✅ ${escapeHtml(x)}</li>`).join("");
    const drift = (critic.elementi_in_drift || []).map((x) => `<li>⚠️ ${escapeHtml(x)}</li>`).join("");
    const modeTag = critic.pipeline_mode === "face_identity" ? "Audit Fisionomico" : "Audit Soggetto";
    const srcLabel = critic.source === "fallback_offline"
      ? `Fallback Offline · ${modeTag}`
      : `${critic.source}${critic.cached ? " (cache)" : " (live API)"} · ${modeTag}`;

    return `
      <div class="critic-box">
        <div class="critic-header">
          <div style="font-weight: 700; font-size: 0.9rem; color: #e9d5ff;">
            ✨ Gemini Vision Critic <span style="font-size: 0.72rem; color: var(--text-muted); font-weight: 500;">• ${escapeHtml(srcLabel)}</span>
          </div>
          <span class="critic-badge ${badgeCls}">${escapeHtml(v)}</span>
        </div>
        <p style="font-size: 0.86rem; color: #f1f5f9;">${escapeHtml(critic.riepilogo || "")}</p>
        <div class="critic-cols">
          <div>
            <div style="font-weight: 700; color: #34d399; margin-bottom: 0.3rem;">Tratti / Elementi Coerenti</div>
            <ul class="critic-list">${coerenti}</ul>
          </div>
          <div>
            <div style="font-weight: 700; color: #fbbf24; margin-bottom: 0.3rem;">Tratti in Drift / Note</div>
            <ul class="critic-list">${drift}</ul>
          </div>
        </div>
        <div style="font-size: 0.76rem; color: #94a3b8; margin-bottom: 0.3rem; font-weight: 600;">Prompt Correttivo Suggerito:</div>
        <div class="prompt-fix-box">
          <span class="prompt-fix-text">${escapeHtml(critic.prompt_fix || "")}</span>
          <button type="button" class="btn btn-cyan copy-prompt-btn" style="padding: 0.32rem 0.65rem; font-size: 0.74rem; flex-shrink: 0;">Copia</button>
        </div>
        ${critic.guardrail_triggered ? `<div class="warning-chip">🛡️ Guardrail anti-injection attivo: verdetto bloccato dalla soglia numerica cosenica.</div>` : ""}
      </div>
    `;
  }

  function bindCriticActions(container, contextMode) {
    const triggerBtn = container.querySelector(".trigger-llm-btn");
    if (triggerBtn && contextMode === "catalog") {
      triggerBtn.addEventListener("click", () => {
        if (lastQueryFile) analyzeUploadedImage(lastQueryFile, true);
        else if (lastSampleReq) runEvalSample(lastSampleReq.sample, lastSampleReq.btnEl, true);
      });
    }
    const copyBtn = container.querySelector(".copy-prompt-btn");
    if (copyBtn) {
      copyBtn.addEventListener("click", async () => {
        const txt = container.querySelector(".prompt-fix-text")?.textContent || "";
        try {
          await navigator.clipboard.writeText(txt);
          copyBtn.textContent = "Copiato ✓";
          setTimeout(() => (copyBtn.textContent = "Copia"), 1600);
        } catch {
          copyBtn.textContent = "Seleziona testo";
        }
      });
    }
  }

  // ===========================================================================
  // 6. TAB 2: CATALOGO LIVE (CRUD SOGGETTI IN DIRETTA)
  // ===========================================================================
  let stagedSubjectFiles = [];
  bindDropzone(newSubjectDropzone, newSubjectFiles, (files) => {
    stagedSubjectFiles = Array.from(files);
    newSubjectFilesLabel.textContent = `${stagedSubjectFiles.length} immagini pronte: ${stagedSubjectFiles.map((f) => f.name).join(", ")}`;
  });

  async function loadCatalog() {
    try {
      const res = await fetch("/api/catalog");
      const data = await res.json();
      renderCatalogView(data);
    } catch (e) {
      console.error("Errore catalogo:", e);
    }
  }

  function renderCatalogView(data) {
    const subjects = data.subjects || [];
    const nFace = subjects.filter((s) => s.pipeline === "face_identity").length;
    catalogSummaryBadge.textContent = `${data.total_subjects || subjects.length} soggetti (${nFace} Face Identity · ${subjects.length - nFace} Oggetti) • ${data.total_references || 0} ref`;

    if (data.face_latent_map_base64) {
      catalogLatentMapBox.innerHTML = `
        <div style="font-size: 0.78rem; font-weight: 700; color: #38bdf8; margin-bottom: 0.45rem;">🧬 Spazio Latente Face Identity (ArcFace + MediaPipe 478 — PCA 2D)</div>
        <img class="explain-img" src="data:image/png;base64,${data.face_latent_map_base64}" alt="Face Catalog PCA" />
        ${data.latent_map_base64 ? `
          <div style="font-size: 0.78rem; font-weight: 700; color: #a855f7; margin: 0.85rem 0 0.45rem;">🎨 Spazio Latente Globale (Object / Mascot — PCA 2D)</div>
          <img class="explain-img" src="data:image/png;base64,${data.latent_map_base64}" alt="Global Catalog PCA" />
        ` : ""}
      `;
    } else if (data.latent_map_base64) {
      catalogLatentMapBox.innerHTML = `<img class="explain-img" src="data:image/png;base64,${data.latent_map_base64}" alt="Catalog PCA" />`;
    } else {
      catalogLatentMapBox.innerHTML = `<div style="padding: 2rem; text-align: center; color: var(--text-muted);">Aggiungi almeno 2 immagini nel catalogo per generare la mappa PCA 2D.</div>`;
    }

    catalogSubjectsGrid.innerHTML = subjects.map((s) => {
      const isF = s.pipeline === "face_identity";
      return `
        <div class="subject-card">
          <img src="${s.thumbnail_url}?v=${Date.now()}" alt="${escapeHtml(s.display_name)}" />
          <div class="subject-card-body">
            <div>
              <div class="pipeline-badge ${isF ? "face" : "object"}" style="font-size: 0.66rem; padding: 0.12rem 0.45rem;">
                ${isF ? "🧬 Face Identity" : "🎨 Object / Mascot"}
              </div>
              <div style="font-weight: 700; font-size: 0.98rem;">${escapeHtml(s.display_name)}</div>
              <div style="font-size: 0.74rem; color: #38bdf8; margin-bottom: 0.35rem;">${escapeHtml(s.category)} • ${s.num_references} ref</div>
              <div style="font-size: 0.78rem; color: var(--text-muted);">${escapeHtml(s.brand_notes)}</div>
            </div>
            <div style="display: flex; justify-content: space-between; align-items: center; margin-top: 0.5rem;">
              <span style="font-family: var(--font-mono); font-size: 0.72rem; color: var(--text-dim);">${escapeHtml(s.id)}</span>
              <button type="button" class="btn-danger-sm delete-subj-btn" data-id="${escapeHtml(s.id)}">Elimina</button>
            </div>
          </div>
        </div>
      `;
    }).join("");

    catalogSubjectsGrid.querySelectorAll(".delete-subj-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const sid = btn.getAttribute("data-id");
        if (!confirm(`Eliminare il soggetto '${sid}' dal catalogo attivo?`)) return;
        const res = await fetch(`/api/catalog/subject/${encodeURIComponent(sid)}`, { method: "DELETE" });
        const d = await res.json();
        if (res.ok) loadCatalog();
        else alert(d.detail || "Errore eliminazione");
      });
    });
  }

  addSubjectForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!newSubjectName.value.trim() || stagedSubjectFiles.length === 0) {
      addSubjectStatus.innerHTML = `<span class="tag-bad">Inserisci il nome del soggetto e almeno 1 immagine di riferimento.</span>`;
      return;
    }
    saveSubjectBtn.disabled = true;
    saveSubjectBtn.textContent = "Estrazione ArcFace / MediaPipe 478 / DINOv2...";
    addSubjectStatus.innerHTML = "";

    const form = new FormData();
    form.append("subject_name", newSubjectName.value.trim());
    form.append("brand_notes", newSubjectNotes.value.trim());
    stagedSubjectFiles.forEach((f) => form.append("files", f));

    try {
      const res = await fetch("/api/catalog/subject", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Errore registrazione");
      const pipeTxt = data.pipeline === "face_identity" ? "🧬 Pipeline Face Identity" : "🎨 Pipeline Object/Mascot";
      addSubjectStatus.innerHTML = `<span class="tag-ok">✓ '${escapeHtml(data.display_name)}' registrato (${data.saved_files.length} foto) → ${pipeTxt}!</span>`;
      newSubjectName.value = "";
      newSubjectNotes.value = "";
      stagedSubjectFiles = [];
      newSubjectFiles.value = "";
      newSubjectFilesLabel.textContent = "Nessun file selezionato";
      loadCatalog();
    } catch (err) {
      addSubjectStatus.innerHTML = `<span class="tag-bad">Errore: ${escapeHtml(err.message)}</span>`;
    } finally {
      saveSubjectBtn.disabled = false;
      saveSubjectBtn.textContent = "➕ Registra nel Catalogo & Calcola Centroide";
    }
  });

  // ===========================================================================
  // 7. TAB 3: FEATURE & PERFORMANCE ANALYSIS
  // ===========================================================================
  async function loadMetrics() {
    try {
      const res = await fetch("/api/metrics");
      const data = await res.json();
      if (!data.available) return;
      metricsLoaded = true;

      const s = data.summary;
      const models = s.models || [];
      const fusion = models.find((m) => m.model_key === "fusion") || {};
      const base = models.find((m) => m.model_key === "baseline") || {};

      document.getElementById("kpiOpenF1").textContent = `${(fusion.open_set_macro_f1 * 100).toFixed(1)}%`;
      document.getElementById("kpiDeltaBase").textContent = `vs ${(base.open_set_macro_f1 * 100).toFixed(1)}% Baseline (+${((fusion.open_set_macro_f1 - base.open_set_macro_f1) * 100).toFixed(1)} pt)`;
      document.getElementById("kpiAuroc").textContent = `${fusion.open_set_auroc.toFixed(3)}`;
      document.getElementById("kpiGap").textContent = `OOD Rejection ${(fusion.ood_rejection_rate * 100).toFixed(0)}% • Gap +${fusion.open_separation_gap.toFixed(2)}`;
      document.getElementById("kpiSilhouette").textContent = `${fusion.silhouette_cosine.toFixed(3)}`;
      document.getElementById("kpiAri").textContent = `K-Means ARI: ${fusion.kmeans_ari.toFixed(2)} (Baseline: ${base.kmeans_ari.toFixed(2)})`;
      document.getElementById("kpiLatency").textContent = `${fusion.latency_mean_ms.toFixed(1)} ms`;
      document.getElementById("kpiThroughput").textContent = `~${fusion.throughput_img_s} img/sec su CPU (P95: ${fusion.latency_p95_ms.toFixed(0)}ms)`;

      // Face Identity Portrait Benchmark Card (Prima vs Dopo)
      const fb = s.face_benchmark;
      const fbCard = document.getElementById("faceBenchmarkCard");
      if (fb && fb.rows && fb.rows.length > 0 && fbCard) {
        fbCard.style.display = "block";
        document.getElementById("faceBenchSubtitle").textContent = `${(fb.face_subjects || []).join(" vs ")} (${fb.num_portrait_images} ritratti LOO)`;
        document.getElementById("faceBenchmarkBody").innerHTML = fb.rows.map((r) => {
          const isHi = r.approach.includes("Face Identity");
          const fpTxt = r.cross_fp || "—";
          const fpCls = fpTxt.startsWith("0/") ? "tag-ok" : (fpTxt === "n/a" ? "" : "tag-bad");
          return `
            <tr class="${isHi ? "row-highlight" : ""}">
              <td>${escapeHtml(r.approach)}</td>
              <td class="${r.centroid_inter_sim > 0.7 ? "tag-bad" : "tag-ok"}">${r.centroid_inter_sim >= 0 ? "+" : ""}${r.centroid_inter_sim.toFixed(3)}</td>
              <td>${r.loo_intra_mean.toFixed(3)}</td>
              <td>${r.loo_cross_mean.toFixed(3)}</td>
              <td class="${r.loo_margin >= 0.2 ? "tag-ok" : "tag-warn"}">+${r.loo_margin.toFixed(3)}</td>
              <td><strong>${r.loo_passed}</strong> (${(r.loo_accuracy * 100).toFixed(0)}%)</td>
              <td class="${fpCls}"><strong>${escapeHtml(fpTxt)}</strong></td>
              <td>${r.silhouette_cosine.toFixed(3)}</td>
            </tr>
          `;
        }).join("");
        if (data.charts && data.charts.face_identity_comparison) {
          document.getElementById("chartFaceIdentity").src = data.charts.face_identity_comparison;
        }
      }

      document.getElementById("modelComparisonBody").innerHTML = models.map((m) => `
        <tr class="${m.model_key === "fusion" ? "row-highlight" : ""}">
          <td>${escapeHtml(m.model_name)}</td>
          <td>${m.embedding_dim}D</td>
          <td>${(m.closed_set_accuracy * 100).toFixed(1)}%</td>
          <td class="${m.open_set_macro_f1 >= 0.9 ? "tag-ok" : "tag-bad"}">${(m.open_set_macro_f1 * 100).toFixed(1)}%</td>
          <td>${m.open_set_auroc.toFixed(3)}</td>
          <td>${(m.ood_rejection_rate * 100).toFixed(0)}%</td>
          <td>+${m.open_separation_gap.toFixed(3)}</td>
          <td>${m.silhouette_cosine.toFixed(3)}</td>
          <td>${m.kmeans_ari.toFixed(3)}</td>
          <td>${m.latency_mean_ms.toFixed(1)} ms</td>
        </tr>
      `).join("");

      document.getElementById("perSubjectBody").innerHTML = (s.per_subject || []).map((r) => `
        <tr class="${r.Soggetto.includes("MEDIA") ? "row-highlight" : ""}">
          <td>${escapeHtml(r.Soggetto)}</td>
          <td>${r.Support}</td>
          <td>${(r.Fusion_Precision * 100).toFixed(1)}%</td>
          <td>${(r.Fusion_Recall * 100).toFixed(1)}%</td>
          <td class="tag-ok">${(r.Fusion_F1 * 100).toFixed(1)}%</td>
          <td>${r.Fusion_Mean_Cos.toFixed(3)}</td>
          <td>${r.Fusion_Min_Cos.toFixed(3)}</td>
          <td class="${r.Baseline_F1 < 0.6 ? "tag-bad" : ""}">${(r.Baseline_F1 * 100).toFixed(1)}%</td>
          <td class="tag-ok">+${(r.Delta_F1 * 100).toFixed(1)}%</td>
        </tr>
      `).join("");

      document.getElementById("stressTestBody").innerHTML = (s.stress_test || []).map((st) => {
        const cls = st.status === "REGGE" ? "tag-ok" : st.status === "DEGRADA" ? "tag-warn" : "tag-bad";
        return `
          <tr>
            <td><strong>${escapeHtml(st.perturbation)}</strong></td>
            <td>${st.passed_cases}</td>
            <td>${(st.open_set_pass_rate * 100).toFixed(0)}%</td>
            <td>${st.mean_fusion_sim.toFixed(3)}</td>
            <td>${st.mean_dinov2_sim.toFixed(3)}</td>
            <td>${st.mean_clip_sim.toFixed(3)}</td>
            <td class="${cls}">${st.status}</td>
          </tr>
        `;
      }).join("");

      document.getElementById("evalCasesBody").innerHTML = (s.cases || []).map((c) => `
        <tr>
          <td style="font-family: var(--font-mono); font-size: 0.76rem;">${escapeHtml(c.case)}</td>
          <td>${escapeHtml(c.true_label)}</td>
          <td class="${c.fusion_correct ? "tag-ok" : "tag-bad"}">${escapeHtml(c.fusion_pred)}</td>
          <td>${c.fusion_sim.toFixed(3)}</td>
          <td>${c.dinov2_sim.toFixed(3)}</td>
          <td>${c.clip_sim.toFixed(3)}</td>
          <td class="${c.baseline_correct ? "tag-ok" : "tag-bad"}">${escapeHtml(c.baseline_pred)}</td>
          <td>${c.baseline_sim.toFixed(3)}</td>
          <td style="font-size: 0.75rem; color: var(--text-muted);">${escapeHtml(c.clip_style)}</td>
        </tr>
      `).join("");

      const ch = data.charts || {};
      document.getElementById("chartModelComparison").src = ch.model_comparison;
      document.getElementById("chartCosineDist").src = ch.cosine_distributions;
      document.getElementById("chartPca").src = ch.feature_space_pca;
      document.getElementById("chartConfusion").src = ch.confusion_matrix;
      document.getElementById("chartThreshLat").src = ch.threshold_and_latency;
      document.getElementById("chartPerSubj").src = ch.per_subject_f1;
    } catch (e) {
      console.error("Errore caricamento metriche:", e);
    }
  }

  function setAreaLoading(el, msg) {
    el.innerHTML = `
      <div class="result-placeholder">
        <div class="spinner" style="margin-bottom: 0.85rem;"></div>
        <div style="font-weight: 600; color: #e2e8f0;">${escapeHtml(msg)}</div>
      </div>
    `;
  }

  function renderError(el, msg) {
    el.innerHTML = `
      <div class="verdict-card unknown">
        <div class="verdict-title" style="font-size: 1.15rem;">⚠️ Input non valido o errore di elaborazione</div>
        <div class="verdict-meta" style="color: #fecdd3; margin-top: 0.4rem;">${escapeHtml(msg)}</div>
      </div>
    `;
  }

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  loadEvalSamples();
});
