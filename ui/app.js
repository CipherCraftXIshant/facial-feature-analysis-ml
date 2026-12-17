(() => {
  "use strict";

  let dashboardData = null;

  const els = {
    apiStatus: document.getElementById("api-status"),
    tabs: Array.from(document.querySelectorAll('[role="tab"]')),
    panels: Array.from(document.querySelectorAll('[role="tabpanel"]')),

    // KPIs
    kpiRows: document.getElementById("kpi-rows"),
    kpiSplit: document.getElementById("kpi-split"),
    kpiMae: document.getElementById("kpi-mae"),
    kpiR2: document.getElementById("kpi-r2"),
    kpiPolyMae: document.getElementById("kpi-poly-mae"),
    kpiPolyR2: document.getElementById("kpi-poly-r2"),
    kpiClf: document.getElementById("kpi-clf"),

    // Sandbox
    uploadZone: document.getElementById("upload-zone"),
    imageInput: document.getElementById("image-input"),
    previewWrap: document.getElementById("image-preview-wrap"),
    annotatedPreview: document.getElementById("annotated-preview"),
    detectionMeta: document.getElementById("detection-meta"),
    sampleSelect: document.getElementById("sample-select"),
    includeDemographics: document.getElementById("include-demographics"),
    demographicsControls: document.getElementById("demographics-controls"),
    genderSelect: document.getElementById("gender-select"),
    raceSelect: document.getElementById("race-select"),

    inEyeDist: document.getElementById("in-eye-distance"),
    inMouthW: document.getElementById("in-mouth-width"),
    inFaceW: document.getElementById("in-face-width"),
    inFaceH: document.getElementById("in-face-height"),
    outEyeDist: document.getElementById("out-eye-distance"),
    outMouthW: document.getElementById("out-mouth-width"),
    outFaceW: document.getElementById("out-face-width"),
    outFaceH: document.getElementById("out-face-height"),
    predictSlidersBtn: document.getElementById("predict-sliders-btn"),

    valAspect: document.getElementById("val-aspect"),
    valEyeRatio: document.getElementById("val-eye-ratio"),
    valMouthRatio: document.getElementById("val-mouth-ratio"),
    actualAgeBanner: document.getElementById("actual-age-banner"),
    predictionError: document.getElementById("prediction-error"),

    geomMlrAge: document.getElementById("geom-mlr-age"),
    geomPolyAge: document.getElementById("geom-poly-age"),
    geomStage: document.getElementById("geom-stage"),
    geomProbs: document.getElementById("geom-probs"),

    fullModelBlock: document.getElementById("full-model-block"),
    fullMlrAge: document.getElementById("full-mlr-age"),
    fullPolyAge: document.getElementById("full-poly-age"),
    fullStage: document.getElementById("full-stage"),
    fullStageSub: document.getElementById("full-stage-sub"),
    fullProbs: document.getElementById("full-probs"),

    // Tables & Gallery
    regTableWrap: document.getElementById("reg-table-wrap"),
    ablationTableWrap: document.getElementById("ablation-table-wrap"),
    bvTableWrap: document.getElementById("bv-table-wrap"),
    cvTableWrap: document.getElementById("cv-table-wrap"),
    clfTableWrap: document.getElementById("clf-table-wrap"),
    clusterTableWrap: document.getElementById("cluster-table-wrap"),
    fairnessTableWrap: document.getElementById("fairness-table-wrap"),
    vizFilters: document.getElementById("viz-filters"),
    vizCount: document.getElementById("viz-count"),
    vizGrid: document.getElementById("viz-grid"),

    // Dialog
    vizDialog: document.getElementById("viz-dialog"),
    vizDialogSection: document.getElementById("viz-dialog-section"),
    vizDialogTitle: document.getElementById("viz-dialog-title"),
    vizDialogImg: document.getElementById("viz-dialog-img"),
    vizDialogFilename: document.getElementById("viz-dialog-filename"),
  };

  function setupTabs() {
    function selectTab(tab, focusTab = false) {
      for (const t of els.tabs) {
        const selected = t === tab;
        t.setAttribute("aria-selected", String(selected));
        t.tabIndex = selected ? 0 : -1;
      }
      for (const panel of els.panels) {
        panel.hidden = panel.id !== tab.dataset.panel;
      }
      tab.scrollIntoView({ block: "nearest", inline: "nearest" });
      if (focusTab) tab.focus();
    }

    els.tabs.forEach((tab, idx) => {
      tab.addEventListener("click", () => selectTab(tab));
      tab.addEventListener("keydown", (event) => {
        let targetIdx = null;
        if (event.key === "ArrowRight") targetIdx = (idx + 1) % els.tabs.length;
        else if (event.key === "ArrowLeft") targetIdx = (idx - 1 + els.tabs.length) % els.tabs.length;
        else if (event.key === "Home") targetIdx = 0;
        else if (event.key === "End") targetIdx = els.tabs.length - 1;
        if (targetIdx !== null) {
          event.preventDefault();
          selectTab(els.tabs[targetIdx], true);
        }
      });
    });
  }

  function setupDialogFallback() {
    const dialog = els.vizDialog;
    if (!dialog) return;
    if (!("closedBy" in HTMLDialogElement.prototype)) {
      const outside = (e) => {
        const r = dialog.getBoundingClientRect();
        return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
      };
      let pressedOutside = false;
      dialog.addEventListener("pointerdown", (e) => {
        pressedOutside = outside(e);
      });
      dialog.addEventListener("pointerup", (e) => {
        if (pressedOutside && outside(e)) dialog.close();
      });
    }
  }

  function formatCellValue(key, val) {
    if (val === null || val === undefined) return "—";
    if (typeof val === "boolean") return val ? "Yes" : "No";
    if (typeof val === "number") {
      if (Number.isInteger(val) && Math.abs(val) < 100000 && !key.toLowerCase().includes("r2")) {
        return String(val);
      }
      if (key.toLowerCase().includes("pct")) return `${val.toFixed(2)}%`;
      return val.toFixed(4);
    }
    return String(val);
  }

  function renderTable(container, rows, columns) {
    container.textContent = "";
    if (!rows || rows.length === 0) {
      const p = document.createElement("p");
      p.className = "muted-meta";
      p.textContent = "No rows available.";
      container.appendChild(p);
      return;
    }

    const table = document.createElement("table");
    const thead = document.createElement("thead");
    const headRow = document.createElement("tr");
    columns.forEach((col) => {
      const th = document.createElement("th");
      th.scope = "col";
      th.textContent = col.label;
      if (col.numeric) th.classList.add("num-cell");
      headRow.appendChild(th);
    });
    thead.appendChild(headRow);
    table.appendChild(thead);

    const tbody = document.createElement("tbody");
    rows.forEach((row) => {
      const tr = document.createElement("tr");
      columns.forEach((col, colIdx) => {
        const raw = row[col.key];
        const formatted = col.format ? col.format(raw, row) : formatCellValue(col.key, raw);
        if (colIdx === 0) {
          const th = document.createElement("th");
          th.scope = "row";
          th.textContent = formatted;
          tr.appendChild(th);
        } else {
          const td = document.createElement("td");
          td.dataset.label = col.label;
          td.textContent = formatted;
          if (col.numeric) td.classList.add("num-cell");
          if (col.highlightGain && typeof raw === "number") {
            td.classList.add(raw < 0 ? "neg-gain" : "pos-gain");
          }
          tr.appendChild(td);
        }
      });
      tbody.appendChild(tr);
    });

    table.appendChild(tbody);
    container.appendChild(table);
  }

  function renderProbBars(container, probs) {
    container.textContent = "";
    if (!probs) return;
    probs.forEach((item) => {
      const row = document.createElement("div");
      row.className = "prob-row";

      const label = document.createElement("span");
      label.textContent = item.stage;

      const track = document.createElement("div");
      track.className = "prob-track";
      const fill = document.createElement("div");
      fill.className = "prob-fill";
      fill.style.width = `${Math.max(2, Math.round(item.prob * 100))}%`;
      track.appendChild(fill);

      const pct = document.createElement("span");
      pct.className = "num-cell";
      pct.textContent = `${(item.prob * 100).toFixed(1)}%`;

      row.append(label, track, pct);
      container.appendChild(row);
    });
  }

  function getSliderMeasurements() {
    const eye = parseFloat(els.inEyeDist.value);
    const mouth = parseFloat(els.inMouthW.value);
    const faceW = parseFloat(els.inFaceW.value);
    const faceH = parseFloat(els.inFaceH.value);
    return {
      eye_distance: eye,
      mouth_width: mouth,
      face_width: faceW,
      face_height: faceH,
      face_aspect_ratio: faceH / faceW,
      eye_to_face_ratio: eye / faceW,
      mouth_to_face_ratio: mouth / faceW,
    };
  }

  function syncSliderOutputs() {
    els.outEyeDist.textContent = Number(els.inEyeDist.value).toFixed(1);
    els.outMouthW.textContent = Number(els.inMouthW.value).toFixed(1);
    els.outFaceW.textContent = Number(els.inFaceW.value).toFixed(1);
    els.outFaceH.textContent = Number(els.inFaceH.value).toFixed(1);
    const m = getSliderMeasurements();
    els.valAspect.textContent = m.face_aspect_ratio.toFixed(4);
    els.valEyeRatio.textContent = m.eye_to_face_ratio.toFixed(4);
    els.valMouthRatio.textContent = m.mouth_to_face_ratio.toFixed(4);
  }

  function setSliderValues(m) {
    els.inEyeDist.value = m.eye_distance;
    els.inMouthW.value = m.mouth_width;
    els.inFaceW.value = m.face_width;
    els.inFaceH.value = m.face_height;
    syncSliderOutputs();
  }

  function showError(msg) {
    if (!msg) {
      els.predictionError.hidden = true;
      els.predictionError.textContent = "";
      return;
    }
    els.predictionError.textContent = msg;
    els.predictionError.hidden = false;
  }

  function renderPredictionResult(prediction) {
    showError("");
    const ratios = prediction.computed_ratios;
    els.valAspect.textContent = ratios.face_aspect_ratio.toFixed(4);
    els.valEyeRatio.textContent = ratios.eye_to_face_ratio.toFixed(4);
    els.valMouthRatio.textContent = ratios.mouth_to_face_ratio.toFixed(4);

    const g = prediction.geometry_only;
    els.geomMlrAge.textContent = `${g.mlr_age} yrs`;
    els.geomPolyAge.textContent = `${g.poly2_age} yrs`;
    els.geomStage.textContent = g.life_stage_svm;
    renderProbBars(els.geomProbs, g.life_stage_probs);

    if (prediction.full_model) {
      const f = prediction.full_model;
      els.fullModelBlock.hidden = false;
      els.fullMlrAge.textContent = `${f.mlr_age} yrs`;
      els.fullPolyAge.textContent = `${f.poly2_age} yrs`;
      els.fullStage.textContent = `${f.life_stage_svm} / ${f.life_stage_rf}`;
      els.fullStageSub.textContent = `SVM: ${f.life_stage_svm} · RF: ${f.life_stage_rf}`;
      renderProbBars(els.fullProbs, f.life_stage_probs);
    } else {
      els.fullModelBlock.hidden = true;
    }
  }

  async function predictFromMeasurements(measurements) {
    const useDemo = els.includeDemographics.checked;
    const payload = {
      measurements,
      gender: useDemo ? Number(els.genderSelect.value) : null,
      race: useDemo ? Number(els.raceSelect.value) : null,
    };
    const res = await fetch("/api/predict-features", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const body = await res.json();
    if (!res.ok) {
      showError(body.error || "Prediction failed.");
      return;
    }
    renderPredictionResult(body.prediction);
  }

  async function handleImageFile(file) {
    if (!file) return;
    els.actualAgeBanner.hidden = true;
    els.sampleSelect.value = "";
    showError("");

    const reader = new FileReader();
    reader.onload = async () => {
      const useDemo = els.includeDemographics.checked;
      const res = await fetch("/api/predict-image", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image_base64: reader.result,
          gender: useDemo ? Number(els.genderSelect.value) : null,
          race: useDemo ? Number(els.raceSelect.value) : null,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        showError(data.error || "Image processing failed.");
        return;
      }
      if (!data.detected) {
        els.previewWrap.hidden = true;
        showError("No face detected by YuNet (score threshold 0.6). Try a clearer front-facing photo.");
        return;
      }
      els.annotatedPreview.src = data.annotated_image;
      els.detectionMeta.textContent = `Detected ${data.faces_count} face(s) · Top confidence: ${(data.confidence * 100).toFixed(1)}% · Image ${data.image_size[0]}×${data.image_size[1]}px`;
      els.previewWrap.hidden = false;
      setSliderValues(data.measurements);
      renderPredictionResult(data.prediction);
    };
    reader.readAsDataURL(file);
  }

  function renderGallery(visualizations) {
    const sections = ["All", ...new Set(visualizations.map((v) => v.section))];
    let activeSection = "All";

    function drawCards() {
      const items = activeSection === "All"
        ? visualizations
        : visualizations.filter((v) => v.section === activeSection);
      els.vizCount.textContent = `Showing ${items.length} of ${visualizations.length} figures`;
      els.vizGrid.textContent = "";

      items.forEach((viz) => {
        const card = document.createElement("article");
        card.className = "viz-card";

        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "viz-trigger";
        btn.addEventListener("click", () => {
          els.vizDialogSection.textContent = viz.section;
          els.vizDialogTitle.textContent = viz.title;
          els.vizDialogImg.src = viz.url;
          els.vizDialogImg.alt = `${viz.section}: ${viz.title}`;
          els.vizDialogFilename.textContent = `visualizations/${viz.filename}`;
          els.vizDialog.showModal();
        });

        const img = document.createElement("img");
        img.className = "viz-thumb";
        img.src = viz.url;
        img.alt = viz.title;
        img.loading = "lazy";

        const cap = document.createElement("div");
        cap.className = "viz-caption";
        const sec = document.createElement("span");
        sec.className = "viz-section";
        sec.textContent = viz.section;
        const title = document.createElement("span");
        title.className = "viz-title";
        title.textContent = viz.title;

        cap.append(sec, title);
        btn.append(img, cap);
        card.appendChild(btn);
        els.vizGrid.appendChild(card);
      });
    }

    els.vizFilters.textContent = "";
    sections.forEach((sec) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "chip-btn";
      chip.textContent = sec;
      chip.setAttribute("aria-pressed", String(sec === activeSection));
      chip.addEventListener("click", () => {
        activeSection = sec;
        Array.from(els.vizFilters.children).forEach((c) => {
          c.setAttribute("aria-pressed", String(c.textContent === activeSection));
        });
        drawCards();
      });
      els.vizFilters.appendChild(chip);
    });

    drawCards();
  }

  function populateTables(data) {
    renderTable(els.regTableWrap, data.regression_models, [
      { key: "Model", label: "Model" },
      { key: "Train_MAE", label: "Train MAE", numeric: true, format: (v) => v.toFixed(2) },
      { key: "Test_MAE", label: "Test MAE", numeric: true, format: (v) => v.toFixed(2) },
      { key: "Train_RMSE", label: "Train RMSE", numeric: true, format: (v) => v.toFixed(2) },
      { key: "Test_RMSE", label: "Test RMSE", numeric: true, format: (v) => v.toFixed(2) },
      { key: "Train_R2", label: "Train R²", numeric: true },
      { key: "Test_R2", label: "Test R²", numeric: true },
    ]);

    renderTable(els.ablationTableWrap, data.ablation, [
      { key: "Feature_Set", label: "Feature Set" },
      { key: "Train_R2", label: "Train R²", numeric: true },
      { key: "Test_R2", label: "Test R²", numeric: true },
      { key: "Test_MAE", label: "Test MAE", numeric: true, format: (v) => v.toFixed(2) },
      { key: "Test_RMSE", label: "Test RMSE", numeric: true, format: (v) => v.toFixed(2) },
    ]);

    renderTable(els.bvTableWrap, data.bias_variance, [
      { key: "Degree", label: "Degree" },
      { key: "Bias2", label: "Bias²", numeric: true, format: (v) => v.toFixed(2) },
      { key: "Variance", label: "Variance", numeric: true, format: (v) => v.toFixed(2) },
      { key: "Avg_Test_MSE", label: "Avg Test MSE", numeric: true, format: (v) => v.toFixed(2) },
    ]);

    renderTable(els.cvTableWrap, data.cv_results, [
      { key: "Model", label: "Model" },
      { key: "CV_R2_Mean", label: "CV R² Mean", numeric: true },
      { key: "CV_R2_Std", label: "CV R² Std", numeric: true },
      { key: "CV_MAE_Mean", label: "CV MAE Mean", numeric: true, format: (v) => v.toFixed(2) },
      { key: "CV_RMSE_Mean", label: "CV RMSE Mean", numeric: true, format: (v) => v.toFixed(2) },
      { key: "Train_R2_Mean", label: "Train R² Mean", numeric: true },
    ]);

    renderTable(els.clfTableWrap, data.classification, [
      { key: "Model", label: "Classifier" },
      { key: "Test_Accuracy", label: "Test Acc", numeric: true },
      { key: "Balanced_Accuracy", label: "Balanced Acc", numeric: true },
      { key: "F1_macro", label: "F1 Macro", numeric: true },
      { key: "F1_weighted", label: "F1 Weighted", numeric: true },
      { key: "Adjacent_Accuracy", label: "Adjacent Acc (±1)", numeric: true },
    ]);

    renderTable(els.clusterTableWrap, data.clustering, [
      { key: "Method", label: "Method" },
      { key: "Parameters", label: "Parameters" },
      { key: "n_clusters", label: "Clusters", numeric: true },
      { key: "Silhouette", label: "Silhouette", numeric: true },
      { key: "ARI_vs_age_group", label: "ARI vs. Age", numeric: true },
      { key: "NMI_vs_age_group", label: "NMI vs. Age", numeric: true },
      { key: "Noise_pct", label: "Noise %", numeric: true },
    ]);

    renderTable(els.fairnessTableWrap, data.subgroup_fairness, [
      { key: "Attribute", label: "Attribute" },
      { key: "Group", label: "Subgroup" },
      { key: "N", label: "N", numeric: true },
      { key: "Mean_actual_age", label: "Mean Age", numeric: true, format: (v) => v.toFixed(1) },
      { key: "Baseline_MAE", label: "Baseline MAE", numeric: true, format: (v) => v.toFixed(2) },
      { key: "Model_MAE", label: "Model MAE", numeric: true, format: (v) => v.toFixed(2) },
      { key: "MAE_gain", label: "MAE Gain", numeric: true, highlightGain: true, format: (v) => `${v >= 0 ? "+" : ""}${v.toFixed(2)}` },
      { key: "Mean_signed_error", label: "Signed Error", numeric: true, format: (v) => `${v >= 0 ? "+" : ""}${v.toFixed(2)}` },
      {
        key: "MAE_CI_low",
        label: "95% Bootstrap CI",
        numeric: true,
        format: (_, row) => `[${row.MAE_CI_low.toFixed(2)}, ${row.MAE_CI_high.toFixed(2)}]`,
      },
      { key: "Small_group", label: "Small Group (N<50)" },
    ]);
  }

  function setupSandboxControls(data) {
    data.sample_records.forEach((sample, idx) => {
      const opt = document.createElement("option");
      opt.value = String(idx);
      opt.textContent = sample.label;
      els.sampleSelect.appendChild(opt);
    });

    els.sampleSelect.addEventListener("change", () => {
      const idx = els.sampleSelect.value;
      if (idx === "") {
        els.actualAgeBanner.hidden = true;
        return;
      }
      const sample = data.sample_records[Number(idx)];
      els.previewWrap.hidden = true;
      setSliderValues(sample.measurements);
      els.genderSelect.value = String(sample.gender);
      els.raceSelect.value = String(sample.race);
      els.actualAgeBanner.textContent = `Holdout Ground Truth: ${sample.actual_age} years (Cohort: ${sample.life_stage})`;
      els.actualAgeBanner.hidden = false;
      predictFromMeasurements(sample.measurements);
    });

    els.includeDemographics.addEventListener("change", () => {
      els.demographicsControls.hidden = !els.includeDemographics.checked;
      predictFromMeasurements(getSliderMeasurements());
    });

    [els.genderSelect, els.raceSelect].forEach((sel) => {
      sel.addEventListener("change", () => {
        if (els.includeDemographics.checked) {
          predictFromMeasurements(getSliderMeasurements());
        }
      });
    });

    [els.inEyeDist, els.inMouthW, els.inFaceW, els.inFaceH].forEach((slider) => {
      slider.addEventListener("input", syncSliderOutputs);
    });

    els.predictSlidersBtn.addEventListener("click", () => {
      els.actualAgeBanner.hidden = true;
      els.sampleSelect.value = "";
      predictFromMeasurements(getSliderMeasurements());
    });

    els.imageInput.addEventListener("change", (e) => {
      const file = e.target.files?.[0];
      if (file) handleImageFile(file);
    });

    els.uploadZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      els.uploadZone.classList.add("drag-over");
    });
    els.uploadZone.addEventListener("dragleave", () => {
      els.uploadZone.classList.remove("drag-over");
    });
    els.uploadZone.addEventListener("drop", (e) => {
      e.preventDefault();
      els.uploadZone.classList.remove("drag-over");
      const file = e.dataTransfer?.files?.[0];
      if (file) handleImageFile(file);
    });

    // Run initial prediction on default slider values
    syncSliderOutputs();
    predictFromMeasurements(getSliderMeasurements());
  }

  async function init() {
    setupTabs();
    setupDialogFallback();

    try {
      const res = await fetch("/api/dashboard");
      dashboardData = await res.json();
      const ov = dashboardData.overview;

      els.kpiRows.textContent = ov.final_rows.toLocaleString();
      els.kpiSplit.textContent = `${ov.train_rows.toLocaleString()} train / ${ov.test_rows.toLocaleString()} test (from ${ov.raw_images.toLocaleString()} raw)`;
      els.kpiMae.textContent = `${ov.best_test_mae.toFixed(2)} yrs`;
      els.kpiR2.textContent = `Multiple LR · Test R² = ${ov.best_test_r2.toFixed(4)}`;
      els.kpiPolyMae.textContent = `${ov.poly2_test_mae.toFixed(2)} yrs`;
      els.kpiPolyR2.textContent = `Test R² = ${ov.poly2_test_r2.toFixed(4)} (within 1-SE)`;

      populateTables(dashboardData);
      renderGallery(dashboardData.visualizations);
      setupSandboxControls(dashboardData);

      els.apiStatus.querySelector("span:last-child").textContent = "Models Ready (YuNet + CE2)";
    } catch (err) {
      els.apiStatus.querySelector("span:last-child").textContent = "Failed to load API";
      showError(`Could not connect to backend: ${err.message}`);
    }
  }

  init();
})();
