const COPY = {
  en: {
    skipLink: "Skip to content", navStudy: "Study", navMethod: "Method", navResults: "Results", navReproduce: "Reproduce", viewCode: "View code",
    eyebrow: "REPRODUCIBLE RESEARCH PROJECT", heroTitleA: "Drosophila connectome-", heroTitleB: "informed dialogue", heroTitleC: "classification.",
    heroDescription: "A reproducibility study using synthetic Taiwanese 1999 customer-service dialogues to examine graph-informed text classification.",
    exploreResults: "Explore results", openRepository: "Open repository", syntheticNote: "Synthetic benchmark · not a real-world service evaluation",
    networkLabel: "SIGNED CONNECTOME SUBGRAPH", networkLive: "LIVE VIEW", inputNodes: "INPUT", outputNodes: "READOUT", networkToggleHint: "toggle below",
    excitatory: "Excitatory", inhibitory: "Inhibitory", visualCaption: "500 neurons · 6,691 directed connections · 1 in 6 edges shown · schematic, not anatomical",
    rotationPause: "Pause rotation", rotationResume: "Resume rotation", playHops: "Animate one-hop to two-hop expansion",
    hopGroupLabel: "Select BFS hop layer", hopSeed: "Start", hopOne: "1 hop", hopTwo: "2 hops",
    hopStatusReady: "From seed 810979. Layers show the undirected BFS used to select the subgraph.",
    hopStatusSeed: "Start neuron 810979 · 1 neuron", hopStatusOne: "1 hop · 242 selected neighbors",
    hopStatusTwo: "2 hops · 257 additional neurons · 500 total",
    projectIdentifier: "TAIPEI 1999 · DATASET V2.0.0", scrollToExplore: "SCROLL TO EXPLORE", studyIdentifier: "G1 / G2 · T = 2 / 4",
    studyKicker: "THE STUDY", studyTitle: "Can a connectome shape a text classifier?",
    studyLead: "This project adapts the wiring of a fruit-fly central nervous system into a sparse computational graph, then uses that graph to transform text features and classify synthetic public-service calls.",
    studyDetail: "The experiment compares two graph variants: G1 treats every connection as excitatory; G2 assigns fixed signs from neurotransmitter labels. Message passing runs for two or four steps, with text embeddings and conventional models as references.",
    researchQuestion: "Does preserving signed connectome structure change classification quality across model depth?",
    briefKicker: "THE PROJECT IN THREE PARTS", briefTaskTitle: "Classify a call", briefTaskBody: "Each synthetic transcript describes one municipal-service request. The model assigns it to one of five categories.",
    briefGraphTitle: "Borrow the wiring", briefGraphBody: "A fixed 500-neuron subgraph from the MaleCNS connectome provides sparse paths that transform text features.",
    briefTestTitle: "Compare carefully", briefTestBody: "G1/G2 signs and T=2/T=4 depths are compared with text-only baselines, using validation to select configurations.",
    statNeurons: "neurons in each subgraph", statEdges: "directed connections", statShared: "shared by G1 and G2", statCalls: "synthetic dialogues", statDimensions: "embedding dimensions",
    methodKicker: "METHOD", methodTitle: "From dialogue to graph readout.", methodIntro: "A compact pipeline separates language representation, graph propagation and classification.",
    step1Title: "Synthetic dialogues", step1Body: "1,000 generated transcripts across five municipal-service categories. A fixed split reserves 700 for training and 150 for validation.",
    step2Title: "Text representation", step2Body: "The multilingual E5-small encoder maps each transcript to a 384-dimensional vector. Baselines classify these features directly.",
    step3Title: "Connectome core", step3Body: "A 500-neuron MaleCNS-derived graph passes signals for T = 2 or T = 4 steps. Fly A learns a 32-dimensional representation.",
    step4Title: "Five-way readout", step4Body: "Fly B or an SVM reads graph representations and predicts one of five service-request categories. Macro-F1 is reported.",
    categoriesLabel: "FIVE CATEGORIES", category1: "Sidewalk maintenance", category2: "Road defects", category3: "Park maintenance", category4: "Waste-truck service", category5: "Street cleaning",
    resultsKicker: "RESULTS", resultsTitle: "Compare the full model set.", resultsIntro: "Macro-F1 across both graph variants, message-passing depths and embedding baselines.",
    depthLabel: "MESSAGE-PASSING DEPTH", splitLabel: "DATA SPLIT", validationLabel: "Validation", testLabel: "Original test", chartEyebrow: "FIVE-CLASS CLASSIFICATION", metricMacroF1: "Macro-F1 score", referenceModel: "Reference",
    loadingResults: "Loading project results…", validationCaption: "Validation scores are mean ± sample SD across three seeds. Higher is better.",
    testCaption: "Original one-time test scores are reported as recorded. Baselines are single fitted models; graph models report the recorded seed mean ± SD.",
    testCaveat: "Test values below are historical: the original study evaluated this split once after model selection; the current rerun covers training and validation only.",
    interpretationNote: "On validation, E5 logistic regression reached 0.953 Macro-F1. Graph-model results vary by objective, readout and depth; no single score captures the comparison.",
    findingsTitle: "What the validation results show", findingBaselineLabel: "Strongest text baseline", findingBaselineBody: "E5 → Logistic regression · validation Macro-F1",
    findingGraphLabel: "Best connectome setting", findingGraphBody: "T2 · G1 · Fly A (distance + SupCon) → SVM · mean across 3 seeds",
    findingReadLabel: "How to read the gap", findingReadBody: "The top graph result is close to, but below, the strongest text-only validation baseline.",
    originalTestLabel: "Original one-time test result", originalTestBody: "The selected T2 / G2 Fly A (distance + SupCon) → Fly B model scored 0.887 ± 0.018; the E5 → LDA → Logistic regression reference scored 0.891.",
    macroExplainer: "Macro-F1 averages the F1 score of all five categories equally. Scores range from 0 to 1; the chart bars use the full scale.",
    resultFootnote: "Data: Claude-generated synthetic transcripts; automatic quality checks passed, no human review. Results do not estimate real-world Taipei 1999 service performance.", fullReportLink: "Read the full report ↗",
    reproduceKicker: "REPRODUCIBILITY", reproduceTitle: "Built to be retraced.", reproduceIntro: "The repository includes the scripts, dataset split, source hashes and reports needed to follow the experiment.",
    reproStep1Title: "Download and verify sources", reproStep1Body: "MaleCNS v1.0 and the pinned multilingual E5 snapshot are checked against recorded SHA-256 hashes.",
    reproStep2Title: "Build the signed subgraphs", reproStep2Body: "A fixed hash-seeded selection procedure produces the same 500-neuron G1 and G2 subgraphs.",
    reproStep3Title: "Run and compare", reproStep3Body: "The numbered scripts run from source preparation through validation, with a verifier for saved results.",
    environmentLabel: "REPRODUCTION ENVIRONMENT", computeLabel: "Approx. disk space", runLabel: "Run the pipeline", readInstructions: "Read run instructions",
    runNote: "The full replay takes about 1.5–2 hours sequentially on the original setup.", sourcesKicker: "DATA & CITATIONS",
    citationText: "Connectome data: Berg et al., Cell (2026), MaleCNS v1.0, CC BY 4.0. The synthetic-dialogue taxonomy is based on Taipei City open-data categories. Glutamate sign choice follows Shiu et al., Nature (2024).",
    scopeTitle: "What this project can tell us", scopeData: "The 1,000 dialogues are synthetic and passed automated checks only; no real 1999 calls or human-reviewed transcripts were used.",
    scopeGraph: "The connectome supplies a fixed graph for computation. The animation is a schematic layout and does not simulate biological brain activity.",
    scopeConclusion: "Results describe this small benchmark and its chosen model settings. They do not establish that connectomes improve real-world call classification.",
    footerMark: "CONNECTOME STUDY", footerText: "An independent computational experiment. Interpret findings within the limits of its synthetic data and reproduction scope.", backToTop: "Back to top",
    noResults: "Project result data could not be loaded. See the repository report for full tables.", nSeeds: "3 seeds", graphFree: "graph-independent", baseline: "baseline", connectomeBased: "connectome model",
    graphGroupLabel: "Choose graph variant", depthGroupLabel: "Select message passing depth", splitGroupLabel: "Select evaluation split", networkAria: "Rotating schematic of the 500-neuron subgraph. Use the controls to animate its one-hop and two-hop selection layers.", pageTitle: "Drosophila Connectome-Informed Dialogue Classification"
  },
  zh: {
    skipLink: "跳至主要內容", navStudy: "研究問題", navMethod: "方法", navResults: "結果", navReproduce: "重現方式", viewCode: "查看程式",
    eyebrow: "可重現研究專案", heroTitleA: "果蠅連接組引導的", heroTitleB: "合成對話分類", heroTitleC: "重現研究。",
    heroDescription: "使用合成的臺北 1999 客服對話，研究連接組圖結構如何參與文字分類，並整理完整重現流程。",
    exploreResults: "查看實驗結果", openRepository: "開啟程式庫", syntheticNote: "合成資料基準 · 不代表真實服務表現",
    networkLabel: "帶正負號的連接組子圖", networkLive: "即時圖示", inputNodes: "輸入點", outputNodes: "讀出點", networkToggleHint: "可在下方切換",
    excitatory: "興奮性", inhibitory: "抑制性", visualCaption: "500 個神經元 · 6,691 條有向連接 · 顯示六分之一連線 · 示意排版，非解剖位置",
    rotationPause: "暫停旋轉", rotationResume: "恢復旋轉", playHops: "播放一跳至二跳擴展",
    hopGroupLabel: "選擇 BFS 跳數層", hopSeed: "起點", hopOne: "一跳", hopTwo: "二跳",
    hopStatusReady: "從起點 810979 開始；動畫呈現子圖選取時的無向 BFS 層次。",
    hopStatusSeed: "起點 810979 · 1 個神經元", hopStatusOne: "一跳 · 選入 242 個鄰接神經元",
    hopStatusTwo: "二跳 · 再選入 257 個，合計 500 個神經元",
    projectIdentifier: "臺北 1999 · 資料集 V2.0.0", scrollToExplore: "向下瀏覽", studyIdentifier: "G1 / G2 · T = 2 / 4",
    studyKicker: "研究問題", studyTitle: "連接組結構能塑造文字分類器嗎？",
    studyLead: "本專案將果蠅中樞神經系統的連線轉為稀疏計算圖，再以此圖轉換文字特徵，分類合成的公共服務通話。",
    studyDetail: "實驗比較兩種圖：G1 將所有連線視為興奮性；G2 則依神經傳導物質標籤固定正負號。訊號傳遞分別執行兩步或四步，並與文字嵌入及傳統模型比較。",
    researchQuestion: "保留連接組的正負號結構，會否隨傳遞深度改變分類品質？",
    briefKicker: "專案分成三個部分", briefTaskTitle: "辨識來電類別", briefTaskBody: "每筆合成逐字稿描述一項市政服務需求，模型將它分到五種類別之一。",
    briefGraphTitle: "借用神經連線", briefGraphBody: "從 MaleCNS 連接組選出的固定 500 神經元子圖，提供轉換文字特徵的稀疏路徑。",
    briefTestTitle: "謹慎比較", briefTestBody: "比較 G1/G2 正負號與 T=2/T=4 深度，並以驗證集選擇設定，再與純文字基準比較。",
    statNeurons: "每個子圖的神經元數", statEdges: "條有向連接", statShared: "G1 與 G2 共用拓樸", statCalls: "筆合成對話", statDimensions: "文字向量維度",
    methodKicker: "方法", methodTitle: "從對話到圖上的分類讀出。", methodIntro: "流程分開處理文字表示、圖訊號傳遞與分類。",
    step1Title: "合成對話", step1Body: "1,000 筆逐字稿，涵蓋五種市政服務類別。固定切分為 700 筆訓練、150 筆驗證及 150 筆測試。",
    step2Title: "文字表示", step2Body: "multilingual E5-small 將每筆逐字稿編碼成 384 維向量；基準模型直接用這些特徵分類。",
    step3Title: "連接組核心", step3Body: "以 MaleCNS 建立 500 神經元圖，訊號傳遞 T=2 或 T=4 步；Fly A 學出 32 維表示。",
    step4Title: "五類讀出", step4Body: "Fly B 或 SVM 根據圖表示預測五種服務類別，並以 Macro-F1 評估。",
    categoriesLabel: "五種類別", category1: "人行道維護", category2: "道路鋪面缺失", category3: "公園一般維護", category4: "垃圾車服務", category5: "街道清潔",
    resultsKicker: "實驗結果", resultsTitle: "比較完整模型組合。", resultsIntro: "比較兩種圖、不同訊號傳遞深度與文字嵌入基準的 Macro-F1。",
    depthLabel: "訊號傳遞深度", splitLabel: "資料切分", validationLabel: "驗證集", testLabel: "原始測試集", chartEyebrow: "五類分類", metricMacroF1: "Macro-F1 分數", referenceModel: "參考模型",
    loadingResults: "正在載入專案結果…", validationCaption: "驗證分數為三個隨機種子的平均值 ± 樣本標準差；分數越高越好。",
    testCaption: "原始的一次性測試分數依紀錄呈現。基準模型為單一訓練結果；圖模型顯示紀錄中的種子平均值 ± 標準差。",
    testCaveat: "下方測試分數來自歷史紀錄：原始實驗在選模後只評估過一次；目前重跑只涵蓋訓練與驗證。",
    interpretationNote: "驗證集中，E5 邏輯迴歸的 Macro-F1 為 0.953。圖模型結果會隨訓練目標、讀出方式與傳遞深度而變，應查看完整比較。",
    findingsTitle: "驗證結果告訴我們什麼", findingBaselineLabel: "最佳純文字基準", findingBaselineBody: "E5 → 邏輯迴歸 · 驗證集 Macro-F1",
    findingGraphLabel: "最佳連接組設定", findingGraphBody: "T2 · G1 · Fly A（distance + SupCon）→ SVM · 三個隨機種子的平均值",
    findingReadLabel: "如何理解差距", findingReadBody: "目前最佳圖模型接近最佳純文字驗證基準，但分數仍略低。",
    originalTestLabel: "原始的一次性測試結果", originalTestBody: "原先選出的 T2 / G2 Fly A（distance + SupCon）→ Fly B 得分為 0.887 ± 0.018；E5 → LDA → 邏輯迴歸基準為 0.891。",
    macroExplainer: "Macro-F1 將五種類別的 F1 等權平均，分數介於 0 至 1；圖表長條使用完整刻度。",
    resultFootnote: "資料為 Claude 生成的合成逐字稿，通過自動品質檢查但未經人工複核；結果不代表臺北 1999 真實業務表現。", fullReportLink: "閱讀完整報告 ↗",
    reproduceKicker: "可重現性", reproduceTitle: "每一步都有跡可循。", reproduceIntro: "程式庫包含執行腳本、固定資料切分、來源雜湊與結果報告，可依序重現實驗。",
    reproStep1Title: "下載並驗證來源", reproStep1Body: "MaleCNS v1.0 與固定版本的 multilingual E5 依記錄的 SHA-256 雜湊檢查。",
    reproStep2Title: "建立正負號子圖", reproStep2Body: "固定雜湊起點與選取程序，可重複產生相同的 500 神經元 G1、G2 子圖。",
    reproStep3Title: "執行並比對", reproStep3Body: "依編號腳本從來源準備一路執行到驗證，並以驗證工具對照已保存的結果。",
    environmentLabel: "重現環境", computeLabel: "約需磁碟空間", runLabel: "執行流程", readInstructions: "閱讀執行說明",
    runNote: "依原始環境順序執行完整流程約需 1.5–2 小時。", sourcesKicker: "資料與引用",
    citationText: "連接組資料：Berg 等人，Cell（2026），MaleCNS v1.0，CC BY 4.0。合成對話分類參考臺北市開放資料；麩胺酸正負號設定參考 Shiu 等人，Nature（2024）。",
    scopeTitle: "這項研究能說明什麼", scopeData: "1,000 筆對話均為合成資料，只通過自動檢查；沒有使用真實 1999 來電或人工審閱的逐字稿。",
    scopeGraph: "連接組在此提供固定的計算圖。動畫是示意排版，並未模擬生物大腦活動。",
    scopeConclusion: "結果僅描述這個小型基準及其模型設定，無法證明連接組能改善真實來電分類。",
    footerMark: "連接組研究", footerText: "本專案為獨立計算實驗，結果應依合成資料與重現範圍審慎解讀。", backToTop: "回到頂端",
    noResults: "無法載入專案結果，完整數值請見程式庫報告。", nSeeds: "3 個種子", graphFree: "不使用圖結構", baseline: "基準模型", connectomeBased: "連接組模型",
    graphGroupLabel: "選擇圖結構版本", depthGroupLabel: "選擇訊號傳遞深度", splitGroupLabel: "選擇評估資料切分", networkAria: "500 神經元子圖的旋轉示意圖。可使用控制項播放一跳及二跳選取層次。", pageTitle: "果蠅連接組引導的合成對話分類研究"
  }
};

const METHODS = [
  { key: "e5_logistic_regression", kind: "baseline", en: "E5 → Logistic regression", zh: "E5 → 邏輯迴歸" },
  { key: "e5_mlp", kind: "baseline", en: "E5 → MLP", zh: "E5 → MLP" },
  { key: "e5_lda_logistic", kind: "baseline", en: "E5 → LDA → Logistic regression", zh: "E5 → LDA → 邏輯迴歸" },
  { key: "lda_to_svm", kind: "reference", en: "LDA → SVM", zh: "LDA → SVM" },
  { key: "fly_a_distance_to_svm", kind: "graph", en: "Fly A (distance) → SVM", zh: "Fly A（distance）→ SVM" },
  { key: "fly_a_distance_supcon_to_svm", kind: "graph", en: "Fly A (distance + SupCon) → SVM", zh: "Fly A（distance + SupCon）→ SVM" },
  { key: "lda_to_fly_b", kind: "graph", en: "LDA → Fly B", zh: "LDA → Fly B" },
  { key: "fly_a_distance_to_fly_b", kind: "graph", en: "Fly A (distance) → Fly B", zh: "Fly A（distance）→ Fly B" },
  { key: "fly_a_distance_supcon_to_fly_b", kind: "graph", en: "Fly A (distance + SupCon) → Fly B", zh: "Fly A（distance + SupCon）→ Fly B" }
];

// Keep this in sync with the repository's default branch if it is not `main`.
const SOURCE_BRANCH = "main";

let locale = "en";
let reportData;
let graphData;
let hopDistances = new Map();
let activeDepth = "T2";
let activeSplit = "validation";
let activeGraph = "G1";
let activeHopStage = -1;
let activeHopStatusKey = "hopStatusReady";
let rotationEnabled = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
let pointerOverNetwork = false;
let hopTimers = [];

function translatePage() {
  document.documentElement.lang = locale === "zh" ? "zh-Hant" : "en";
  document.title = COPY[locale].pageTitle;
  document.querySelectorAll("[data-i18n]").forEach((element) => {
    const value = COPY[locale][element.dataset.i18n];
    if (value) element.textContent = value;
  });
  document.querySelectorAll("[data-i18n-aria]").forEach((element) => {
    const value = COPY[locale][element.dataset.i18nAria];
    if (value) element.setAttribute("aria-label", value);
  });
  const languageToggle = document.getElementById("language-toggle");
  languageToggle.textContent = locale === "en" ? "繁中" : "EN";
  languageToggle.setAttribute("aria-label", locale === "en" ? "切換為繁體中文" : "Switch to English");
  syncRotationButton();
  updateHopStatus();
  renderResults();
}

function syncRotationButton() {
  const button = document.getElementById("rotation-toggle");
  if (!button) return;
  button.setAttribute("aria-pressed", String(rotationEnabled));
  button.querySelector(".rotation-icon").textContent = rotationEnabled ? "Ⅱ" : "▶";
  button.querySelector("[data-i18n]").textContent = COPY[locale][rotationEnabled ? "rotationPause" : "rotationResume"];
}

function updateHopStatus() {
  const status = document.getElementById("hop-status");
  if (status) status.textContent = COPY[locale][activeHopStatusKey];
  document.querySelectorAll(".hop-step").forEach((button) => {
    const selected = Number(button.dataset.hopStage) === activeHopStage;
    button.classList.toggle("is-active", selected);
    button.setAttribute("aria-pressed", String(selected));
  });
}

function setHopStage(stage, statusKey) {
  activeHopStage = stage;
  activeHopStatusKey = statusKey;
  const rotor = document.getElementById("network-rotor");
  if (rotor) rotor.dataset.hopStage = String(stage);
  updateHopStatus();
}

function playHopAnimation() {
  hopTimers.forEach(window.clearTimeout);
  hopTimers = [];
  setHopStage(0, "hopStatusSeed");
  hopTimers.push(window.setTimeout(() => setHopStage(1, "hopStatusOne"), 850));
  hopTimers.push(window.setTimeout(() => setHopStage(2, "hopStatusTwo"), 1700));
}

function sampleStats(values) {
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
  if (values.length < 2) return { mean, sd: 0 };
  const variance = values.reduce((sum, value) => sum + ((value - mean) ** 2), 0) / (values.length - 1);
  return { mean, sd: Math.sqrt(variance) };
}

function metricFor(method, graph) {
  if (!reportData) return null;
  if (activeSplit === "validation") {
    if (method.kind === "baseline") return { mean: reportData.baselines_validation[method.key], sd: 0 };
    const values = reportData.tuning[activeDepth][graph].validation_macro_f1[method.key];
    return values ? sampleStats(values) : null;
  }
  const lookup = method.kind === "baseline" ? method.key : `${activeDepth}/${graph}/${method.key}`;
  return reportData.test.macro_f1[lookup] || null;
}

function scoreText(metric) {
  if (!metric) return "—";
  const mean = metric.mean.toFixed(3);
  if (!metric.sd) return mean;
  return `${mean} ± ${metric.sd.toFixed(3)}`;
}

function makeSeries(metric, seriesName, localeKey, fillClass) {
  if (!metric) return "";
  const scoreLabel = scoreText(metric);
  const percent = Math.max(0, Math.min(100, metric.mean * 100));
  const seedHint = activeSplit === "validation" && metric.sd ? ` · ${COPY[locale].nSeeds}` : "";
  const label = localeKey ? COPY[locale][localeKey] : seriesName;
  return `<div class="metric-line" title="${label}: ${scoreLabel}${seedHint}"><span class="metric-name ${fillClass}">${label}</span><span class="metric-track"><span class="metric-fill ${fillClass}" style="width:${percent.toFixed(2)}%"></span></span><span class="metric-score">${scoreLabel}</span></div>`;
}

function renderResults() {
  const chart = document.getElementById("results-chart");
  if (!chart) return;
  if (!reportData) {
    chart.innerHTML = `<p class="loading-message">${COPY[locale].loadingResults}</p>`;
    return;
  }
  const graphOneText = "G1";
  const graphTwoText = "G2";
  const rows = METHODS.map((method) => {
    const label = method[locale];
    let series = "";
    let detail = "";
    if (method.kind === "baseline") {
      detail = COPY[locale].baseline;
      series = makeSeries(metricFor(method), COPY[locale].referenceModel, "", "ref");
    } else if (method.kind === "reference") {
      detail = COPY[locale].graphFree;
      series = makeSeries(metricFor(method, "G1"), COPY[locale].referenceModel, "", "ref");
    } else {
      detail = COPY[locale].connectomeBased;
      series = makeSeries(metricFor(method, "G1"), graphOneText, "", "g1") + makeSeries(metricFor(method, "G2"), graphTwoText, "", "g2");
    }
    return `<article class="chart-row"><div class="chart-method">${label}<small>${detail}</small></div><div class="chart-series">${series}</div></article>`;
  }).join("");
  chart.innerHTML = rows || `<p class="chart-error">${COPY[locale].noResults}</p>`;
  const caption = document.getElementById("chart-caption");
  caption.textContent = activeSplit === "validation" ? COPY[locale].validationCaption : COPY[locale].testCaption;
}

function findHopDistances(graph) {
  const adjacency = new Map(graph.node_ids.map((id) => [id, new Set()]));
  graph.edges.forEach(([source, target]) => {
    adjacency.get(source)?.add(target);
    adjacency.get(target)?.add(source);
  });
  const distances = new Map([[810979, 0]]);
  const queue = [810979];
  for (let index = 0; index < queue.length; index += 1) {
    const source = queue[index];
    if (distances.get(source) >= 2) continue;
    adjacency.get(source)?.forEach((target) => {
      if (!distances.has(target)) {
        distances.set(target, distances.get(source) + 1);
        queue.push(target);
      }
    });
  }
  return distances;
}

function buildNetworkSvg() {
  const svg = document.getElementById("network-svg");
  if (!svg || !graphData) return;
  const width = 500;
  const height = 320;
  const cx = width / 2;
  const cy = height / 2;
  const radius = 146;
  const signs = new Map(graphData.node_signs);
  const inputIds = new Set(graphData.input_node_ids);
  const outputIds = new Set(graphData.output_node_ids);
  const positions = new Map();

  graphData.node_ids.forEach((id, index) => {
    const angle = index * 2.399963229728653;
    const radial = Math.sqrt((index + .5) / graphData.node_ids.length);
    positions.set(id, {
      x: cx + Math.cos(angle) * radius * radial,
      y: cy + Math.sin(angle) * radius * radial
    });
  });

  const edgeMarkup = [];
  const sampleStride = 6;
  graphData.edges.forEach(([source, target, weight], index) => {
    if (index % sampleStride !== 0) return;
    const start = positions.get(source);
    const end = positions.get(target);
    if (!start || !end) return;
    const sourceHop = hopDistances.get(source) ?? -1;
    const targetHop = hopDistances.get(target) ?? -1;
    const minHop = Math.min(sourceHop, targetHop);
    const maxHop = Math.max(sourceHop, targetHop);
    const frontier = maxHop === minHop + 1 && maxHop <= 2 ? maxHop : 0;
    const weightScale = (.38 + Math.min(.5, Math.log1p(weight) * .06)).toFixed(2);
    edgeMarkup.push(`<line class="network-edge" x1="${start.x.toFixed(2)}" y1="${start.y.toFixed(2)}" x2="${end.x.toFixed(2)}" y2="${end.y.toFixed(2)}" stroke-width="${weightScale}" data-sign="${signs.get(source) ?? 1}" data-frontier="${frontier}"/>`);
  });

  const nodeMarkup = graphData.node_ids.map((id) => {
    const point = positions.get(id);
    const role = id === 810979 ? "seed" : inputIds.has(id) ? "input" : outputIds.has(id) ? "output" : "internal";
    const distance = hopDistances.get(id) ?? -1;
    const radiusValue = role === "internal" ? 1.45 : 2.5;
    return `<circle class="network-node" cx="${point.x.toFixed(2)}" cy="${point.y.toFixed(2)}" r="${radiusValue}" data-role="${role}" data-sign="${signs.get(id) ?? 1}" data-hop="${distance}"/>`;
  }).join("");

  svg.dataset.graph = activeGraph;
  svg.innerHTML = `<g id="network-rotor" class="network-rotor" data-hop-stage="${activeHopStage}">${edgeMarkup.join("")}${nodeMarkup}</g>`;
}

function updateRotation() {
  const panel = document.querySelector(".hero-visual");
  const paused = !rotationEnabled || pointerOverNetwork || document.hidden;
  panel?.classList.toggle("is-rotation-paused", paused);
  syncRotationButton();
}

function connectRepositoryLinks() {
  const host = window.location.hostname;
  const githubHost = host.endsWith(".github.io");
  const owner = githubHost ? host.slice(0, -".github.io".length) : "";
  const repository = window.location.pathname.split("/").filter(Boolean)[0] || "";
  const base = githubHost && repository ? `https://github.com/${owner}/${repository}` : "https://github.com";
  document.querySelectorAll("[data-repo-link]").forEach((link) => { link.href = base; });
  document.querySelectorAll("[data-repo-path]").forEach((link) => { link.href = `${base}/blob/${SOURCE_BRANCH}/${link.dataset.repoPath}`; });
}

async function loadSiteData() {
  try {
    const [reportResponse, graphResponse] = await Promise.all([
      fetch("./data/report-results.json"),
      fetch("./data/subgraph-g2.json")
    ]);
    if (!reportResponse.ok || !graphResponse.ok) throw new Error("Unable to load site data.");
    [reportData, graphData] = await Promise.all([reportResponse.json(), graphResponse.json()]);
    hopDistances = findHopDistances(graphData);
    renderResults();
    buildNetworkSvg();
    updateRotation();
  } catch (error) {
    const chart = document.getElementById("results-chart");
    if (chart) chart.innerHTML = `<p class="chart-error">${COPY[locale].noResults}</p>`;
    const svg = document.getElementById("network-svg");
    if (svg) svg.setAttribute("aria-label", COPY[locale].noResults);
  }
}

document.getElementById("language-toggle").addEventListener("click", () => {
  locale = locale === "en" ? "zh" : "en";
  translatePage();
});

document.querySelectorAll(".result-toggle").forEach((button) => {
  button.addEventListener("click", () => {
    activeDepth = button.dataset.depth;
    document.querySelectorAll(".result-toggle").forEach((item) => {
      const selected = item === button;
      item.classList.toggle("is-active", selected);
      item.setAttribute("aria-pressed", String(selected));
    });
    renderResults();
  });
});

document.querySelectorAll(".split-toggle").forEach((button) => {
  button.addEventListener("click", () => {
    activeSplit = button.dataset.split;
    document.querySelectorAll(".split-toggle").forEach((item) => {
      const selected = item === button;
      item.classList.toggle("is-active", selected);
      item.setAttribute("aria-pressed", String(selected));
    });
    renderResults();
  });
});

document.querySelectorAll(".graph-toggle").forEach((button) => {
  button.addEventListener("click", () => {
    activeGraph = button.dataset.graph;
    document.querySelectorAll(".graph-toggle").forEach((item) => {
      const selected = item === button;
      item.classList.toggle("is-active", selected);
      item.setAttribute("aria-pressed", String(selected));
    });
    const svg = document.getElementById("network-svg");
    if (svg) svg.dataset.graph = activeGraph;
  });
});

document.querySelectorAll(".hop-step").forEach((button) => {
  button.addEventListener("click", () => {
    hopTimers.forEach(window.clearTimeout);
    hopTimers = [];
    const stage = Number(button.dataset.hopStage);
    const statusKey = stage === 0 ? "hopStatusSeed" : stage === 1 ? "hopStatusOne" : "hopStatusTwo";
    setHopStage(stage, statusKey);
  });
});

document.getElementById("hop-play").addEventListener("click", playHopAnimation);
document.getElementById("rotation-toggle").addEventListener("click", () => {
  rotationEnabled = !rotationEnabled;
  updateRotation();
});

const networkPanel = document.querySelector(".hero-visual");
networkPanel.addEventListener("pointerenter", () => {
  pointerOverNetwork = true;
  updateRotation();
});
networkPanel.addEventListener("pointerleave", () => {
  pointerOverNetwork = false;
  updateRotation();
});
document.addEventListener("visibilitychange", updateRotation);
connectRepositoryLinks();
translatePage();
loadSiteData();
