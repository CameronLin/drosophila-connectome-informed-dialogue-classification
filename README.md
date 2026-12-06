# FlyCall-1999:G1 / G2 重現版

用果蠅腦連接圖(MaleCNS v1.0)當模型骨架,做臺北 1999 客服通話的五類分類。這個資料夾只包含報告採用的部分:**資料集 v2.0.0、子圖 G1 / G2、T = 2 與 T = 4**,可以從原始連接圖一路重跑到最終結果。

```
連接圖原始檔 ─step1→ 全腦邊表 + 正負號 ─step2→ 起始點 → 500 點子圖 → G1、G2
通話逐字稿   ─step3→ E5 384 維 ─┬─step4→ E5 基準模型
                                └─step5→ {Fly A, LDA} × {SVM, Fly B} ─step6→ 腦部比較 ─step7→ test
```

## 專案展示頁

GitHub Pages 展示頁的原始檔位於 [`docs/`](docs/)，發布方式見 [`PAGES.md`](PAGES.md)。

## 資料夾

| 路徑 | 內容 |
|---|---|
| `data/dataset_v2/` | 通話資料(JSONL、CSV)、類別定義、固定切分、品質檢查與已知問題 |
| `step0` … `step7` | 依序執行的流程 |
| `flycall/` | 各步驟共用的程式 |
| `reference/` | 報告採用的原始結果([`REPORT_RESULTS.md`](reference/REPORT_RESULTS.md) 可直接閱讀) |
| `verify.py` | 把 `results/`(或重跑結果)和 `reference/` 逐項比對 |
| `results/` | **最終結果**:2026-12-01 從頭重跑的產物(見下一節) |
| [`SOURCES.md`](SOURCES.md) | 外部檔案的網址、雜湊、授權與引用 |

## 已保存的最終結果

| 想看什麼 | 檔案 |
|---|---|
| 報告數字總表(validation 與 test) | `reference/REPORT_RESULTS.md` |
| T = 2 / T = 4 的 validation 表、G2 − G1 差異、選定設定 | `results/T2/report.md`、`results/T4/report.md`(完整數值在同資料夾 `results.json`) |
| T = 4 對 T = 2 | `results/t4_vs_t2.md` |
| Fly A / Fly B 腦部比較 | `results/brain_T2/report.md`、`results/brain_T4/report.md` |
| 訓練好的模型(每個 T 30 個) | `results/T2/checkpoints/`、`results/T4/checkpoints/` |
| 子圖與起始點 | `results/subgraph/` |
| E5 向量、基準模型 | `results/embeddings/`、`results/baselines/` |
| 讀 test 前的鎖定紀錄(重跑產生,只用 validation) | `results/test/lock.json` |
| test 的逐類別指標與混淆矩陣(原始那一次的紀錄,非本資料夾重跑) | `reference/original_test_results.json` |

`results/` 裡沒有 test 分數,因為重跑時沒有讀取 test。`progress.log` 內的輸出路徑是重跑當時的暫存位置,內容之後原樣複製進來。

## 安裝(Windows PowerShell)

需要 Python 3.14.3、[uv](https://docs.astral.sh/uv/)、可用磁碟空間約 25 GB(多數是 step1 的暫存)。虛擬環境請放在雲端同步資料夾以外。

```powershell
$work = "$env:LOCALAPPDATA\FlyCall-1999-G1G2"
uv venv --python 3.14.3 "$work\venv"
uv pip install --python "$work\venv\Scripts\python.exe" --index-strategy unsafe-best-match -r requirements.txt
$py = "$work\venv\Scripts\python.exe"
```

## 重跑前:指定新的結果位置

結果不會被覆寫,而 `results/` 已經放了最終結果。要重跑時,先把輸出指到別的資料夾(同一個終端機有效);下面各指令的 `results/` 就會改成這個位置:

```powershell
$env:FLYCALL_RESULTS = "$work\rerun-results"
```

## 一次跑完

```powershell
& $py -X utf8 run_all.py
```

本機已有原始檔時,可以用複製代替下載:

```powershell
& $py -X utf8 run_all.py --connectome-from <放兩個 .feather 的資料夾> --e5-from <E5 snapshot 資料夾>
```

## 分步執行

| 指令 | 做什麼 | 產物 | 大約時間 |
|---|---|---|---|
| `step0_download.py` | 下載連接圖(1.1 GB)與 E5(490 MB),檢查雜湊 | 工作目錄 `raw/`、`e5/` | 看網速 |
| `step1_build_connectome.py` | 匯入 1.5 億條邊;依神經傳導物質指定正負號 | 工作目錄 `derived/` | 2 分鐘 |
| `step2_select_subgraph.py` | **選起始點**、BFS、選輸入 / 輸出點、建立 G1 與 G2 | `results/subgraph/` | 1 分鐘內 |
| `step3_embed.py` | E5 編碼 train + validation | `results/embeddings/` | 數分鐘 |
| `step4_baselines.py` | E5 → 邏輯迴歸 / MLP / LDA | `results/baselines/` | 1 分鐘內 |
| `step5_train.py` | **T = 2、T = 4** 的調參與訓練 | `results/T2/`、`results/T4/`、`results/t4_vs_t2.*` | 依序跑約 1.5–2 小時;同時跑約 75 分鐘 |
| `step6_brain_compare.py` | Fly A 與 Fly B 的邊改變、活性、損傷實驗 | `results/brain_T2/`、`brain_T4/` | 每個 T 約 5 分鐘 |
| `step7_test_eval.py` | 鎖定設定並核對;加 `--evaluate-test` 才讀 test | `results/test/` | 數分鐘 |
| `verify.py` | 和報告結果比對 | 螢幕輸出 | 數秒 |

`step5_train.py --steps 2` 與 `--steps 4` 可以開兩個終端機同時跑(兩邊都要設定相同的 `FLYCALL_RESULTS`)。結果資料夾不會覆寫。

## 流程重點

### 起始點與子圖(step2)

1. **起始點**:在所有可判定正負號的神經元中,取雜湊(BLAKE2b-128,salt `FlyCallM12-v1`)排序最小者,得到 `810979`(乙醯膽鹼神經元,類型 IN07B098)。這是可重現的抽籤,不是依生物功能挑選。
2. **配額 BFS**:從起始點一層層往外收鄰居(不分方向),同層依同一個雜湊排序;興奮 300、抑制 200,沒有正負號或名額已滿者跳過。兩層收滿 500 個。
3. **邊**:保留兩端都在這 500 點內的原始有向邊,共 6,691 條。
4. **輸入點**:用另一個固定雜湊選 32 個。**輸出點**:在輸入點 2 跳內可到達的其他節點中選 32 個。
5. **G1 / G2**:點、邊、輸入與輸出點完全相同。G1 全部 +1;G2 依神經傳導物質標正負號(麩胺酸 = 抑制)。

### 模型與訓練(step5)

- 圖核心傳遞 T 步,輸入在第 0 步注入,所以訊號最多走 T 跳。T = 2 時能影響輸出的邊有 510 條,T = 4 時 5,602 條。
- Fly A:E5 → 32 維。目標為 `distance`(保留距離)或 `distance_supcon`(距離 + 監督式對比,λ = 1、τ = 0.1)。
- Fly B:輸入(LDA 4 維或 Fly A 32 維)→ 五類。
- 學習率 {0.001, 0.003, 0.01} 與訓練長度,只用 train 的分組 5-fold CV 決定(同一情境家族不拆開);先調 Fly A,再調 Fly B。
- 最終模型用全部 700 筆 train、固定 epoch 訓練;validation 每個模型只讀一次。Seeds:42、1337、2026。

### test(step7)

候選名單與選模規則先用 validation 鎖定,之後才讀 test。**看過 test 分數後,不能再回頭改模型、設定或資料。** 原始實驗在 2026-11-14 評估過一次;這裡的 `--evaluate-test` 只用來重現那一次。原專案有防止重複評估的紀錄機制,本資料夾簡化為「已有結果就拒絕覆寫」。

## 搬移到別的位置或電腦

- 整個資料夾可以直接複製;程式只用相對路徑,資料集已包含在內。
- 大型檔案放在工作目錄(Windows 預設 `%LOCALAPPDATA%\FlyCall-1999-G1G2`),可用環境變數 `FLYCALL_WORK` 改位置。換電腦後重跑 step0、step1 即可重建。
- `FLYCALL_RESULTS` 可把結果寫到其他資料夾,例如保留舊結果另跑一次。
- `data/` 內的檔案以 SHA-256 檢查,請勿用會轉換換行符號的方式傳輸或編輯。

## 重現程度

2026-12-01 在原實驗的同一台 Windows 電腦、依 `requirements.txt` 新建的虛擬環境中,逐步執行 step0–step6,再與原專案的檔案直接比對:

| 項目 | 結果 |
|---|---|
| 全腦邊表(檔案 SHA-256)、1,835,518 個神經元的正負號 | 相同 |
| 起始點、BFS 各層、G1 / G2 子圖定義 | 相同 |
| 850 筆 E5 向量 | 逐位元相同 |
| 三個基準模型的 train / validation 逐筆預測 | 相同 |
| T = 2、T = 4 的交叉驗證分數、選定設定、最終指標 | 相同 |
| 60 個最終模型(T = 2、T = 4 各 30 個) | 檔案逐位元組相同 |
| T = 4 對 T = 2、兩個 T 的腦部比較 | 相同 |
| 讀 test 前選定的模型與 12 個 Fly B 流程的 validation 分數 | 相同 |

沒有驗證的部分:

- **step7 讀 test 的那一段沒有執行**(test 不重開),所以 test 分數尚未用本資料夾重現;`reference/` 裡的 test 數字來自原始那一次。
- step0 的網路下載沒有實際執行(用本機檔案複製;兩個連接圖網址回應正常)。
- `run_all.py` 沒有整串跑過一次,驗證時是逐步執行。
- 其他電腦、作業系統(含 macOS)或套件版本未測試。浮點運算可能有小差異,這時以 `verify.py` 列出的項目判斷。

## 本資料夾刻意不包含

資料 v1、子圖 G0 與 G2-glu+、早期試跑與診斷實驗、工作票與研究筆記、展示介面、訓練後的腦部比較 PNG 圖。需要時請回原專案查閱。

結果來自合成資料,屬研究性質,不代表真實 1999 業務的表現。
