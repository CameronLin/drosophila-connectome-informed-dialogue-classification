# 資料來源與授權

## MaleCNS v1.0 連接圖

- 官方下載頁:https://male-cns.janelia.org/download/
- 授權:CC BY 4.0(https://creativecommons.org/licenses/by/4.0/)
- 引用:Berg S. et al., “Sexual dimorphism in the complete Drosophila male central nervous system connectome,” *Cell* 189(18), 5504–5526.e15 (2026), https://doi.org/10.1016/j.cell.2026.08.015
- 製作單位:FlyEM Project Team(HHMI Janelia Research Campus)、劍橋大學動物學系、MRC 分子生物學實驗室、Google Research

網址前綴:`https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/`

| 檔案 | 大小 (bytes) | generation | SHA-256 |
|---|---:|---|---|
| `connectome-weights-male-cns-v1.0-minconf-0.5.feather` | 1,051,241,946 | 1780494887545976 | `e35da783d1c686b2b58b3b87cd6a403ae43bfcfba8bff28e08ef752c1a56afc1` |
| `body-neurotransmitters-male-cns-v1.0.feather` | 43,282,834 | 1780894899156750 | `95c9289220663abeb3409f3ad9e5a7f8a53f8093f5139d15502cd08da8879621` |

**本專案對原始資料的改動:** 只取其中 500 個神經元的子圖;另外依 `consensus_nt` 加上正負號欄位。原始檔不修改。

### 正負號規則

| 神經傳導物質 | 正負號 |
|---|---|
| 乙醯膽鹼 | +1 |
| GABA、組織胺 | −1 |
| 麩胺酸 | −1(G2 採用) |
| 多巴胺、章魚胺、血清素、unclear、缺值 | 不指定(選子圖時跳過) |

麩胺酸視為抑制的依據:Shiu P.K. et al., *Nature* 634, 210–219 (2024), https://doi.org/10.1038/s41586-024-07763-9。

## 文字嵌入模型

`intfloat/multilingual-e5-small`,固定 revision `614241f622f53c4eeff9890bdc4f31cfecc418b3`(Hugging Face)。各檔案的 SHA-256 列在 `flycall/e5.py`。

## 通話資料集 v2.0.0

合成的臺北 1999 客服通話逐字稿 1,000 筆(5 類 × 200;train 700 / validation 150 / test 150),由 Claude 逐筆撰寫。自動品質檢查通過,**未經人工複核**。檢查結果見 `data/dataset_v2/validation_report_v2.0.0.md`,已知問題見 `data/dataset_v2/KNOWN_ISSUES.md`。

這兩份文件是原專案的原文,其中提到的腳本路徑(`scripts/...`、`.scratch/...`)不在本資料夾內。
