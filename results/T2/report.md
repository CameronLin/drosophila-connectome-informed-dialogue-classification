# T = 2：Fly A / Fly B（validation）

資料 v2.0.0（合成資料，自動品質檢查通過、未經人工複核）。Seeds 42, 1337, 2026；數值為 validation Macro-F1 平均 ± 樣本標準差。test 未讀取。

| 組合 | G1 | G2 |
|---|---:|---:|
| Fly A（distance）→ SVM | 0.8952 ± 0.0145 | 0.9223 ± 0.0136 |
| Fly A（distance+SupCon）→ SVM | 0.9381 ± 0.0162 | 0.9357 ± 0.0094 |
| LDA → SVM（參考，與圖無關） | 0.9132 ± 0.0000 | 0.9132 ± 0.0000 |
| LDA → Fly B | 0.8793 ± 0.0178 | 0.8756 ± 0.0282 |
| Fly A（distance）→ Fly B | 0.8855 ± 0.0254 | 0.9006 ± 0.0195 |
| Fly A（distance+SupCon）→ Fly B | 0.9141 ± 0.0295 | 0.9187 ± 0.0196 |

## 差異（三個 seed 同號且 |平均| ≥ 0.02 才算一致）

| 比較 | 組合 | 平均 Δ | 各 seed | 判讀 |
|---|---|---:|---|---|
| 加入抑制（G2 − G1） | Fly A（distance）→ SVM | +0.0271 | +0.0265, +0.0070, +0.0478 | 一致 |
| 加入抑制（G2 − G1） | Fly A（distance+SupCon）→ SVM | -0.0024 | -0.0067, -0.0256, +0.0252 | 不明確 |
| 加入抑制（G2 − G1） | LDA → Fly B | -0.0037 | -0.0492, +0.0332, +0.0048 | 不明確 |
| 加入抑制（G2 − G1） | Fly A（distance）→ Fly B | +0.0152 | +0.0268, -0.0052, +0.0239 | 不明確 |
| 加入抑制（G2 − G1） | Fly A（distance+SupCon）→ Fly B | +0.0046 | +0.0077, -0.0446, +0.0508 | 不明確 |
| Fly A 目標（SupCon − distance），G1 | → SVM | +0.0429 | +0.0336, +0.0530, +0.0420 | 一致 |
| Fly A 目標（SupCon − distance），G1 | → Fly B | +0.0286 | +0.0124, +0.0409, +0.0325 | 一致 |
| Fly A 目標（SupCon − distance），G2 | → SVM | +0.0134 | +0.0004, +0.0205, +0.0194 | 不明確 |
| Fly A 目標（SupCon − distance），G2 | → Fly B | +0.0180 | -0.0067, +0.0014, +0.0594 | 不明確 |

## 交叉驗證選出的設定

| 圖 | 項目 | 學習率 | 最終 epoch |
|---|---|---:|---:|
| G1 | Fly A distance | 0.001 | 84 |
| G1 | Fly A distance_supcon | 0.003 | 8 |
| G1 | Fly B on lda | 0.01 | 6 |
| G1 | Fly B on fly_a_distance | 0.01 | 21 |
| G1 | Fly B on fly_a_distance_supcon | 0.003 | 31 |
| G2 | Fly A distance | 0.01 | 58 |
| G2 | Fly A distance_supcon | 0.01 | 7 |
| G2 | Fly B on lda | 0.01 | 7 |
| G2 | Fly B on fly_a_distance | 0.01 | 23 |
| G2 | Fly B on fly_a_distance_supcon | 0.003 | 31 |

## Fly A validation 距離 stress（越低越能保留距離）

| 圖 | distance | distance+SupCon |
|---|---:|---:|
| G1 | 0.0036 | 0.1022 |
| G2 | 0.0056 | 0.1181 |
