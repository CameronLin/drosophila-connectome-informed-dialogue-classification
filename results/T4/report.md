# T = 4：Fly A / Fly B（validation）

資料 v2.0.0（合成資料，自動品質檢查通過、未經人工複核）。Seeds 42, 1337, 2026；數值為 validation Macro-F1 平均 ± 樣本標準差。test 未讀取。

| 組合 | G1 | G2 |
|---|---:|---:|
| Fly A（distance）→ SVM | 0.8958 ± 0.0367 | 0.9042 ± 0.0105 |
| Fly A（distance+SupCon）→ SVM | 0.9142 ± 0.0109 | 0.9048 ± 0.0115 |
| LDA → SVM（參考，與圖無關） | 0.9132 ± 0.0000 | 0.9132 ± 0.0000 |
| LDA → Fly B | 0.8233 ± 0.0176 | 0.8860 ± 0.0186 |
| Fly A（distance）→ Fly B | 0.8827 ± 0.0308 | 0.8985 ± 0.0428 |
| Fly A（distance+SupCon）→ Fly B | 0.8827 ± 0.0674 | 0.8954 ± 0.0187 |

## 差異（三個 seed 同號且 |平均| ≥ 0.02 才算一致）

| 比較 | 組合 | 平均 Δ | 各 seed | 判讀 |
|---|---|---:|---|---|
| 加入抑制（G2 − G1） | Fly A（distance）→ SVM | +0.0085 | +0.0585, -0.0135, -0.0196 | 不明確 |
| 加入抑制（G2 − G1） | Fly A（distance+SupCon）→ SVM | -0.0095 | -0.0124, -0.0164, +0.0005 | 不明確 |
| 加入抑制（G2 − G1） | LDA → Fly B | +0.0627 | +0.0392, +0.0970, +0.0518 | 一致 |
| 加入抑制（G2 − G1） | Fly A（distance）→ Fly B | +0.0158 | +0.0989, -0.0411, -0.0104 | 不明確 |
| 加入抑制（G2 − G1） | Fly A（distance+SupCon）→ Fly B | +0.0127 | -0.0271, -0.0021, +0.0675 | 不明確 |
| Fly A 目標（SupCon − distance），G1 | → SVM | +0.0184 | +0.0718, +0.0022, -0.0186 | 不明確 |
| Fly A 目標（SupCon − distance），G1 | → Fly B | -0.0001 | +0.0859, +0.0021, -0.0883 | 不明確 |
| Fly A 目標（SupCon − distance），G2 | → SVM | +0.0005 | +0.0009, -0.0007, +0.0015 | 不明確 |
| Fly A 目標（SupCon − distance），G2 | → Fly B | -0.0031 | -0.0401, +0.0411, -0.0104 | 不明確 |

## 交叉驗證選出的設定

| 圖 | 項目 | 學習率 | 最終 epoch |
|---|---|---:|---:|
| G1 | Fly A distance | 0.001 | 74 |
| G1 | Fly A distance_supcon | 0.01 | 8 |
| G1 | Fly B on lda | 0.01 | 6 |
| G1 | Fly B on fly_a_distance | 0.01 | 26 |
| G1 | Fly B on fly_a_distance_supcon | 0.01 | 10 |
| G2 | Fly A distance | 0.003 | 56 |
| G2 | Fly A distance_supcon | 0.003 | 15 |
| G2 | Fly B on lda | 0.01 | 6 |
| G2 | Fly B on fly_a_distance | 0.01 | 20 |
| G2 | Fly B on fly_a_distance_supcon | 0.003 | 21 |

## Fly A validation 距離 stress（越低越能保留距離）

| 圖 | distance | distance+SupCon |
|---|---:|---:|
| G1 | 0.0035 | 0.1177 |
| G2 | 0.0038 | 0.1068 |
