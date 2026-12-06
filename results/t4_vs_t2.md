# T = 4 − T = 2（validation Macro-F1）

| 圖 | 組合 | T=2 | T=4 | Δ | 判讀 |
|---|---|---:|---:|---:|---|
| G1 | Fly A（distance）→ SVM | 0.8952 | 0.8958 | +0.0006 | 不明確 |
| G1 | Fly A（distance+SupCon）→ SVM | 0.9381 | 0.9142 | -0.0238 | 一致 |
| G1 | LDA → SVM（參考，與圖無關） | 0.9132 | 0.9132 | +0.0000 | 不明確 |
| G1 | LDA → Fly B | 0.8793 | 0.8233 | -0.0560 | 一致 |
| G1 | Fly A（distance）→ Fly B | 0.8855 | 0.8827 | -0.0027 | 不明確 |
| G1 | Fly A（distance+SupCon）→ Fly B | 0.9141 | 0.8827 | -0.0314 | 不明確 |
| G2 | Fly A（distance）→ SVM | 0.9223 | 0.9042 | -0.0180 | 不明確 |
| G2 | Fly A（distance+SupCon）→ SVM | 0.9357 | 0.9048 | -0.0309 | 一致 |
| G2 | LDA → SVM（參考，與圖無關） | 0.9132 | 0.9132 | +0.0000 | 不明確 |
| G2 | LDA → Fly B | 0.8756 | 0.8860 | +0.0104 | 不明確 |
| G2 | Fly A（distance）→ Fly B | 0.9006 | 0.8985 | -0.0021 | 不明確 |
| G2 | Fly A（distance+SupCon）→ Fly B | 0.9187 | 0.8954 | -0.0233 | 不明確 |
