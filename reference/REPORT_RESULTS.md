# 報告採用的結果（資料 v2.0.0，G1 / G2）

Macro-F1；果蠅模型為 seeds 42 / 1337 / 2026 平均。合成資料，自動品質檢查通過、未經人工複核。
test 為 2026-11-14 唯一一次評估。完整數值見 `report_results.json`。

| 組合 | T=2 G1 val | T=2 G2 val | T=4 G1 val | T=4 G2 val | T=2 G1 test | T=2 G2 test | T=4 G1 test | T=4 G2 test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fly A（distance）→ SVM | 0.895 | 0.922 | 0.896 | 0.904 | 0.800 | 0.768 | 0.778 | 0.799 |
| Fly A（distance+SupCon）→ SVM | 0.938 | 0.936 | 0.914 | 0.905 | 0.914 | 0.922 | 0.901 | 0.896 |
| LDA → SVM（與圖無關） | 0.913 | 0.913 | 0.913 | 0.913 | 0.899 | 0.899 | 0.899 | 0.899 |
| LDA → Fly B | 0.879 | 0.876 | 0.823 | 0.886 | 0.875 | 0.857 | 0.852 | 0.887 |
| Fly A（distance）→ Fly B | 0.885 | 0.901 | 0.883 | 0.899 | 0.814 | 0.821 | 0.795 | 0.803 |
| Fly A（distance+SupCon）→ Fly B | 0.914 | 0.919 | 0.883 | 0.895 | 0.869 | 0.887 | 0.868 | 0.908 |

| E5 基準模型 | validation | test |
|---|---:|---:|
| e5_logistic_regression | 0.953 | 0.791 |
| e5_mlp | 0.946 | 0.845 |
| e5_lda_logistic | 0.907 | 0.891 |

讀 test 之前依 validation 選定的 Fly 模型：`T2/G2/fly_a_distance_supcon_to_fly_b`，test 0.887 ± 0.018。
