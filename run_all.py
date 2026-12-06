#!/usr/bin/env python3
"""依序執行 step0 → step6,最後 verify。任何一步失敗就停止。

  python run_all.py
  python run_all.py --connectome-from <資料夾> --e5-from <資料夾>   # 用本機檔案代替下載
  python run_all.py --evaluate-test                                 # 另外重現 test 評估(見 step7 說明)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

# 本檔所在的資料夾(所有 step 腳本都在這裡)
ROOT = Path(__file__).resolve().parent


def run(script: str, *arguments: str) -> None:
    # 用同一個 Python 直譯器執行子腳本:-B 不產生 .pyc,-X utf8 強制 UTF-8(避免 Windows 中文亂碼)
    print(f"\n===== {script} {' '.join(arguments)}", flush=True)
    code = subprocess.call([sys.executable, "-B", "-X", "utf8", str(ROOT / script), *arguments])
    # 子腳本的結束碼不是 0 → 整個流程中止
    if code:
        raise SystemExit(f"{script} 失敗(exit {code})。")


def main() -> int:
    # 命令列參數;--evaluate-test 沒加時,不會讀取 test
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--connectome-from")
    parser.add_argument("--e5-from")
    parser.add_argument("--evaluate-test", action="store_true")
    args = parser.parse_args()
    # 只有使用者給了 --connectome-from / --e5-from,才轉交給 step0(改用本機檔案代替下載)
    copy = []
    if args.connectome_from:
        copy += ["--connectome-from", args.connectome_from]
    if args.e5_from:
        copy += ["--e5-from", args.e5_from]
    # 依序執行:step0 下載 → step1 ~ step6;任何一步失敗就中止
    run("step0_download.py", *copy)
    for script in ("step1_build_connectome.py", "step2_select_subgraph.py", "step3_embed.py",
                   "step4_baselines.py", "step5_train.py", "step6_brain_compare.py"):
        run(script)
    # step7 會讀 test,所以預設不跑,必須明確加上 --evaluate-test
    if args.evaluate_test:
        run("step7_test_eval.py", "--evaluate-test")
    # 最後把結果與報告採用的原始結果逐項比對
    run("verify.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
