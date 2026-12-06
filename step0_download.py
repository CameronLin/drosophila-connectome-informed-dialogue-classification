#!/usr/bin/env python3
"""Step 0:取得固定版本的 MaleCNS 原始檔(約 1.1 GB)與 E5 模型(約 490 MB)。

已存在且雜湊正確的檔案會跳過。本機已經有檔案時可以用複製代替下載:
  python step0_download.py --connectome-from <放兩個 .feather 的資料夾> --e5-from <E5 snapshot 資料夾>
"""

from __future__ import annotations

import argparse
import shutil
import urllib.request
from pathlib import Path

from flycall import e5
from flycall.config import E5_REVISION, E5_SNAPSHOT, RAW, sha256_file
from flycall.sources import BASE_URL, CONNECTOME_FILES


def fetch(spec: dict, copy_from: Path | None) -> None:
    # 已存在、大小與雜湊都正確 → 直接跳過,不重複下載
    target = RAW / spec["name"]
    if target.is_file() and target.stat().st_size == spec["bytes"] and sha256_file(target) == spec["sha256"]:
        print(f"已存在:{target.name}")
        return
    # 先寫到 .partial 暫存檔,驗證通過才改名,避免留下不完整的檔案
    partial = target.with_name(target.name + ".partial")
    # 兩種取得方式:從本機資料夾複製,或從網路下載
    if copy_from:
        print(f"複製 {spec['name']} ...", flush=True)
        shutil.copyfile(copy_from / spec["name"], partial)
    else:
        print(f"下載 {spec['name']}({spec['bytes'] / 1e6:.0f} MB)...", flush=True)
        # generation 參數固定雲端物件的版本;User-Agent 使用通用名稱
        request = urllib.request.Request(
            f"{BASE_URL}{spec['name']}?generation={spec['generation']}", headers={"User-Agent": "flycall-reproduce"}
        )
        # 串流下載,每次寫入 8 MB
        with urllib.request.urlopen(request) as response, partial.open("wb") as stream:
            shutil.copyfileobj(response, stream, 8 * 1024 * 1024)
    # 驗證大小與 SHA-256;不符就保留 .partial 供檢查,並中止
    if partial.stat().st_size != spec["bytes"] or sha256_file(partial) != spec["sha256"]:
        raise SystemExit(f"{spec['name']} 的大小或 SHA-256 不符,已保留在 {partial}。")
    # 驗證通過 → 改成正式檔名
    partial.replace(target)
    print(f"完成:{target.name}(SHA-256 正確)")


def fetch_e5(copy_from: Path | None) -> None:
    # E5 模型的取得順序:已經存在 > 從本機複製 > 從 Hugging Face 下載(固定 revision)
    if all((E5_SNAPSHOT / name).is_file() for name in e5.MODEL_FILES):
        print("E5 已存在,檢查雜湊 ...")
    elif copy_from:
        for name in e5.MODEL_FILES:
            (E5_SNAPSHOT / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(copy_from / name, E5_SNAPSHOT / name)
    else:
        from huggingface_hub import snapshot_download

        snapshot_download(e5.MODEL_ID, revision=E5_REVISION, local_dir=str(E5_SNAPSHOT),
                          allow_patterns=list(e5.MODEL_FILES))
    # 不論從哪裡來,最後都逐檔檢查 SHA-256
    e5.verify_snapshot()
    print("E5 snapshot 雜湊正確。")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--connectome-from", type=Path, help="改從本機資料夾複製兩個 MaleCNS 檔案")
    parser.add_argument("--e5-from", type=Path, help="改從本機 E5 snapshot 資料夾複製")
    args = parser.parse_args()
    # RAW:原始大檔的存放資料夾(在專案資料夾外,見 flycall/config.py)
    RAW.mkdir(parents=True, exist_ok=True)
    print(f"大型檔案位置:{RAW.parent}")
    for spec in CONNECTOME_FILES:
        fetch(spec, args.connectome_from)
    fetch_e5(args.e5_from)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
