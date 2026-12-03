#!/bin/bash
# 在 Mac 上執行：盯著 Pi 的辨識資料夾，每出現一張新的框框照片（*_pred.jpg）就傳回 Mac 並用「預覽程式」打開。
# 只負責顯示，不改 Pi 上的辨識程式，也不影響計時（秒數只算到 Pi 終端機顯示文字結果為止）。
#
# 用法（在 pill-review-assistant 資料夾）：
#   bash scripts/watch_pred.sh run          # 12/5 正式拍攝
#   bash scripts/watch_pred.sh trial-cam    # 試跑
# 按 Ctrl-C 結束。

FOLDER="${1:?請指定 run 或 trial-cam}"
PI=sherry@sherry.local
REMOTE="pill-review-pi/live1205/$FOLDER"
LOCAL="$(cd "$(dirname "$0")/../.." && pwd)/1205樹莓派實拍/${FOLDER}_即時框圖"
mkdir -p "$LOCAL"

# 共用一條 SSH 連線，每次查詢不用重新連線。
SOCK="$HOME/.ssh/watch_pred_%r@%h"
SSH=(ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPath="$SOCK" -o ControlPersist=10m)
"${SSH[@]}" "$PI" true || { echo "連不到 Pi，請確認 Pi 已開機。"; exit 1; }

# 啟動前已經有的照片不打開，只顯示之後新拍的。
seen="$("${SSH[@]}" "$PI" "ls $REMOTE 2>/dev/null | grep '_pred.jpg$'")"
echo "開始監看 Pi 的 $REMOTE；新拍的框框照片會存到 $LOCAL 並自動打開。按 Ctrl-C 結束。"

while true; do
  now="$("${SSH[@]}" "$PI" "ls $REMOTE 2>/dev/null | grep '_pred.jpg$'")"
  while IFS= read -r f; do
    [ -z "$f" ] && continue
    if ! grep -qxF "$f" <<< "$seen"; then
      sleep 0.3  # 等 Pi 把檔案寫完
      if scp -q -o ControlPath="$SOCK" "$PI:$REMOTE/$f" "$LOCAL/$f"; then
        open -a Preview "$LOCAL/$f"
        echo "$(date +%H:%M:%S) 已打開 $f"
        seen="$seen"$'\n'"$f"
      fi
    fi
  done <<< "$now"
  sleep 1
done
