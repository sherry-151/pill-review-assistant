#!/bin/bash
# 在樹莓派上拍一張照片，檔名＝包號。
# 用法：
#   ./shoot.sh D-05          拍藥包 D-05      → ~/1130樹莓派相片/D/D-05.jpg
#   ./shoot.sh D bg_start    拍 D 場次開始空背景 → ~/1130樹莓派相片/D/D_bg_start.jpg
#   ./shoot.sh D bg_end      拍 D 場次結束空背景 → ~/1130樹莓派相片/D/D_bg_end.jpg
# 已存在的檔案不會被覆蓋；重拍會存成 D-05_retake1.jpg、_retake2…

ROOT="$HOME/1130樹莓派相片"
PLAN="$HOME/packplan-v2.csv"

if [ "$2" = "bg_start" ] || [ "$2" = "bg_end" ]; then
  SESSION="$1"
  NAME="${1}_$2"
else
  NAME="$1"
  SESSION="${1%%-*}"
  if [ -f "$PLAN" ] && ! grep -q "^${NAME}," "$PLAN"; then
    echo "❌ 清單裡沒有包號 ${NAME}，請檢查輸入（例如 D-05、T1-12）"; exit 1
  fi
fi

case "$SESSION" in P|D|T1|T2|T3) ;; *) echo "❌ 場次只能是 P、D、T1、T2、T3"; exit 1;; esac

DIR="$ROOT/$SESSION"
mkdir -p "$DIR"
OUT="$DIR/$NAME.jpg"
n=1
while [ -e "$OUT" ]; do OUT="$DIR/${NAME}_retake$n.jpg"; n=$((n+1)); done

rpicam-still -n -t 1500 -o "$OUT" && echo "✅ 已存：$OUT"
