# 樹莓派現場辨識程式：部署與執行

程式：`scripts/pi_live.py`。規則見 [12/5 實拍規則](live-1205-protocol.md)。

## Mac 上已完成的測試（2026-12-03）

- 用「假相機」把 D-01 到 D-12 的原圖當成剛拍的照片，跑完 12 張。預測、信心值、裁切圖雜湊都和 [D20 評估](d20-v1.md) 的新模型結果完全相同（12／12），表示程式的裁切與推論和評估時一致。
- 重拍（只能選「對焦失敗」或「程式錯誤」）、暫停、再次執行從下一張繼續，都已測過。

## 放上樹莓派（Mac 終端機）

先確認 Pi 已開機、和 Mac 在同一個網路。`sherry.local` 找不到時，在 Pi 上用 `hostname -I` 查目前 IP。密碼只在自己的終端機輸入。

```bash
ssh sherry@sherry.local 'mkdir -p ~/pill-review-pi/models ~/pill-review-pi/live1205'
scp scripts/pi_live.py sherry@sherry.local:~/pill-review-pi/
scp outputs/mixpi-rev-20261202-203026/weights/selected.pt sherry@sherry.local:~/pill-review-pi/models/
scp ../1205樹莓派實拍/實拍清單.csv "../1130樹莓派相片/先導 P/重拍_自動對焦/P-01_a1.json" sherry@sherry.local:~/pill-review-pi/live1205/
```

`P-01_a1.json` 是 11/30 D、T 場次用的相機鎖定檔（對焦 6.484、快門 5967、增益 1.123、白平衡 2.0713,1.8109），讓實拍和訓練照片的相機設定相同。

## 在樹莓派執行

Pi 上已放好兩個啟動腳本（在 `~/pill-review-pi/live1205/`）：`trial.sh` 試跑存到 `trial-cam`，`run.sh` 正式拍攝存到 `run`。從 Mac 終端機執行：

```bash
ssh -t sherry@sherry.local 'bash ~/pill-review-pi/live1205/run.sh'
```

腳本內容等同：

```bash
source ~/pill-inference-venv/bin/activate
python ~/pill-review-pi/pi_live.py \
  --model ~/pill-review-pi/models/selected.pt \
  --answers ~/pill-review-pi/live1205/實拍清單.csv \
  --lock ~/pill-review-pi/live1205/P-01_a1.json \
  --out ~/pill-review-pi/live1205/run
```

- 程式會先檢查模型和答案清單的雜湊，不對就停止。
- 每張照片：照畫面指示擺藥 → Enter 拍照 → 畫面顯示辨識結果、實際擺放、對錯與秒數 → Enter 採用。
- 打 p 再按 Enter 會採用並暫停；再執行同一個指令，會從還沒採用的照片繼續。

### 邊拍邊看框框照片（Mac 另開一個終端機分頁）

```bash
bash scripts/watch_pred.sh run
```

- 每拍完一張，Pi 上新的 `_pred.jpg`（畫好辨識框）會自動傳回 Mac，存到 `1205樹莓派實拍/run_即時框圖/`，並用「預覽程式」打開。試跑時改成 `trial-cam`。
- 只負責顯示，不改 Pi 上的辨識程式。秒數只算到 Pi 終端機顯示文字結果為止，照片跳出時間不計入。
- 測試（2026-12-03）：Pi 出現新檔後約 0.8 秒在 Mac 打開。
- 按 Ctrl-C 結束。

## 樹莓派上的檢查（2026-12-03）

- 環境：Python 3.13.5、Ultralytics 8.4.177、torch 2.14.1+cpu，相機 imx708。程式、模型、答案清單、鎖定檔的 SHA-256 與 Mac 相同。
- 假相機跑 D-01～D-12：12 張的預測與信心值和 Mac 完全相同，裁切圖像素相同（PNG 檔案雜湊因壓縮不同而不同）。Pi CPU 每張辨識約 0.55 秒，啟動＋預熱約 4–5 秒。
- 真實相機試拍 1 張（消氣爽×1，存在 `1205樹莓派實拍/trial-cam/`，不算正式結果）：
  - 辨識正確，信心 0.91；總共 2.44 秒（拍照 1.89、辨識 0.55）。
  - 對焦位置、快門、增益、白平衡與 11/30 的 D-13 相同。藥錠大小 263×272 像素（D-13 265×263），清晰度（Laplacian 變異數）13.5（D-13 11.0）。
  - 相機測到的環境光比 11/30 少約 17%，但背景亮度幾乎相同。
- 修正：啟動腳本原本過濾警告時也擋掉了輸入提示（Python 的提示寫在 stderr），已改為 `PYTHONWARNINGS=ignore`、不過濾輸出。

## 拍完後取回（Mac 終端機）

```bash
scp -r sherry@sherry.local:~/pill-review-pi/live1205/run ../1205樹莓派實拍/
```

之後在 Mac 用舊模型離線跑同一批裁切圖，做新舊對照。
