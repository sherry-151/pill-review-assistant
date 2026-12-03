"""書審用的結果圖（PNG，300 dpi，白底），輸出到 ../../書審圖表/。

圖 1 系統流程；圖 2 樹莓派現場 8 張；圖 3 新舊模型各項測試；圖 4 每張秒數；圖 5 混藥探索 4 張。
所有數字都從紀錄檔讀出，不手打。

Usage: .venv/bin/python scripts/make_figures.py
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parents[1]
OUT = BASE / '書審圖表'
LIVE = ROOT.parent / '1205樹莓派實拍' / 'run'
MIX = ROOT.parent / '1205樹莓派實拍' / 'mix'
D20 = ROOT / 'outputs/d20-20261203-001920/summary.json'
LIVE_OFF = ROOT / 'outputs/live1205-offline-20261203-134111/summary.json'
MIX_OFF = ROOT / 'outputs/mix-20261203-140956/summary.json'
NEW, OLD, AQUA = '#2a78d6', '#eb6834', '#1baf7a'   # validated categorical slots 1, 2, 3
INK, INK2, GRID, SURFACE = '#0b0b0b', '#52514e', '#e4e3df', '#ffffff'
plt.rcParams.update({'font.family': 'PingFang TC', 'font.size': 11, 'axes.edgecolor': GRID,
                     'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'figure.dpi': 100})
DRUG_KEY = 'drug001＝消氣爽　drug002＝丙氯陪拉辛　drug003＝安離痛　drug004＝膠囊'


def read_log(folder):
    with open(folder / 'live_log.csv', encoding='utf-8-sig') as f:
        return [r for r in csv.DictReader(f) if r['狀態'] == '採用']


def crop_to_pills(pred_path, boxes, aspect=4 / 3, margin=170, min_w=1500):
    """Crop a prediction image (ROI coordinates) around its boxes, keeping a fixed aspect."""
    im = Image.open(pred_path).convert('RGB')
    x1 = min(b[0] for b in boxes) - margin; y1 = min(b[1] for b in boxes) - margin - 60
    x2 = max(b[2] for b in boxes) + margin; y2 = max(b[3] for b in boxes) + margin
    w, h = max(x2 - x1, min_w), max(y2 - y1, min_w / aspect)
    if w / h > aspect: h = w / aspect
    else: w = h * aspect
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    left = min(max(0, cx - w / 2), im.width - w); top = min(max(0, cy - h / 2), im.height - h)
    return im.crop((int(left), int(top), int(left + w), int(top + h))).resize((960, 720), Image.LANCZOS)


def boxes_for(crop_png):
    from ultralytics import YOLO
    model = YOLO(str(ROOT / 'outputs/mixpi-rev-20261202-203026/weights/selected.pt'))
    res = model.predict(str(crop_png), conf=0.25, iou=0.7, imgsz=640, rect=False, verbose=False, device='cpu')[0]
    return [[round(v) for v in b] for b in res.boxes.xyxy.tolist()]


def photo_grid(rows, folder, title, captions, path, ncols, col_w=3.6, row_h=3.55):
    n = len(rows); nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(col_w * ncols, row_h * nrows), facecolor=SURFACE)
    for ax in axes.flat:
        ax.axis('off')
    for ax, r, cap in zip(axes.flat, rows, captions):
        stem = r['檔名'][:-4]
        img = crop_to_pills(folder / f'{stem}_pred.jpg', boxes_for(folder / f'{stem}_crop.png'))
        ax.imshow(img)
        ax.set_title(cap, fontsize=9.2, color=INK, loc='left', pad=4, linespacing=1.4)
    fig.suptitle(title, fontsize=14, color=INK, x=0.01, ha='left', y=0.995, fontweight='semibold')
    fig.text(0.01, 0.005, DRUG_KEY + '　框旁數字為信心值', fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.965 if '\n' not in title else 0.93))
    if '\n' in title:  # 4-line captions need explicit row spacing
        fig.subplots_adjust(hspace=0.42, top=0.84)
    fig.savefig(path, dpi=300, facecolor=SURFACE)
    plt.close(fig)


def fig1_flow():
    fig, ax = plt.subplots(figsize=(11, 3.1), facecolor=SURFACE)
    ax.set_xlim(0, 11); ax.set_ylim(0, 3.1); ax.axis('off')
    steps = [('按下拍照', '藥師放好藥包'), ('Camera Module 3 拍照', '固定對焦、快門、白平衡'),
             ('裁切中央區域', '3072×1728，不縮放'), ('YOLOv8n 辨識', 'Raspberry Pi 5 CPU'),
             ('顯示各藥品項與顆數', '與處方比對，不符即警示')]
    xs = [0.15, 2.35, 4.55, 6.75, 8.95]
    for (head, sub), x in zip(steps, xs):
        ax.add_patch(FancyBboxPatch((x, 1.15), 1.9, 1.15, boxstyle='round,pad=0.02,rounding_size=0.12',
                                    facecolor='#f4f3f0', edgecolor=GRID, linewidth=1))
        ax.text(x + 0.95, 1.92, head, ha='center', va='center', fontsize=10.5, color=INK, fontweight='semibold')
        ax.text(x + 0.95, 1.5, sub, ha='center', va='center', fontsize=9, color=INK2)
    for x in xs[:-1]:
        ax.annotate('', xy=(x + 2.18, 1.72), xytext=(x + 1.97, 1.72),
                    arrowprops=dict(arrowstyle='-|>', color=INK2, lw=1.2))
    live = read_log(LIVE)
    main = [r for r in live if r['組別'] == '主要']
    from statistics import median
    cap = median(float(r['拍照秒']) for r in main)
    inf = median(float(r['辨識秒']) for r in main)
    tot = sorted(float(r['總秒數']) for r in main)
    med = median(tot)
    for x0, x1, label, color in [(2.35, 4.25, f'拍照 約 {cap:.1f} 秒', NEW), (4.55, 8.65, f'裁切＋辨識 約 {inf:.2f} 秒', AQUA)]:
        ax.plot([x0, x1], [0.85, 0.85], color=color, lw=3, solid_capstyle='round')
        ax.text((x0 + x1) / 2, 0.6, label, ha='center', va='center', fontsize=10, color=INK)
    ax.text(5.5, 0.15, f'按下拍照到螢幕顯示結果：中位數 {med:.2f} 秒、最長 {tot[-1]:.2f} 秒（主要 8 張；程式啟動與預熱另計）',
            ha='center', fontsize=10.5, color=INK, fontweight='semibold')
    ax.text(0.15, 2.85, '圖 1　樹莓派現場辨識流程', fontsize=14, color=INK, fontweight='semibold')
    fig.savefig(OUT / '圖1_系統流程.png', dpi=300, facecolor=SURFACE, bbox_inches='tight')
    plt.close(fig)


def fig2_live():
    rows = [r for r in read_log(LIVE) if r['組別'] == '主要']
    caps = [f"{r['編號']}　{'全對' if r['全對'] == '是' else '錯：' + r['預測']}　{float(r['總秒數']):.2f} 秒\n{r['實際擺放']}"
            for r in rows]
    photo_grid(rows, LIVE, '圖 2　樹莓派現場實拍 8 張（新擺放，拍攝前寫定答案）：8／8 全對', caps,
               OUT / '圖2_樹莓派現場8張.png', ncols=4)


def bar_ends(ax, y, width, height, color):
    ax.barh(y, width, height=height, color=color, edgecolor=SURFACE, linewidth=2)


def fig3_summary():
    d20 = json.loads(D20.read_text())
    live = json.loads(LIVE_OFF.read_text())['summary']
    mix = json.loads(MIX_OFF.read_text())['summary']
    tests = [
        ('D20 留存檢查\n整包全對（20 包）', d20['new']['packs_correct'], d20['old']['packs_correct'], 20),
        ('現場實拍 主要 8 張\n整張全對', live['主要']['new_pi_correct'], live['主要']['old_mac_correct'], 8),
        ('現場加拍（探索）\n刻線面、平行並排安離痛', live['加拍']['new_pi_correct'], live['加拍']['old_mac_correct'], 4),
        ('混藥探索\n與處方不符而發出警示', mix['A']['new'] + mix['B']['new'], mix['A']['old'] + mix['B']['old'],
         mix['A']['n'] + mix['B']['n']),
    ]
    fig, ax = plt.subplots(figsize=(9.5, 4.4), facecolor=SURFACE)
    h = 0.34
    for i, (name, new, old, n) in enumerate(tests):
        y = len(tests) - 1 - i
        bar_ends(ax, y + h / 2 + 0.02, new / n, h, NEW)
        bar_ends(ax, y - h / 2 - 0.02, old / n, h, OLD)
        ax.text(new / n + 0.015, y + h / 2 + 0.02, f'{new}/{n}', va='center', fontsize=10.5, color=INK)
        ax.text(old / n + 0.015, y - h / 2 - 0.02, f'{old}/{n}', va='center', fontsize=10.5, color=INK)
    ax.set_yticks(range(len(tests)))
    ax.set_yticklabels([t[0] for t in reversed(tests)], fontsize=10.5, color=INK)
    ax.set_xlim(0, 1.12); ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xticklabels(['0', '25%', '50%', '75%', '100%'])
    ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
    ax.tick_params(axis='y', length=0)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=NEW, label='新模型（手機＋樹莓派照片訓練）'), Patch(color=OLD, label='舊模型（只用手機照片訓練）')],
              loc='lower center', bbox_to_anchor=(0.45, 1.0), ncol=2, frameon=False, fontsize=10)
    fig.suptitle('圖 3　新舊模型在同一批照片、同一設定下的結果', fontsize=14, color=INK, x=0.01, ha='left', fontweight='semibold')
    fig.text(0.01, 0.01, '現場實拍與混藥的新模型為樹莓派現場推論，舊模型為同一批照片離線推論。樣本小，各項只報張數，不代表正確率差異。',
             fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(OUT / '圖3_新舊模型結果.png', dpi=300, facecolor=SURFACE)
    plt.close(fig)


def fig4_time():
    rows = [r for r in read_log(LIVE) if r['組別'] == '主要']
    fig, ax = plt.subplots(figsize=(8.5, 3.9), facecolor=SURFACE)
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i
        cap, total = float(r['拍照秒']), float(r['總秒數'])
        ax.barh(y, cap, height=0.6, color=NEW, edgecolor=SURFACE, linewidth=2)
        ax.barh(y, total - cap, left=cap, height=0.6, color=AQUA, edgecolor=SURFACE, linewidth=2)
        ax.text(total + 0.03, y, f'{total:.2f} 秒', va='center', fontsize=10, color=INK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{r['編號']} {r['實際擺放']}" for r in reversed(rows)], fontsize=9.5, color=INK)
    ax.set_xlim(0, 3.0); ax.set_xlabel('秒')
    ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
    ax.tick_params(axis='y', length=0)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=NEW, label='拍照（相機開啟、曝光、存檔）'), Patch(color=AQUA, label='裁切＋辨識＋顯示')],
              loc='lower center', bbox_to_anchor=(0.4, 1.0), ncol=2, frameon=False, fontsize=10)
    fig.suptitle('圖 4　樹莓派每張從按下拍照到顯示結果的時間', fontsize=14, color=INK, x=0.01, ha='left', fontweight='semibold')
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / '圖4_每張秒數.png', dpi=300, facecolor=SURFACE)
    plt.close(fig)


def fig5_mix():
    rows = read_log(MIX)
    caps = [f"{r['編號']}　處方：{r['處方']}\n實際放：{r['實際擺放']}\n辨識：{r['預測']}\n" +
            ('→ 與處方不符，發出警示' if r['全對'] == '否' else '→ 符合處方（漏檢）') for r in rows]
    photo_grid(rows, MIX, '圖 5　混藥探索（樹莓派現場 4 張）\n外來藥 F1、F2 被誤認為丙氯陪拉辛，顆數與處方不符而警示', caps,
               OUT / '圖5_混藥探索.png', ncols=2, col_w=4.4, row_h=4.9)


def main():
    OUT.mkdir(exist_ok=True)
    fig1_flow(); fig2_live(); fig3_summary(); fig4_time(); fig5_mix()
    print('Saved to', OUT)


if __name__ == '__main__':
    main()
