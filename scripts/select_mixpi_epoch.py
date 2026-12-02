"""Pick the revision run's weights by whole-image count accuracy on the validation set.

Rule (written into the plan, section 五之一, before the revision run finished):
  every epochN.pt predicts the 52 validation images at conf 0.25, NMS IoU 0.7, imgsz 640;
  an image is correct when the predicted count of each of the 4 drugs equals its label count.
  Rank by Pi correct, then phone correct, then that epoch's mAP50, then the later epoch.
The chosen file is copied to weights/selected.pt. D20 and the live photos are not used here.

Usage: .venv/bin/python scripts/select_mixpi_epoch.py outputs/mixpi-rev-YYYYMMDD-HHMMSS
"""
import csv
import hashlib
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VAL_IMAGES = ROOT / 'data/mix-pi-v001/images/val'
VAL_LABELS = ROOT / 'data/mix-pi-v001/labels/val'
CONF, IOU, IMGSZ = 0.25, 0.7, 640
NAMES = ['drug001', 'drug002', 'drug003', 'drug004']


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def label_counts(stem):
    counts = Counter()
    for line in (VAL_LABELS / f'{stem}.txt').read_text().splitlines():
        if line.strip():
            counts[int(line.split()[0])] += 1
    return [counts[c] for c in range(4)]


def main():
    import torch
    from ultralytics import YOLO

    run = Path(sys.argv[1]).resolve()
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    images = sorted(p for p in VAL_IMAGES.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
    truth = {p.stem: label_counts(p.stem) for p in images}
    camera = {p.stem: 'pi' if p.stem.startswith('pi_') else 'phone' for p in images}
    totals = Counter(camera.values())

    with open(run / 'results.csv') as f:
        rows = {int(float(r['epoch'])): r for r in csv.DictReader(f)}
    checkpoints = sorted(run.glob('weights/epoch*.pt'), key=lambda p: int(re.findall(r'\d+', p.stem)[0]))
    if not checkpoints:
        raise SystemExit('No epochN.pt files; was the run trained with --revision?')

    table, details = [], {}
    for path in checkpoints:
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        epoch = len(ckpt['train_results']['epoch'])  # 1-based epoch, as in results.csv
        model = YOLO(str(path))
        correct, wrong = Counter(), []
        for result in model.predict([str(p) for p in images], conf=CONF, iou=IOU, imgsz=IMGSZ,
                                    device=device, verbose=False, stream=True):
            stem = Path(result.path).stem
            counts = Counter(int(c) for c in result.boxes.cls.tolist())
            predicted = [counts[c] for c in range(4)]
            if predicted == truth[stem]:
                correct[camera[stem]] += 1
            else:
                wrong.append(dict(image=stem, truth=truth[stem], predicted=predicted))
        row = dict(epoch=epoch, file=path.name, pi_correct=correct['pi'], phone_correct=correct['phone'],
                   mAP50=float(rows[epoch]['metrics/mAP50(B)']), mAP50_95=float(rows[epoch]['metrics/mAP50-95(B)']))
        table.append(row)
        details[epoch] = wrong
        print(f"epoch {epoch:2d}: Pi {row['pi_correct']}/{totals['pi']}  phone {row['phone_correct']}/{totals['phone']}"
              f"  mAP50 {row['mAP50']:.3f}", flush=True)

    best = max(table, key=lambda r: (r['pi_correct'], r['phone_correct'], r['mAP50'], r['epoch']))
    with open(run / 'selection.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    selected = run / 'weights/selected.pt'
    shutil.copyfile(run / 'weights' / best['file'], selected)
    record = dict(
        rule='Pi whole-image correct, then phone correct, then mAP50, then later epoch; '
             f'conf {CONF}, NMS IoU {IOU}, imgsz {IMGSZ}, device {device}',
        validation_images=dict(totals), selected=best, selected_sha256=sha256(selected),
        selected_errors=details[best['epoch']],
        note='Rule written after seeing run mixpi-20261202-172644 (plan section 五之一). '
             'Validation was used for selection, so its scores are optimistic; D20 and live photos are the results.',
    )
    (run / 'selection.json').write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
    print('Selected:', json.dumps(best), '\nErrors:', json.dumps(details[best['epoch']]))


if __name__ == '__main__':
    main()
