"""Train the 12/2 model: phone session01 + Pi T48 (train), phone session02 + Pi T12 (val).

Settings are frozen in 實作流程_12月版_樹莓派即時辨識.md (section 5). Run once from the project venv;
do not tune on D20 or the live Pi photos.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / 'data/mix-pi-v001/dataset.yaml'
MANIFEST = ROOT / 'data/mix-pi-v001/manifest.csv'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true', help='One epoch to check the workflow; not a result')
    parser.add_argument('--device', default='mps', choices=['mps', 'cpu'])
    parser.add_argument('--revision', action='store_true',
                        help='12/2 revision: no early stopping, save every epoch; select with select_mixpi_epoch.py')
    args = parser.parse_args()
    if not DATASET.exists() or not MANIFEST.exists():
        raise SystemExit('Build data/mix-pi-v001 first.')

    import torch
    from ultralytics import YOLO
    if args.device == 'mps' and not torch.backends.mps.is_available():
        raise SystemExit('MPS unavailable. Rerun with --device cpu.')

    name = ('smoke-' if args.smoke else 'mixpi-rev-' if args.revision else 'mixpi-') + datetime.now().strftime('%Y%m%d-%H%M%S')
    folder = ROOT / 'outputs' / name
    folder.mkdir(parents=True, exist_ok=False)

    def git(*cmd):
        try:
            return subprocess.check_output(['git', *cmd], cwd=ROOT, text=True).strip()
        except Exception:
            return None

    (folder / 'requirements.lock.txt').write_text(
        subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))

    config = dict(
        data=str(DATASET), epochs=1 if args.smoke else 50, imgsz=640, batch=8, device=args.device,
        workers=0, seed=42, deterministic=True, optimizer='AdamW', lr0=0.001, patience=15,
        # Augmentation frozen on 12/2: only scale, rotation and brightness.
        scale=0.3, degrees=15.0, hsv_v=0.15,
        hsv_h=0.0, hsv_s=0.0, translate=0.0, fliplr=0.0, flipud=0.0, mosaic=0.0, mixup=0.0,
        amp=False, project=str(ROOT / 'outputs'), name=name, exist_ok=True, plots=True,
    )
    if args.revision:
        # Only these two change; see section 五之一 of the plan.
        config.update(patience=0, save_period=1)
    record = dict(
        status='starting', smoke_only=args.smoke, started=datetime.now().isoformat(timespec='seconds'),
        git_commit=git('rev-parse', 'HEAD'), git_uncommitted=git('status', '--porcelain'),
        python=sys.version, torch=torch.__version__,
        dataset_yaml_sha256=sha256(DATASET), manifest_sha256=sha256(MANIFEST), model='yolov8n.pt',
        arguments=config,
        note='Train phone s01 80 + Pi T48; val phone s02 40 + Pi T12. Pi photos cropped to [768,432,3840,2160].',
        revision=('Rerun after mixpi-20261202-172644 stopped at epoch 18 and fitness chose epoch 3. '
                  'Only patience=0 and save_period=1 differ. Weights chosen by select_mixpi_epoch.py, '
                  'a rule written after seeing run 1.') if args.revision else None,
    )
    record_path = folder / 'experiment.json'
    record_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
    try:
        model = YOLO(str(ROOT / 'yolov8n.pt'))
        record['initial_weights_sha256'] = sha256(ROOT / 'yolov8n.pt')
        record_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
        model.train(**config)
        record['status'] = 'completed'
        best = folder / 'weights/best.pt'
        if best.exists():
            record['best_weights_sha256'] = sha256(best)
    except Exception as error:
        record['status'] = 'failed'
        record['error'] = str(error)
        raise
    finally:
        record['finished'] = datetime.now().isoformat(timespec='seconds')
        record_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
    print('Results:', folder)


if __name__ == '__main__':
    main()
