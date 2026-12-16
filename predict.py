import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source')
    parser.add_argument('--dataset', choices=('UAVHS', 'VISDRONE'), default='VISDRONE')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--output', type=Path, default=Path('predictions'))
    args = parser.parse_args()
    checkpoint = Path(__file__).resolve().parent / f'BIMSA-{args.dataset}.pt'
    YOLO(checkpoint, task='detect').predict(
        source=args.source,
        device=args.device,
        imgsz=args.imgsz,
        conf=args.conf,
        save=True,
        project=str(args.output.parent),
        name=args.output.name,
    )


if __name__ == '__main__':
    main()
