import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--dataset', choices=('UAVHS', 'VISDRONE'), default='VISDRONE')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--device', default=None)
    parser.add_argument('--pretrained', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    name = f'BIMSA-{args.dataset}'
    model_file = root / f'{name}.pt' if args.pretrained else root / 'configs' / f'{name}.yaml'
    YOLO(model_file, task='detect').train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device,
    )


if __name__ == '__main__':
    main()
