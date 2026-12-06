"""Explicitly install the hash-pinned YOLOX-Tiny release and its Apache-2.0 license."""
import argparse
import hashlib
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import lane_gpu

CPU_DETECTOR_ID = 'yolox-tiny-416-coco60-detail640-fusion75-v1'
INVALID_DETECTOR_ID = lane_gpu.INVALID_ID
ROOT = Path(__file__).resolve().parent / 'local_data' / 'lane_model' / 'yolox-tiny-0.1.1rc0'
MODEL = ('yolox_tiny.onnx', 20_219_662, '427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7')
LICENSE = ('LICENSE', 11_352, '577c03d505ec80f667ebf96ebd0cc4f6825c817ca1088ee348c48aaabd51bd92')
_ASSETS = (
    (LICENSE, 'https://raw.githubusercontent.com/Megvii-BaseDetection/YOLOX/0.1.1rc0/LICENSE'),
    (MODEL, 'https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx'),
)


def active_detector_id():
    return lane_gpu.detector_id(ROOT / lane_gpu.FILENAME, CPU_DETECTOR_ID)


DETECTOR_ID = active_detector_id()  # Snapshot for this process; rechecked against the sealed artifact on load.


def load_prepared_gpu(core, expected_id):
    return lane_gpu.load(core, ROOT / lane_gpu.FILENAME, expected_id, CPU_DETECTOR_ID, MODEL[2])


def verified_bytes(path, size, expected):
    with path.open('rb') as source:
        data = source.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'{path.name}: 크기 또는 SHA-256 불일치')
    return data


def install() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as td:
        staged = []
        for (name, size, expected), url in _ASSETS:
            target = ROOT / name
            if target.exists():
                verified_bytes(target, size, expected)
                continue
            temp = Path(td) / name
            subprocess.run(['curl.exe', '-q', '-fsSL', '--proto', '=https', '--proto-redir', '=https',
                            '--max-redirs', '3', '--max-time', '60', '--max-filesize', str(size),
                            '--output', str(temp), url], check=True, timeout=65)
            verified_bytes(temp, size, expected)
            staged.append((temp, target))
        for temp, target in staged:
            target.hardlink_to(temp)  # Publish verified bytes without overwriting another installation.


def prepare_gpu(*, replace=False):
    env = Path(__file__).resolve().parent / 'local_data' / 'lane_env'
    if sys.platform != 'win32' or Path(sys.prefix).resolve() != env.resolve():
        raise ValueError('Windows의 local_data/lane_env/Scripts/python.exe 로 실행하세요')
    verified_bytes(ROOT / LICENSE[0], *LICENSE[1:])
    onnx = verified_bytes(ROOT / MODEL[0], *MODEL[1:])
    import openvino as ov
    return lane_gpu.prepare(ov.Core(), ROOT / lane_gpu.FILENAME, onnx, CPU_DETECTOR_ID, MODEL[2], replace=replace)


def main(argv=None):
    parser = argparse.ArgumentParser(description='검수 차로 전용 로컬 차량 검출 모델 설치')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--install', action='store_true', help='해시 고정 ONNX·라이선스 설치')
    mode.add_argument('--prepare-gpu', action='store_true', help='이미 설치한 모델로 현재 사용자 전용 GPU 검출기 준비')
    parser.add_argument('--replace-gpu', action='store_true', help='기존 GPU 파일 명시적 교체 (--prepare-gpu 전용)')
    args = parser.parse_args(argv)
    if args.replace_gpu and not args.prepare_gpu:
        parser.error('--replace-gpu requires --prepare-gpu')
    try:
        if args.prepare_gpu:
            detector = prepare_gpu(replace=args.replace_gpu)
            print(f'{detector} GPU 검출기 확인 완료')
        else:
            install()
            print(f'모델·라이선스 확인 완료 · local_data/lane_model/{ROOT.name}')
    except Exception as error:  # Includes optional pywin32 and OpenVINO native API errors.
        parser.exit(1, f'모델 설치 실패: {error}\n')


if __name__ == '__main__':
    main()
