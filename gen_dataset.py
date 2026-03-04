import os
from pathlib import Path
import cv2
import numpy as np

base = Path('.')
img_dir = base / 'img'
out_dir = base / 'dataset_raw'
out_dir.mkdir(parents=True, exist_ok=True)

img_paths = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']])

npy_paths = []
for p in img_paths:
    img = cv2.imread(str(p))
    if img is None:
        continue
    size = 640
    h, w = img.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    img_resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top = (size - nh) // 2
    left = (size - nw) // 2
    img_padded = cv2.copyMakeBorder(img_resized, top, size - nh - top, left, size - nw - left,
                                    cv2.BORDER_CONSTANT, value=(114, 114, 114))
    img_rgb = img_padded[:, :, ::-1]
    img_chw = np.transpose(img_rgb, (2, 0, 1)).astype(np.float32)
    blob = np.expand_dims(img_chw, 0)
    npy_path = out_dir / (p.stem + '.npy')
    np.save(npy_path, blob)
    npy_paths.append(npy_path)

list_path = base / 'dataset.txt'
with open(list_path, 'w', encoding='utf-8') as f:
    for npy in npy_paths:
        f.write(str(npy) + '\n')

print('dataset.txt:', list_path)
print('npy count:', len(npy_paths))