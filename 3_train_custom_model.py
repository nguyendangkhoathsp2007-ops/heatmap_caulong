import argparse
import glob
import os
import random
import time
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

import config
from custom_model import (
    BadmintonPlayerNet,
    compute_loss,
    decode_predictions,
    encode_targets,
)


def discover_video_samples():
    img_root = os.path.join(config.DATASET_DIR, "images")
    lbl_root = os.path.join(config.DATASET_DIR, "labels")
    by_video = {}

    if not os.path.exists(img_root):
        return by_video

    for entry in sorted(os.listdir(img_root)):
        if entry in ("train", "val"):
            continue
        vid_img_dir = os.path.join(img_root, entry)
        vid_lbl_dir = os.path.join(lbl_root, entry)
        if not os.path.isdir(vid_img_dir):
            continue

        samples = []
        for img_path in sorted(glob.glob(os.path.join(vid_img_dir, "*"))):
            if not img_path.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            stem = os.path.splitext(os.path.basename(img_path))[0]
            lbl_path = os.path.join(vid_lbl_dir, f"{stem}.txt")
            boxes = []
            if os.path.exists(lbl_path):
                with open(lbl_path, "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) == 5:
                            _, xc, yc, bw, bh = map(float, parts)
                            boxes.append([xc, yc, bw, bh])
            samples.append((img_path, boxes))
        if samples:
            by_video[entry] = samples

    return by_video


def split_train_val_by_video(by_video, val_videos=None):
    video_names = sorted(by_video.keys())
    if not video_names:
        return [], []

    val_videos = [v for v in (val_videos or []) if v in by_video]

    if not val_videos and config.SPLIT_BY_VIDEO and len(video_names) >= 3:
        total = sum(len(by_video[v]) for v in video_names)
        chosen = min(video_names, key=lambda v: abs(len(by_video[v]) / max(1, total) - 0.25))
        val_videos = [chosen]

    train_samples, val_samples = [], []
    if val_videos and len(val_videos) < len(video_names):
        for v in video_names:
            if v in val_videos:
                val_samples.extend(by_video[v])
            else:
                train_samples.extend(by_video[v])
        print(f"Chia theo VIDEO doc lap:")
        print(f"  -> Train videos ({len(video_names)-len(val_videos)}): {[v for v in video_names if v not in val_videos]} ({len(train_samples)} anh)")
        print(f"  -> Val   videos ({len(val_videos)}): {val_videos} ({len(val_samples)} anh)")
    else:
        for v in video_names:
            s_list = by_video[v]
            cut = max(1, int(len(s_list) * config.TRAIN_SPLIT_RATIO))
            train_samples.extend(s_list[:cut])
            val_samples.extend(s_list[cut:])
        print(f"Chia theo doan thoi gian 80/20 tren tung video ({video_names}):")
        print(f"  -> Train: {len(train_samples)} anh | Val: {len(val_samples)} anh")

    return train_samples, val_samples


class BadmintonDataset(Dataset):

    def __init__(self, samples, img_size=320, augment=False):
        self.samples = samples
        self.img_size = img_size
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def _augment_color(self, img):
        if random.random() < 0.85:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int16)
            hue_shift = random.randint(-90, 90)
            sat_scale = random.uniform(0.40, 1.65)
            val_scale = random.uniform(0.65, 1.35)
            hsv[:, :, 0] = (hsv[:, :, 0] + hue_shift) % 180
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_scale, 0, 255)
            hsv[:, :, 2] = np.clip(hsv[:, :, 2] * val_scale, 0, 255)
            img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        if random.random() < 0.20:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        elif random.random() < 0.25:
            perm = [0, 1, 2]
            random.shuffle(perm)
            img = img[:, :, perm].copy()

        if random.random() < 0.45:
            alpha = random.uniform(0.85, 1.18)
            beta = random.uniform(-16, 16)
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        if random.random() < 0.15:
            img = cv2.GaussianBlur(img, (3, 3), 0)

        return img

    def __getitem__(self, idx):
        img_path, boxes = self.samples[idx]
        img = cv2.imread(img_path)
        boxes = [b[:] for b in boxes]

        if self.augment:
            if random.random() < 0.5:
                img = cv2.flip(img, 1)
                boxes = [[1.0 - xc, yc, bw, bh] for xc, yc, bw, bh in boxes]

            img = self._augment_color(img)

            if random.random() < 0.50 and boxes:
                scale = random.uniform(0.88, 1.12)
                dx = random.uniform(-0.06, 0.06)
                dy = random.uniform(-0.06, 0.06)
                h, w = img.shape[:2]
                cx, cy = w / 2.0, h / 2.0
                M = np.float32([
                    [scale, 0, (1 - scale) * cx + dx * w],
                    [0, scale, (1 - scale) * cy + dy * h],
                ])
                img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
                new_boxes = []
                for xc, yc, bw, bh in boxes:
                    nx = (xc - 0.5) * scale + 0.5 + dx
                    ny = (yc - 0.5) * scale + 0.5 + dy
                    nw, nh = bw * scale, bh * scale
                    if 0.02 < nx < 0.98 and 0.02 < ny < 0.98 and nw > 0.01 and nh > 0.01:
                        new_boxes.append([nx, ny, min(0.95, nw), min(0.95, nh)])
                boxes = new_boxes

        resized = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        rgb = resized[:, :, ::-1].copy()
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0)
        return tensor, boxes


def collate_fn(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    boxes = [b[1] for b in batch]
    return imgs, boxes


def compute_iou_xyxy(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
    return inter / max(1e-6, area_a + area_b - inter)


def evaluate_val(model, val_ds, conf_thresh=0.35, iou_match=0.50):
    model.eval()
    all_preds = []
    total_gt = 0

    with torch.no_grad():
        for i in range(len(val_ds)):
            img_t, gt_boxes_norm = val_ds[i]
            sz = val_ds.img_size
            gt_xyxy = [
                [(xc - bw / 2) * sz, (yc - bh / 2) * sz, (xc + bw / 2) * sz, (yc + bh / 2) * sz]
                for xc, yc, bw, bh in gt_boxes_norm
            ]
            total_gt += len(gt_xyxy)

            pred = model(img_t.unsqueeze(0))
            dets = decode_predictions(pred, sz, sz, conf_thresh=conf_thresh, iou_thresh=0.45)

            matched = set()
            for x1, y1, x2, y2, score in dets:
                best_iou = 0.0
                best_j = -1
                for j, gbox in enumerate(gt_xyxy):
                    if j in matched:
                        continue
                    iou = compute_iou_xyxy((x1, y1, x2, y2), gbox)
                    if iou > best_iou:
                        best_iou = iou
                        best_j = j
                if best_iou >= iou_match and best_j >= 0:
                    matched.add(best_j)
                    all_preds.append((score, 1))
                else:
                    all_preds.append((score, 0))

    if total_gt == 0 or not all_preds:
        return 0.0, 0.0, 0.0

    all_preds.sort(key=lambda x: x[0], reverse=True)
    tp = np.cumsum([p[1] for p in all_preds], dtype=np.float64)
    fp = np.cumsum([1 - p[1] for p in all_preds], dtype=np.float64)
    recalls = tp / total_gt
    precisions = tp / np.maximum(1.0, tp + fp)

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for idx in range(len(mpre) - 2, -1, -1):
        mpre[idx] = max(mpre[idx], mpre[idx + 1])
    i_list = np.where(mrec[1:] != mrec[:-1])[0]
    ap50 = float(np.sum((mrec[i_list + 1] - mrec[i_list]) * mpre[i_list + 1]))

    return float(precisions[-1]), float(recalls[-1]), ap50


def benchmark_cpu_fps(model, img_size):
    model.eval()
    dummy = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
    with torch.no_grad():
        for _ in range(5):
            r = cv2.resize(dummy, (img_size, img_size))
            t = torch.from_numpy(r[:, :, ::-1].copy()).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
            _ = decode_predictions(model(t), 1280, 720, config.CONF_THRESHOLD, config.NMS_IOU_THRESHOLD)

        n_test = 120
        t0 = time.time()
        for _ in range(n_test):
            r = cv2.resize(dummy, (img_size, img_size))
            t = torch.from_numpy(r[:, :, ::-1].copy()).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
            _ = decode_predictions(model(t), 1280, 720, config.CONF_THRESHOLD, config.NMS_IOU_THRESHOLD)
        dt = time.time() - t0
    return n_test / dt


def main():
    parser = argparse.ArgumentParser(description="Train BadmintonPlayerNet v2 (chi luu checkpoint tot nhat)")
    parser.add_argument("--val-videos", nargs="*", default=config.VAL_VIDEOS, help="Ten cac video dung lam tap val")
    parser.add_argument("--epochs", type=int, default=config.TRAIN_EPOCHS)
    args = parser.parse_args()

    torch.set_num_threads(config.CPU_THREADS)
    by_video = discover_video_samples()
    train_samples, val_samples = split_train_val_by_video(by_video, val_videos=args.val_videos)
    if not train_samples or not val_samples:
        raise RuntimeError("Dataset rong hoac khong du du lieu train/val! Hay chay 1_extract_frames.py -> 2_auto_label.py.")

    train_ds = BadmintonDataset(train_samples, img_size=config.MODEL_IMG_SIZE, augment=True)
    val_ds = BadmintonDataset(val_samples, img_size=config.MODEL_IMG_SIZE, augment=False)
    train_loader = DataLoader(train_ds, batch_size=config.TRAIN_BATCH, shuffle=True, collate_fn=collate_fn)

    model = BadmintonPlayerNet(img_size=config.MODEL_IMG_SIZE, grid_s=config.MODEL_GRID_S)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Khoi tao BadmintonPlayerNet v2 | {n_params:,} tham so | imgsz={config.MODEL_IMG_SIZE} | epochs={args.epochs}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.TRAIN_LR, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    os.makedirs(config.WEIGHTS_DIR, exist_ok=True)
    best_score = -1.0
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_loss, ep_obj, ep_box, n_batches = 0.0, 0.0, 0.0, 0

        for imgs, boxes_batch in train_loader:
            targets, obj_mask = encode_targets(boxes_batch, grid_s=config.MODEL_GRID_S)
            optimizer.zero_grad()
            preds = model(imgs)
            loss, l_obj, l_box = compute_loss(preds, targets, obj_mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            ep_loss += float(loss.item())
            ep_obj += l_obj
            ep_box += l_box
            n_batches += 1

        scheduler.step()
        avg_loss = ep_loss / max(1, n_batches)

        if epoch % 5 == 0 or epoch == 1 or epoch == args.epochs:
            prec, rec, ap50 = evaluate_val(model, val_ds, conf_thresh=config.CONF_THRESHOLD)
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            print(
                f"Epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} "
                f"(obj={ep_obj/n_batches:.3f}, box={ep_box/n_batches:.3f}) | "
                f"P={prec:.3f} R={rec:.3f} mAP@50={ap50:.3f}"
            )
            score = ap50 * 0.7 + f1 * 0.3
            if score >= best_score:
                best_score = score
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "img_size": config.MODEL_IMG_SIZE,
                        "grid_s": config.MODEL_GRID_S,
                        "epoch": epoch,
                        "precision": prec,
                        "recall": rec,
                        "map50": ap50,
                    },
                    config.MODEL_WEIGHTS,
                )

    total_time = time.time() - t_start
    ckpt = torch.load(config.MODEL_WEIGHTS, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    fps_cpu = benchmark_cpu_fps(model, config.MODEL_IMG_SIZE)

    print("\n      KET QUA MODEL PYTORCH TU VIET        ")
    print(f"Thoi gian train (CPU): {total_time:.1f} giay")
    print(f"Best epoch           : {ckpt['epoch']}")
    print(f"Precision            : {ckpt['precision']:.4f}")
    print(f"Recall               : {ckpt['recall']:.4f}")
    print(f"mAP@50               : {ckpt['map50']:.4f}")
    print(f"Toc do suy luan CPU  : {fps_cpu:.1f} anh/giay (FPS) -> {'DAT' if fps_cpu >= 24 else 'CHUA DAT'}")


if __name__ == "__main__":
    main()
