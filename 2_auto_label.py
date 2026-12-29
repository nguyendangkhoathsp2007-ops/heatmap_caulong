import argparse
import glob
import os
import shutil
import cv2
from ultralytics import YOLO

import config
import court_utils

VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv")


def find_video_for_stem(stem):
    for ext in VIDEO_EXTS:
        cand = os.path.join(config.BASE_DIR, f"{stem}{ext}")
        if os.path.exists(cand):
            return cand
    return None


def label_video_folder(stem, raw_img_dir, yolo_labeler, force=False):
    raw_imgs = sorted(
        p for p in glob.glob(os.path.join(raw_img_dir, "*"))
        if p.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    if not raw_imgs:
        return 0, 0

    img_out_dir = os.path.join(config.DATASET_DIR, "images", stem)
    lbl_out_dir = os.path.join(config.DATASET_DIR, "labels", stem)
    existing_lbls = glob.glob(os.path.join(lbl_out_dir, "*.txt"))
    if len(existing_lbls) >= len(raw_imgs) and not force:
        print(f"Video '{stem}' da duoc gan nhan ({len(existing_lbls)} anh)")
        return 0, 0

    video_path = find_video_for_stem(stem)
    if not video_path:
        print(f"Khong tim thay file video cho '{stem}', bo qua.")
        return 0, 0

    H_full, _, _ = court_utils.get_full_homography(video_path, auto=True)
    os.makedirs(img_out_dir, exist_ok=True)
    os.makedirs(lbl_out_dir, exist_ok=True)

    total_boxes = 0
    near_boxes = 0
    far_boxes = 0

    for img_path in raw_imgs:
        filename = os.path.basename(img_path)
        # Dam bao ten file luon gan ten video de khong bao gio trung lap
        if not filename.startswith(f"{stem}__"):
            out_filename = f"{stem}__{filename}"
        else:
            out_filename = filename
        name_no_ext = os.path.splitext(out_filename)[0]

        shutil.copy2(img_path, os.path.join(img_out_dir, out_filename))
        img = cv2.imread(img_path)
        if img is None:
            continue
        img_h, img_w = img.shape[:2]

        results = yolo_labeler(img_path, classes=[0], conf=0.35, verbose=False)
        boxes_raw = []
        if results[0].boxes is not None and len(results[0].boxes) > 0:
            xyxy = results[0].boxes.xyxy.cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()
            for b, c in zip(xyxy, confs):
                boxes_raw.append((float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(c)))

        players = court_utils.filter_players_full_court(boxes_raw, H_full)
        txt_path = os.path.join(lbl_out_dir, f"{name_no_ext}.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            for p in players:
                x1, y1, x2, y2 = p["xyxy"]
                xc = ((x1 + x2) / 2.0) / img_w
                yc = ((y1 + y2) / 2.0) / img_h
                bw = (x2 - x1) / img_w
                bh = (y2 - y1) / img_h
                f.write(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")
                total_boxes += 1
                if p["side"] == "near":
                    near_boxes += 1
                else:
                    far_boxes += 1

    print(f"'{stem}': {len(raw_imgs)} anh | {total_boxes} box '0' (san gan={near_boxes}, san xa={far_boxes})")
    return len(raw_imgs), total_boxes


def main():
    parser = argparse.ArgumentParser(description="Gan nhan cong don nhieu video bang YOLO + Homography")
    parser.add_argument("--force", action="store_true", help="Gan nhan lai ca nhung video da co nhan")
    args = parser.parse_args()

    raw_root = config.DATASET_RAW_DIR
    if not os.path.exists(raw_root):
        raise FileNotFoundError("Chua co dataset_raw/. Hay chay 'python 1_extract_frames.py' truoc.")

    yolo_weights = os.path.join(config.BASE_DIR, "yolov8n.pt")
    yolo_labeler = YOLO(yolo_weights if os.path.exists(yolo_weights) else "yolov8n.pt")

    video_folders = [
        d for d in sorted(os.listdir(raw_root))
        if os.path.isdir(os.path.join(raw_root, d))
    ]
    if not video_folders:
        raise RuntimeError("Khong co thu muc video nao trong dataset_raw/. Hay chay 1_extract_frames.py.")

    sum_imgs = 0
    sum_boxes = 0
    for stem in video_folders:
        n_img, n_box = label_video_folder(stem, os.path.join(raw_root, stem), yolo_labeler, force=args.force)
        sum_imgs += n_img
        sum_boxes += n_box

    print(f"\nDa xu ly moi {sum_imgs} anh ({sum_boxes} box). Tiep theo chay 'python 3_train_custom_model.py'.")


if __name__ == "__main__":
    main()
