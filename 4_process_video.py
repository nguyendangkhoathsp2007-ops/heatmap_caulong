import argparse
import csv
import importlib
import os
import time
import cv2

import config
import court_utils
from custom_model import CustomPlayerDetector


def process_video(video_path=None, auto=True):
    video_path = video_path or config.VIDEO_PATH
    if not os.path.exists(config.MODEL_WEIGHTS):
        raise FileNotFoundError(
            f"Khong tim thay trong so PyTorch tu train: {config.MODEL_WEIGHTS}\n"
            "Hay chay 'python 3_train_custom_model.py' truoc."
        )

    H_full, _, _ = court_utils.get_full_homography(video_path, auto=auto)
    detector = CustomPlayerDetector(
        config.MODEL_WEIGHTS,
        img_size=config.MODEL_IMG_SIZE,
        grid_s=config.MODEL_GRID_S,
        cpu_threads=config.CPU_THREADS,
    )

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_vid = cap.get(cv2.CAP_PROP_FPS) or 25.0

    rows = []
    frame_idx = 0
    processed = 0
    ai_time = 0.0
    t_wall = time.time()

    print(f"Quet nguyen san bang BadmintonPlayerNet: {total_frames} frames, stride={config.FRAME_STRIDE}...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % config.FRAME_STRIDE == 0:
            processed += 1
            t0 = time.time()
            detections = detector.predict(frame, conf_thresh=config.CONF_THRESHOLD, iou_thresh=config.NMS_IOU_THRESHOLD)
            ai_time += time.time() - t0

            players = court_utils.filter_players_full_court(detections, H_full)
            t_sec = round(frame_idx / fps_vid, 2)
            for p in players:
                xm, ym_full = p["foot_full_m"]
                y_half = "" if p["y_half_m"] is None else f"{p['y_half_m']:.4f}"
                rows.append((frame_idx, t_sec, p["side"], f"{xm:.4f}", f"{ym_full:.4f}", y_half))

        frame_idx += 1
        if frame_idx % 1000 == 0:
            print(f"  -> Da duyet {frame_idx}/{total_frames} frames | Thu duoc {len(rows)} diem")

    cap.release()
    ai_fps = processed / max(ai_time, 1e-6)
    wall_time = time.time() - t_wall
    print(
        f"Hoan tat trong {wall_time:.1f}s | Xu ly {processed} frames | "
        f"Toc do AI thuan tren CPU: {ai_fps:.1f} anh/giay (FPS)"
    )

    with open(config.CSV_OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["frame_idx", "time_sec", "side", "x_m", "y_full_m", "y_half_m"])
        writer.writerows(rows)
    print(f"Da luu {len(rows)} diem (ca 2 phan san) vao '{config.CSV_OUTPUT}'.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", nargs="?", default=config.VIDEO_PATH)
    parser.add_argument("--manual", action="store_true", help="Click tay 4 goc nguyen san")
    args = parser.parse_args()

    process_video(args.video, auto=not args.manual)
    plotter = importlib.import_module("5_plot_heatmap")
    plotter.main()


if __name__ == "__main__":
    main()
