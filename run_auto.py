import argparse
import csv
import importlib
import os
import time
import cv2
import numpy as np

import config
import court_utils
from custom_model import CustomPlayerDetector


def run_pipeline(video_path, manual=False, demo_len_sec=60, confirm_gui=False, force_reselect=False):
    if not os.path.exists(video_path):
        candidate = os.path.join(config.BASE_DIR, video_path)
        if os.path.exists(candidate):
            video_path = candidate
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Khong tim thay video: {video_path}")
    if not os.path.exists(config.MODEL_WEIGHTS):
        raise FileNotFoundError(
            f"Khong tim thay model PyTorch tu train: {config.MODEL_WEIGHTS}\n"
            "Hay chay 1_extract_frames.py -> 2_auto_label.py -> 3_train_custom_model.py truoc."
        )

    H_full, full_poly, near_poly = court_utils.get_full_homography(
        video_path,
        auto=not manual,
        confirm_gui=confirm_gui,
        force_reselect=force_reselect,
    )
    full_poly_int = full_poly.astype(np.int32)
    near_poly_int = near_poly.astype(np.int32)

    detector = CustomPlayerDetector(
        config.MODEL_WEIGHTS,
        img_size=config.MODEL_IMG_SIZE,
        grid_s=config.MODEL_GRID_S,
        cpu_threads=config.CPU_THREADS,
    )

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_sec = total_frames / fps

    speed_x = 1 if total_sec <= 90 else 3
    max_demo_frames = int(fps * demo_len_sec)

    pad = 45
    scale = (vid_h - 2 * pad) / config.HALF_L
    canvas_w = int(config.COURT_W * scale) + 2 * pad

    def to_px(xm, ym):
        return (int(pad + xm * scale), int(pad + ym * scale))

    heat_acc = np.zeros((vid_h, canvas_w), dtype=np.float32)
    sigma = max(5.5, 0.08 * scale)
    radius = int(np.ceil(3.0 * sigma))
    kernel = court_utils.make_gaussian_kernel(radius=radius, sigma=sigma)

    stem = os.path.splitext(os.path.basename(video_path))[0]
    if os.path.abspath(video_path) == os.path.abspath(config.VIDEO_PATH):
        demo_out = config.DEMO_VIDEO_OUT
        csv_out = config.CSV_OUTPUT
        heatmap_out = config.HEATMAP_OUT
    else:
        demo_out = os.path.join(config.BASE_DIR, f"demo_{stem}.mp4")
        csv_out = os.path.join(config.BASE_DIR, f"foot_points_{stem}.csv")
        heatmap_out = os.path.join(config.BASE_DIR, f"heatmap_{stem}.png")

    out_w = vid_w + canvas_w
    writer = cv2.VideoWriter(demo_out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, vid_h))

    csv_rows = []
    frame_idx = 0
    written_demo = 0
    demo_near_pts = 0
    processed = 0
    ai_time = 0.0
    t_wall = time.time()

    print(
        f"Xu ly tu dong '{os.path.basename(video_path)}' ({vid_w}x{vid_h}, {fps:.1f} FPS, {total_sec:.1f}s) "
        f"bang BadmintonPlayerNet..."
    )

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        need_demo = (written_demo < max_demo_frames) and (frame_idx % speed_x == 0)
        need_csv = (frame_idx % config.FRAME_STRIDE == 0)

        if need_demo or need_csv:
            processed += 1
            t0 = time.time()
            detections = detector.predict(frame, conf_thresh=config.CONF_THRESHOLD, iou_thresh=config.NMS_IOU_THRESHOLD)
            ai_time += time.time() - t0

            players = court_utils.filter_players_full_court(detections, H_full)
            t_sec = round(frame_idx / fps, 2)

            if need_csv:
                for p in players:
                    xm, ym_full = p["foot_full_m"]
                    y_half = "" if p["y_half_m"] is None else f"{p['y_half_m']:.4f}"
                    csv_rows.append((frame_idx, t_sec, p["side"], f"{xm:.4f}", f"{ym_full:.4f}", y_half))

            if need_demo:
                cv2.polylines(frame, [full_poly_int], isClosed=True, color=(255, 200, 0), thickness=1)
                cv2.polylines(frame, [near_poly_int], isClosed=True, color=(0, 255, 0), thickness=2)

                curr_near_m = []
                for p in players:
                    x1, y1, x2, y2 = p["xyxy"]
                    court_utils.draw_player_box_and_foot(frame, x1, y1, x2, y2, side=p["side"])
                    if p["side"] == "near":
                        xm = p["foot_full_m"][0]
                        ym_half = p["y_half_m"]
                        curr_near_m.append((xm, ym_half))
                        px, py = to_px(xm, ym_half)
                        court_utils.add_heat_point(heat_acc, px, py, kernel, radius)
                        demo_near_pts += 1

                ai_fps_now = processed / max(ai_time, 1e-6)
                cv2.putText(frame, f"AI CPU: {ai_fps_now:.1f} FPS", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                court_panel = court_utils.render_live_heatmap_panel(
                    vid_h, heat_acc, to_px, canvas_w,
                    curr_pts_m=curr_near_m, t_sec=t_sec, total_pts=demo_near_pts, speed_x=speed_x,
                )
                writer.write(np.hstack([frame, court_panel]))
                written_demo += 1
                if written_demo == max_demo_frames:
                    print(f"[DONE] Da ghi xong video demo '{demo_out}' ({written_demo} frames).")

        frame_idx += 1
        if frame_idx % 1000 == 0:
            print(f"  -> Da quet {frame_idx}/{total_frames} frames | Thu duoc {len(csv_rows)} diem")

    cap.release()
    writer.release()

    ai_fps = processed / max(ai_time, 1e-6)
    wall_time = time.time() - t_wall
    print(f"Hoan tat toan bo trong {wall_time:.1f}s ({processed} frames suy luan).")
    print(f"Toc do AI thuan tren CPU: {ai_fps:.1f} anh/giay -> {'DAT' if ai_fps >= 24 else 'CHUA DAT'}")

    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        writer_csv = csv.writer(f)
        writer_csv.writerow(["frame_idx", "time_sec", "side", "x_m", "y_full_m", "y_half_m"])
        writer_csv.writerows(csv_rows)
    print(f"Da luu {len(csv_rows)} diem vao '{csv_out}'.")

    plotter = importlib.import_module("5_plot_heatmap")
    plotter.main(csv_path=csv_out, out_path=heatmap_out)


def main():
    parser = argparse.ArgumentParser(description="Chay tu dong he thong Heatmap VDV cau long (PyTorch tu train)")
    parser.add_argument("video", nargs="?", default=config.VIDEO_PATH, help="Duong dan video dau vao")
    parser.add_argument("--manual", action="store_true", help="Bat che do click tay 4 goc nguyen san")
    parser.add_argument("--demo-sec", type=int, default=60, help="Do dai video demo (mac dinh 60s)")
    args = parser.parse_args()

    run_pipeline(args.video, manual=args.manual, demo_len_sec=args.demo_sec)


if __name__ == "__main__":
    main()
