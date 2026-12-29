import argparse
import os
import time
import cv2
import numpy as np

import config
import court_utils
from custom_model import CustomPlayerDetector

DEMO_SPEED_X = 2
DEMO_VIDEO_LEN_SEC = 100


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", nargs="?", default=config.VIDEO_PATH)
    parser.add_argument("--manual", action="store_true", help="Click tay 4 goc nguyen san")
    args = parser.parse_args()

    if not os.path.exists(config.MODEL_WEIGHTS):
        raise FileNotFoundError(
            f"Khong tim thay trong so PyTorch tu train: {config.MODEL_WEIGHTS}\n"
        )

    H_full, full_poly, near_poly = court_utils.get_full_homography(args.video, auto=not args.manual)
    full_poly_int = full_poly.astype(np.int32)
    near_poly_int = near_poly.astype(np.int32)

    detector = CustomPlayerDetector(
        config.MODEL_WEIGHTS,
        img_size=config.MODEL_IMG_SIZE,
        grid_s=config.MODEL_GRID_S,
        cpu_threads=config.CPU_THREADS,
    )

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    speed_x = 1 if (total_frames / fps) <= 90 else DEMO_SPEED_X
    max_out_frames = int(fps * DEMO_VIDEO_LEN_SEC)

    pad = 45
    scale = (vid_h - 2 * pad) / config.HALF_L
    canvas_w = int(config.COURT_W * scale) + 2 * pad

    def to_px(xm, ym):
        return (int(pad + xm * scale), int(pad + ym * scale))

    heat_acc = np.zeros((vid_h, canvas_w), dtype=np.float32)
    sigma = max(5.5, 0.08 * scale)
    radius = int(np.ceil(3.0 * sigma))
    kernel = court_utils.make_gaussian_kernel(radius=radius, sigma=sigma)

    out_w = vid_w + canvas_w
    writer = cv2.VideoWriter(config.DEMO_VIDEO_OUT, cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, vid_h))

    frame_idx = 0
    written_frames = 0
    total_near_pts = 0
    ai_time = 0.0

    print(f"Dang xuat video demo ({DEMO_VIDEO_LEN_SEC}s toc do {speed_x}x) -> '{config.DEMO_VIDEO_OUT}'...")

    while cap.isOpened() and written_frames < max_out_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % speed_x == 0:
            t0 = time.time()
            detections = detector.predict(frame, conf_thresh=config.CONF_THRESHOLD, iou_thresh=config.NMS_IOU_THRESHOLD)
            ai_time += time.time() - t0

            players = court_utils.filter_players_full_court(detections, H_full)

            # Ve khung nguyen san (xanh duong nhat) & nua san gan (xanh la)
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
                    total_near_pts += 1

            ai_fps_now = (written_frames + 1) / max(ai_time, 1e-6)
            cv2.putText(frame, f"AI CPU: {ai_fps_now:.1f} FPS", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            t_sec = frame_idx / fps
            court_panel = court_utils.render_live_heatmap_panel(
                vid_h, heat_acc, to_px, canvas_w,
                curr_pts_m=curr_near_m, t_sec=t_sec, total_pts=total_near_pts, speed_x=speed_x,
            )
            writer.write(np.hstack([frame, court_panel]))
            written_frames += 1

            if written_frames % 150 == 0:
                print(f"  -> Da render {written_frames}/{max_out_frames} frames | AI CPU: {ai_fps_now:.1f} FPS")

        frame_idx += 1

    cap.release()
    writer.release()
    avg_fps = written_frames / max(ai_time, 1e-6)
    print(f"Da xuat '{config.DEMO_VIDEO_OUT}' | Toc do AI trung binh tren CPU: {avg_fps:.1f} anh/giay (FPS).")


if __name__ == "__main__":
    main()
