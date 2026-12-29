import argparse
import glob
import os
import cv2
import config

VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv")


def find_source_videos():
    videos = []
    for f in sorted(os.listdir(config.BASE_DIR)):
        low = f.lower()
        if low.endswith(VIDEO_EXTS) and not low.startswith("demo_"):
            videos.append(os.path.join(config.BASE_DIR, f))
    return videos


def extract_one_video(video_path, interval_sec, force=False):
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Khong tim thay video: {video_path}")

    stem = os.path.splitext(os.path.basename(video_path))[0]
    out_dir = os.path.join(config.DATASET_RAW_DIR, stem)
    existing = glob.glob(os.path.join(out_dir, "*.jpg"))
    if existing and not force:
        print(f"[SKIP] '{stem}' da co {len(existing)} anh trong '{out_dir}'. (Dung --force neu muon cat lai)")
        return 0

    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(fps * interval_sec))

    frame_idx = 0
    saved = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % step == 0:
            out_path = os.path.join(out_dir, f"{stem}__frame_{saved:04d}.jpg")
            cv2.imwrite(out_path, frame)
            saved += 1
        frame_idx += 1

    cap.release()
    print(f"[DONE] '{stem}': da trich xuat {saved} anh vao '{out_dir}'.")
    return saved


def main():
    parser = argparse.ArgumentParser(description="Trich xuat khung hinh cong don nhieu video")
    parser.add_argument("videos", nargs="*", help="Danh sach video (de trong de tu quet toan thu muc)")
    parser.add_argument("--interval", type=float, default=config.EXTRACT_INTERVAL_SEC)
    parser.add_argument("--force", action="store_true", help="Cat lai ke ca video da co anh")
    args = parser.parse_args()

    targets = args.videos if args.videos else find_source_videos()
    if not targets:
        raise FileNotFoundError(f"Khong tim thay video nao trong {config.BASE_DIR}")

    total_new = 0
    for vp in targets:
        if not os.path.exists(vp):
            vp = os.path.join(config.BASE_DIR, vp)
        total_new += extract_one_video(vp, args.interval, force=args.force)

    print(f"\nTong so anh moi trich xuat: {total_new}. Tiep theo chay 'python 2_auto_label.py'.")


if __name__ == "__main__":
    main()
