import os
import sys
import tkinter as tk
from tkinter import filedialog, messagebox

import config
import court_utils
import run_auto


def pick_video_file():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    file_path = filedialog.askopenfilename(
        title="Chon video tran dau cau long",
        initialdir=config.BASE_DIR,
        filetypes=[
            ("Video files", "*.mp4 *.avi *.mov *.mkv"),
            ("All files", "*.*"),
        ],
    )
    root.destroy()
    return file_path


def ask_reselect_if_exists(video_path):
    corners_path = court_utils.get_corners_json_path(video_path)
    if not os.path.exists(corners_path):
        return False

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    reselect = messagebox.askyesno(
        "Chon goc san cho video",
        f"Video '{os.path.basename(video_path)}' da co 4 goc nguyen san luu truoc do.\n\n"
        "Ban co muon CHON / CHINH LAI 4 goc moi cho video nay khong?\n"
        "(Yes = Mo cua so chon/sua lai | No = Dung lai goc da luu)",
    )
    root.destroy()
    return reselect


def main():
    video_path = sys.argv[1] if len(sys.argv) > 1 and os.path.exists(sys.argv[1]) else pick_video_file()

    if not video_path:
        print("Ban chua chon file video nao.")
        return

    print(f"Da chon video: {video_path}")
    corners_path = court_utils.get_corners_json_path(video_path)
    had_saved = os.path.exists(corners_path)
    reselect = ask_reselect_if_exists(video_path)

    confirm_gui = (not had_saved) or reselect
    run_auto.run_pipeline(
        video_path,
        manual=reselect,
        confirm_gui=confirm_gui,
        force_reselect=reselect,
    )


if __name__ == "__main__":
    main()
