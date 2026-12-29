import csv
import os
import cv2
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

import config
import court_utils


def make_reference_colormap():
    stops = [
        (0.00, (0.12, 0.45, 0.72, 0.00)),
        (0.10, (0.12, 0.45, 0.72, 0.72)),
        (0.32, (0.13, 0.56, 0.78, 0.78)),
        (0.52, (0.12, 0.78, 0.68, 0.82)),
        (0.72, (0.80, 0.83, 0.16, 0.86)),
        (0.87, (0.86, 0.48, 0.10, 0.90)),
        (1.00, (0.68, 0.22, 0.08, 0.94)),
    ]
    return LinearSegmentedColormap.from_list("badminton_ref", stops, N=256)


def load_near_points(csv_path=None):
    csv_path = csv_path or config.CSV_OUTPUT
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Chua co file '{csv_path}'!\n"
        )

    xs, ys = [], []
    total_all = 0
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            total_all += 1
            if row.get("side") == "near" and row.get("y_half_m"):
                xs.append(float(row["x_m"]))
                ys.append(float(row["y_half_m"]))
            elif "side" not in row and "y_m" in row:
                xs.append(float(row["x_m"]))
                ys.append(float(row["y_m"]))
    return np.array(xs), np.array(ys), total_all


def print_zone_stats(ys, total_all):
    total = len(ys)
    if total == 0:
        return
    front = np.sum(ys <= 1.98) / total * 100
    mid = np.sum((ys > 1.98) & (ys <= 4.50)) / total * 100
    back = np.sum(ys > 4.50) / total * 100

    print("\n      THONG KE VUNG HOAT DONG NUA SAN GAN ")
    print(f"Tong diem quet nguyen san (ca 2 VDV) : {total_all} diem")
    print(f"Diem dung ve heatmap (nua san gan)    : {total} diem")
    print(f"Vung truoc (0.00 - 1.98 m, sat luoi)  : {front:5.1f}%")
    print(f"Vung giua  (1.98 - 4.50 m, phong thu) : {mid:5.1f}%")
    print(f"Vung sau   (> 4.50 m, cuoi san)       : {back:5.1f}%")


def build_smooth_heatmap(xs, ys, grid_w=360, grid_h=395, sigma=4.5):
    hist, _, _ = np.histogram2d(
        ys,
        xs,
        bins=[grid_h, grid_w],
        range=[[0.0, config.HALF_L], [0.0, config.COURT_W]],
    )
    heat = cv2.GaussianBlur(hist.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma)

    nonzero = heat[heat > 1e-4]
    if nonzero.size == 0:
        return np.zeros_like(heat)

    heat = np.log1p(heat * 3.0)
    nz_log = heat[heat > 1e-4]
    vmax = float(np.percentile(nz_log, 98.5))
    if vmax > 0:
        heat = np.clip(heat / vmax, 0.0, 1.0)
        heat = np.power(heat, 0.85)
    return heat


def main(csv_path=None, out_path=None):
    csv_path = csv_path or config.CSV_OUTPUT
    out_path = out_path or config.HEATMAP_OUT

    xs, ys, total_all = load_near_points(csv_path)
    if len(xs) == 0:
        print("Khong co diem nao o nua san gan de ve heatmap!")
        return

    print_zone_stats(ys, total_all)

    fig, ax = plt.subplots(figsize=(6, 6.6), dpi=220)
    court_utils.draw_half_court_mpl(ax)

    if len(xs) > 5:
        heat = build_smooth_heatmap(xs, ys, grid_w=360, grid_h=395, sigma=4.5)
        cmap = make_reference_colormap()
        ax.imshow(
            heat,
            extent=[0.0, config.COURT_W, config.HALF_L, 0.0],
            cmap=cmap,
            vmin=0.0,
            vmax=1.0,
            interpolation="bilinear",
            aspect="equal",
            zorder=2,
        )

    ax.set_title("heatmap các vận động viên nửa sân cầu", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Da xuat '{out_path}'.")


if __name__ == "__main__":
    main()
