import os
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

VIDEO_PATH = os.path.join(BASE_DIR, "input_video.mp4")
DATASET_RAW_DIR = os.path.join(BASE_DIR, "dataset_raw")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
WEIGHTS_DIR = os.path.join(BASE_DIR, "weights")
MODEL_WEIGHTS = os.path.join(WEIGHTS_DIR, "badminton_net.pth")

CORNERS_JSON = os.path.join(BASE_DIR, "court_points.json")
CSV_OUTPUT = os.path.join(BASE_DIR, "foot_points.csv")
HEATMAP_OUT = os.path.join(BASE_DIR, "output_heatmap_half.png")
DEMO_VIDEO_OUT = os.path.join(BASE_DIR, "demo_output.mp4")

# Tham so trich xuat anh (cong don tung video vao dataset_raw/<ten_video>/)
EXTRACT_INTERVAL_SEC = 1.5

# Tham so chia train / val theo video trong 3_train_custom_model.py
# - De rong [] -> neu co >=3 video va SPLIT_BY_VIDEO=True se chon 1 video lam val;
#   neu chi co <=2 video se chia 80% dau / 20% cuoi theo thoi gian cua MOI video de hoc duoc ca 2 tran.
# - Dien ten video (vd: ["badminton_video"]) de giu nguyen video do lam tap val doc lap.
VAL_VIDEOS = []
SPLIT_BY_VIDEO = True
TRAIN_SPLIT_RATIO = 0.80

# Tham so model PyTorch tu viet (BadmintonPlayerNet v2)
MODEL_IMG_SIZE = 320       # 320x320 giup phat hien ro ca VDV o nua san xa ma van dat > 40 FPS CPU
MODEL_GRID_S = 20          # Luoi 20x20 (stride = 16)
TRAIN_EPOCHS = 70
TRAIN_BATCH = 16
TRAIN_LR = 1.8e-3
CPU_THREADS = 10           # So luong CPU toi uu cho suy luan

# Tham so suy luan & LOC TRONG TAI / NGUOI NGOAI SAN
CONF_THRESHOLD = 0.35
NMS_IOU_THRESHOLD = 0.45
FRAME_STRIDE = 3           # Quet 1 frame moi 3 frame khi xuat CSV toan tran
MAX_PLAYERS_FULL = 4       # Toi da 4 VDV tren nguyen san (2 danh don / 4 danh doi)
DEMO_DURATION_SEC = 60     # Do dai video demo (< 2 phut)

# Bien loc chat che quanh NGUYEN SAN (met) de KHONG quet trong tai / giam bien / khan gia
MARGIN_SIDE_M = 0.25       # Bien doc trai/phai (25 cm -> loai trong tai & ghe trong tai)
MARGIN_BACK_M = 0.40       # Bien sau 2 vach cuoi san (40 cm -> cho phep lui cuu cau)

# Kich thuoc chuan san cau long BWF (don vi: met)
COURT_W = 6.10             # Chieu rong danh doi
COURT_L = 13.40            # Chieu dai NGUYEN SAN
HALF_L = COURT_L / 2.0     # 6.70 m (chieu dai 1 nua san)
SINGLE_MARGIN = 0.46       # Le doc danh don: (6.10 - 5.18) / 2
SHORT_SERVICE_DIST = 1.98  # Tu luoi den vach giao cau ngan
LONG_SERVICE_BACK = 0.76   # Tu bien cuoi san vao vach giao cau dai (danh doi)

FULL_DST_POINTS = np.array([
    [0.0,     0.0],        # 1: Goc cuoi san xa ben trai
    [COURT_W, 0.0],        # 2: Goc cuoi san xa ben phai
    [COURT_W, COURT_L],    # 3: Goc cuoi san gan ben phai
    [0.0,     COURT_L],    # 4: Goc cuoi san gan ben trai
], dtype=np.float32)
