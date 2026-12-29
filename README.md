# Heatmap Vùng Hoạt Động Các Vận Động Viên Cầu Lông

Đề tài cuối kỳ môn **Nhập môn Trí tuệ Nhân tạo**:
- **Bước gán nhãn (`2_auto_label.py`):** dùng YOLO có sẵn (`yolov8n.pt`) để gán nhãn lớp `player` cho **cả 2 vận động viên trên nguyên sân** (`6.10 m × 13.40 m`), đồng thời dùng Homography để loại bỏ trọng tài, giám biên và khán giả.
- **Mô hình AI chính (`custom_model.py`, `3_train_custom_model.py`):** **tự viết hoàn toàn bằng PyTorch thuần** (`BadmintonPlayerNet`, không gọi lại YOLO khi huấn luyện và suy luận), đạt tốc độ **> 24 ảnh/giây trên CPU**.
- **Hiển thị kết quả (`5_plot_heatmap.py`, `6_make_demo.py`, `run_auto.py`):** quét cả 2 VĐV trên nguyên sân, nhưng **chỉ thống kê và vẽ heatmap/live demo cho nửa sân gần** (`6.10 m × 6.70 m`) để tránh sai số do lưới che chân VĐV ở xa.

---

## Thành viên nhóm

Nguyễn Đăng Khoa 
Phạm Hùng Khổng 
Phạm Trọng Nguyên 
Lê Trung Nghĩa 
Hồ Đoàn Nhựt Thắng 

---

## Cấu trúc thư mục dự án

```text
badminton_heatmap/
├── config.py                 # Cấu hình kích thước sân BWF, siêu tham số model & lọc trọng tài
├── custom_model.py           # Kiến trúc mạng PyTorch tự viết (BadmintonPlayerNet), loss CIoU & NMS
├── court_utils.py            # Tự động nhận diện 4 góc nguyên sân, Homography & vẽ sân/heatmap
├── 1_extract_frames.py       # [Data] Trích xuất ảnh từ video vào dataset_raw/
├── 2_auto_label.py           # [Data] Dùng YOLO có sẵn chỉ để gán nhãn 2 VĐV nguyên sân (lọc trọng tài)
├── 3_train_custom_model.py   # [Train] Tự huấn luyện BadmintonPlayerNet từ đầu -> weights/badminton_net.pth
├── 4_process_video.py        # [Infer] Quét nguyên sân, đo FPS CPU & lưu foot_points.csv
├── 5_plot_heatmap.py         # [Plot] Lọc nửa sân gần -> xuất output_heatmap_half.png & thống kê %
├── 6_make_demo.py            # [Demo] Xuất video demo < 2 phút có live heatmap nửa sân gần
├── run_auto.py               # Chạy tự động 1 lệnh (dùng model đã train, không train lại)
├── chon_video_va_chay.py     # Giao diện chọn file video & xác nhận/chọn 4 góc riêng từng video
├── CHAY_CHON_VIDEO.bat       # Click đúp ngoài Windows để chọn video và chạy bằng chuột
├── weights/
│   └── badminton_net.pth     # Trọng số mô hình PyTorch tự huấn luyện
└── README.md
```

---
