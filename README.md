# Heatmap vùng hoạt động của vận động viên cầu lông (nửa sân)

Đồ án cuối kỳ môn **Nhập môn Trí tuệ Nhân tạo**. Chương trình nhận diện vận động viên trong video cầu lông, quy đổi vị trí bàn chân sang tọa độ sân thật (mét) và vẽ heatmap cho **nửa sân gần camera**.

Mô hình nhận diện **BadmintonPlayerNet** được viết bằng PyTorch và huấn luyện từ đầu. YOLOv8n có sẵn **chỉ dùng để tạo nhãn dữ liệu**, không dùng khi nhận diện.

## Thành viên

1. Nguyễn Đăng Khoa
2. Phạm Hùng Khổng
3. Lê Trung Nghĩa
4. Phạm Trọng Nguyên
5. Hồ Đoàn Nhựt Thắng

## Cài đặt

```bash
pip install torch opencv-python numpy matplotlib ultralytics
```

`ultralytics` chỉ cần cho bước gán nhãn.

## Chạy nhanh (đã có model)

Cần có file `weights/badminton_net.pth`.

- **Bằng chuột:** nhấp đúp `CHAY_CHON_VIDEO.bat` (Windows), chọn video.
- **Bằng lệnh:**

```bash
python run_auto.py ten_video.mp4
python run_auto.py ten_video.mp4 --manual --demo-sec 100
```

Không truyền tên video thì chương trình dùng `input_video.mp4`.

Kết quả gồm video demo (khung nhận diện và heatmap trực tiếp), file CSV tọa độ và ảnh heatmap. Với video khác `input_video.mp4`, tên file có kèm tên video: `demo_<video>.mp4`, `foot_points_<video>.csv`, `heatmap_<video>.png`.

### Chọn 4 góc sân

Chương trình tự dò 4 góc **nguyên sân** và lưu vào `court_full_<video>.json`. Khi cửa sổ xem trước hiện ra, hoặc khi không dò được:

- Bấm theo thứ tự: xa-trái, xa-phải, gần-phải, gần-trái.
- `Enter` để xác nhận, `R` để chọn lại, `Esc` để hủy.

Hãy kiểm tra 4 góc cho từng video, vì góc sai sẽ làm sai toàn bộ tọa độ.

## Huấn luyện lại

Đặt các video vào thư mục dự án, rồi chạy:

```bash
python 1_extract_frames.py            # cắt 1 ảnh mỗi 1,5 giây vào dataset_raw/<video>/
python 2_auto_label.py                # tạo nhãn vào dataset/
python 3_train_custom_model.py        # train và lưu weights/badminton_net.pth
```

Thêm video mới: chép vào thư mục rồi chạy lại 3 lệnh. Video đã cắt và đã gán nhãn được bỏ qua.

- Từ 3 video trở lên: một video được giữ riêng làm validation.
- Có 1 hoặc 2 video: 80% đầu mỗi video để train, 20% cuối để validation.
- Tự chọn video validation: `python 3_train_custom_model.py --val-videos ten_video`

## Cách hoạt động

1. BadmintonPlayerNet tìm hộp bao quanh vận động viên.
2. Lấy trung điểm cạnh dưới của hộp làm vị trí bàn chân.
3. Dùng Homography đổi từ pixel sang mét trên sân 6,10 m × 13,40 m.
4. Loại người ngoài sân (biên hai bên 0,25 m, biên cuối sân 0,40 m), giữ tối đa 4 người.
5. Lấy các điểm ở nửa sân gần để vẽ heatmap (làm mượt Gaussian, nén logarit).

## Mô hình và tham số

| Mục | Giá trị |
| --- | --- |
| Backbone | Tích chập tách chiều sâu, khối residual, SPPF rút gọn |
| Đầu ra | Lưới 20 × 20, tách nhánh objectness và nhánh hộp |
| Hàm mất mát | Focal BCE cho objectness, CIoU và Smooth L1 cho hộp |
| Kích thước ảnh | 320 × 320 |
| Epoch / batch | 70 / 16 |
| Tối ưu | AdamW (lr 0,0018), cosine annealing |
| Tăng cường dữ liệu | Lật ngang, đổi màu HSV, ảnh xám, đảo kênh màu, độ sáng, làm mờ, zoom và dịch |
| Ngưỡng tin cậy / NMS | 0,35 / 0,45 |

## Kết quả trên video huấn luyện

Thống kê 4.179 điểm ở nửa sân gần:

| Vùng (tính từ lưới) | Tỷ lệ |
| --- | --- |
| Trước (0 – 1,98 m) | 1,0% |
| Giữa (1,98 – 4,50 m) | 65,8% |
| Sau (trên 4,50 m) | 33,2% |

![Heatmap nửa sân](output_heatmap_half.png)

## Cấu trúc thư mục

```text
├── config.py                   # đường dẫn và tham số
├── custom_model.py             # BadmintonPlayerNet, loss, giải mã dự đoán
├── court_utils.py              # 4 góc sân, Homography, lọc người, vẽ
├── 1_extract_frames.py
├── 2_auto_label.py
├── 3_train_custom_model.py
├── 4_process_video.py          # xuất CSV rồi vẽ heatmap
├── 5_plot_heatmap.py
├── 6_make_demo.py              # video demo 2x, tối đa 100 giây
├── run_auto.py                 # chạy một lệnh
├── chon_video_va_chay.py
├── CHAY_CHON_VIDEO.bat
└── weights/badminton_net.pth
```

## Hạn chế

- Dữ liệu huấn luyện còn ít video, nên với góc quay, màu sân hoặc màu áo lạ, mô hình có thể bỏ sót hoặc nhận nhầm.
- Camera cần đứng yên, vì 4 góc sân chỉ xác định một lần cho mỗi video.
- Vận động viên đứng sát lưới hoặc đang bật nhảy có thể bị quy đổi lệch vị trí.
