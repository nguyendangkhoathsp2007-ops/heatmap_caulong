# Heatmap vùng hoạt động của vận động viên cầu lông (nửa sân)
Dự án giữa kỳ môn **Nhập môn Trí tuệ Nhân tạo**.
Mô hình nhận diện **BadmintonPlayerNet** được viết bằng PyTorch và huấn luyện từ đầu. YOLOv8n có sẵn **chỉ dùng để tạo nhãn dữ liệu**, không dùng khi nhận diện.

## Thành viên
1. Nguyễn Đăng Khoa
2. Phạm Hùng Khổng
3. Lê Trung Nghĩa
4. Phạm Trọng Nguyên
5. Hồ Đoàn Nhựt Thắng

## Video demo 

https://youtu.be/wBUxVWcujK0

https://drive.google.com/drive/folders/1fNSETzlyYhA0v5OlVwTMpVETb9njO9JP?usp=sharing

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

Kết quả gồm video demo (khung nhận diện và heatmap trực tiếp), file CSV tọa độ và ảnh heatmap. Với video khác `input_video.mp4`, tên file có kèm tên video: `demo_<video>.mp4`, `foot_points_<video>.csv`, `heatmap_<video>.png`.

Lưu ý: Hãy kiểm tra 4 góc cho từng video, vì góc sai sẽ làm sai toàn bộ tọa độ.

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
├── config.py                   
├── custom_model.py             
├── court_utils.py              
├── 1_extract_frames.py
├── 2_auto_label.py
├── 3_train_custom_model.py
├── 4_process_video.py         
├── 5_plot_heatmap.py
├── 6_make_demo.py             
├── run_auto.py                
├── chon_video_va_chay.py
├── CHAY_CHON_VIDEO.bat
└── weights/badminton_net.pth
```

## Hạn chế

- Dữ liệu huấn luyện còn ít video, nên với góc quay, màu sân hoặc màu áo lạ, mô hình có thể bỏ sót hoặc nhận nhầm.
- Camera cần đứng yên, vì 4 góc sân chỉ xác định một lần cho mỗi video.
- Vận động viên đứng sát lưới hoặc đang bật nhảy có thể bị quy đổi lệch vị trí.
