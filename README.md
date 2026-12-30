# Heatmap vùng hoạt động của vận động viên cầu lông (nửa sân)
Dự án giữa kỳ môn **Nhập môn Trí tuệ Nhân tạo**.
Mô hình BadmintonPlayerNet được viết bằng PyTorch và train từ đầu để nhận diện. YOLOv8n có sẵn chỉ dùng để tạo nhãn dữ liệu, không dùng khi nhận diện.

## Video demo

https://youtu.be/KnC1Izb3H0I?si=CR76Rc5vQn4kjVpP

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

## Chạy nhanh (khi đã train có model riêng)

Cần có file `weights/badminton_net.pth`.

- **Bằng chuột:** nhấp đúp `CHAY_CHON_VIDEO.bat` (Windows), chọn video.
- **Bằng lệnh:**

```bash
python run_auto.py ten_video.mp4
python run_auto.py ten_video.mp4 --manual --demo-sec 100
```

Kết quả gồm video demo (khung nhận diện và heatmap trực tiếp), file CSV tọa độ và ảnh heatmap. Với video khác `input_video.mp4`, tên file có kèm tên video: `demo_<video>.mp4`, `foot_points_<video>.csv`, `heatmap_<video>.png`.

Lưu ý: Hãy kiểm tra 4 góc cho từng video, vì góc sai sẽ làm sai toàn bộ tọa độ.
