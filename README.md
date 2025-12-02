# FaceID - Hệ Thống Nhận Diện Khuôn Mặt Thời Gian Thực (High-Performance Face Recognition Core)

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8-green)
![InsightFace](https://img.shields.io/badge/InsightFace-ArcFace-orange)
![Performance](https://img.shields.io/badge/Performance-Realtime-brightgreen)

> **Lưu ý:** Dự án này là phần lõi (Core Engine) tập trung tối ưu hóa hiệu năng xử lý ảnh và thuật toán AI, được thiết kế để chạy mượt mà (30 FPS) ngay cả trên các thiết bị cấu hình tầm trung không có GPU mạnh.

## 📖 Giới thiệu
FaceID là hệ thống định danh sinh trắc học được xây dựng với tư duy giải quyết bài toán "độ trễ" (latency) trong Computer Vision. Thay vì sử dụng luồng xử lý đơn tuyến (Single-thread) truyền thống, dự án áp dụng kiến trúc Đa tiến trình (Multiprocessing) kết hợp với thuật toán Tracking tự phát triển để đảm bảo trải nghiệm người dùng mượt mà nhất.

## 🚀 Điểm nổi bật về Kỹ thuật (Technical Highlights)

Dự án không chỉ dừng lại ở việc gọi thư viện, mà tập trung giải quyết các vấn đề kỹ thuật chuyên sâu:

* **⚡ Kiến trúc Đa luồng (Multiprocessing Producer-Consumer):**
    * Tách biệt hoàn toàn luồng Đọc Camera (IO-Bound) và luồng Xử lý AI (CPU-Bound).
    * Sử dụng cơ chế **Drop-frame (Chống trễ)**: Tự động loại bỏ các frame cũ trong hàng đợi khi AI quá tải, đảm bảo hình ảnh hiển thị luôn là thời gian thực (Real-time).

* **🔍 Tối ưu hóa So khớp (Vectorization):**
    * Thay thế vòng lặp so sánh truyền thống bằng **Phép nhân ma trận (Matrix Multiplication)** trên NumPy.
    * Cho phép so khớp vector đặc trưng (512 chiều) với Database hàng nghìn người dùng chỉ trong tích tắc (<10ms).

* **🎯 Smart Face Tracking & Smoothing:**
    * Tự xây dựng bộ Tracker dựa trên **IoU (Intersection over Union)** để duy trì định danh khi khuôn mặt bị che khuất tạm thời hoặc AI chưa kịp xử lý.
    * Áp dụng thuật toán **EMA (Exponential Moving Average)** để làm mềm chuyển động, giúp khung hình bám dính mượt mà theo khuôn mặt, loại bỏ hiện tượng giật cục (Jitter).

* **📸 Pipeline Thu thập dữ liệu thông minh:**
    * Tích hợp **MediaPipe FaceMesh** để tính toán góc nghiêng khuôn mặt (Yaw/Pitch), tự động hướng dẫn người dùng quay các góc (Trái/Phải/Lên/Xuống) để đảm bảo vector khuôn mặt đầu vào có chất lượng cao nhất.

## 🛠️ Cài đặt

### Yêu cầu hệ thống
* Python 3.8 trở lên
* Webcam (Laptop hoặc USB)

### Các bước cài đặt

1.  **Clone dự án:**
    ```bash
    git clone [https://github.com/Duck095/FaceID.git](https://github.com/Duck095/FaceID.git)
    cd FaceID
    ```

2.  **Tạo môi trường ảo (Khuyên dùng):**
    ```bash
    python -m venv venv
    # Windows:
    .\venv\Scripts\activate
    # Linux/Mac:
    source venv/bin/activate
    ```

3.  **Cài đặt thư viện phụ thuộc:**
    ```bash
    pip install -r requirements.txt
    ```

## 📖 Hướng dẫn sử dụng

Hệ thống hoạt động theo quy trình 3 bước chuẩn: **Thu thập -> Mã hóa -> Nhận diện**.

### Bước 1: Thu thập dữ liệu khuôn mặt
Chạy công cụ thu thập dữ liệu với hướng dẫn AI:
```bash
python capture_faces.py
```
**Quy trình:**
1. Nhập tên người dùng (viết liền không dấu, vd: `Tuan`).
2. Làm theo hướng dẫn trên màn hình (Nhìn thẳng, Quay trái, Quay phải...).
3. Hệ thống sẽ tự động chụp khi góc mặt đạt chuẩn và ảnh không bị mờ.
4. Nhấn `Q` để thoát.

### Bước 2: Xây dựng Database (Mã hóa)
Trích xuất đặc trưng khuôn mặt (Embeddings) từ ảnh thô và lưu vào file nhị phân (`.npz`):

```bash
python build_db.py
```

### Bước 3: Chạy Nhận diện (Real-time)
Khởi động Core Engine với chế độ Tracking & Multiprocessing:

```bash
python run_recognition.py
```

* Quan sát thông số **FPS** và trạng thái (**AI UPDATE** / **TRACKING**) ở góc màn hình.
* Nhấn `Q` để thoát.

## 📂 Cấu trúc dự án

```text
FaceID/
├── faces/               # Thư mục chứa ảnh thô (User Data)
├── face_db.npz          # Database vector đã mã hóa (Generated)
├── capture_faces.py     # Tool thu thập dữ liệu (dùng MediaPipe)
├── build_db.py          # Tool tạo database (dùng InsightFace)
├── run_recognition.py   # Core Engine (Multiprocessing + Tracking)
├── face_engine.py       # Config Model AI (Buffalo_s)
├── config.py            # Các tham số cài đặt (Threshold, Colors...)
├── requirements.txt     # Danh sách thư viện
└── README.md            # Tài liệu dự án
```

## ⚙️ Công nghệ sử dụng
* **Ngôn ngữ:** Python
* **Computer Vision:** OpenCV, MediaPipe
* **Deep Learning:** InsightFace (Model ArcFace/Buffalo_s)
* **Math & Data:** NumPy
* **System:** Python Multiprocessing (Queue, Process)
