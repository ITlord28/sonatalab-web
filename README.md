# SonataLab — Web Demo Nhận diện 12 Nhạc cụ (One Page)

Ứng dụng web demo **gọn nhẹ, 1 trang duy nhất (One Page for All)**, giao diện sáng trắng – vàng, song ngữ **Việt / Anh `[VI | EN]`** cho đồ án **projectMusic (CT227H · Đại học Cần Thơ)**.

Teammate chỉ cần clone repo này là chạy được ngay (**không cần cài Node.js**, **không cần tải dataset 350 MB** vì đã kèm sẵn 36 mẫu âm thanh thật + 12 ảnh nhạc cụ + bản build giao diện trong `frontend/dist/`).

## 1. Cách chạy nhanh (chỉ cần Python ≥ 3.11)

### macOS / Linux
```bash
chmod +x run_demo.sh
./run_demo.sh
```

### Windows
Double-click file `run_demo.bat` (hoặc chạy trong Command Prompt / PowerShell):
```bat
run_demo.bat
```

Sau đó mở trình duyệt tại: **http://127.0.0.1:8010** *(đổi cổng bằng `PORT=8080 ./run_demo.sh`)*.

---

## 2. Trải nghiệm One Page

- **Vào web dùng ngay:** Chọn **Nhập tệp âm thanh** (`.wav`, `.mp3`, `.flac`, `.ogg`, hoặc thử nhanh mẫu có sẵn) hoặc **Thu âm / Nghe Live Mic** (tối đa 10 giây).
- **Thanh chọn đoạn cắt 10 giây tự động:** Khi tải lên tệp dài hơn 10 giây, thanh chọn đoạn cắt tự động hiện ra (kéo vùng vàng trên sóng âm hoặc trượt thanh chọn điểm bắt đầu + chọn nhanh `3s / 5s / 10s` + nghe thử đúng đoạn cắt).
- **Kết quả gọn, không rối mắt:** Sau khi nhận diện, màn hình chỉ hiển thị danh sách **các loại nhạc cụ có trong đoạn âm thanh**.
- **Click vào nhạc cụ → mở hộp thoại chi tiết (Modal):** Xem hình ảnh rõ nét, mô tả dễ hiểu cho người không chuyên (màu âm, cách tạo tiếng, tầm âm), nguồn gốc văn hóa – tác phẩm tiêu biểu và **nghe thử âm thanh thật**.
- **Nút `12 nhạc cụ` trên góc phải:** Tra cứu và nghe thử cả 12 nhạc cụ bất cứ lúc nào ngay trên cùng trang.

---

## 3. Hướng dẫn nhóm gắn lõi Mô hình Nhận diện sau này

Khi nhóm chốt mô hình cuối cùng (XGBoost, CRNN, CNN14, Gated Fusion, hay Stacking):

1. Tạo file mới trong `backend/app/recognition/` cài đặt `Recognizer` Protocol từ `backend/app/recognition/base.py`:
   ```python
   import numpy as np
   from .base import Recognizer
   from ..schemas import Candidate, RecognitionResult, RecognitionWindow

   class TeamRecognizer:
       name = "team_model"

       def recognize(self, y: np.ndarray, sr: int) -> RecognitionResult:
           # y là mảng float32 mono ở 22.050 Hz (tối đa 10 giây)
           return RecognitionResult(
               status="ok",
               model_name=self.name,
               windows=[...],  # dự đoán theo từng cửa sổ 3 giây (tùy chọn)
               summary=[...],  # danh sách nhạc cụ phát hiện kèm độ tin cậy (0..1)
           )
   ```
2. Đăng ký class này trong `backend/app/recognition/__init__.py` theo biến môi trường `MUSIC_RECOGNIZER`.
3. Chạy lại server với `MUSIC_RECOGNIZER=team_model ./run_demo.sh` — **Frontend tự động hiển thị danh sách nhạc cụ thật và cho phép click mở thông tin chi tiết mà không cần sửa giao diện.**

---

## 4. Phát triển & Kiểm thử (cho dev)

```bash
# Kiểm thử backend (17 tests)
cd backend && PYTHONPATH=. ../.venv/bin/pytest -v

# Sửa & build lại Frontend (cần Node.js >= 20)
cd frontend && npm install && npm run dev
cd frontend && npm run build
```
