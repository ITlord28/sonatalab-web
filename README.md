# SonataLab — Web Demo Phân tích Âm thanh & Nhận diện 12 Nhạc cụ

Gói web demo **độc lập hoàn chỉnh** cho đồ án **projectMusic (CT227H · Đại học Cần Thơ)**.
Teammate chỉ cần clone thư mục/repo này là chạy được ngay (**không cần cài Node.js**, **không cần tải 350 MB dataset** vì đã kèm sẵn 36 mẫu âm thanh thật + 12 hình ảnh nhạc cụ + bản build giao diện trong `frontend/dist/`).

## 1. Cách chạy cho Teammate (chỉ cần Python ≥ 3.11)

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

*(Lần đầu chạy script sẽ tự tạo `.venv` và cài thư viện từ `backend/requirements.txt` trong ~30 giây.)*
Sau đó mở trình duyệt tại: **http://127.0.0.1:8010**

> Có thể đổi cổng bằng biến môi trường `PORT=8080 ./run_demo.sh` (hoặc `set PORT=8080 && run_demo.bat`).

---

## 2. Tính năng nổi bật

- **Giao diện sáng trắng – vàng** gọn gàng, dễ dùng, **song ngữ Việt / Anh `[VI | EN]`** toàn trang + nút **Giải mã thuật ngữ (`?`)** cho người không chuyên.
- **3 nguồn đầu vào (tối đa 10 giây mỗi lần phân tích):**
  1. **Tải tệp lên** (`.wav`, `.mp3`, `.flac`, `.ogg`): tệp dài > 10 giây có khung kéo chọn đoạn trực tiếp trên dạng sóng.
  2. **Nghe live & Ghi âm từ Micro**: đo cao độ & tên nốt trực tiếp thời gian thực (`Live Pitch Tuner` + thanh dB), tùy chọn Monitor (khuyến nghị đeo tai nghe), ghi âm tối đa 10s mã hóa thẳng WAV PCM.
  3. **Mẫu có sẵn**: 36 đoạn mẫu 3 giây thật đại diện cho đủ 12 lớp nhạc cụ (đóng gói sẵn trong `demo_samples/`).
- **Đơn âm vs Đa âm:**
  - **Đơn âm (Monophonic)**: bóc từng nốt nhạc (gắn cờ luyến `~` và rung `≈`), vẽ **Piano-roll đè đường cao độ `f0`**, khuông nhạc **VexFlow**.
  - **Đa âm (Polyphonic)**: đo **quãng âm thanh dao động (min–max pitch band)**, đường cao độ nổi bật và **chuỗi hợp âm** theo thời gian + khuông nhạc hợp âm.
- **Xuất file MIDI chuẩn phát lại được (`.mid`):** mở phát trực tiếp bằng GarageBand, MuseScore, VLC, QuickTime… kèm nút nghe lại ngay trên web (Tone.js).
- **4 tab biểu đồ đồng bộ con trỏ phát nhạc:**
  1. Nốt nhạc / Hợp âm & Khuông nhạc
  2. Cao độ (`f0`) · Cường độ (`RMS dB`, `pp–ff`) · Trường độ & Nhịp (`Onset`, `BPM`)
  3. Phổ Mel (thang màu ấm nền sáng), Chromagram 12 cung, MFCC, Centroid/Bandwidth/Rolloff
  4. Bộ **127 đặc trưng chuẩn L2** + ảnh Log-Mel 128×128 theo cửa sổ 3 giây
- **Thư viện kiến thức 12 nhạc cụ**: viết theo 2 tầng (*Hiểu nhanh cho người mới* & *Văn hóa – Học thuật*), kèm ảnh cục bộ, thanh tầm âm, nghe thử WAV thật và nút *"Phân tích đoạn này"*.

---

## 3. Hướng dẫn nhóm gắn lõi Mô hình Nhận diện sau này

Phần nhận diện nhạc cụ hiện dựng sẵn khung UI (`RecognitionPanel` có công tắc *Xem thử bố cục UI mẫu*). Khi nhóm chốt mô hình cuối cùng (XGBoost, CRNN, CNN14, Gated Fusion, hay Stacking):

1. Tạo file mới trong `backend/app/recognition/` cài đặt `Recognizer` Protocol từ `backend/app/recognition/base.py`:
   ```python
   import numpy as np
   from .base import Recognizer
   from ..schemas import Candidate, RecognitionResult, RecognitionWindow

   class TeamRecognizer:
       name = "team_model"

       def recognize(self, y: np.ndarray, sr: int) -> RecognitionResult:
           # y là mảng float32 mono ở 22.050 Hz
           return RecognitionResult(
               status="ok",
               model_name=self.name,
               windows=[...],  # dự đoán theo từng cửa sổ 3 giây
               summary=[...],  # top-k tổng hợp cả đoạn
           )
   ```
2. Đăng ký class này trong `backend/app/recognition/__init__.py` theo biến môi trường `MUSIC_RECOGNIZER`.
3. Khởi chạy với `MUSIC_RECOGNIZER=team_model ./run_demo.sh` — **Frontend tự động hiển thị kết quả thật mà không cần sửa giao diện.**

---

## 4. Phát triển & Kiểm thử (cho dev)

```bash
# Kiểm thử backend (16 tests)
cd backend && PYTHONPATH=. ../.venv/bin/pytest -v

# Chỉnh sửa & build lại Frontend (cần Node.js >= 20)
cd frontend
npm install
npm run dev      # dev mode tại http://localhost:5173
npm run build    # cập nhật bản production vào frontend/dist/
```
