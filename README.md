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

## 2. Trải nghiệm One Page & Mô hình AI tích hợp sẵn

- **Vào web dùng ngay:** Chọn **Nhập tệp âm thanh / video** (`.wav`, `.mp3`, `.m4a`, `.flac`, `.ogg`, `.mp4`, `.mov`, `.webm` — giới hạn tới **250 MB**, trình duyệt tự tách riêng đoạn âm thanh ≤ 10 giây dạng Mono 22.05 kHz chỉ ~440 KB trước khi gửi lên để cực nhanh & nhẹ) hoặc **Thu âm / Nghe Live Mic** (tối đa 10 giây).
- **Thanh chọn đoạn cắt 10 giây tự động:** Khi tải lên tệp dài hơn 10 giây, thanh chọn đoạn cắt tự động hiện ra (kéo vùng vàng trên sóng âm hoặc trượt thanh chọn điểm bắt đầu + chọn nhanh `3s / 5s / 10s` + nghe thử đúng đoạn cắt).
- **Lõi AI hiệu suất cao nhất đã tích hợp sẵn — `M04_mit_ast` (MIT Audio Spectrogram Transformer, Fold 1 tốt nhất):**
  - Hiệu năng kiểm thử đa nhãn (`mir_12_multilabel_v2`): **Test Macro-mAP 90,62%** (Độc tấu k=1: **96,01%**, Song tấu k=2: **91,60%**, Tam tấu k=3: **85,28%**), **Test Macro-F1 82,19%**, **Đàn Bầu AP 88,96%**.
  - Chạy **100% ngoại tuyến** (trọng số float16 chia 2 shard đặt sẵn tại `backend/weights/m04_mit_ast/`), hỗ trợ tăng tốc Apple Silicon MPS / NVIDIA CUDA / CPU (~50 ms mỗi đoạn 3s trên MPS).
- **Kết quả gọn & Hộp thoại nổi (Modal):** Sau khi nhận diện chỉ hiển thị danh sách **các loại nhạc cụ có trong đoạn âm thanh**; bấm vào từng loại để mở **Modal chi tiết** (ảnh, hiểu nhanh cho người mới, văn hóa–tác phẩm và nghe thử âm thanh thật).

---

## 3. Đổi sang mô hình khác (tùy chọn)

Hệ thống mặc định chạy `MUSIC_RECOGNIZER=ast` (`M04_mit_ast`). Nếu nhóm muốn thử mô hình khác (hoặc tắt model với `MUSIC_RECOGNIZER=null`), chỉ cần cài đặt `Recognizer` Protocol trong `backend/app/recognition/` và đăng ký tại `backend/app/recognition/__init__.py` — Frontend giữ nguyên 100%.

---

## 4. Phát triển & Kiểm thử (cho dev)

```bash
# Kiểm thử backend (17 tests)
cd backend && PYTHONPATH=. ../.venv/bin/pytest -v

# Sửa & build lại Frontend (cần Node.js >= 20)
cd frontend && npm install && npm run dev
cd frontend && npm run build
```
