# SonataLab — Web Demo Nhận diện 12 Nhạc cụ (One Page · Hội đồng 5 Mô hình 2D V2.1)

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

Lần đầu chạy, script sẽ tự tải bộ trọng số FP16 của **Hội đồng 5 mô hình 2D V2.1** từ GitHub Release (`v2.1-council`) và kiểm tra SHA-256 (nếu không có mạng sẽ tự lùi về mô hình `M04_mit_ast` ngoại tuyến đi kèm trong repo).

Mở trình duyệt tại:
- **Người dùng thường:** **http://127.0.0.1:8010** *(đổi cổng bằng `PORT=8011 ./run_demo.sh`)*
- **Chế độ trình bày / phản biện (xem phiếu bầu từng mô hình):** **http://127.0.0.1:8010/?debug=1**

---

## 2. Trải nghiệm One Page & Lõi AI Hội đồng 5 Mô hình 2D V2.1

- **Vào web dùng ngay:** Chọn **Nhập tệp âm thanh / video** (`.wav`, `.mp3`, `.m4a`, `.flac`, `.ogg`, `.mp4`, `.mov`, `.webm` — giới hạn tới **250 MB**, trình duyệt tự tách riêng đoạn âm thanh ≤ 10 giây dạng Mono 22,05 kHz chỉ ~440 KB trước khi gửi lên) hoặc **Thu âm / Nghe Live Mic** (tối đa 10 giây).
- **Thanh chọn đoạn cắt 10 giây tự động:** Khi tải lên tệp dài hơn 10 giây, thanh chọn đoạn cắt tự động hiện ra (kéo vùng vàng trên sóng âm hoặc trượt thanh chọn điểm bắt đầu + chọn nhanh `3s / 5s / 10s` + nghe thử đúng đoạn cắt).
- **Lõi AI Hội đồng 5 mô hình 2D V2.1 (`CouncilV21Recognizer`):**
  - Gồm 5 mô hình bổ trợ thế mạnh theo từng nhóm nhạc cụ: `MIT AST`, `ConvNeXt-Tiny (AcousticMix)`, `ConvNeXt-Tiny (DryMix)`, `PANNs CNN14-BiGRU-SED` và `AudioCRNN`, gộp bằng **Logit-Simplex 12×5** theo từng nhạc cụ.
  - Hiệu năng trên **120 clip hòa tấu thật `T2`**: **81,45% Macro-mAP** · **68,79% Macro-F1** · **88,89% Accuracy** *(vượt AST đơn +2,92% mAP / +5,05% F1 và vượt cả bản Full 8 mô hình có nhánh 1D)*.
  - Tốc độ thực tế trên Apple Silicon MPS: **~107 ms** (đoạn 3s) · **~442 ms** (đoạn 10s).
  - Xem tài liệu kiến trúc chi tiết tại [`docs/KIEN_TRUC_HOI_DONG_5_MO_HINH_WEB.md`](docs/KIEN_TRUC_HOI_DONG_5_MO_HINH_WEB.md).
- **Kết quả gọn & Hộp thoại nổi (Modal):** Chỉ hiển thị danh sách nhạc cụ phát hiện được kèm nhãn độ tin cậy **Chắc chắn / Có thể** (dựa trên mức đồng thuận của 5 mô hình); bấm vào từng thẻ để mở **Modal chi tiết** (ảnh, hiểu nhanh, văn hóa–tác phẩm và nghe thử âm thanh thật).

---

## 3. Tải trọng số & Đổi mô hình (tùy chọn)

```bash
# Tải lại & kiểm tra SHA-256 trọng số Hội đồng 5 mô hình từ GitHub Release
python backend/scripts/download_weights.py
```

Hệ thống mặc định chạy `MUSIC_RECOGNIZER=council` (tự fallback sang `ast` nếu thiếu trọng số Release). Có thể ép chế độ qua biến môi trường: `MUSIC_RECOGNIZER=council|ast|null`.

---

## 4. Phát triển & Kiểm thử (cho dev)

```bash
# Kiểm thử backend (22 tests)
cd backend && PYTHONPATH=. ../.venv/bin/pytest -v

# Sửa & build lại Frontend (cần Node.js >= 20)
cd frontend && npm install && npm run dev
cd frontend && npm run build
```
