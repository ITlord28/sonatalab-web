# SonataLab — Web Demo Nhận diện 12 Nhạc cụ (One Page · Hội đồng 8 Mô hình V2.1)

Ứng dụng web demo **gọn nhẹ, 1 trang duy nhất (One Page for All)**, giao diện sáng trắng – vàng, song ngữ **Việt / Anh `[VI | EN]`** cho đồ án **projectMusic (CT227H · Đại học Cần Thơ)**.

Teammate chỉ cần clone repo này là chạy được ngay (**không cần cài Node.js**, **không cần tải dataset 350 MB** vì đã kèm sẵn 36 mẫu âm thanh thật + 12 ảnh nhạc cụ + bản build giao diện trong `frontend/dist/`).

## Tài liệu kiến trúc chi tiết (dùng viết báo cáo)

- **Bản chính thức (8 mô hình V2.1 + sơ đồ End-to-End + toán học + bảng ablation + kết quả kiểm thử):** [`docs/KIEN_TRUC_HOI_DONG_8_MO_HINH_WEB.md`](docs/KIEN_TRUC_HOI_DONG_8_MO_HINH_WEB.md)
- *Bản lịch sử (5 mô hình 2D trước đó):* [`docs/KIEN_TRUC_HOI_DONG_5_MO_HINH_WEB.md`](docs/KIEN_TRUC_HOI_DONG_5_MO_HINH_WEB.md)

---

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

Mở trình duyệt tại:
- **Người dùng thường:** **http://127.0.0.1:8010** *(đổi cổng bằng `PORT=8011 ./run_demo.sh`)*
- **Chế độ trình bày / phản biện (xem đủ 8 phiếu bầu chia 2 nhánh 1D / 2D):** **http://127.0.0.1:8010/?debug=1**

> **Lưu ý về trọng số 8 mô hình (`468,79 MB`):** Các file trọng số lớn (`.pt`, `.npz`) trong `backend/weights/council_v21/` được loại trừ khỏi git qua `.gitignore`. Lần đầu chạy, script gọi `download_weights.py` để tải từ GitHub Release và kiểm tra SHA-256; nếu chưa có mạng hoặc chưa tải đủ trọng số `council_v21/`, hệ thống tự lùi về mô hình `M04_mit_ast` ngoại tuyến đi kèm trong repo.

---

## 2. Trải nghiệm One Page & Lõi AI Hội đồng 8 Mô hình V2.1

- **Vào web dùng ngay:** Chọn **Nhập tệp âm thanh / video** (`.wav`, `.mp3`, `.m4a`, `.flac`, `.ogg`, `.mp4`, `.mov`, `.webm` — giới hạn tới **250 MB**; tệp âm thanh nén ≤ 25 MB gửi thẳng giữ nguyên chuẩn 22,05 kHz, video/tệp nặng tự tách phần âm thanh) hoặc **Thu âm / Nghe Live Mic** (tối đa **10 phút** @ 22,05 kHz).
- **Chọn đoạn linh hoạt (tối đa 10 phút):** Đoạn **≤ 10 giây** tự lấy hết (ẩn thanh cắt); đoạn **> 10 giây** mặc định chọn sẵn toàn bộ (≤ 10 phút) kèm khung kéo cắt tùy ý và nút **Hủy**.
- **Lõi AI Hội đồng 8 mô hình đa phương thức V2.1 (`CouncilV21Recognizer`):**
  - **Nhánh 1D (`M01`, 475 đặc trưng Librosa):** `ResMLP-ASL`, `SVM-RBF`, `LightGBM` — đã đóng gói portable không pickle (**`310,5 MB → 21,01 MB`**, không cần cài `lightgbm` / `libomp` / `scikit-learn` / `joblib` lúc chạy web).
  - **Nhánh 2D (`M02` + `M04`):** `ConvNeXt-Tiny (DryMix)`, `ConvNeXt-Tiny (AcousticMix)`, `AudioCRNN`, `PANNs CNN14-BiGRU-SED`, `MIT AST` (`447,78 MB` FP16).
  - Gộp trong không gian **Logit-Simplex** với ma trận trọng số `12×8` nguyên bản (`fusion_config_v21.json`), chạy **mini-batch 16 cửa sổ** + **adaptive hop** (`1,5s` ≤ 60s, `3,0s` > 60s) + **top-k mean bền vững** + **chồng lịch CPU 1D / MPS 2D**.
  - Hiệu năng chuẩn 4-fold `V2.1`: **91,14% T1 mAP** · **81,07% T2 mAP / 66,56% Macro-F1 / 88,33% Accuracy** (120 clip hòa tấu thật).
  - Tốc độ thực tế trên Apple Silicon MPS: nạp **3,92s** · **188 ms** (3s) · **625 ms** (10s) · **26,28s** (trọn 10 phút, 0 OOM).
- **Kết quả gọn gàng & Hộp thoại tri thức:**
  - Lưới **thẻ nhạc cụ vàng đồng bộ** (ảnh, tên, `%`, thanh tiến độ) — bấm vào thẻ mở **Modal kiến thức** song ngữ VI/EN kèm nghe thử 3 mẫu WAV thật.
  - Bảng **Mức độ nhận diện nhạc cụ** (thanh `%` đủ 12 lớp kèm vạch mốc chuẩn xác nhận, mặc định top 5 + nút mở 12) và dòng **Lưu ý phạm vi** tổng quát (VI/EN).

---

## 3. Tải trọng số & Biến môi trường

```bash
# Tải lại & kiểm tra SHA-256 trọng số theo manifest.json
python backend/scripts/download_weights.py

# (Dành cho dev) Đóng gói lại cả 8 mô hình & sinh manifest.json mới
cd backend && PYTHONPATH=. ../.venv/bin/python scripts/pack_weights_v21.py --all --update-manifest --stage-release
```

Biến môi trường tùy chọn:
- `MUSIC_RECOGNIZER=council|ast|null` *(mặc định `council`)*
- `MUSIC_ENABLE_1D=1|0` *(mặc định `1` = đủ 8/8; đặt `0` để chạy nhánh 2D 5/8)*

---

## 4. Phát triển & Kiểm thử (cho dev)

```bash
# Kiểm thử backend (28 tests)
cd backend && PYTHONPATH=. ../.venv/bin/pytest -v

# Sửa & build lại Frontend (cần Node.js >= 20)
cd frontend && npm install && npm run dev
cd frontend && npm run build
```
