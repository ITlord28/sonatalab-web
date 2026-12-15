# Kiến Trúc Tích Hợp Hội Đồng 5 Mô Hình 2D V2.1 Lên Web Thực Tế (`SonataLab`)

> **Ứng dụng:** `sonatalab_web/` (FastAPI + PyTorch + React/Vite/TypeScript)  
> **Lõi AI đang chạy:** **Hội đồng 5 mô hình 2D V2.1 (`CouncilV21Recognizer`)** — gộp bằng *Logit-Simplex* theo từng nhạc cụ.  
> **Hiệu suất kiểm chuẩn trên 120 clip hòa tấu thật (`T2`):** **81,45% Macro-mAP** · **68,79% Macro-F1** · **88,89% Class Accuracy** *(vượt MIT AST đơn +2,92% mAP / +5,05% F1 và vượt cả bản Full 8 mô hình có nhánh 1D +0,38% mAP / +2,23% F1)*.

---

## 1. Vì sao chọn kiến trúc Hội đồng 5 mô hình 2D (bỏ nhánh 1D)?

Trên dữ liệu hòa tấu thật `T2` (120 clip từ 20 bản thu YouTube độc lập), các mô hình 2D thể hiện thế mạnh bổ trợ rất rõ theo từng nhóm nhạc cụ:

| Nhóm nhạc cụ | Mô hình mạnh hơn trên T2 | Chênh lệch AP |
| --- | --- | --- |
| **Flute, Sáo trúc, Cello, Đàn bầu** | `ConvNeXt-Tiny (AcousticMix)` | Vượt AST **+16,7%** (Flute), **+12,7%** (Sáo trúc), **+10,4%** (Cello) |
| **Đàn nhị, Trumpet, Đàn tranh, Đàn tỳ bà** | `MIT AST` (Audio Spectrogram Transformer) | Vượt ConvNeXt **+20,5%** (Đàn nhị), **+12,9%** (Trumpet), **+12,0%** (Tỳ bà) |
| **Luyến láy / sự kiện theo khung thời gian** | `PANNs CNN14-BiGRU-SED` & `AudioCRNN` | Bổ sung độ nhạy khung thời gian (frame-level SED) |

**Kết quả thực nghiệm đối chứng (Ablation trên 120 clip `T2`):**

| Cấu hình | T2 mAP | T2 Macro-F1 | T2 Accuracy | Ghi chú vận hành web |
| --- | ---: | ---: | ---: | --- |
| **5 mô hình 2D-only (đang triển khai)** | **81,45%** | **68,79%** | **88,89%** | Nhanh (~0,44s / 10s), không cần trích 475 đặc trưng librosa |
| Full 8 mô hình (1D + 2D) | 81,07% | 66,56% | 88,33% | Chậm hơn, phải nạp thêm SVM-RBF (~800 MB) & kéo tụt Đàn nhị/Guitar |
| 1 mô hình đơn (`MIT AST`) | 78,53% | 63,74% | 87,57% | Thua Hội đồng −2,92% mAP và −5,05% F1 |

---

## 2. Sơ đồ luồng xử lý End-to-End trên Web

```mermaid
flowchart TD
    U["Người dùng (Upload Audio/Video ≤ 250 MB hoặc Live Mic)"] --> F1["Frontend: Trích & cắt đoạn ≤ 10s thành Mono WAV 22.05 kHz (~440 KB)"]
    F1 --> API["FastAPI: POST /api/recognize"]
    API --> W["Tách cửa sổ trượt 3.0s (bước 1.5s) + Chuẩn hóa RMS=0.05"]
    W --> B22["Nhánh 22.05 kHz (66.150 mẫu/cửa sổ)"]
    W --> B16["Nhánh 16 kHz (48.000 mẫu/cửa sổ)"]

    B22 --> M1["M02: ConvNeXt-Tiny DryMix (hop=256)"]
    B22 --> M2["M02: ConvNeXt-Tiny AcousticMix (hop=256)"]
    B22 --> M3["M04: AudioCRNN (LogMel + BiGRU)"]
    B16 --> M4["M04: PANNs CNN14-BiGRU-SED"]
    B16 --> M5["M04: MIT AST (Kaldi fbank + ViT)"]

    M1 & M2 & M3 & M4 & M5 --> CAL["Chuẩn hóa nhiệt độ (Temperature Scaling) → Xác suất (5, W, 12)"]
    CAL --> FUSE["Logit-Simplex Fusion theo từng lớp (Ma trận trọng số 12×5)"]
    FUSE --> AGG["Gộp cửa sổ thời gian: 0.65·max + 0.35·mean"]
    AGG --> AGREE["So sánh 5 mô hình → Độ tin cậy: Chắc chắn / Có thể"]
    AGREE --> UI["One Page UI: Thẻ nhạc cụ + Modal kiến thức (?debug=1 xem phiếu 5 AI)"]
```

---

## 3. Chi tiết 5 tầng triển khai trong mã nguồn

### Tầng 1 — Tiền xử lý phía trình duyệt & API thu nhận âm thanh
- **Tối ưu dung lượng tải lên (`frontend/src/lib/audioTrim.ts`):** Dù người dùng chọn file nhạc/video nặng tới **250 MB** (MP3, WAV, M4A, MP4, MOV, WebM...), trình duyệt chỉ giải mã và cắt đúng đoạn **≤ 10 giây** đã chọn trên thanh sóng âm rồi mã hóa thành **Mono WAV 22,05 kHz (~440 KB)** trước khi gửi lên server (giảm >95% băng thông).
- **Dự phòng phía máy chủ (`backend/app/audio_io.py`):** Nếu trình duyệt không giải mã được container video đặc biệt, server tự động tách riêng luồng âm thanh bằng `soundfile` / `ffmpeg` / `afconvert` và cắt đúng khung thời gian yêu cầu.

### Tầng 2 — Chuẩn bị đầu vào đa tần số theo cửa sổ trượt 3 giây
- Toàn bộ 5 mô hình V2.1 được huấn luyện trên đoạn 3,0 giây. Do đó đoạn âm thanh đầu vào (≤ 10 giây) được cắt thành các cửa sổ trượt dài **3,0 giây**, bước trượt **1,5 giây** (tối đa ~5–6 cửa sổ, bỏ qua cửa sổ im lặng có RMS ≤ `1e-5`).
- Mỗi cửa sổ được chuẩn hóa chuẩn âm học `RMS = 0.05`, giới hạn đỉnh `peak ≤ 0.99`, sau đó cấp song song cho 2 nhánh tần số lấy mẫu:
  - **22,05 kHz:** `ConvNeXt-Tiny DryMix`, `ConvNeXt-Tiny AcousticMix` (Mel `hop_length=256`), `AudioCRNN` (`LogMelFrontend`, `hop_length=512`).
  - **16 kHz:** `PANNs CNN14-BiGRU-SED` (`PureSpectrogram` + 64-bin Slaney Mel), `MIT AST` (`ASTKaldiFbankFrontend`, 128-bin Kaldi fbank).

### Tầng 3 — Nạp mô hình ngoại tuyến & Tự hạ cấp an toàn (`backend/app/recognition/council_v21.py`)
- Cả 5 kiến trúc PyTorch được khởi tạo với `pretrained=False` (chạy **100% ngoại tuyến**, không cần tải backbone từ Internet khi khởi động).
- Bộ trọng số được nén từ `FP32` (563 MB) sang **`FP16` (448 MB)** bằng `backend/scripts/pack_weights_v21.py` và ép lại `float32` khi nạp vào RAM/MPS để suy luận ổn định trên cả **Apple Silicon MPS, CUDA và CPU**.
- **Graceful Degradation:** Nếu máy chỉ có một phần bộ trọng số, hệ thống tự động nạp các mô hình hiện có và chuẩn hóa lại từng hàng trọng số sao cho tổng bằng `1.0`. Nếu chưa tải bộ V2.1, `recognition/__init__.py` tự lùi về mô hình `M04_mit_ast` cục bộ.

### Tầng 4 — Gộp Logit-Simplex & Chấm độ đồng thuận (`backend/app/recognition/fusion_math.py`)
1. **Chuẩn hóa ma trận trọng số `12 × 5`:** Lấy 5 cột 2D từ `weights_12x8` trong `fusion_config_v21.json` (bỏ 3 cột 1D), chuẩn hóa lại mỗi hàng (mỗi nhạc cụ) có tổng trọng số `= 1.0`.
2. **Gộp trong không gian Logit:** Với từng nhạc cụ $c$ và cửa sổ $w$:
   $$p_{\text{fused}}(w, c) = \sigma\!\left(\sum_{m=1}^{5} W_{c,m} \cdot \operatorname{logit}\!\big(p_m(w, c)\big)\right)$$
3. **Tổng hợp theo thời gian:** Với clip có nhiều cửa sổ 3 giây, xác suất tổng hợp của mỗi nhạc cụ là $0{,}65 \cdot \max_w p(w, c) + 0{,}35 \cdot \operatorname{mean}_w p(w, c)$ (nhạy với nhạc cụ chỉ xuất hiện giữa đoạn nhưng vẫn giữ độ ổn định).
4. **Lọc ngưỡng & Chấm độ đồng thuận hội đồng:**
   - Lọc theo ngưỡng tối ưu riêng của từng lớp (`thresholds_12_oof`).
   - Đếm số mô hình trong 5 mô hình đều vượt ngưỡng cho nhạc cụ đó (`models_agree / 5`):
     - **Chắc chắn (`high`):** có **≥ 3/5 mô hình** đồng thuận hoặc xác suất gộp vượt ngưỡng sâu (`≥ threshold + 0.18`).
     - **Có thể (`medium`):** vượt ngưỡng gộp nhưng hội đồng còn phân hóa (1–2/5 mô hình đồng thuận).

### Tầng 5 — Giao diện One Page & Phân phối trọng số qua GitHub Release
- **UI gọn cho người dùng phổ thông (`frontend/src/components/DetectedInstrumentsSection.tsx`):** Chỉ hiện danh sách nhạc cụ phát hiện kèm nhãn **Chắc chắn / Có thể**; bấm vào thẻ mở hộp thoại kiến thức + ảnh + nghe thử âm thanh thật. Không có nút switch hay biểu đồ kỹ thuật gây rối mắt.
- **Chế độ trình bày kỹ thuật (`?debug=1`):** Mở `http://127.0.0.1:8010/?debug=1` để hiển thị trực tiếp số mô hình đồng thuận (`5/5`) và điểm dự đoán riêng của từng mô hình trong hội đồng ngay dưới mỗi thẻ nhạc cụ.
- **Phân phối nhẹ qua GitHub Release:** `.gitignore` loại trừ toàn bộ tệp `.pt` nặng của bộ V2.1; repo chỉ theo dõi `manifest.json` (chứa URL + checksum SHA-256) và `backend/scripts/download_weights.py`. Khi chạy `./sonatalab_web/run_demo.sh`, hệ thống tự tải và kiểm tra SHA-256 nếu máy chưa có trọng số.

---

## 4. Kết quả đo kiểm thực tế trên máy cục bộ (Apple Silicon MPS)

| Hạng mục kiểm chứng | Kết quả đo được |
| --- | --- |
| **Thời gian nạp đủ 5 mô hình** | **3,17 giây** (MPS) |
| **Độ trễ suy luận đoạn 3 giây** | **107 ms** (trung vị) |
| **Độ trễ suy luận đoạn 10 giây (5 cửa sổ × 5 mô hình)** | **442 ms** (trung vị) |
| **Kiểm thử tự động Backend (`pytest`)** | **22/22 PASS** (12,13s) |
| **Build Frontend (`tsc` + `vite build`)** | **0 lỗi** (77,2 KB gzip) |
| **36 mẫu chuẩn tích hợp sẵn (12 lớp × 3 mẫu)** | **35/36 Top-1 (97,2%)** — 11/12 lớp đạt 3/3 |
| **4 bài hòa tấu thật 55s (`demo_song_01..04.wav`)** | Phát hiện chính xác đa nhạc cụ kèm phân tách rõ *Chắc chắn (4–5/5)* vs *Có thể (2/5)* |

---

## 5. Lệnh chạy & kiểm tra nhanh

```bash
# Chạy web demo cục bộ (cổng mặc định 8010)
./sonatalab_web/run_demo.sh

# Mở giao diện người dùng thường
#   http://127.0.0.1:8010
# Mở giao diện soi phiếu bầu 5 mô hình (khi bảo vệ / phản biện)
#   http://127.0.0.1:8010/?debug=1

# Chạy toàn bộ bộ kiểm thử backend
cd sonatalab_web/backend && PYTHONPATH=. ../.venv/bin/pytest -v
```
