# Tài Liệu Kiến Trúc Kỹ Thuật — Hệ Thống Web `SonataLab` (Hội Đồng 8 Mô Hình V2.1)

> **Tài liệu dành cho nhóm viết báo cáo đồ án & bảo vệ — Học phần `CT227H` (Máy học và Ứng dụng · Đại học Cần Thơ)**  
> **Repository web độc lập:** `https://github.com/ITlord28/sonatalab-web.git` (`sonatalab_web/`)  
> **Cập nhật lần cuối:** 15/12/2026  
> **Lõi AI mặc định:** **Hội đồng 8 mô hình đa phương thức V2.1 (`LLM-Guided Fusion V2.1 — 8/8 models`)**  
> **Lưu ý kế thừa:** File này thay thế tài liệu cũ [`KIEN_TRUC_HOI_DONG_5_MO_HINH_WEB.md`](./KIEN_TRUC_HOI_DONG_5_MO_HINH_WEB.md) (bản 5 mô hình 2D / 10 giây trước đó, vẫn giữ lại để tham khảo lịch sử ablation).

---

## 1. Tổng quan hệ thống & Phạm vi triển khai

### 1.1. Mục tiêu ứng dụng
**SonataLab** là ứng dụng web một trang (**One Page for All**) chạy cục bộ (local demo) cho phép người dùng tải lên tệp âm thanh/video (tối đa **250 MB**) hoặc thu âm trực tiếp từ micro, chọn đoạn cần phân tích (tối đa **10 phút / 600 giây**), nhận diện **đa nhãn (multi-label)** các nhạc cụ xuất hiện trong tập cố định **12 lớp**, xem mức độ tin cậy của từng lớp so với ngưỡng xác nhận và tra cứu hồ sơ văn hóa – âm học song ngữ **Việt / Anh `[VI | EN]`** kèm nghe thử 36 mẫu âm thanh thật.

### 1.2. Phân công nhóm & Nguồn gốc 8 mô hình
| Mã | Thành viên | Vai trò chính | Đóng góp trực tiếp trong hệ thống 8 mô hình / Web |
| --- | --- | --- | --- |
| `M01` | Nguyễn Thị Ngọc Trân | Nhóm trưởng | Thiết kế 475 đặc trưng âm học 1D, huấn luyện 3 mô hình nhánh 1D (`ResMLP-ASL`, `SVM-RBF`, `LightGBM`), chạy `LLM-Guided Fusion 12×8 V2.1` |
| `M02` | Nguyễn Thị Ngọc Quý | Thành viên | Huấn luyện 2 mô hình nhánh 2D Vision CNN (`ConvNeXt-Tiny DryMix` & `ConvNeXt-Tiny AcousticMix`) |
| `M03` | Huỳnh Tấn Phúc (`B2303893`) | Thành viên | Kiểm định thực nghiệm, tối ưu & đóng gói portable 8 mô hình, xây dựng toàn bộ ứng dụng web `SonataLab` (Backend + Frontend + Tri thức) |
| `M04` | Lê Quốc Kiệt | Thư ký | Huấn luyện 3 mô hình nhánh 2D Audio (`AudioCRNN`, `PANNs CNN14-BiGRU-SED`, `MIT AST`) + hiệu chuẩn nhiệt độ |

### 1.3. Tập 12 nhạc cụ cố định (Closed-Set)
- **5 nhạc cụ truyền thống Á Đông:** `dan_bau` (Đàn Bầu), `dan_nhi` (Đàn Nhị / Nhị hồ), `dan_tranh` (Đàn Tranh / Cổ tranh), `dan_ty_ba` (Đàn Tỳ Bà / Pipa), `sao_truc` (Sáo Trúc / Địch tử).
- **7 nhạc cụ phương Tây:** `acoustic_guitar` (Guitar thùng), `cello` (Cello), `flute` (Sáo Tây / Western Concert Flute), `piano` (Piano), `saxophone` (Saxophone), `trumpet` (Trumpet), `violin` (Violin).

### 1.4. Phân tách ranh giới tính năng (tránh nhầm lẫn khi viết báo cáo)
- **Giao diện chính (`OnePageStudio.tsx`):** gọi `/api/recognize` (và `/api/recognize-sample` khi bấm nghe/thử mẫu từ hộp thoại nhạc cụ), hiển thị **thẻ nhạc cụ phát hiện** + **bảng mức độ nhận diện 12 lớp** + **modal kiến thức**. Không hiển thị biểu đồ cao độ/phổ/khuông nhạc để giữ gọn cho người dùng phổ thông.
- **API phân tích tín hiệu bổ trợ:** Backend vẫn giữ `/api/analyze`, `/api/analyze-sample`, `/api/analyses/{id}/midi` (cao độ pYIN, động lực học, nhịp, phổ, 127 đặc trưng L2, xuất MIDI) cho kiểm thử/mở rộng sau.
- **Tri thức văn hóa – lịch sử:** tra cứu từ **JSON tĩnh** (`instruments_culture.json`, `l2_knowledge.json`, `bilingual_enrichment.json`) theo nhãn dự đoán — **không** gọi LLM trực tuyến lúc chạy web để suy diễn dân tộc hay tên bài hát.
- **Vai trò của LLM trong `LLM-Guided Fusion`:** LLM chỉ được dùng ở bước **nghiên cứu ngoại tuyến (offline)** để sinh ma trận tiên nghiệm (*prior*) điều chuẩn (`λ = 0,05`) khi tối ưu ma trận trọng số tĩnh `weights_12x8` lưu trong `fusion_config_v21.json`. Web chạy **100% ngoại tuyến** (không gọi API ngoài).

---

## 2. Kiến trúc phần mềm 3 tầng & Cây thư mục

### 2.1. Ngăn xếp công nghệ (Tech Stack)
- **Frontend:** React `18.3.1`, TypeScript `5.6.3`, Vite `6.0.1` (build tĩnh vào `frontend/dist/` để máy demo không cần Node.js), `wavesurfer.js 7.8.11` (kèm `RegionsPlugin`), `lucide-react 0.460.0`.
- **Backend API:** Python `≥ 3.11` (kiểm thử trên `3.14.3`), FastAPI `≥ 0.115`, Uvicorn `≥ 0.32`, Pydantic v2 `≥ 2.9`.
- **Xử lý âm thanh & Suy luận AI:** PyTorch `≥ 2.4` (MPS / CUDA / CPU), `torchaudio ≥ 2.4`, `timm ≥ 1.0`, `transformers ≥ 4.45`, `librosa ≥ 0.11`, `scipy ≥ 1.12`, `numpy ≥ 1.26`, `soundfile ≥ 0.12.1`, `mido ≥ 1.3.2`.
- **Không cần cài thêm gói 1D lúc chạy web:** nhờ bước đóng gói portable (Mục 5), runtime **không** yêu cầu `lightgbm`, `libomp`, `scikit-learn` hay `joblib` *(chỉ cần khi chạy lại script chuyển đổi checkpoint `pack_weights_v21.py --only-1d`)*.

### 2.2. Sơ đồ kiến trúc 3 tầng

```mermaid
flowchart LR
    subgraph FE["Tang 1 — Frontend (React 18 + Vite + TS)"]
        UP["OnePageStudio: Upload Audio/Video <= 250 MB · Live Mic 22.05 kHz"]
        WF["WaveformPlayer: WaveSurfer v7 (22.05 kHz) · Cat doan <= 600s"]
        AT["audioTrim.ts / wavEncoder.ts: Gui thang <= 25 MB · Video -> WAV 22.05 kHz"]
        RES["DetectedInstruments · ConfidenceMeter · InstrumentModal · CatalogModal"]
    end

    subgraph BE["Tang 2 — Backend (FastAPI + Uvicorn)"]
        R1["/api/recognize & /api/recognize-sample"]
        R2["/api/instruments & /api/samples"]
        R3["/api/health & /api/analyze (bo tro)"]
        IO["audio_io.py: soundfile / ffmpeg / afconvert · Mono 22.05 kHz"]
        KN["knowledge/loader.py: JSON tri thuc song ngu VI/EN"]
        ST["StaticFiles: frontend/dist & images"]
    end

    subgraph AI["Tang 3 — Loi AI (CouncilV21Recognizer)"]
        B1["branch_1d.py (M01): extract_features_475 + 3 model portable"]
        B2["council_v21.py (M02 + M04): 5 mang 2D PyTorch (mini-batch 16)"]
        FM["fusion_math.py: Logit-Simplex 12x8 + Top-k + Dong thuan"]
        WT["weights/council_v21/: 468.79 MB (9 file + JSON config)"]
    end

    UP --> WF --> AT --> R1
    R1 --> IO --> AI
    B1 --> FM
    B2 --> FM
    WT -.-> B1
    WT -.-> B2
    FM --> R1 --> RES
    R2 --> KN --> RES
    ST -.-> FE
```

### 2.3. Cấu trúc mã nguồn chính (`sonatalab_web/`)
```text
sonatalab_web/
├── run_demo.sh / run_demo.bat          # Script khởi chạy tự tạo .venv, tải trọng số & mở Uvicorn
├── demo_samples/                       # 36 tệp WAV chuẩn (12 lớp × 3 mẫu) dùng nghe thử & test
├── docs/
│   ├── KIEN_TRUC_HOI_DONG_8_MO_HINH_WEB.md   # Tài liệu này (bản chính thức 8 mô hình)
│   └── KIEN_TRUC_HOI_DONG_5_MO_HINH_WEB.md   # Tài liệu lịch sử (bản 5 mô hình 2D)
├── backend/
│   ├── requirements.txt                # Phụ thuộc runtime (không chứa lightgbm/sklearn/joblib)
│   ├── scripts/
│   │   ├── pack_weights_v21.py         # Đóng gói 3× 1D portable + 5× 2D FP16 + manifest SHA-256
│   │   └── download_weights.py         # Tải trọng số từ GitHub Release & xác minh SHA-256
│   ├── weights/
│   │   ├── council_v21/                # 9 file trọng số (.pt/.npz, git-ignored) + JSON config (tracked)
│   │   └── m04_mit_ast/                # Dự phòng offline MIT AST đơn (chia 2 phần ~163 MB)
│   ├── tests/                          # 28 unit & API tests (pytest)
│   └── app/
│       ├── main.py                     # Khởi tạo FastAPI, CORS, mount SPA frontend/dist
│       ├── config.py                   # Hằng số SR=22050, MAX_RECOGNIZE_SECONDS=600, ENABLE_1D_BRANCH
│       ├── audio_io.py                 # Decode & cắt đoạn an toàn (soundfile/ffmpeg/afconvert)
│       ├── schemas.py                  # Pydantic v2 schemas
│       ├── recognition/
│       │   ├── __init__.py             # Registry + fallback (Council 8/8 → AST → Null)
│       │   ├── branch_1d.py            # Trích 475 đặc trưng tối ưu + ResMLP / PortableRbfSvm / PortableLgbmForest
│       │   ├── council_v21.py          # 5 kiến trúc 2D offline + chồng lịch CPU 1D / MPS 2D
│       │   ├── fusion_math.py          # Logit-Simplex, chuẩn hóa trọng số con, top-k pooling, đồng thuận
│       │   └── ast_model.py            # MIT AST + Kaldi fbank frontend + resample 16 kHz
│       ├── knowledge/                  # Tri thức 12 nhạc cụ song ngữ VI/EN (JSON tĩnh)
│       ├── routers/                    # health.py, analyze.py, instruments.py, samples.py
│       ├── analysis/ & export/         # Module phân tích tín hiệu L2 & xuất MIDI (API bổ trợ)
└── frontend/
    ├── dist/                           # Bản build production sẵn sàng phục vụ (tracked trong git)
    └── src/
        ├── pages/OnePageStudio.tsx     # Luồng chính: Upload / Live Mic → Waveform → Kết quả
        ├── components/
        │   ├── WaveformPlayer.tsx      # Sóng âm WaveSurfer v7 (22,05 kHz) + khung cắt ≤ 10 phút
        │   ├── input/LiveMicPanel.tsx  # Thu âm Live Mic @ 22,05 kHz tối đa 10 phút
        │   ├── DetectedInstrumentsSection.tsx  # Lưới thẻ vàng đồng bộ + hộp ?debug=1 (8 phiếu 1D/2D)
        │   ├── ConfidenceMeterSection.tsx      # Thanh mức độ 12 lớp + vạch ngưỡng + lưu ý phạm vi
        │   ├── InstrumentModal.tsx / CatalogModal.tsx / Navbar.tsx
        ├── lib/                        # api.ts, audioTrim.ts, wavEncoder.ts, types.ts
        └── i18n/                       # vi.ts, en.ts, I18nContext.tsx
```

---

## 3. Chi tiết Hội đồng 8 mô hình & Cơ chế hợp nhất toán học

### 3.1. Phân rã 475 đặc trưng âm học nhánh 1D (`M01`)
Mỗi cửa sổ 3,0 giây (`66.150` mẫu ở `22.050 Hz`, `n_fft = 2048`, `hop_length = 512`) được biểu diễn thành vectơ **475 chiều** (`float32`, `nan_to_num`):

| Nhóm đặc trưng | Thống kê tổng hợp | Số chiều |
| --- | --- | ---: |
| MFCC (20) + Delta (20) + Delta-2 (20) từ Log-Mel 128 | `mean`, `std` | 120 |
| Chroma STFT (12) + Chroma CQT (12) | `mean`, `std` | 48 |
| Spectral Contrast (7) + Tonnetz từ Chroma CQT (6) | `mean`, `std` | 26 |
| 6 đặc trưng vô hướng (Centroid, Bandwidth, Rolloff 85%, Flatness, ZCR, RMS) | `mean`, `std`, `p90` | 18 |
| MFCC (20) phân vị cao | `p90` | 20 |
| Log-Mel 64 bin (dB, `ref=max`) | `mean`, `std`, `p90` | 192 |
| HPSS (tỷ lệ năng lượng P/H, RMS H/P `mean/std`, Centroid H/P, Flatness H/P, ZCR H/P) | 12 giá trị | 12 |
| MFCC `0..12` chia 3 đoạn thời gian đầu – giữa – cuối | `mean` × 3 | 39 |
| **Tổng cộng** | | **475** |

### 3.2. Kiến trúc 8 mô hình thành phần & Hiệu chuẩn đầu ra
- **Nhánh 1D (`M01`, chuẩn hóa qua 3 `StandardScaler` riêng biệt, `temps = None`):**
  1. **`M01_resmlp_asl_475`:** `TabularResMLP(in=475, hidden=512, blocks=3, dropout=0.30, out=12)` với `LayerNorm` + `SiLU` + kết nối phần dư, huấn luyện bằng *Asymmetric Loss (ASL)*.
  2. **`M01_svm_rbf_475`:** `OneVsRestClassifier(CalibratedClassifierCV(SVC(kernel='rbf'), method='sigmoid', cv=3))` — gồm **36 sub-SVC** (12 lớp × 3 fold hiệu chuẩn Platt).
  3. **`M01_lightgbm_475`:** `OneVsRestClassifier(LGBMClassifier)` — gồm **12 ensemble × 400 cây = 4.800 cây** (`objective = binary sigmoid:1`, toàn bộ điều kiện rẽ nhánh `<=`, `max_nodes = 61`, `max_depth = 21`).
- **Nhánh 2D (`M02` — 22,05 kHz, `temps = None`):**
  4. **`M02_convnext_dry`:** `convnext_tiny.fb_in22k_ft_in1k` (`in_chans=1`, `pretrained=False`) trên Log-Mel `128` bin (`hop=256`, `instance_norm=True`) + `TemporalAttentionHead`, huấn luyện với dữ liệu phối khô (*S1-DryMix*).
  5. **`M02_convnext_acoustic`:** cùng kiến trúc, huấn luyện với tăng cường môi trường âm học (*S1-AcousticMix*).
- **Nhánh 2D (`M04` — có Temperature Scaling theo từng lớp từ `*_config.json`):**
  6. **`M04_audiocrnn`:** `LogMelFrontend` (22,05 kHz, `128` bin, `hop=512`, `instance_norm`) → 4 `ConvBlock` (32→64→128→128) → BiGRU 2 tầng (hidden 128×2) → Attention Pooling.
  7. **`M04_cnn14_bigru_sed`:** `PureSpectrogram` + `PureLogmelFilterBank` (16 kHz, 64 bin Slaney, 50–8000 Hz) → 6 `PANNsConvBlock` (64→2048) → FC 2048 → BiGRU 1 tầng + residual → Attention SED.
  8. **`M04_mit_ast`:** Kaldi filterbank (16 kHz, `128` bin, `max_length=306`) → Audio Spectrogram Transformer (ViT) → đầu phân loại 12 lớp.

### 3.3. Hiệu suất đơn lẻ của từng mô hình (4-fold ensemble `V2.1`)
Nguồn: `experiments/03_ngoc_tran/gd3_fusion_outputs_v21/single_8models_t1_vs_t2.csv`.

| Mô hình | Nhánh | OOF mAP | T1 mAP (1.000) | T1 F1 | T2 mAP (120 thật) | T2 Acc | T2 Prec | T2 Rec | T2 F1 | T2 Exact |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2D MIT AST` | Transformer | 89,24% | 90,84% | 82,67% | 78,53% | 87,57% | 81,82% | 54,27% | 62,37% | 20,8% |
| `2D ConvNeXt (Acoustic)` | Vision CNN | 86,73% | 88,14% | 80,28% | 77,75% | 87,08% | 81,27% | 49,38% | 57,13% | 18,3% |
| `2D ConvNeXt (DryMix)` | Vision CNN | 87,03% | 88,32% | 80,17% | 77,38% | 87,50% | 77,76% | 55,12% | 61,39% | 18,3% |
| `2D PANNs CNN14-SED` | CRNN-SED | 84,11% | 85,56% | 76,59% | 71,85% | 86,25% | 74,00% | 54,07% | 59,17% | 18,3% |
| `2D AudioCRNN` | CRNN-SED | 82,03% | 83,14% | 75,55% | 70,13% | 85,42% | 66,42% | 54,37% | 57,71% | 12,5% |
| `1D ResMLP (ASL)` | Tabular 1D | 64,91% | 66,24% | 60,59% | 49,84% | 77,29% | 51,05% | 38,87% | 35,87% | 1,7% |
| `1D SVM-RBF` | Tabular 1D | 65,80% | 67,13% | 61,16% | 49,65% | 78,89% | 49,65% | 38,37% | 36,57% | 3,3% |
| `1D LightGBM (w=4.5)` | Tabular 1D | 66,68% | 65,39% | 59,90% | 48,59% | 78,61% | 46,97% | 41,18% | 36,84% | 3,3% |

### 3.4. Ma trận trọng số `weights_12x8` & Ngưỡng `thresholds_12_oof` (`λ = 0,05`)
Nguồn: `backend/weights/council_v21/fusion_config_v21.json` (trùng từng byte với `fusion_config_for_webapp.json`, đơn vị `%`).

| Nhạc cụ (`c`) | ResMLP | SVM | LGBM | *Tổng 1D* | Cnx-Dry | Cnx-Ac | CRNN | CNN14 | AST | Ngưỡng |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `acoustic_guitar` | 0,0 | 7,9 | 6,4 | *14,3* | 7,9 | 24,4 | 0,0 | 7,8 | 45,6 | 0,45 |
| `cello` | 5,2 | 5,7 | 1,1 | *12,1* | 18,3 | 16,8 | 3,0 | 14,1 | 35,6 | 0,39 |
| `dan_bau` | 0,0 | 2,5 | 0,0 | *2,5* | 12,0 | 21,2 | 8,8 | 17,2 | 38,3 | 0,42 |
| `dan_nhi` | 0,0 | 8,2 | 7,5 | *15,7* | 19,7 | 19,3 | 0,3 | 1,3 | 43,7 | 0,52 |
| `dan_tranh` | 0,1 | 0,0 | 0,0 | *0,1* | 18,6 | 22,1 | 10,0 | 11,3 | 37,9 | 0,32 |
| `dan_ty_ba` | 2,3 | 7,7 | 9,9 | *19,9* | 17,3 | 21,1 | 3,0 | 4,0 | 34,8 | 0,55 |
| `flute` | 4,4 | 2,6 | 3,4 | *10,5* | 18,2 | 17,5 | 0,5 | 8,9 | 44,4 | 0,36 |
| `piano` | 0,0 | 5,6 | 2,4 | *8,0* | 13,7 | 20,2 | 0,7 | 7,4 | 50,0 | 0,49 |
| `sao_truc` | 6,1 | 1,7 | 0,4 | *8,2* | 15,5 | 23,8 | 7,3 | 14,2 | 31,0 | 0,34 |
| `saxophone` | 1,4 | 10,9 | 5,8 | *18,2* | 12,4 | 14,3 | 0,4 | 4,6 | 50,2 | 0,51 |
| `trumpet` | 1,0 | 3,9 | 9,9 | *14,8* | 12,3 | 15,7 | 1,7 | 5,1 | 50,4 | 0,68 |
| `violin` | 0,0 | 8,3 | 7,2 | *15,6* | 6,8 | 20,0 | 1,1 | 6,8 | 49,8 | 0,33 |
| **Trung bình** | **1,7** | **5,4** | **4,5** | ***11,6*** | **14,4** | **19,7** | **3,1** | **8,6** | **42,6** | **0,45** |

### 3.5. Công thức gộp `Logit-Simplex` & Tổng hợp theo thời gian (`fusion_math.py`)
1. **Gộp trong không gian Logit:** Với cửa sổ $w \in \{1,\dots,W\}$ và lớp $c \in \{1,\dots,12\}$, xác suất từng mô hình $p_m(w, c)$ được kẹp vào $[10^{-5}, 1 - 10^{-5}]$ trước khi chuyển sang logit:
   $$p_{\text{fused}}(w, c) = \sigma\!\left(\sum_{m=1}^{M} W_{c,m} \cdot \ln\frac{p_m(w, c)}{1 - p_m(w, c)}\right), \quad \sum_{m=1}^{M} W_{c,m} = 1$$
   Nếu thiếu một số mô hình ($M < 8$), hàm `renormalize_subset_weights` tự động cắt các cột đang hoạt động và chuẩn hóa lại mỗi hàng về tổng bằng `1,0`.
2. **Tổng hợp nhiều cửa sổ (Clip-level Aggregation):**
   - **Đoạn ngắn ($W \le 10$, khoảng $\le 15\text{ s}$):** nhạy với nhạc cụ xuất hiện thoáng qua:
     $$\hat{p}(c) = 0{,}65 \cdot \max_w p(w, c) + 0{,}35 \cdot \overline{p}(c)$$
   - **Đoạn dài ($W > 10$, tối đa $10\text{ phút} / 200$ cửa sổ):** chống nhiễu đơn khung bằng *robust top-$k$ mean*, với $k = \max(2, \min(8, \lceil 0{,}15 \cdot W \rceil))$:
     $$\hat{p}(c) = 0{,}70 \cdot \overline{p}_{\text{top-}k}(c) + 0{,}30 \cdot \overline{p}(c)$$
3. **Quyết định nhãn & Đồng thuận hội đồng:** lớp $c$ được phát hiện khi $\hat{p}(c) \ge \tau_c$ (`thresholds_12_oof[c]`); nếu không lớp nào vượt ngưỡng nhưng $\max_c \hat{p}(c) \ge 0{,}25$, trả về duy nhất lớp cao nhất. Số mô hình đồng thuận đếm số $m$ thỏa $\hat{p}_m(c) \ge \tau_c$ trên tổng $M$ (ngưỡng đa số $\lceil 0{,}6 M \rceil = 5/8$ cho 8 mô hình).

---

## 4. Luồng xử lý End-to-End (hỗ trợ tối đa 10 phút)

```mermaid
flowchart TD
    U["Nguoi dung: Upload Audio/Video <= 250 MB hoac Live Mic 22.05 kHz"] --> F1["Frontend: <= 10s lay het; > 10s mac dinh chon full <= 600s, cho keo cat"]
    F1 --> F2["Toi uu gui len: Audio <= 25 MB gui thang · Video/nang -> WAV 22.05 kHz"]
    F2 --> API["FastAPI: POST /api/recognize (max_seconds = 600.0)"]
    API --> W["Adaptive Window 3.0s: hop 1.5s (<= 60s), 3.0s (> 60s), bo RMS <= 1e-5"]
    W --> N["Chuan hoa RMS = 0.05 (peak <= 0.99): chunks_22k va chunks_16k"]

    subgraph B1D["Luong nen CPU (chong lich khi co MPS/CUDA)"]
        N --> FE["extract_features_475: 1x STFT phuc + 1x HPSS + cached Mel (ThreadPool)"]
    end

    subgraph B2D["Luong chinh MPS/CUDA (mini-batch = 16 cua so)"]
        N --> M4["M02 ConvNeXt DryMix (22k)"]
        N --> M5["M02 ConvNeXt Acoustic (22k)"]
        N --> M6["M04 AudioCRNN (22k + T-scale)"]
        N --> M7["M04 PANNs CNN14-SED (16k + T-scale)"]
        N --> M8["M04 MIT AST (16k + T-scale)"]
    end

    FE --> SC["3x PortableScaler (.npz)"]
    SC --> M1["M01 ResMLP-ASL (PyTorch FP16)"]
    SC --> M2["M01 SVM-RBF (7.523 SV duy nhat, MPS FP32)"]
    SC --> M3["M01 LightGBM (4.800 cay NumPy FP64)"]

    M1 & M2 & M3 & M4 & M5 & M6 & M7 & M8 --> STK["Ghep tensor xac suat (8, W, 12)"]
    STK --> FUSE["Logit-Simplex Fusion (W_12x8)"]
    FUSE --> AGG["Gop thoi gian (ngan / dai top-k)"]
    AGG --> THR["Loc nguong thresholds_12_oof + Dem dong thuan k/8"]
    THR --> UI["One Page UI: The vang dong bo + Thanh 12 lop + Modal + ?debug=1 (8 phieu)"]
```

**An toàn luồng khi chồng lịch (Concurrency Safety):**
- Khi chạy trên **MPS/CUDA**, `predict_windows()` chỉ đẩy `extract_batch_475` (thuần NumPy/SciPy/Librosa, giải phóng GIL, chừa 2 nhân CPU cho luồng chính) sang `ThreadPoolExecutor` nền trong khi luồng chính chạy vòng lặp mini-batch 5 mạng 2D. PyTorch/MPS **không bao giờ** bị gọi đồng thời từ 2 luồng (tránh race condition Metal/CUDA).
- Khi chạy trên **máy chỉ có CPU**, hệ thống chạy tuần tự nhánh 1D (`max_workers ≤ 4`) rồi nhánh 2D để tránh tranh chấp luồng BLAS với PyTorch.
- **Sửa lỗi hạ tần số 8 kHz của WaveSurfer v7:** mặc định `WaveSurfer.create()` giải mã ở `8.000 Hz` (Nyquist 4 kHz), làm mất sạch hài âm 4–11 kHz nếu tái sử dụng `getDecodedData()`. Hệ thống đặt tường minh `sampleRate: 22050`, chặn buffer `< 22.050 Hz` trong `audioTrim.ts` và ưu tiên gửi thẳng tệp âm thanh nén gốc `≤ 25 MB` để backend giải mã chuẩn phòng thu.

---

## 5. Các kỹ thuật tối ưu triển khai (Production Engineering)

### 5.1. So sánh dung lượng trước và sau đóng gói (`pack_weights_v21.py`)
| Thành phần (`fold_1`) | Gốc trên Drive | Sau đóng gói | Tỷ lệ nén | Sai số tối đa (`X_t2_475`) |
| --- | ---: | ---: | ---: | ---: |
| `3× StandardScaler` | 0,035 MB | **0,024 MB** (`.npz`) | 1,4× | `< 1e-04` |
| `M01_resmlp_asl_475` | 7,33 MB | **3,67 MB** (FP16 `.pt`) | 2,0× | `2,97e-04` |
| `M01_svm_rbf_475` | 286,18 MB | **14,91 MB** (FP32 `.pt`) | **19,2×** | `2,31e-05` CPU / `2,48e-05` MPS |
| `M01_lightgbm_475` | 16,99 MB | **2,40 MB** (NumPy `.npz`) | **7,1×** | `2,98e-08` |
| ***Tổng nhánh 1D (3 model + scaler)*** | ***310,54 MB*** | ***21,01 MB*** | ***14,8×*** | |
| `M02_convnext_dry` | 111,94 MB | **56,00 MB** (FP16 `.pt`) | 2,0× | — |
| `M02_convnext_acoustic` | 111,94 MB | **56,00 MB** (FP16 `.pt`) | 2,0× | — |
| `M04_audiocrnn` | 5,85 MB | **2,93 MB** (FP16 `.pt`) | 2,0× | — |
| `M04_cnn14_bigru_sed` | 162,18 MB | **161,63 MB** (FP16 `.pt`) | 1,0× *(đã FP16)* | — |
| `M04_mit_ast` | 171,28 MB | **171,22 MB** (FP16 `.pt`) | 1,0× *(đã FP16)* | — |
| ***Tổng nhánh 2D (5 model)*** | ***563,19 MB*** | ***447,78 MB*** | ***1,26×*** | |
| **TỔNG TOÀN BỘ 8 MÔ HÌNH** | **873,73 MB** | **468,79 MB** | **1,86×** | |

*(Ghi chú: đơn vị thập phân `1 MB = 10⁶ byte` khớp `pack_weights_v21.py`.)*

### 5.2. Ba nút thắt lớn đã giải quyết ở nhánh 1D
1. **Tối ưu trích xuất 475 đặc trưng trùng khớp từng bit (`branch_1d.py`):**
   - Hàm gốc gọi `librosa.decompose.hpss(S)` rồi gọi thêm `librosa.effects.hpss(y)` (chạy STFT + lọc trung vị HPSS + ISTFT lại lần thứ hai) và dựng lại bộ lọc Mel trên mỗi cửa sổ.
   - Bản tối ưu giữ phổ phức `D = librosa.stft(...)`, gọi `librosa.decompose.hpss(S, mask=True)` **1 lần duy nhất**, khôi phục `y_h, y_p` bằng `istft(D * mask)`, cache bộ lọc Mel bằng `@lru_cache` và chạy song song `ThreadPoolExecutor` (6 luồng).
   - **Kết quả:** sai số tuyệt đối trên WAV thật **`0,000000e+00`**; tốc độ 200 cửa sổ (10 phút) giảm từ **`48,3s` → `10,8s–13,3s`** (~**4×**).
2. **Gộp trùng Support Vector cho `SVM-RBF` (`PortableRbfSvm`):**
   - 36 sub-SVC được huấn luyện trên cùng tập dữ liệu nên có 74.901 tham chiếu vector `float64` (`286,18 MB`), nhưng thực tế chỉ chứa **7.523 support vector duy nhất**.
   - Lưu bảng duy nhất `unique_sv (7523, 475)` ở `float32` (`14,91 MB`, kèm chỉ số `int32` cho từng sub-SVC) và tính ma trận khoảng cách bình phương $\|x - s\|^2 = \|x\|^2 + \|s\|^2 - 2 x s^\top$ **đúng 1 lần** cho mỗi batch `64` cửa sổ trên MPS, sau đó gom tổng xác suất Platt của 36 sub-SVC và đồng bộ về CPU 1 lần/batch.
   - **Kết quả:** giảm **19,2×** dung lượng; thời gian suy luận 120 cửa sổ giảm từ **`1.500 ms` (`sklearn` CPU) xuống `27,0 ms` (MPS)** — nhanh hơn **`55,6×`**, sai số `2,48e-05`.
3. **Export `LightGBM` sang mảng phẳng NumPy FP64 (`PortableLgbmForest`):**
   - Khi mở `fold_1.joblib` (được lưu từ `scikit-learn 1.6.1`, chạy trên `1.10.0`) chung tiến trình với `PyTorch` trên macOS ARM64, hệ thống bị sập **`SIGSEGV (rc=139)`** do xung đột ABI giữa **3 bản `libomp.dylib`** (`torch/lib/libomp.dylib`, `sklearn/.dylibs/libomp.dylib`, và `/opt/homebrew/opt/libomp/lib/libomp.dylib`).
   - `pack_weights_v21.py` chạy 1 **subprocess không import `torch`** để duyệt 4.800 cây và lưu thành mảng phẳng nén `.npz` (`feature`, `threshold` FP64, `left`, `right`, `default_left`, `is_leaf`, `leaf_value` FP64 — nút lá tự trỏ về chính nó). Lúc chạy web, `PortableLgbmForest` duyệt song song tối đa 21 bước hoàn toàn bằng NumPy.
   - **Kết quả:** giảm **7,1×** dung lượng (`16,99 MB → 2,40 MB`), sai số **`2,98e-08`**, triệt tiêu hoàn toàn `SIGSEGV` và **loại bỏ 100% phụ thuộc `lightgbm` / `libomp` / `sklearn` / `joblib` khỏi runtime**.

### 5.3. Biến môi trường cấu hình (`config.py`)
| Biến môi trường | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `PORT` | `8010` | Cổng HTTP Uvicorn (dùng trong `run_demo.sh` / `run_demo.bat`) |
| `MUSIC_RECOGNIZER` | `council` | Chọn backend: `council` \| `ast` \| `null` |
| `MUSIC_ENABLE_1D` | `1` | `1` = chạy đủ 8/8; `0` = tắt nhanh 3 model 1D (chạy 5/8) |
| `MUSIC_MAX_RECOGNIZE_SECONDS` | `600.0` | Độ dài tối đa cho `/api/recognize` (giây) |
| `MUSIC_MAX_UPLOAD_BYTES` | `262144000` | Giới hạn tệp tải lên (250 MB) |
| `MUSIC_COUNCIL_WEIGHTS_DIR` | `backend/weights/council_v21` | Đường dẫn thư mục trọng số |

---

## 6. Giao diện One Page & Hợp đồng REST API

### 6.1. Giao diện người dùng
- **Tối giản 1 trang (tông trắng – vàng ấm, nền khán phòng mờ):** vào web thấy ngay 2 nguồn đầu vào **Nhập tệp âm thanh/video** và **Thu âm / Nghe Live Mic** (đã lược bỏ thanh chọn mẫu nhanh ở khung upload để giữ gọn).
- **Sóng âm & cắt đoạn:** đoạn `≤ 10s` tự lấy toàn bộ (ẩn thanh cắt); đoạn `> 10s` mặc định chọn sẵn toàn bộ (`≤ 10 phút`) kèm khung kéo cắt và nút **Hủy** (`AbortController`).
- **Kết quả trực quan:**
  - *Nhạc cụ có trong đoạn âm thanh:* lưới thẻ vàng đồng bộ (ảnh, tên, `%`, thanh tiến độ vàng đậm, họ nhạc cụ) — không phân biệt màu thẻ top-1, không hiện badge chữ `Chắc chắn/Có thể`. Bấm vào thẻ mở **Modal kiến thức** song ngữ + nghe thử 3 mẫu WAV thật.
  - *Mức độ nhận diện nhạc cụ:* thanh `%` cho cả 12 lớp kèm **vạch dọc mốc ngưỡng xác nhận** (mặc định gọn top `max(số phát hiện, 5)` + nút mở rộng 12) và dòng **Lưu ý phạm vi** tổng quát (VI/EN) ở cuối thẻ.
- **Chế độ kiểm chứng/phản biện (`?debug=1`):** mở `http://127.0.0.1:8010/?debug=1` để hiển thị tỷ lệ đồng thuận `k/8` và **8 phiếu bầu riêng lẻ** chia thành 2 nhóm **Nhánh 1D (M01)** và **Nhánh 2D (M02 · M04)**.

### 6.2. Danh sách REST API
| Method | Endpoint | Chức năng |
| --- | --- | --- |
| `GET` | `/api/health` | Trạng thái server, tên recognizer (`LLM-Guided Fusion V2.1 (8/8 models)`), giới hạn `max_recognize_seconds` |
| `POST` | `/api/recognize` | Nhận diện tệp upload (`file`, `start_s`, `duration_s`, tối đa 600s) |
| `POST` | `/api/recognize-sample` | Nhận diện 1 trong 36 mẫu tích hợp (`cls_id`, `filename`, `start_s`, `duration_s`) |
| `GET` | `/api/instruments` | Danh sách hồ sơ song ngữ 12 nhạc cụ |
| `GET` | `/api/instruments/{instrument_id}` | Chi tiết hồ sơ 1 nhạc cụ |
| `GET` | `/api/samples` | Danh sách 36 tệp mẫu phân nhóm theo 12 lớp |
| `GET` | `/api/samples/{cls_id}/{filename}` | Tải/phát trực tiếp tệp WAV mẫu |
| `POST` | `/api/analyze` & `/api/analyze-sample` | *(Bổ trợ)* Phân tích âm học đầy đủ (pYIN, RMS, nhịp, phổ, 127 đặc trưng L2, ≤ 10s) |
| `GET` | `/api/analyses/{analysis_id}/midi` | *(Bổ trợ)* Tải tệp `.mid` từ phiên `/api/analyze` |

---

## 7. Kết quả thực nghiệm, Ablation & Kiểm định

### 7.1. So sánh các chiến lược hợp nhất (Ablation `T1` & `T2`)
Nguồn: `ablation_5_fusion_optimizers.csv` và kiểm định bổ sung `5×2D` trên 120 clip `T2`.

| Cấu hình | T1 mAP | T1 F1 | T2 mAP | T2 Acc | T2 F1 | T2 Exact | Ghi chú |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `F1` Equal Average (8 model) | 88,11% | 81,75% | 75,72% | 86,94% | 60,05% | 16,7% | Kém hơn `MIT AST` đơn (`78,53%`) |
| `F2` Family-Balanced (1D+2D) | 90,44% | 83,43% | 79,41% | 88,12% | 65,34% | 22,5% | |
| `F3` Power-Geometric (`W_LLM`) | 90,80% | 83,50% | 79,99% | 88,75% | 67,36% | 22,5% | |
| `F4` Unconstrained Logit-Simplex | 91,23% | 83,48% | 81,34% | 88,26% | 65,32% | 20,8% | |
| **`F5` LLM-Reg Logit-Simplex (8/8 — triển khai)** | **91,14%** | **83,64%** | **81,07%** | **88,33%** | **66,56%** | **19,2%** | Khớp nguyên bản khung `12×8` |
| *Đối chứng:* `5×2D-only` (bỏ nhánh 1D) | — *(chưa lưu)* | — | 81,45% | 88,89% | 68,79% | 22,5% | Cờ dự phòng `MUSIC_ENABLE_1D=0` |

**Kiểm định ý nghĩa thống kê (Paired Bootstrap trên `T2`, 120 clip):**
- `F5 (8/8)` vs `MIT AST` đơn: **`+2,54%` mAP**, `CI95 = [+0,26%, +5,06%]`, **`p = 0,037`** (có ý nghĩa ở `α = 0,05`).
- `F5 (8/8)` vs `ConvNeXt (Acoustic)`: **`+3,33%` mAP**, `CI95 = [+1,17%, +5,36%]`, **`p = 0,005`**.
- `F5 (8/8)` vs `ResMLP-ASL` (1D tốt nhất): **`+31,23%` mAP**, `CI95 = [+24,81%, +34,90%]`, **`p = 0,001`**.
- *Ghi nhận khách quan `5×2D − Full 8` (`n = 2.000` bootstrap):* `ΔmAP = +0,36%` (`CI95 = [−0,31%, +1,16%]`, `p(5>8) = 0,843` — **hòa thống kê**); `ΔF1 = +2,23%` (`CI95 = [+0,48%, +4,48%]`, `p(5>8) = 0,996` — nhánh 1D giúp tăng AP ở `saxophone +1,15%` và `sao_truc +1,44%`, nhưng kéo giảm F1 ở 6 lớp, mạnh nhất `dan_ty_ba −11,13%`). Web vẫn triển khai **đủ 8/8** để thống nhất tuyệt đối với kiến trúc nghiên cứu `12×8`, đồng thời cung cấp số liệu ablation minh bạch và cờ `MUSIC_ENABLE_1D=0`.

### 7.2. Độ trễ & Kiểm thử tự động trên máy cục bộ (Apple Silicon MPS, 8 nhân CPU)
| Hạng mục kiểm chứng | Kết quả đo thực tế |
| --- | --- |
| **Thời gian nạp đủ 8/8 mô hình** | **3,92 giây** (chỉ thêm `+0,75s` so với 5 mô hình `3,17s`) |
| **Suy luận đoạn 3 giây (1 cửa sổ)** | **188 ms** (trung vị 5 lần) |
| **Suy luận đoạn 10 giây (6 cửa sổ)** | **625 ms** (trung vị 5 lần) |
| **Suy luận đoạn 10 phút / 600s (200 cửa sổ)** | **26,28 giây** (chồng lịch) vs **33,08 giây** (tuần tự: 1D feat `13,29s` + 1D inf `1,06s` + 2D `18,73s`), **0 OOM** |
| **Kiểm thử tự động Backend (`pytest`)** | **28/28 PASS** (`22,15s`), xác nhận `lightgbm` không import lúc chạy |
| **Build Frontend (`tsc && vite build`)** | **0 lỗi** (`958 ms`, `index-CyClQtrk.js`, `80,30 KB` gzip) |
| **Tương quan `fold_1` 1D vs 4-fold `T2`** | `ResMLP r = 0,8817` (`44,06%`) · `SVM-RBF r = 0,9281` (`47,31%`) · `LightGBM r = 0,9369` (`47,96%`) |
| **36 mẫu demo chuẩn (12 lớp × 3)** | **35/36 Top-1 (97,2%)** — bằng hệt bản 5/5 (11/12 lớp đạt 3/3) |

### 7.3. Kết quả kiểm thử 6 bản thu hòa tấu thật (`8/8` vs `5/5`)
Trên cả **6/6** bản thu thật (từ 115s đến 308s), tập nhạc cụ vượt ngưỡng của `8/8` **trùng khớp 100%** với `5/5`:

| Bản thu thật | Thời lượng | Kết quả `8/8` (thời gian chạy) |
| --- | ---: | --- |
| *River Flows In You* (Violin, Cello, Piano) | 231,1s | **`Violin 83% (8/8)`, `Piano 83% (7/8)`, `Cello 78% (8/8)`** (`9,72s`) — **3/3 = 100%, 0 FP, 0 FN** |
| *Tenor Madness* (Jazz quintet: Sax, Trumpet, Piano, Bass, Trống) | 115,4s | `Trumpet 85% (6/8)`, `Saxophone 85% (7/8)` (`5,32s`) *(Piano nền 37%)* |
| *Đoản Ca Xuân* (hòa tấu 8 người) | 226,5s | `Violin 82% (8/8)`, `Đàn Tranh 77% (8/8)`, `Guitar 67% (8/8)`, `Flute 66% (5/8)`, `Sáo Trúc 52% (8/8)` (`10,30s`) *(Piano 43%)* |
| *Một Vòng Việt Nam* (hòa tấu dân tộc) | 233,9s | `Đàn Bầu 83% (8/8)`, `Flute 80% (7/8)`, `Guitar 65% (7/8)`, `Đàn Nhị 65% (7/8)`, `Cello 41% (7/8)` |
| *Anh Về Đi* (Cẩm Ly) | 263,8s | `Flute 76% (5/8)`, `Đàn Nhị 71% (5/8)`, `Violin 67% (8/8)`, `Saxophone 63% (8/8)`, `Piano 50% (7/8)` (`8,72s`) |
| *Đêm Tóc Rối* (Hương Lan) | 307,7s | `Đàn Nhị 70% (6/8)`, `Đàn Bầu 66% (6/8)`, `Violin 58% (8/8)`, `Đàn Tranh 53% (4/8)` (`17,11s`) |

---

## 8. Hạn chế hiện tại & Hướng phát triển

1. **Phạm vi đóng 12 lớp (Closed-Set):** âm thanh ngoài danh sách (trống/bộ gõ, guitar điện, bass/contrabass, viola, organ/synth, giọng hát, nhạc cụ dân tộc khác) có thể rò xác suất sang lớp có âm sắc gần nhất (ví dụ *Đoản Ca Xuân* có violin gảy *pizzicato* và dàn dây dày nên `acoustic_guitar` báo 67%).
2. **Mất cân bằng nguồn dữ liệu lớp `Sáo Trúc`:** trong tập phát triển, `sao_truc` gồm **93,6%** từ ChMusic Dizi (523 clip / 4 bản thu, có màng rung *dimo*) và chỉ **6,4%** từ sáo trúc Việt Nam (36 clip / 2 video), chưa tách nhãn phụ (*bangdi/qudi/xindi*), nên sáo trúc mượt không màng rung dễ nghiêng sang `flute` (Sáo Tây).
3. **Suy luận đơn fold (`fold_1`) trên web:** điểm bảng Mục 3.3 & 7.1 là 4-fold ensemble khi đánh giá nghiên cứu; web chỉ nạp 1 fold (`fold_1`) để giảm 4× dung lượng & thời gian chạy.
4. **Lệch hiệu chuẩn giữa các nhánh:** chỉ 3 mô hình `M04` có *temperature scaling* theo lớp; `ConvNeXt` và `ResMLP`/`LightGBM` chưa áp dụng temperature scaling riêng trước khi gộp logit.
5. **Hướng phát triển:** bổ sung dữ liệu sáo trúc Việt Nam và nhạc cụ nền (*out-of-distribution* / lớp phủ định), áp dụng *temperature scaling* đồng bộ cho cả 8 mô hình, tối ưu lại ngưỡng theo mục tiêu precision/recall trên bản nhạc hòa tấu dài (> 1 phút), và mở rộng nhận diện/bóc nốt đa âm (*Basic Pitch*) ở chế độ chuyên sâu.
