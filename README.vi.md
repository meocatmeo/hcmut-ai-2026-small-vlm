<div align="center">

# Small VLM for Vietnamese Document Understanding

**Giải pháp đạt Giải Nhất — Hội thi Kỹ thuật AI 2026: Thách thức Mô hình Thị giác Nhỏ**

Khoa Khoa học và Kỹ thuật Máy tính · Trường Đại học Bách khoa – ĐHQG-HCM

[English](README.md) | **Tiếng Việt**

[Model](https://huggingface.co/ThutXiDauOngBeLac/r-f6e13ca4-final) · [Kết quả](#kết-quả) · [Phương pháp](#tổng-quan-giải-pháp) · [Cài đặt](#cài-đặt) · [Sử dụng](#sử-dụng) · [Giấy phép](#giấy-phép)

</div>

---

## Giới thiệu

Repo này là mã nguồn giải pháp của **đội ĐờiTV**, **hạng 1 vòng Chung kết** Hội thi Kỹ thuật AI 2026. Bài toán là trích xuất thông tin có cấu trúc từ ảnh tài liệu tiếng Việt bằng một mô hình thị giác–ngôn ngữ có **tổng số tham số không quá 2.5B**.

Giải pháp fine-tune [`Qwen/Qwen3-VL-2B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) và gồm đầy đủ pipeline: sinh dữ liệu, huấn luyện, đánh giá theo thang điểm của Ban tổ chức, merge và đóng gói model để triển khai trên vLLM.

## Điểm nổi bật

- **Giải Nhất Chung kết** với **221.32 điểm** sau 3 gói đề, hơn đội hạng 2 **24.71 điểm**.
- **Duy nhất hoàn thành 100/100 câu** của gói cuối trong giới hạn 40 phút, nhờ model nhỏ và suy luận nhanh.
- **83.83 điểm vòng Chung khảo** (Part 2 đạt **92.95**) trên 500 câu chấm kín.
- **Chỉ 2B tham số**, một model duy nhất cho cả hai dạng đề, không dùng kiến trúc ngoài Qwen3-VL.
- **Triển khai gọn**: weights đã merge, tương thích vLLM và Transformers, suy luận deterministic.
- **Pipeline có thể tái lập**: sinh dữ liệu, huấn luyện, đánh giá và đóng gói đều có test.

## Bài toán

Đầu vào là ảnh chụp hoặc scan tài liệu tiếng Việt (hóa đơn, biên lai, văn bản hành chính, hồ sơ y tế, sao kê ngân hàng, chứng từ vận tải, ...). Đầu ra là JSON.

| Phần | Tỉ trọng | Mô tả | Thang điểm |
| :--- | :---: | :--- | :--- |
| Part 1 — Schema-guided extraction | 40% | Cho ảnh và JSON schema, điền giá trị từng trường; trả `null` với trường không xuất hiện; xác định tính hợp lệ của tổng tiền | F1 trên giá trị |
| Part 2 — Schema induction | 60% | Chỉ cho ảnh, mô hình tự dựng cấu trúc JSON theo Rulebook: key sinh từ nhãn in trên tài liệu, object lồng nhau, bảng dạng danh sách | 0.3 × F1 schema + 0.7 × F1 cặp key–value |

So khớp chuỗi dùng ANLS, chuỗi ngắn yêu cầu khớp tuyệt đối, nên mô hình phải đọc đúng từng dấu tiếng Việt.

**Thể thức.** Vòng Chung khảo chấm trực tuyến 500 câu, chọn 4 đội vào Chung kết. Vòng Chung kết thi trực tiếp trên 3 gói đề theo chủ đề (ví dụ bán lẻ – hóa đơn, hành chính – pháp lý – nhân sự, tài chính – ngân hàng), mỗi gói 100 ảnh gồm cả Part 1 và Part 2, thời gian chạy 40 phút mỗi gói; xếp hạng theo tổng điểm các gói.

## Kết quả

### Chung kết

| Hạng | Đội | Tổng điểm (3 gói) |
| :---: | :--- | :---: |
| **1** | **ĐờiTV (repo này)** | **221.32** |
| 2 | NPT Team | 196.61 |
| 3 | Claude auto fill | 193.21 |
| 4 | ClaudeHelpMe | 165.06 |

Ở gói đề cuối, giải pháp hoàn thành **100/100 câu** trong thời gian cho phép với **78.26 điểm**; ba đội còn lại hoàn thành 74, 72 và 58 câu.

### Chung khảo

| Điểm tổng | Part 1 | Part 2 | Kết quả |
| :---: | :---: | :---: | :--- |
| 83.83 | 70.15 | 92.95 | Top 4, vào Chung kết |

## Tổng quan giải pháp

```
 Ảnh tài liệu thật ─┐
                    ├─► Chuẩn hóa nhãn ─► Kiểm tra chống rò rỉ ─► Tập SFT
 Ảnh tổng hợp ──────┘        (Rulebook)       (so với tập val)
                                                     │
                                                     ▼
              Qwen3-VL-2B-Instruct ─► LoRA trên khối ngôn ngữ ─► Merge weights
              (vision encoder đóng băng)                              │
                                                                      ▼
                                          Suy luận: prompt thống nhất, ảnh độ phân giải cao
```

### Dữ liệu

- **Ảnh tài liệu tiếng Việt thật** từ nhiều bộ dữ liệu công khai, được chuẩn hóa nhãn theo Rulebook và lọc chất lượng.
- **Ảnh tổng hợp đa chủ đề**: tài liệu sinh từ template HTML/CSS với giá trị tiếng Việt thực tế, render và làm bẩn như ảnh chụp thật (nghiêng phối cảnh, mờ, nếp gấp, con dấu, chữ ký, nén JPEG).
- **Mẫu đối chứng**: các cặp ảnh gần như giống hệt nhau nhưng khác đúng thông tin quyết định đáp án, buộc mô hình dựa vào nội dung ảnh thay vì ghi nhớ bố cục.
- **Kiểm soát rò rỉ**: mọi tập huấn luyện được đối chiếu với các tập đánh giá trước khi sử dụng.

### Huấn luyện

- **Parameter-efficient fine-tuning**: LoRA chỉ trên các lớp attention và MLP của khối ngôn ngữ; vision encoder và projector giữ nguyên trọng số gốc để bảo toàn khả năng đọc chữ của Qwen3-VL.
- **Token-weighted loss**: tăng trọng số cho các token quyết định điểm (tên key, chữ số, dấu tiếng Việt, `null`, giá trị boolean), giảm trọng số cho ký tự cú pháp JSON.
- **Robustness distillation**: ràng buộc phân phối dự đoán trên ảnh bị làm bẩn bám sát phân phối trên ảnh sạch tương ứng.
- **Tối ưu ổn định**: LoRA+, NEFTune, gradient checkpointing, bf16.

### Suy luận

- Một system prompt thống nhất giữa huấn luyện và suy luận, không dùng chế độ suy nghĩ (`<think>`).
- Giải mã greedy (`temperature = 0`) cho đầu ra ổn định, JSON hợp lệ.
- Tăng độ phân giải tối thiểu của ảnh đầu vào để đọc chính xác chữ nhỏ có dấu.

### Đánh giá

- Scorer tái hiện thang điểm của Ban tổ chức (ANLS, F1, ghép bảng bằng Hungarian matching).
- Bộ cổng chấp nhận trên nhiều tập (in-domain, chủ đề chưa thấy, ảnh khó) gồm điểm từng phần, độ chính xác chuỗi ngắn, tỉ lệ JSON hợp lệ.
- Công cụ so sánh từng câu giữa hai model và phân rã lỗi theo loại.

## Cấu trúc mã nguồn

```
.
├── src/
│   ├── config/prompts.py          # system prompt và template câu hỏi
│   ├── datagen/                   # sinh dữ liệu, nhập dữ liệu thật, augment, build tập SFT
│   ├── train/                     # SFT, loss functions, preference training
│   ├── eval/                      # scorer, phân tích lỗi, so sánh model
│   ├── eval_local.py              # chạy đánh giá (Transformers / vLLM)
│   ├── merge_lora.py              # trộn adapter LoRA
│   ├── merge_full.py              # merge full weights
│   └── package_submission.py      # kiểm tra và đóng gói model
├── scripts/                       # đánh giá theo cổng, đóng gói, benchmark tốc độ, smoke test vLLM
├── final_prompts/                 # prompt theo từng gói đề Chung kết
├── notebooks/                     # notebook huấn luyện
└── tests/                         # unit test
```

## Cài đặt

```bash
git clone https://github.com/meocatmeo/smallvlm-hcmut-2026.git
cd smallvlm-hcmut-2026

pip install -r requirements-train.txt   # huấn luyện / suy luận trên GPU
pip install -r requirements-local.txt   # sinh dữ liệu, chấm điểm
python -m pytest -q
```

Yêu cầu: Python 3.10+, một GPU 24 GB cho huấn luyện.

## Sử dụng

### Suy luận với model đã huấn luyện

```python
from transformers import AutoModelForImageTextToText, AutoProcessor

model_id = "ThutXiDauOngBeLac/r-f6e13ca4-final"
model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype="bfloat16", device_map="auto")
processor = AutoProcessor.from_pretrained(model_id)
```

System prompt và template câu hỏi nằm trong `submission_config.json` của repo model. Khuyến nghị `temperature = 0`, `max_tokens = 2048`.

### Sinh dữ liệu

```bash
python -m src.datagen.generate_dataset --num-docs 2000 --out-dir data/train_v1 --seed 42
python -m src.datagen.import_public --sources all --out-dir data/public_real
python -m src.datagen.build_sft_data --input data/train_v1/train_raw.jsonl data/public_real/public_part1_raw.jsonl \
    --output data/train_v1/train_sft.jsonl --unified-web-prompt
```

### Huấn luyện

```bash
python -m src.train.train_sft \
    --train-file data/train_v1/train_sft.jsonl \
    --output-dir outputs/sft \
    --base-model Qwen/Qwen3-VL-2B-Instruct \
    --backend hf --unified-prompt --no-micro-think
```

### Đánh giá

```bash
python -m src.eval_local \
    --dataset data/train_v1/val_unseen_raw.jsonl \
    --backend hf --base-model Qwen/Qwen3-VL-2B-Instruct \
    --adapter-path outputs/sft/adapter \
    --report-out outputs/sft/val_unseen_report.json
```

### Merge và đóng gói

```bash
python -m src.merge_lora --export-merged-16bit --base-model Qwen/Qwen3-VL-2B-Instruct \
    --adapters outputs/sft/adapter --output-dir outputs/merged
python -m src.package_submission --artifact-dir outputs/merged --round chungket \
    --config-path outputs/merged/submission_config.json --generate-config
```

## Ghi nhận

- Ban tổ chức Hội thi Kỹ thuật AI 2026, Khoa Khoa học và Kỹ thuật Máy tính, Trường Đại học Bách khoa – ĐHQG-HCM.
- Nhóm phát triển [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL).
- Các bộ dữ liệu công khai được dùng: `N9h1ax/Vietnamese_invoices`, `wuiynosuy/Bill_dataset_vietnamese`, `tqhuyen/MC_OCR2021`, `YuukiAsuna/VietnameseTableVQA`, `davidle7/funsd-json`, `Humayoun/DocILE100`.
- Các thư viện [Transformers](https://github.com/huggingface/transformers), [PEFT](https://github.com/huggingface/peft), [vLLM](https://github.com/vllm-project/vllm).

## Trích dẫn

```bibtex
@misc{doitv2026smallvlm,
  title        = {Small VLM for Vietnamese Document Understanding: 1st Place Solution at the HCMUT AI Engineering Contest 2026},
  author       = {Team DoiTV},
  year         = {2026},
  howpublished = {\url{https://github.com/meocatmeo/smallvlm-hcmut-2026}}
}
```

## Giấy phép

Phát hành theo giấy phép [MIT](LICENSE).

---

Dữ liệu thi và checkpoint trung gian không được phát hành trong repo này.
