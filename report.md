# Báo cáo Day 17 · Neural Network Architectures

**Đặng Long Nhật · 2A202603483.** MNIST, 55.000 ảnh train mỗi lượt, CPU AMD EPYC 7763, Python 3.12, PyTorch `2.5.1+cpu` và torchvision `0.20.1+cpu`. [Kết quả gốc](results.csv).

## 1. MLP và CNN

| Model | Tham số | Val gốc qua 3 seed (%) |
|---|---:|---:|
| `raw_mlp / default` | 50.890 | 95.25 ± 0.38 |
| `cnn / w8-flatten` | 9.098 | 98.10 ± 0.16 |

CNN có số tham số ít hơn khoảng 5,6 lần. Mỗi kernel học một đặc trưng cục bộ và dùng lại cùng trọng số ở mọi vị trí. MLP duỗi ảnh thành 784 đầu vào và dùng trọng số riêng theo vị trí. Hai mô hình cũng dùng trình tối ưu khác nhau, SGD thủ công cho MLP và AdamW cho CNN.

## 2. Xáo pixel ở seed 0

| Model | Val gốc (%) | Val xáo (%) | Chênh lệch (điểm %) |
|---|---:|---:|---:|
| `raw_mlp` | 94.88 | 95.28 | +0.40 |
| `cnn` | 98.18 | 94.60 | -3.58 |

Cùng một hoán vị được áp dụng cho train, val và test. MLP có thể học lại ánh xạ theo thứ tự đầu vào mới. CNN mất lợi thế từ các pixel lân cận vì phép xáo phá vỡ cấu trúc nét chữ trong cửa sổ 3×3.

## 3. Thử nghiệm ở seed 0

| Model / config | Val gốc (%) | Val dịch 4 px (%) | Tham số | p95 (ms) | Train (s) |
|---|---:|---:|---:|---:|---:|
| `cnn / w8-flatten` | 98.18 | 61.34 | 9.098 | 0.451 | 33.4 |
| `cnn / w8-flatten-aug2` | 97.92 | 90.50 | 9.098 | 0.381 | 34.7 |
| `cnn / w8-flatten-bn` | 98.18 | 63.76 | 9.146 | 0.874 | 38.0 |
| `lstm / default` | 97.04 | 48.70 | 24.714 | 0.711 | 11.2 |

CNN gốc mất 36.84 điểm phần trăm khi dịch phải 4 px. LSTM đọc lần lượt 28 hàng và phân loại từ trạng thái ở hàng cuối. Lượt LSTM train nhanh hơn CNN gốc, dùng nhiều tham số hơn và có p95 cao hơn. Val gốc và val dịch đều thấp hơn.

## 4. Cấu hình đề xuất

Chọn `cnn / w8-flatten-aug2`. Ngưỡng val gốc là 98.18 − 0.50 = **97.68%**. Augmentation và BatchNorm đều qua ngưỡng. Augmentation đạt val dịch 4 px cao nhất (**90.50%**) nhờ cho CNN gặp chữ số lệch vị trí lúc train.

Mỗi ô val ghi ảnh gốc / dịch 4 px. Mỗi ô test ghi ảnh gốc / dịch 2 px / dịch 4 px. Đơn vị là %, dòng cuối dùng độ lệch chuẩn mẫu.

| Seed | Val CNN gốc | Val CNN aug2 | Test CNN gốc | Test CNN aug2 |
|---|---:|---:|---:|---:|
| 0 | 98.18 / 61.34 | 97.92 / 90.50 | 98.46 / 95.35 / 62.83 | 98.51 / 97.94 / 92.25 |
| 1 | 97.92 / 58.92 | 98.06 / 90.38 | 98.40 / 94.53 / 61.73 | 98.47 / 97.69 / 91.52 |
| 2 | 98.20 / 60.68 | 97.92 / 88.10 | 98.55 / 95.94 / 63.82 | 98.53 / 97.74 / 89.63 |
| TB ± ĐLC | 98.10 ± 0.16 / 60.31 ± 1.25 | 97.97 ± 0.08 / 89.66 ± 1.35 | 98.47 ± 0.08 / 95.27 ± 0.71 / 62.79 ± 1.05 | 98.50 ± 0.03 / 97.79 ± 0.13 / 91.13 ± 1.35 |

Trên test dịch phải 4 px, augmentation tăng trung bình **28.34 điểm phần trăm**, giữ nguyên 9.098 tham số. Ảnh thực tế bị cắt mất nét hoặc xoay mạnh có thể làm độ chính xác giảm vì các biến đổi đó nằm ngoài phép dịch đã thử.

## Bonus · Diffusion

Tiny U-Net (349.633 tham số), 3 epoch trên 20.000 ảnh train, loss từ 0.2101 xuống 0.0445. Dùng cùng mô hình, seed 0 và DDIM với η = 1 để sinh 64 ảnh mỗi lượt. [Số đo](diffusion.csv).

| Số lần gọi mạng | Thời gian sinh 64 ảnh (s) |
|---:|---:|
| [200](samples_200.png) | 13.93 |
| [20](samples_20.png) | 1.25 |
| [5](samples_5.png) | 0.2 |

Lưới 200 và 20 bước đều có nhiều chữ số dễ đọc. Lượt 20 bước nhanh hơn khoảng 11 lần. Ở 5 bước, nền nhiễu hơn và nhiều nét bị đứt hoặc chồng lên nhau.

Có sử dụng trợ lý AI để triển khai TODO, chạy và tổng hợp thí nghiệm.
