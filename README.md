# twineval-lab

Mô hình đồ chơi exact (mọi số là `Fraction`, thư viện chuẩn thuần) về
**đánh giá policy bằng digital twin**: một hệ số tương quan Pearson cao
giữa điểm mô phỏng và điểm thật thực sự bảo đảm điều gì về *thứ hạng*
policy — và điều gì nó không bảo đảm.

Lấy cảm hứng từ abstract của *Raiden: Multi-Modal Data Collection and
Digital-Twin Policy Evaluation for Bimanual YAMs* (arXiv:2612.36361,
nộp 22/12/2026). Lab này **không tái lập** hệ thống, nhiệm vụ hay số
liệu của tác giả (Pearson r trung bình theo nhiệm vụ 0,82 trong phân
phối / 0,86 ngoài phân phối, thứ hạng gộp trùng khớp, fine-tune trên
rollout mô phỏng thành công nâng thành công thật 13% → 30% nhanh gấp
9 lần là khẳng định của tác giả). Mọi mô hình dưới đây do lab tự định
nghĩa tường minh để đếm được toàn bộ.

## Mô hình

- **Census hoán vị**: 5 policy, điểm thật cố định, điểm twin là một
  hoán vị của điểm thật; liệt kê đủ 120 hoán vị, điều kiện hoá theo
  ngưỡng r. r tự nó vô tỉ nên lab dùng r² có dấu (sign(r)·r²), so sánh
  exact với ngưỡng như r ≥ 4/5.
- **Méo affine theo nhiệm vụ**: điểm twin = a·thật + b riêng từng nhiệm
  vụ, gộp theo trọng số rollout; census lưới (a, b, trọng số).
- **Gộp so trung bình theo nhiệm vụ**: độ lệch độ khó giữa nhiệm vụ
  chi phối Pearson gộp ra sao.
- **Range restriction**: twin = thật + nhiễu độc lập, r² = V/(V+σ²).
- **Nhiễu nhị thức**: mỗi policy n rollout, xác suất đảo hạng cặp exact.
- **Chọn argmax nhiễu**: census nhiễu rời rạc, regret và thiên lệch
  winner's curse exact.
- **Lọc rollout thành công mô phỏng**: precision của dữ liệu giữ lại
  theo tỉ lệ thành công giả trong mô phỏng.

## Phát hiện chính

1. **r = 0,8–0,9 vẫn để policy tốt nhất bị xếp sai thường xuyên.**
   Census 120 hoán vị, điểm thật cách đều 10–50: điều kiện r ≥ 0,8 còn
   8 hoán vị, trong đó chỉ 62,50% giữ đúng policy tốt nhất và 12,50%
   đúng toàn bộ thứ hạng. r ≥ 2/3 cho top-1 64,29% — *cao hơn* ngưỡng
   r ≥ 0,8: điều kiện hoá theo r không đơn điệu ở quy mô 5 policy.
   Hoán đổi đúng hai policy đầu (lỗi consequential nhất) tốn rất ít
   tương quan: n = 5 cho r = 0,90, tau = 0,80; n = 20 cho r = 0,9985,
   tau = 0,9895 mà policy tốt nhất vẫn sai. Ngược lại, một policy vượt
   trội hẳn (10, 12, 14, 16, 60) làm r ≥ 0,8 ở 24/120 hoán vị với
   top-1 luôn đúng nhưng thứ tự bốn policy còn lại tuỳ ý (đúng toàn bộ
   chỉ 1/24): **r chứng nhận policy ngoại lai, không chứng nhận thứ
   hạng**.
2. **Pearson theo nhiệm vụ mù hoàn toàn trước méo affine; gộp lại thì
   sập.** Twin = a·thật + b với a > 0 cho r theo nhiệm vụ đúng bằng 1
   ở mọi điểm census, nhưng census 180 điểm (a ∈ {1/2, 1, 2, 3}, b ∈
   {−20,…,20}, trọng số nhiệm vụ 1/10…9/10, hai nhiệm vụ có thứ hạng
   policy ngược nhau) cho argmax gộp sai **44,44%**. Offset b không bao
   giờ đổi thứ hạng nào; thang a và trọng số gộp mới là thứ quyết định.
   Điểm sáng: Pearson *gộp* bắt được lỗi này — mọi điểm sai đều có
   r² có dấu ≤ −729/12604 ≈ −0,058, và 100 điểm có r gộp ≥ 0,8 không
   điểm nào sai. Bài học không phải "r vô ích" mà là "r trung bình theo
   nhiệm vụ không thay được r gộp + hiệu chuẩn thang/trọng số".
3. **Pearson gộp và trung bình r theo nhiệm vụ có thể nói ngược nhau
   hoàn toàn.** Twin đảo ngược thứ hạng trong từng nhiệm vụ (r theo
   nhiệm vụ = −1) nhưng giữ độ lệch độ khó D giữa hai nhiệm vụ: r² gộp
   đi từ −1 (D = 0) qua −1/9 (D = 20) tới 529/729 ≈ 0,726 (D = 100) và
   2401/2601 ≈ 0,923 (D = 200) — gộp càng lệch độ khó, tương quan gộp
   càng đẹp trong khi mọi thứ hạng trong nhiệm vụ đều ngược. Ngược
   lại twin hoàn hảo trong nhiệm vụ (r = 1) nhưng xoá độ lệch +100 cho
   r² gộp chỉ 2/27 ≈ 0,074. Và trung bình che nhiệm vụ hỏng: 8 nhiệm
   vụ hoàn hảo + 1 nhiệm vụ đảo ngược hẳn cho r trung bình 7/9 ≈ 0,778.
4. **r ngoài phân phối cao hơn trong phân phối không cần twin tốt
   hơn.** Với twin = thật + nhiễu độc lập, r² = V/(V+σ²) trong đó V là
   phương sai điểm thật của các policy được đánh giá: cùng σ² = 25,
   V = 25 → r² = 0,50, V = 100 → 0,80, V = 400 → 0,941. Điều kiện khởi
   tạo ngoài phân phối tách các policy ra xa hơn (V lớn hơn) tự nó nâng
   r; so r giữa hai chế độ mà không báo V là so hai đại lượng khác
   nhau.
5. **Số rollout mỗi ô quyết định độ tin cậy thứ hạng, và nó cạn rất
   nhanh.** Đảo hạng cặp exact theo nhị thức: chênh 10 điểm (40% so
   30%) với n = 35 rollout/policy vẫn đảo 15,66% (hoà 6,78%), n = 70
   còn 9,09%, n = 200 còn 1,55%. Chênh 5 điểm (30% so 25%) ở n = 70 đảo
   22,39%, n = 200 vẫn 11,94%. Muốn phân biệt policy chênh nhau vài
   điểm cần hàng trăm rollout mỗi ô, hoặc phải báo khoảng tin cậy thứ
   hạng thay vì thứ hạng điểm.
6. **Chọn argmax của điểm twin nhiễu là mua thiên lệch.** Nhiễu
   −10/0/+10 (xác suất 1/4, 1/2, 1/4) trên 5 policy: điểm thật cách đều
   20–40 cho P(chọn đúng tốt nhất) 59,91%, regret kỳ vọng 2,81 điểm,
   điểm twin của policy được chọn cao hơn điểm thật của nó trung bình
   5,37 điểm. Điểm thật sát nhau 28–32: P(đúng) 40,92%, regret 1,21,
   nhưng thiên lệch của lựa chọn vẫn 7,62 điểm — đúng bằng trường hợp
   mọi policy bằng nhau (E[max] = 37,62 khi thật đều 30). Thiên lệch
   chọn lựa do nhiễu và số ứng viên quyết định, không do độ trải điểm
   thật; báo điểm twin của policy thắng mà không hiệu chỉnh là báo số
   đã phồng.
7. **Lọc rollout thành công trong mô phỏng: precision là hàm của thành
   công giả.** Nếu 13% rollout thành công cả hai nơi và 7% chỉ thành
   công trong mô phỏng, dữ liệu giữ lại có precision thật 65% với 5
   rollout mô phỏng mỗi mẫu giữ; thành công giả 27% kéo precision
   xuống 32,50% (nhưng chỉ 2,5 rollout/mẫu — rẻ hơn mà bẩn hơn). Đường
   mô phỏng thắng thu thập thành công thật khi chi phí mỗi rollout mô
   phỏng dưới (good+sim_only)/good lần chi phí rollout thật (1,538 lần
   ở trường hợp đầu, 3,077 lần ở trường hợp bẩn) — ngưỡng hoà vốn nới
   ra đúng khi dữ liệu bẩn đi, nên "rẻ" và "sạch" phải báo cùng nhau.

## Chạy

```bash
python3 -m unittest discover -s tests   # 20 test
python3 -m benchmarks.bench             # 8 bảng exact
```

## English summary

Exact toy models (all `Fraction`, standard library only) of digital-twin
policy evaluation, inspired by the Raiden abstract (arXiv:2612.36361)
without reproducing its system or numbers. A 120-permutation census
shows r >= 0.8 still picks the wrong best policy 37.5% of the time at
five equally spaced policies, and swapping exactly the top two costs
r = 0.90 at n = 5 and r = 0.9985 at n = 20; a runaway policy makes r
certify the outlier, not the order. Per-task Pearson is blind to affine
distortion: an 180-point census with per-task r = 1 everywhere still
gets the pooled argmax wrong 44.44% of the time, though pooled r catches
every such failure. Pooled r and mean per-task r can flatly contradict
each other under task-difficulty offsets, and out-of-distribution r can
exceed in-distribution r purely through wider true-score spread
(r^2 = V/(V+sigma^2)). Exact binomial inversion rates, a winner's-curse
selection census, and sim-success filtering precision complete the lab.

## Giấy phép

MIT.
