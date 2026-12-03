# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo**: `yolo26n.pt` (trọng số pretrained COCO, dùng thống nhất cho `baseline` và toàn bộ các vòng `round0`, `round1`, `round2` với cùng cấu hình 50 epoch, `imgsz=640`, `batch=8`, `freeze=23`, `optimizer=AdamW`, `lr0=0.001`, `seed=19`, chạy trên Colab GPU T4 với `ultralytics==8.4.215`).
- **Số ảnh test và số box theo từng lớp**: **30 ảnh** cố định lấy từ 3 đoạn ghi (`R04`: 10 ảnh, `R05`: 10 ảnh, `R06`: 10 ảnh; trong đó có 3 ảnh không có vật đạt ngưỡng chiều cao ≥ 16 px là `d19_068.jpg`, `d19_139.jpg`, `d19_267.jpg`), tổng cộng **110 box**:
  - `car`: **86** box
  - `truck`: **12** box
  - `pedestrian`: **12** box
  - Bản chốt test (`labels/test.xml`, SHA-256 `d8326b30f2e5c7d7ba3f0be5f345d0fa0389871f838d7e2124e51782421c3a81`) được commit trước khi chạy baseline và giữ nguyên trong toàn bộ quá trình so sánh.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: Sử dụng lệnh `python tools/al.py init --seed 42` để chọn 20 ảnh trải đều qua toàn bộ **7 đoạn ghi** trong `data/pool/images/` (`R01`: 3, `R02`: 3, `R03`: 3, `R07`: 3, `R08`: 3, `R09`: 3, `R10`: 2), bảo đảm hai ảnh cùng đoạn ghi cách nhau tối thiểu 3 giây. Tôi giữ nguyên danh sách này vì nó bao phủ cân bằng cả 4 đoạn ghi lớn (60 ảnh/đoạn) lẫn 3 đoạn ghi hiếm (`R02`, `R09`, `R10` chỉ có 6 ảnh/đoạn), hạn chế trùng cảnh liên tiếp và chứa đủ cả 3 lớp (`car`: 35, `truck`: 5, `pedestrian`: 5; tổng 45 box, 4 ảnh trống) cùng nhiều tình huống biên (rơ-moóc khung lưới, xe buýt, công trường, ngược sáng).
- **Quy ước tôi tự thêm khi gán nhãn**:
  - **Xe nhà di động / RV (Class-C motorhome)** dựng trên khung gầm xe tải với thùng hộp vuông cao hơn cabin: gán `truck` tương tự xe tải thùng kín và pickup lắp thùng chuyên dụng (ví dụ `d19_272.jpg`). Nếu phần thân xe bị vật cản che gần hết chỉ lộ mảng nóc phía trên thùng rác thì bỏ (ví dụ `d19_267.jpg`).
  - **Xe tải thùng / đầu kéo nhìn xiên gần trực diện ở khoảng cách xa** khó tách ranh giới đầu kéo–thùng liền khối (`d19_168.jpg`): gán một box `truck` ôm trọn khối xe tải nhìn thấy; ngược lại, khi rơ-moóc tách biệt rõ với xe kéo (`d19_220.jpg`, `d19_019.jpg`) hoặc rơ-moóc khung lưới che hoàn toàn xe kéo phía trước (`d19_007.jpg`, `d19_047.jpg`, `d19_029.jpg`, `d19_119.jpg`, `d19_191.jpg`, `d19_230.jpg`, `d19_113.jpg`, `d19_219.jpg`) thì tuân thủ tuyệt đối quy tắc không gán rơ-moóc.
  - **Xe tải chở ô tô (car carrier)**: chỉ gán phần đầu kéo `truck`, bỏ toàn bộ xe con được chở trên sàn (`d19_172.jpg`).

## 2. Kết quả từng phase

Bảng số liệu sinh trực tiếp từ `results/summary.md` (`python tools/al.py summary`):

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.696 | 0.827 | 0.736 | 0.779 | 0.865 | 0.358 | 0.865 |
| round0 | 20 | 0.747 | 0.891 | 0.745 | 0.812 | 0.904 | 0.523 | 0.815 |
| round1 | 35 | 0.801 | 0.865 | 0.818 | 0.841 | 0.913 | 0.611 | 0.878 |
| round2 | 50 | 0.826 | 0.860 | 0.836 | 0.848 | 0.920 | 0.705 | 0.854 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 38 / 24 / 2 / 10 / 7 | `d19_188.jpg` (`u = 0.8970`): xe bán tải trắng đứng cạnh xe con dưới ánh nắng chiều ngược sáng khiến model phân vân biên lớp `car`/`truck`. `d19_238.jpg` (`u = 0.8605`): SUV bị cột đèn giao thông chia đôi và người đi bộ đi ngang sát cột. `d19_029.jpg` (`u = 0.8394`): xe bán tải lớn ở mép trái kết hợp rơ-moóc khung lưới ở giữa và xe tải phía xa. `d19_177.jpg` (`u = 0.7660`): người đi bộ trong bóng râm đậm bị pre-label bỏ sót hoàn toàn. |
| round2 | 15 / 15 | 23 / 13 / 2 / 10 / 8 | `d19_093.jpg` (`u = 0.9466`): có xe buýt lớn mà pre-label nhận nhầm thành `truck` cùng nhiều xe đi ngược sáng. `d19_210.jpg` (`u = 0.7517`): nắng chói gắt trên kính lái và xe cắt mép trái dưới biển báo khiến pre-label sinh hai box trùng lớp `car` và `truck`. `d19_019.jpg` (`u = 0.6061`): xe van thân kín kéo rơ-moóc bị minivan che một phần nên pre-label gán nhầm `car`. `d19_219.jpg` (`u = 0.6140`): rơ-moóc khung lưới giữa đường và xe bán tải bạc đỗ lề phải. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO**:
  - Tổng thể trên cùng bộ test 30 ảnh (110 box), `mAP50` tăng đều qua cả ba lượt huấn luyện: `baseline 0.696 → round0 0.747 (+0.051) → round1 0.801 (+0.105) → round2 0.826 (+0.130)`. Chỉ số `F1` tăng từ `0.779` lên `0.848 (+0.069)`, trong đó `Recall` tăng mạnh từ `0.736` lên `0.836 (+0.100)` và `Precision` tăng từ `0.827` lên `0.860 (+0.033)`.
  - Chi tiết theo lớp từ `baseline` đến `round2`:
    - `car` (86 GT): `AP50` tăng `0.865 → 0.920 (+0.055)`, `TP` tăng `69 → 76`, `FN` giảm `17 → 10`, `Precision` giữ cao `0.920 → 0.927`, `Recall` tăng `0.802 → 0.884`.
    - `truck` (12 GT): `AP50` tăng vọt `0.358 → 0.705 (+0.347)`, `TP` tăng `6 → 10`, `FN` giảm `6 → 2`, `Precision` tăng `0.400 → 0.556`, `Recall` tăng `0.500 → 0.833`.
    - `pedestrian` (12 GT): `AP50` dao động nhẹ quanh baseline (`0.865 → 0.815 → 0.878 → 0.854`, chênh `-0.011` ở vòng 2); `TP` giữ `6/12` (`Recall = 0.500`) nhưng `FP` giảm `2 → 1` giúp `Precision` tăng từ `0.750` lên `0.857`.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất**: `truck` (`+0.347 AP50`, từ `0.358` lên `0.705`). Ở baseline COCO, định nghĩa lớp lệch trực tiếp với guideline: COCO liên tục dự đoán xe bán tải thường (`d19_037.jpg`, `d19_084.jpg`, `d19_184.jpg`, `d19_220.jpg`) và SUV lớn (`d19_049.jpg`, `d19_280.jpg`) là `truck`, gây 9 FP `truck` (`Precision = 0.400`) đồng thời tạo FN cho `car`. Khi được huấn luyện trên 50 ảnh đúng quy ước (tổng 17 box `truck` và nhiều mẫu pickup gán `car`), model học lại ranh giới `car`/`truck` đúng chuẩn hơn hẳn.
  - **Kém nhất**:
    - Xét theo **AP50 tuyệt đối**, `truck` vẫn thấp nhất (`0.705`, `Precision = 0.556`, còn `8 FP`) vì lớp này có hình dạng rất đa dạng (van kín, box truck, đầu kéo, RV) nhưng mới có 17 box train, và model vẫn dễ nhầm xe buýt hoặc rơ-moóc thành `truck`.
    - Xét theo **mức tăng so với baseline**, `pedestrian` ít tiến triển nhất (`0.865 → 0.854`, `Recall = 0.500` với `6 FN`). Nguyên nhân là trọng số COCO gốc đã nhận diện `person` rất mạnh trên dữ liệu lớn, còn 50 ảnh train của lab chỉ chứa tổng cộng **15 box `pedestrian`** (5 box/vòng) — quá ít để cải thiện khả năng bắt người nhỏ (16–27 px), đứng trong bóng râm hoặc che khuất chồng nhau.
- **Lỗi theo ID ảnh** (đối chiếu `results/round2/test_predictions.csv`, `results/round2/preview.jpg` và `labels/test.xml` ở ngưỡng `conf >= 0.25`):
  - **Ví dụ bỏ sót (`FN`)**:
    1. `d19_024.jpg` — bỏ sót `pedestrian` đi bộ sát cột đèn bên mép trái `(6, 154, 15, 176)` (cao 21.8 px) và bỏ sót `truck` là xe van giao hàng trắng thứ hai `(81, 145, 114, 165)` đứng ngay sau xe con màu đen. *Giả thuyết*: Người đi bộ mảnh, tương phản thấp với nền tối và xe van bị che khuất quá nửa thân dưới; kích thước gốc 480×300 khiến đặc trưng bị mờ và tập train ít mẫu người nhỏ ở rìa ảnh.
    2. `d19_145.jpg` — bỏ sót `car` màu trắng đi ngược chiều `(163, 154, 185, 170)` (cao đúng ngưỡng 16 px); ngoài ra `d19_253.jpg` bỏ sót 1 trong 2 `pedestrian` đứng sát nhau trên vạch qua đường `(259, 146, 266, 174)` do hai bóng người chồng khít nên đầu phát hiện chỉ giữ một dự đoán.
  - **Ví dụ nhận nhầm (`FP`)**:
    1. `d19_253.jpg` — nhận nhầm người đang đạp xe đạp ở mép phải `(440, 124, 465, 181)` là `pedestrian` với `conf = 0.7062` (đây là trường hợp phải bỏ theo guideline). *Giả thuyết*: Cấu hình `freeze=23` giữ nguyên backbone COCO (vốn gán mọi người đạp xe là `person`) trong khi tập 50 ảnh train không có đủ ví dụ âm người đạp xe để đầu phát hiện học ức chế.
    2. `d19_184.jpg` và `d19_084.jpg` — nhận nhầm xe buýt trắng là `truck` (`d19_184.jpg` mép trái `(0, 131, 25, 173)`, `conf = 0.6639`; `d19_084.jpg` hai xe buýt với `conf = 0.4435` và `0.3638`). *Giả thuyết*: Sau khi loại bỏ lớp `bus` của COCO chỉ còn 3 lớp, thân xe buýt lớn hình hộp gần nhất với `truck`, trong khi tập train 50 ảnh chỉ gặp đúng 2 ảnh có xe buýt làm mẫu âm (`d19_156.jpg` ở vòng 0 và `d19_093.jpg` ở vòng 2) nên chưa đủ để khử hoàn toàn lỗi này.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - Vòng 0 chọn trải đều theo `seed 42` có mật độ vật thể thấp (**2.25 box/ảnh**, 4/20 ảnh trống), chủ yếu là khung cảnh thoáng, dễ tách vật.
  - Hai vòng active learning tập trung rõ rệt vào các đoạn ghi đông đúc và có nhiều tình huống khó (`R07`, `R08`, `R03`, `R01`, `R09`): mật độ nhảy lên **4.93 box/ảnh** ở vòng 1 (0 ảnh trống, 74 box) và **3.20 box/ảnh** ở vòng 2 (48 box). Model chủ động truy vấn đúng các mẫu nằm sát ranh giới quyết định: xe bán tải vs xe tải thùng, van kín vs van chở khách, xe buýt, rơ-moóc khung lưới, nắng chói, người trong bóng râm và xe bị che khuất. Điều này giải thích vì sao chỉ thêm 15 ảnh/vòng vẫn kéo `mAP50` tăng mạnh (`+0.054` ở vòng 1 và `+0.025` ở vòng 2) và nâng số box `truck` và `pedestrian` tăng gấp hơn 3 lần so với vòng 0.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**
  - Số lượng mẫu đánh giá nhỏ, đặc biệt ở hai lớp thiểu số (`truck`: 12 box, `pedestrian`: 12 box). Chỉ một hoặc hai thay đổi TP/FP/FN cũng làm `AP50` của lớp dao động 5–8 điểm phần trăm, khiến xu hướng của lớp nhỏ khó phân biệt giữa cải thiện thực chất và nhiễu lấy mẫu (ví dụ `pedestrian AP50` dao động `0.815 → 0.878 → 0.854` khi TP chỉ biến thiên giữa 5, 7 và 6).
  - Ba đoạn ghi `R04`, `R05`, `R06` đều quay ban ngày trong điều kiện thời tiết khô ráo và các khung hình cùng đoạn có tương quan về ánh sáng, góc camera cũng như bối cảnh (ví dụ `d19_253.jpg` và `d19_266.jpg` chiếm tới 8/12 tổng số `pedestrian` của cả bộ test). Vì vậy điểm test không đại diện cho khả năng tổng quát hóa ban đêm, trời mưa hay mật độ giao thông đô thị khác.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - Tôi dừng sau **round2** (50 ảnh train) vì đã hoàn thành trọn vẹn hai vòng active learning theo tiêu chuẩn bài lab, mô hình đã vượt xa baseline (`mAP50 0.826` so với `0.696`) và mức tăng bắt đầu chậm lại (`+0.051 → +0.054 → +0.025`). Danh sách và pre-label do vòng 2 sinh ra (`selections/round3.txt`, `prelabels/round3.xml`) vẫn được giữ nguyên trong repo.
  - Nếu có thêm **hai giờ**, tôi sẽ thực hiện 3 việc:
    1. Gán nhãn và chạy tiếp **vòng 3** (15 ảnh trong `selections/round3.txt`), đồng thời ưu tiên bổ sung **mẫu âm khó (hard negatives)** chứa xe buýt, rơ-moóc và người đạp xe đạp cùng thêm ảnh chứa `pedestrian` nhỏ/đứng sát nhau để xử lý trực tiếp hai nhóm lỗi FP/FN còn tồn tại.
    2. Tách một tập validation riêng theo đoạn ghi từ phần pool chưa dùng để chọn siêu tham số khách quan mà không chạm vào bộ test cố định.
    3. Chạy thử nghiệm đối chứng (lưu tách biệt ngoài bảng so sánh chuẩn) với `yolo26s.pt` hoặc giảm `freeze` xuống mở khóa thêm tầng neck khi dữ liệu đạt 65–80 ảnh, nhằm cải thiện khả năng trích đặc trưng cho vật thể nhỏ 16–25 px và phân biệt tốt hơn giữa `truck` và xe buýt/van.
