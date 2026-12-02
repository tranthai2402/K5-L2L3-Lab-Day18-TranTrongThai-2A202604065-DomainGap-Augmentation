# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202604065
Link fork GitHub: https://github.com/tranthai2402/K5-L2L3-Lab-Day18-TranTrongThai-2A202604065-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): train trên máy cá nhân, thiết bị CPU (AMD Ryzen 5 6600HS), không dùng GPU

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Rà nhãn hai tập ảnh thật bằng `offline/label_test.html` và `offline/label_train.html`, rồi chạy `python scripts/lab.py labels`. Lệnh in ra: tập test 109 car và 37 person, so với nhãn YOLO26x gán sẵn thì giữ nguyên 140 box, chỉnh 1, thêm 5, xóa 2; tập train 167 car và 15 person, giữ nguyên 176 box, chỉnh 0, thêm 6, xóa 1.

Lỗi gán nhãn rõ nhất là ảnh r025 có ba người đứng sát nhau ở góc trái, mỗi người chỉ khoảng 8×21 pixel. Nhãn gán sẵn gộp cả ba thành một khung người lớn từ x = 39 đến 66, tôi tách thành ba box riêng. Lỗi thứ hai là r030 có một chiếc xe cắt ngang đáy ảnh, nhãn gán sẵn đặt thêm một khung car nhỏ ở giữa 341 đến 351, tôi xóa và giữ lại khung bám sát phần xe nhìn thấy ở đáy ảnh từ x = 3 đến 228. Lỗi thứ ba là ở r021 và r027 có người đang đi xe ở mép phải, nhãn gán sẵn bỏ sót hoàn toàn, tôi bổ sung box person ở r021 quanh x = 380 đến 394 và ở r027 quanh x = 381 đến 403.

Trường hợp khó quyết định là r020: một chiếc xe bán tải bị cột đèn tín hiệu che mất giữa ảnh, phần nhìn thấy là hai mảnh ngang bị ngắt. Nhãn gán sẵn đặt hai khung chồng lên nhau, một khung 306 đến 319 và một khung 313 đến 332. Tôi giữ khung 313 đến 342 và xóa khung kia, vì một vật chỉ nên có một khung và box phải sát phần nhìn thấy, không tách vật thể thành hai khối chồng nhau. Ở tập train, r053 có một chiếc xe bị che bởi đường ngang bị bỏ sót hoàn toàn, r050 thêm một chiếc xe bị che, r058 thêm ba người đứng ở góc phải, và r067 xóa một khung car trùng với khung đã có.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 63.6

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 56.5 | 59.2 | 53.7 | 86.2 |
| synth_only | 36.2 | 47.4 | 25.0 | 99.8 |

Độ đo cho thấy mức chênh lệch rõ ràng: 63.6 điểm AP50. Model `synth_only` đạt AP50 99.8 trên 24 ảnh mô phỏng (person 99.7, car 100.0) nhưng chỉ 36.2 trên 24 ảnh thật (person 25.0, car 47.4). Trên cùng bộ 24 ảnh thật, precision cao 89.4 trong khi recall chỉ 28.8: những gì model tìm thấy thì đúng, nhưng nó bỏ sót phần lớn vật. Ảnh r028 bị bỏ sót nhiều nhất, 15 trong 17 vật không được tìm thấy.

Trong `results/synth_only_misses.jpg`, ảnh r028 cho thấy đúng một vật được vẽ khung vàng (dự đoán) và không có khung đỏ cho vật nào, nghĩa là không vật nào khớp đủ điều kiện. Ở góc phải có một chiếc car lớn vẽ khung đỏ (đã tìm thấy), còn các xe nhỏ và người đứng dọc đường chạy xe ở giữa ảnh đều bị bỏ sót và gom thành một khối dài. Model chỉ đề xuất một khung car lớn ở góc phải và một khung car trung gian, không tách được từng chiếc xe nhỏ. Riêng một person ở r028 có khung người rất nhỏ, model có dự đoán nhưng độ tin cậy chỉ 0.012, thấp hơn ngưỡng 0.25 nên không tính là tìm thấy.

Khác biệt giữa ảnh thật và ảnh mô phỏng là mật độ vật và độ tương phản. Ảnh thật đông vật nhỏ áp sát nhau, trung bình 6.1 vật mỗi ảnh với diện tích vật trung vị 515 px; ảnh mô phỏng ít vật và vật to, trung bình 2.0 vật mỗi ảnh với diện tích trung vị 1720 px. Ảnh thật cũng tối hơn, độ sáng trung bình 97.7 so với 130.8 của ảnh mô phỏng, lại có đường ngưỡi và bóng đổ đè lên nhau. Đây là lý do chênh lệch lớn nhất: model chỉ học được đúng những vật to, rõ, sáng và thưa như ảnh mô phỏng.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Bước 1, thu1. Giả thuyết: thêm ảnh mô phỏng vào 30 ảnh thật sẽ làm AP50 trên ảnh thật tăng, vì ảnh mô phỏng bổ sung mẫu cho lớp car. Thay đổi: 30 ảnh thật + 200 ảnh mô phỏng, không augmentation, cùng 400 bước, imgsz 480, freeze 10, seed 0. Lọc ảnh: `synth.count` 200 lấy ngẫu nhiên theo seed 0, không dùng bộ lọc night, rain, fog nên ảnh gồm cả bản ngày và bản đêm, không loại ảnh nào. Kết quả: AP50 thật 54.3, car 66.3, person 42.3, recall 51.4, precision 77.3, AP50 synth 99.8. Nhận xét: car tăng mạnh so với `real_only` (59.2 lên 66.3) nhưng person giảm (53.7 xuống 42.3). Nhận xét ảnh trong `results/thu1_misses.jpg`: những nhóm người nhỏ đứng sát nhau ở r028, r011 và r020 vẫn bị bỏ sót, vì 200 ảnh mô phỏng có trung bình chỉ 2.0 vật mỗi ảnh, không tạo ra được cảnh xe đông như ảnh thật. Quyết định: giảm số ảnh mô phỏng xuống 100 để kiểm tra xem ít ảnh có rất hơn không, và thử augmentation lật ngang để bù lại tình trạng ghi nhớ.

Bước 2, thu2. Giả thuyết: 100 ảnh mô phỏng sẽ ít gây nhiễu ép (overfitting) hơn 200 ảnh và do đó AP50 trên ảnh thật sẽ khỏe mạnh hơn. Thay đổi: chỉ giảm `synth.count` từ 200 xuống 100, giữ nguyên 30 ảnh thật, không augmentation, cùng 400 bước và seed 0. Lọc ảnh: 100 ảnh lấy ngẫu nhiên theo seed 0, không dùng bộ lọc điều kiện và không loại ảnh. Kết quả: AP50 thật 58.5, car 59.2, person 57.8, recall 52.7, precision 80.2, AP50 synth 98.0. Nhận xét: giữ yên thuộc tính của ảnh thật thì AP50 thật tăng 4.2 điểm so với thu1, nhưng AP50 car lại lùi về ngang `real_only`. Đó là bằng chứng rằng ảnh mô phỏng hướng dẫn model về phía ảnh mô phỏng chứ không giúp nhiều cho lớp person. Quyết định: dùng chính thu2 làm nền để đo riêng tác động của từng phép tăng cường một.

Bước 3, thu2_fliplr. Giả thuyết: lật ngang sẽ làm model bỏ qua hướng của ảnh và giữ được đặc trưng hình dạng, nên AP50 trên ảnh thật sẽ tăng. Thay đổi: giữ nguyên 30 ảnh thật + 100 ảnh mô phỏng, chỉ bật thêm `augment.fliplr` = 1, tất cả phép khác vẫn tắt, cùng 400 bước, imgsz 480, freeze 10, seed 0. Lọc ảnh: y hệu một, 100 ảnh mô phỏng lấy theo seed 0 y hệu của thu2. Kết quả: AP50 thật 62.4, car 63.6, person 61.2, recall 54.8, precision 78.4, AP50 synth 99.8. So với thu2: AP50 thật tăng 3.9 điểm, cả hai lớp đều tăng (car +4.4, person +3.4), recall tăng từ 52.7 lên 54.8 còn precision giảm nhẹ từ 80.2 xuống 78.4. Dấu hiệu này đúng như giả thuyết: model tìm được nhiều hơn một chút và đoán sai thêm một chút, tức là nó bị ghi nhớ ảnh train và bây giờ đã hiểu tổng quát hơn. Nhận xét `results/thu2_fliplr_batch.jpg`: ảnh sau khi lật ngang vẫn giữ nguyên hình dạng vật thể, không có hiện tượng nghịch. Trên ảnh thật, tổng số vật bị bỏ sót giảm từ 69 xuống 66, nhưng ảnh r028 vẫn bị bỏ sót 13 vật. Quyết định: lật ngang là phép tăng cường đơn giản đáng, giữ lại trong cấu hình, và tiếp tục thêm phép tăng cường nâng cao để biến ảnh của mẫu sang ngữ cảnh đông vật như ảnh thật.

Bước 4, thu3. Giả thuyết: ghép ảnh (mosaic) sẽ tạo ra những cảnh xe đông vật như ảnh thật, sửa được chính khiến gap về mật độ vật. Thay đổi: giữ nguyên 30 ảnh thật + 100 ảnh mô phỏng và lật ngang, bật thêm `augment.mosaic` = 1, cùng 400 bước, imgsz 480, freeze 10, seed 0. Lọc ảnh: y hệu một, không dùng bộ lọc điều kiện. Kết quả: AP50 thật 67.2, car 65.8, person 68.6, recall 57.5, precision 86.6, AP50 synth 100.0. Đây là kết quả tốt nhất cho đến nay, vượt `real_only` 10.7 điểm. Nhận xét `results/thu3_batch.jpg`: ảnh ghép bốn ảnh vào nhau, mỗi vật thể vẫn nhìn ra, box vẫn bám sát vật thể, không có vòng khung bị kéo dài. Trên ảnh thật, tổng số vật bị bỏ sót giảm từ 66 xuống 61 và ảnh r028 giảm từ 13 xuống 10 vật. Quyết định: ghép ảnh là phép tăng cường nâng cao tốt nhất, giữ lại trong cấu hình.

Bước 5, thu4. Giả thuyết: loại bỏ 24 ảnh mô phỏng có nhãn sai bằng `synth.exclude` sẽ làm sạch dữ liệu và giúp model tốt hơn. Thay đổi: giữ nguyên cấu hình của thu3 và chỉ thêm `synth.exclude` = "experiments/synth_exclude.txt", cùng 400 bước và seed 0. Lọc ảnh: danh sách 24 id trong `experiments/synth_exclude.txt` do chọn trên `offline/synth.html`, gồm các ảnh có box tràn ra ngoài khung ảnh hoặc phủ cả khung ảnh. Kết quả: AP50 thật 63.2, car 64.3, person 62.2, recall 56.8, precision 76.1, AP50 synth 100.0. AP50 thật giảm 4.0 điểm so với thu3 và nhìn chung AP50 car giảm 1.5, person giảm 6.4. Lý do không phải do loại ảnh xấu: hàm `pick_synth` loại id trước khi cắt `count` = 100, nên loại 24 ảnh kéo 24 ảnh khác vào tập train, tập vẫn là 130 ảnh nhưng thành phần đã đổi, và 5 ảnh bị loại vừa nằm trong tập của thu3. Kết quả này cho thấy kích thước chênh lệch vài điểm trên 24 ảnh thật có thể do cách lấy mẫu quyết định hơn là do chất lượng dữ liệu. Quyết định: giữ thu3 làm cấu hình tốt nhất, không dùng `synth.exclude` trong cấu hình được chọn, và ghi nhớ rằng mỗi lượt chỉ nên đổi một yếu tố.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 56.5 | 59.2 | 53.7 | 55.5 | 73.0 | 86.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 36.2 | 47.4 | 25.0 | 28.8 | 89.4 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 67.2 | 65.8 | 68.6 | 57.5 | 86.6 | 100.0 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 63.2 | 64.3 | 62.2 | 56.8 | 76.1 | 100.0 |
| thu2_fliplr | 30+100+0 | 400 | 480 | 10 | 62.4 | 63.6 | 61.2 | 54.8 | 78.4 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 58.5 | 59.2 | 57.8 | 52.7 | 80.2 | 98.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 54.3 | 66.3 | 42.3 | 51.4 | 77.3 | 99.8 |

Cấu hình được chọn là `thu3`: 30 ảnh thật + 100 ảnh mô phỏng, `augment.fliplr` = 1 và `augment.mosaic` = 1, không dùng augmentation offline, 400 bước, imgsz 480, freeze 10, seed 0. Cấu hình này đạt AP50 trên 24 ảnh thật là 67.2, vượt `real_only` 10.7 điểm và vượt `synth_only` 31.0 điểm. Chênh lệch AP50 so với `real_only` là +10.7 điểm chung, car +6.6 và person +14.9; recall 57.5 và precision 86.6 đều cao hơn 55.5 và 73.0 của `real_only`, nghĩa là model bổ sung được mẫu mà không đánh đổi độ chính xác. Trên 24 ảnh mô phỏng AP50 đạt 100.0.

Giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật là đánh giá này bị nhiễu: cùng một con số 24 ảnh, một chênh lệch vài điểm có thể do cách lấy mẫu hay doán hình ngẫu nhiên của lượt train chứ không phải do chất lượng mô hình thật sự. Lượt `thu4` là ví dụ rõ: chỉ thêm `synth.exclude` loại 24 ảnh, không sửa gì cả chất lượng dữ liệu, nhưng AP50 thật giảm 4.0 điểm chỉ vì tập train đổi thành phần. Hơn nữa, toàn bộ ảnh thật được dùng để chọn cấu hình nên kết quả trên 24 ảnh đó không còn là ước lượng khách quan, mà là ước lượng trên chính tập đã dùng để chọn. Muốn kiểm chứng thì cần một tập ảnh thật khác, hoặc chạy lại cùng cấu hình nhiều seed để ước lượng độ phân tán.
