"""Part-2 label-transliteration generator.

Goal: teach the model to turn ANY printed Vietnamese label into its snake_case ASCII key letter by letter
(``Thực lĩnh`` -> ``thuc_linh``) by showing ~1,200+ distinct, realistic labels spread over 36 document topics.

Reuses the repo's renderer (``HtmlRenderer`` diverse layouts), degradation (``DocumentAugmentor``), raw-row
format (``_make_record_for_spec``), ``ViFaker`` values and the official key helper ``normalize_key``.
Keys are NEVER typed by hand: every key is ``normalize_key(printed label)`` via ``build_part2_gt``.

The label bank below is written from general knowledge of Vietnamese forms, grouped by topic. It is not derived
from any validation file.

Usage:
    python -m src.datagen.generate_p2_labels --out-dir data/p2_labels \
        --check-no-leak-against data/train_v1/val_indomain_raw.jsonl \
        data/train_v1/val_unseen_raw.jsonl data/patch_v3/val_stress_raw.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from src.eval.scorer import normalize_key

from .augment import DocumentAugmentor
from .build_sft_data import _assert_no_val_leakage
from .domains import DocumentSpec, FieldItem, TableSpec, build_part2_gt
from .generate_surgical_patch import _assert_pure_ascii_keys, _gen_val_for_kind
from .generate_v3_patch import _make_record_for_spec
from . import templates
from .templates import ALL_THEMES, HtmlRenderer
from .vi_faker import ViFaker

SOURCE = "synthetic_p2_labels"
DOMAIN = "v3_open_vocab_doc"  # accepted by _make_record_for_spec; overwritten per row with p2_labels_<topic>

# ---------------------------------------------------------------------------------------------------------------------
# Label bank: topic -> titles (printed, uppercase), fields (flat labels), cols (table column labels), tables (table titles)
# Items are separated by ';'.
# ---------------------------------------------------------------------------------------------------------------------
BANK: dict[str, dict[str, Any]] = {
    "hop_dong_lao_dong": {
        "titles": ["HỢP ĐỒNG LAO ĐỘNG", "PHỤ LỤC HỢP ĐỒNG LAO ĐỘNG", "QUYẾT ĐỊNH TIẾP NHẬN NHÂN SỰ"],
        "fields": "Họ và tên người lao động;Chức danh chuyên môn;Địa điểm làm việc;Loại hợp đồng;Thời hạn hợp đồng;Mức lương chính;Phụ cấp trách nhiệm;Phụ cấp xăng xe;Hình thức trả lương;Thời giờ làm việc;Chế độ nghỉ ngơi;Số sổ bảo hiểm xã hội;Thời gian thử việc;Lương thử việc;Người đại diện theo pháp luật;Quốc tịch;Nơi đăng ký hộ khẩu thường trú;Trình độ văn hóa;Ngày bắt đầu làm việc;Ngày ký kết;Người ký hợp đồng;Bộ phận trực thuộc;Người quản lý trực tiếp;Số quyết định;Cấp bậc;Hệ số lương;Ngày hết hạn;Trợ cấp thôi việc;Nghề nghiệp;Công việc phải làm;Trang bị bảo hộ lao động;Chế độ nâng lương;Tiền thưởng cuối năm;Số hợp đồng gốc;Nơi cấp căn cước;Ngày cấp căn cước;Giấy phép lao động;Người làm chứng;Thời hạn báo trước;Điều khoản bảo mật",
        "cols": "Hạng mục phụ cấp;Mức hưởng;Điều kiện áp dụng;Thời gian áp dụng;Hệ số;Ghi chú thêm;Tần suất chi trả;Căn cứ tính",
        "tables": "Bảng phụ cấp và thưởng;Các khoản phúc lợi",
    },
    "phieu_luong": {
        "titles": ["PHIẾU LƯƠNG", "BẢNG THANH TOÁN TIỀN LƯƠNG", "PHIẾU CHI LƯƠNG THÁNG"],
        "fields": "Thực lĩnh;Lương cơ bản;Lương theo ngày công;Ngày công thực tế;Ngày công chuẩn;Số giờ làm thêm;Tiền làm thêm giờ;Phụ cấp ăn trưa;Phụ cấp điện thoại;Phụ cấp chuyên cần;Thưởng hiệu suất;Thưởng doanh số;Các khoản khấu trừ;Bảo hiểm xã hội;Bảo hiểm y tế;Bảo hiểm thất nghiệp;Thuế thu nhập cá nhân;Thu nhập chịu thuế;Giảm trừ gia cảnh;Số người phụ thuộc;Tạm ứng kỳ trước;Truy lĩnh;Truy thu;Tổng thu nhập;Kỳ lương;Mã nhân viên;Phòng ban;Chức vụ;Số tài khoản nhận lương;Ngân hàng thụ hưởng;Ngày chi trả;Người lập phiếu;Kế toán trưởng;Người nhận tiền;Lương đóng bảo hiểm;Khoản trừ vi phạm;Phép năm còn lại;Số ngày nghỉ không lương;Lương tháng mười ba;Công đoàn phí",
        "cols": "Khoản mục;Số tiền;Diễn giải;Mã khoản;Tỷ lệ;Số công;Đơn giá công;Cộng dồn",
        "tables": "Chi tiết các khoản thu nhập;Chi tiết các khoản khấu trừ",
    },
    "kham_benh": {
        "titles": ["PHIẾU KHÁM BỆNH", "GIẤY RA VIỆN", "SỔ KHÁM SỨC KHỎE ĐỊNH KỲ"],
        "fields": "Họ tên bệnh nhân;Năm sinh;Giới tính;Dân tộc;Nghề nghiệp;Số thẻ bảo hiểm y tế;Nơi đăng ký khám chữa bệnh;Mã số bệnh án;Khoa điều trị;Buồng bệnh;Số giường;Lý do vào viện;Quá trình bệnh lý;Tiền sử bệnh;Dị ứng thuốc;Chẩn đoán sơ bộ;Chẩn đoán ra viện;Mã ICD;Phương pháp điều trị;Lời dặn của bác sĩ;Ngày vào viện;Ngày ra viện;Số ngày điều trị;Tình trạng ra viện;Bác sĩ điều trị;Trưởng khoa;Giám đốc bệnh viện;Huyết áp;Nhịp tim;Nhiệt độ;Cân nặng;Chiều cao;Chỉ số khối cơ thể;Nhóm máu;Thị lực;Hẹn tái khám;Người nhà liên hệ;Số điện thoại người nhà;Tổng viện phí;Bảo hiểm chi trả",
        "cols": "Tên dịch vụ;Nơi thực hiện;Kết quả;Ngày thực hiện;Bác sĩ chỉ định;Đơn vị tính;Thành tiền;Đối tượng",
        "tables": "Danh sách dịch vụ kỹ thuật;Chi phí khám chữa bệnh",
    },
    "don_thuoc": {
        "titles": ["ĐƠN THUỐC", "TOA THUỐC NGOẠI TRÚ", "PHIẾU CẤP PHÁT THUỐC"],
        "fields": "Họ tên người bệnh;Tuổi;Cân nặng trẻ em;Địa chỉ người bệnh;Mã đơn thuốc;Chẩn đoán bệnh;Triệu chứng chính;Bác sĩ kê đơn;Cơ sở khám bệnh;Số chứng chỉ hành nghề;Thuốc dị ứng cần tránh;Lời khuyên;Số ngày dùng thuốc;Hẹn khám lại;Ngày kê đơn;Mã người bệnh;Phòng khám;Số điện thoại phòng khám;Người bán thuốc;Nhà thuốc;Số giấy phép nhà thuốc;Thuốc nhận;Thuốc điều trị kèm theo;Cách bảo quản;Hạn dùng của đơn;Lưu ý khi dùng;Thuốc uống buổi sáng;Thuốc uống buổi tối;Thuốc dùng ngoài da;Chế độ ăn kiêng;Người giám hộ;Tên thuốc chính;Hàm lượng;Liều dùng một lần;Số lần dùng trong ngày;Đường dùng;Thời điểm uống;Tổng số lượng;Giá tiền thuốc;Ký xác nhận",
        "cols": "Tên thuốc;Hàm lượng;Liều dùng;Cách dùng;Số lượng;Đơn vị;Số lô;Hạn sử dụng",
        "tables": "Danh mục thuốc được kê;Thuốc đã cấp phát",
    },
    "hoc_ba": {
        "titles": ["HỌC BẠ THCS", "BẢNG ĐIỂM CÁ NHÂN", "GIẤY BÁO KẾT QUẢ HỌC TẬP"],
        "fields": "Họ và tên học sinh;Lớp chủ nhiệm;Giáo viên chủ nhiệm;Năm học;Học kỳ;Điểm trung bình;Điểm rèn luyện;Xếp loại học lực;Xếp loại hạnh kiểm;Số buổi nghỉ có phép;Số buổi nghỉ không phép;Danh hiệu thi đua;Nhận xét của giáo viên;Ý kiến phụ huynh;Chữ ký phụ huynh;Hiệu trưởng;Nơi sinh;Họ tên cha;Họ tên mẹ;Nghề nghiệp của cha;Số điện thoại phụ huynh;Mã học sinh;Mã định danh;Khối lớp;Trường tiểu học trước đây;Điểm thi tuyển sinh;Nguyện vọng đăng ký;Kết quả xét tuyển;Học bổng khuyến khích;Khen thưởng;Kỷ luật;Môn tự chọn;Câu lạc bộ tham gia;Chứng chỉ ngoại ngữ;Tổng số tiết;Tiết vắng mặt;Ngày bắt đầu học kỳ;Ngày kết thúc học kỳ;Điểm cộng ưu tiên;Điểm thi cuối kỳ",
        "cols": "Môn học;Điểm miệng;Điểm một tiết;Điểm giữa kỳ;Điểm cuối kỳ;Điểm tổng kết;Giáo viên bộ môn;Nhận xét môn",
        "tables": "Kết quả học tập các môn;Bảng điểm chi tiết",
    },
    "ho_tich": {
        "titles": ["GIẤY CHỨNG NHẬN KẾT HÔN", "TRÍCH LỤC KHAI SINH", "GIẤY XÁC NHẬN TÌNH TRẠNG HÔN NHÂN"],
        "fields": "Họ và tên chồng;Họ và tên vợ;Ngày tháng năm sinh;Nơi cư trú hiện tại;Quê quán;Tôn giáo;Dân tộc của cha;Dân tộc của mẹ;Giấy tờ tùy thân;Số định danh cá nhân;Nơi đăng ký kết hôn;Ngày đăng ký kết hôn;Quyển số;Trang số;Số đăng ký;Cán bộ hộ tịch;Chủ tịch ủy ban nhân dân;Người đi đăng ký;Quan hệ với người được khai sinh;Nơi sinh của trẻ;Giờ sinh;Giới tính của trẻ;Họ tên người khai;Nơi làm chứng sinh;Số giấy chứng sinh;Tình trạng hôn nhân;Mục đích sử dụng;Nơi nhận;Lệ phí hộ tịch;Biên lai thu lệ phí;Cơ quan cấp bản sao;Thời hạn giá trị;Ngày cấp lại;Người yêu cầu cấp;Nơi thường trú trước đây;Số điện thoại liên hệ;Ghi chú hộ tịch;Người ký cấp;Ngày đăng ký lại;Họ tên người giám hộ",
        "cols": "Họ và tên;Năm sinh;Quan hệ với chủ hộ;Nghề nghiệp;Nơi làm việc;Số giấy tờ;Ngày chuyển đến;Ghi chú nhân khẩu",
        "tables": "Danh sách thành viên hộ gia đình;Nhân khẩu đăng ký",
    },
    "thue_nha": {
        "titles": ["HỢP ĐỒNG THUÊ NHÀ", "BIÊN BẢN GIAO NHẬN NHÀ Ở", "GIẤY ĐẶT CỌC THUÊ PHÒNG TRỌ"],
        "fields": "Bên cho thuê;Bên thuê;Địa chỉ căn nhà cho thuê;Diện tích sử dụng;Giá thuê hàng tháng;Tiền đặt cọc;Thời hạn thuê;Ngày bàn giao nhà;Ngày thanh toán tiền thuê;Phương thức thanh toán;Tiền điện;Tiền nước;Phí quản lý chung cư;Phí giữ xe;Số người ở;Mục đích thuê;Số chỉ số điện đầu kỳ;Số chỉ số nước đầu kỳ;Nội quy chung;Điều khoản gia hạn;Điều khoản chấm dứt;Mức phạt vi phạm;Tình trạng nội thất;Số chìa khóa bàn giao;Người đại diện bên A;Người đại diện bên B;Giấy chứng nhận sở hữu nhà;Số sổ hồng;Tiền thuê trả trước;Tiền cọc hoàn trả;Hình thức bảo trì;Người chứng kiến;Địa điểm lập hợp đồng;Số bản hợp đồng;Tầng lầu;Số phòng;Tiện ích đi kèm;Loại thang máy;Hướng nhà;Thời gian báo trước khi trả nhà",
        "cols": "Tên tài sản;Số lượng;Tình trạng;Giá trị ước tính;Vị trí lắp đặt;Thương hiệu;Năm sử dụng;Hư hỏng",
        "tables": "Danh sách tài sản bàn giao;Biên bản kiểm kê nội thất",
    },
    "xay_dung": {
        "titles": ["BIÊN BẢN NGHIỆM THU CÔNG TRÌNH", "NHẬT KÝ THI CÔNG", "PHIẾU KIỂM TRA CHẤT LƯỢNG XÂY DỰNG"],
        "fields": "Tên công trình;Hạng mục thi công;Chủ đầu tư;Nhà thầu thi công;Đơn vị tư vấn giám sát;Đơn vị thiết kế;Địa điểm xây dựng;Cấp công trình;Giấy phép xây dựng;Ngày khởi công;Ngày hoàn thành;Thời gian nghiệm thu;Khối lượng hoàn thành;Chất lượng công việc;Kết luận nghiệm thu;Kiến nghị xử lý;Biện pháp khắc phục;Chỉ huy trưởng công trường;Kỹ sư giám sát;Cán bộ an toàn lao động;Điều kiện thời tiết;Số công nhân;Máy móc thiết bị;Vật liệu nhập về;Mác bê tông;Cường độ nén;Độ sụt;Tiến độ thực hiện;Giá trị hợp đồng;Giá trị quyết toán;Bảo hành công trình;Tuyến đường thi công;Cốt nền;Chiều sâu móng;Số tầng;Tổng diện tích sàn;Biện pháp an toàn;Sự cố phát sinh;Thay đổi thiết kế;Phụ lục đính kèm",
        "cols": "Công việc thực hiện;Đơn vị đo;Khối lượng thiết kế;Khối lượng thực tế;Tỷ lệ hoàn thành;Đánh giá chất lượng;Tổ đội phụ trách;Vật tư sử dụng",
        "tables": "Bảng khối lượng công việc;Danh mục vật tư nghiệm thu",
    },
    "tien_dien_nuoc": {
        "titles": ["HÓA ĐƠN TIỀN ĐIỆN", "THÔNG BÁO CƯỚC NƯỚC SINH HOẠT", "GIẤY BÁO TIỀN ĐIỆN THOẠI"],
        "fields": "Mã khách hàng;Kỳ hóa đơn;Chỉ số cũ;Chỉ số mới;Điện năng tiêu thụ;Hệ số nhân;Tiền điện chưa thuế;Thuế giá trị gia tăng;Tổng tiền thanh toán;Hạn thanh toán;Điểm giao dịch;Địa chỉ sử dụng điện;Mục đích sử dụng điện;Mã trạm biến áp;Số công tơ;Loại công tơ;Lượng nước tiêu thụ;Phí bảo vệ môi trường;Phí thoát nước;Cước thuê bao;Cước gọi nội mạng;Cước dữ liệu di động;Khuyến mại trừ vào cước;Nợ kỳ trước;Số tiền đã thanh toán;Tiền phạt chậm trả;Số hộ sử dụng chung;Định mức sinh hoạt;Bậc thang giá;Ngày ghi chỉ số;Nhân viên ghi chỉ số;Kênh thanh toán;Mã thanh toán điện tử;Số điện thoại hỗ trợ;Tên chủ hộ;Số hợp đồng cung cấp;Điện áp cấp;Công suất đăng ký;Thời gian cắt điện;Sản lượng bình quân",
        "cols": "Bậc;Sản lượng;Đơn giá bậc;Thành tiền bậc;Từ ngày;Đến ngày;Loại cước;Số phút",
        "tables": "Chi tiết theo bậc thang;Bảng kê cước dịch vụ",
    },
    "van_chuyen": {
        "titles": ["VẬN ĐƠN", "PHIẾU GỬI HÀNG", "BIÊN BẢN GIAO NHẬN HÀNG HÓA"],
        "fields": "Mã vận đơn;Người gửi;Số điện thoại người gửi;Địa chỉ gửi hàng;Người nhận hàng;Địa chỉ giao hàng;Tên hàng hóa;Trọng lượng quy đổi;Kích thước kiện;Số kiện;Giá trị khai báo;Tiền thu hộ;Cước vận chuyển;Phụ phí xăng dầu;Phí bảo hiểm hàng hóa;Dịch vụ giao hàng;Thời gian lấy hàng;Thời gian giao dự kiến;Bưu cục phát;Bưu cục nhận;Tuyến vận chuyển;Biển số xe tải;Tài xế;Số điện thoại tài xế;Giấy phép lái xe;Điểm trung chuyển;Lộ trình;Ghi chú giao hàng;Điều kiện bảo quản;Hàng dễ vỡ;Yêu cầu giao tận tay;Chữ ký người nhận;Người giao hàng;Trạng thái đơn hàng;Lý do giao không thành;Số lần giao lại;Ngày xuất bến;Ngày đến nơi;Tổng cước thanh toán;Người thanh toán cước",
        "cols": "Tên mặt hàng;Quy cách đóng gói;Số kiện;Khối lượng;Thể tích;Giá trị;Mã vạch;Tình trạng hàng",
        "tables": "Danh sách hàng vận chuyển;Chi tiết kiện hàng",
    },
    "kho_hang": {
        "titles": ["PHIẾU NHẬP KHO", "PHIẾU XUẤT KHO", "BIÊN BẢN KIỂM KÊ HÀNG TỒN KHO"],
        "fields": "Số phiếu nhập;Kho nhập;Kho xuất;Người giao hàng;Người nhận hàng;Thủ kho;Kế toán kho;Lý do xuất kho;Lý do nhập kho;Theo hóa đơn số;Theo hợp đồng số;Nhà cung cấp;Đơn vị nhận;Vị trí kệ;Khu vực lưu trữ;Số lô hàng;Ngày sản xuất;Hạn sử dụng;Tồn đầu kỳ;Nhập trong kỳ;Xuất trong kỳ;Tồn cuối kỳ;Số lượng kiểm kê;Số lượng chênh lệch;Nguyên nhân chênh lệch;Hướng xử lý;Tổng giá trị nhập;Tổng giá trị xuất;Hàng hóa hư hỏng;Hàng hết hạn;Thời gian kiểm kê;Tổ kiểm kê;Trưởng ban kiểm kê;Điều kiện nhiệt độ kho;Số phương tiện vận chuyển;Chứng từ gốc kèm theo;Số lệnh điều động;Người duyệt xuất;Người lập biểu;Phương thức bảo quản",
        "cols": "Mã vật tư;Tên vật tư;Quy cách;Số lượng yêu cầu;Số lượng thực nhập;Số lượng thực xuất;Đơn giá nhập;Giá trị tồn",
        "tables": "Danh mục vật tư hàng hóa;Bảng kê tồn kho",
    },
    "bao_hanh": {
        "titles": ["PHIẾU BẢO HÀNH", "GIẤY TIẾP NHẬN SỬA CHỮA", "THẺ BẢO HÀNH ĐIỆN TỬ"],
        "fields": "Tên sản phẩm;Model máy;Số sê-ri;Mã IMEI;Ngày mua hàng;Thời hạn bảo hành;Ngày hết hạn bảo hành;Cửa hàng bán;Nhân viên bán hàng;Tên khách hàng;Số điện thoại khách;Địa chỉ nhận máy;Tình trạng hư hỏng;Mô tả lỗi;Tình trạng ngoại quan;Phụ kiện đi kèm;Dự kiến hoàn thành;Ngày trả máy;Kỹ thuật viên;Phương án sửa chữa;Linh kiện thay thế;Chi phí sửa chữa;Chi phí vận chuyển;Chính sách đổi trả;Điều kiện bảo hành;Trường hợp không bảo hành;Mã phiếu tiếp nhận;Trung tâm bảo hành;Giờ làm việc;Số tổng đài;Khuyến mại tặng kèm;Gói bảo hành mở rộng;Màu sắc thiết bị;Dung lượng bộ nhớ;Mật khẩu màn hình;Sao lưu dữ liệu;Hình thức nhận máy;Cam kết của khách hàng;Người tiếp nhận;Người kiểm tra",
        "cols": "Linh kiện;Mã linh kiện;Số lượng thay;Bảo hành linh kiện;Đơn giá linh kiện;Công thợ;Tình trạng cũ;Tình trạng mới",
        "tables": "Linh kiện thay thế;Chi tiết công việc sửa chữa",
    },
    "phuong_tien": {
        "titles": ["GIẤY ĐĂNG KÝ XE MÔ TÔ", "GIẤY PHÉP LÁI XE", "GIẤY CHỨNG NHẬN KIỂM ĐỊNH AN TOÀN KỸ THUẬT"],
        "fields": "Biển số đăng ký;Nhãn hiệu xe;Số loại;Loại phương tiện;Màu sơn;Số khung;Số máy;Dung tích xi lanh;Năm sản xuất;Nước sản xuất;Số chỗ ngồi;Tải trọng cho phép;Chủ phương tiện;Nơi đăng ký;Ngày đăng ký lần đầu;Hạng giấy phép lái xe;Giá trị đến;Số giấy phép;Nơi cư trú;Chu kỳ kiểm định;Hiệu lực kiểm định đến;Trạm kiểm định;Đăng kiểm viên;Số tem kiểm định;Số lần kiểm định;Khí thải;Kích thước bao ngoài;Công thức bánh xe;Loại nhiên liệu;Số seri phiếu;Biển số cũ;Số hồ sơ đăng ký;Lệ phí trước bạ;Cơ quan cấp đăng ký;Thời hạn bảo hiểm bắt buộc;Công ty bảo hiểm xe;Phí bảo hiểm xe;Mức khấu hao;Lái xe chính;Tình trạng đăng ký",
        "cols": "Hạng mục kiểm tra;Kết quả đo;Giới hạn cho phép;Đánh giá;Ghi chú kiểm định;Thiết bị đo;Mã hạng mục;Mức độ hư hỏng",
        "tables": "Kết quả kiểm tra hệ thống phanh;Hạng mục kiểm định",
    },
    "ngan_hang": {
        "titles": ["ỦY NHIỆM CHI", "SAO KÊ TÀI KHOẢN", "GIẤY ĐỀ NGHỊ VAY VỐN"],
        "fields": "Tên chủ tài khoản;Số tài khoản ngân hàng thụ hưởng;Chi nhánh mở tài khoản;Loại tiền;Số dư đầu kỳ;Số dư cuối kỳ;Số dư khả dụng;Tổng phát sinh nợ;Tổng phát sinh có;Lãi suất cho vay;Lãi suất tiền gửi;Kỳ hạn vay;Số tiền vay;Mục đích vay vốn;Hình thức bảo đảm;Tài sản thế chấp;Giá trị tài sản bảo đảm;Dư nợ gốc;Dư nợ lãi;Nợ quá hạn;Ngày giải ngân;Ngày đáo hạn;Ngày trả nợ;Phương thức trả nợ;Phí trả nợ trước hạn;Phí thường niên;Hạn mức thẻ tín dụng;Số thẻ;Ngày phát hành thẻ;Người thụ hưởng;Nội dung chuyển khoản;Phí chuyển khoản;Mã giao dịch;Số tham chiếu;Giao dịch viên;Kiểm soát viên;Giám đốc chi nhánh;Mã chi nhánh;Mã swift;Thu nhập hàng tháng",
        "cols": "Ngày giao dịch;Diễn giải giao dịch;Ghi nợ;Ghi có;Số dư sau giao dịch;Mã tham chiếu;Kênh giao dịch;Loại giao dịch",
        "tables": "Chi tiết giao dịch phát sinh;Lịch trả nợ",
    },
    "bao_hiem": {
        "titles": ["GIẤY CHỨNG NHẬN BẢO HIỂM", "HỒ SƠ YÊU CẦU BỒI THƯỜNG", "THẺ BẢO HIỂM Y TẾ"],
        "fields": "Số hợp đồng bảo hiểm;Bên mua bảo hiểm;Người được bảo hiểm;Quyền lợi bảo hiểm;Số tiền bảo hiểm;Phí bảo hiểm đóng định kỳ;Kỳ đóng phí;Thời hạn đóng phí;Ngày hiệu lực;Ngày hết hiệu lực;Phạm vi bảo hiểm;Điều khoản loại trừ;Mức miễn thường;Người thụ hưởng;Tỷ lệ thụ hưởng;Ngày xảy ra sự cố;Địa điểm xảy ra sự cố;Nguyên nhân tổn thất;Mức độ thiệt hại;Số tiền yêu cầu bồi thường;Số tiền được bồi thường;Giám định viên;Biên bản giám định;Tài liệu kèm theo;Đại lý bảo hiểm;Mã đại lý;Số thẻ bảo hiểm y tế;Mức hưởng bảo hiểm;Nơi đăng ký ban đầu;Thời điểm đủ năm năm liên tục;Mã quyền lợi;Giá trị hoàn lại;Thời gian chờ;Bệnh có sẵn;Quyền lợi thai sản;Quyền lợi nội trú;Quyền lợi nha khoa;Hạn mức theo năm;Mã số bảo hiểm xã hội;Cơ quan bảo hiểm",
        "cols": "Quyền lợi;Hạn mức;Mức đồng chi trả;Thời gian chờ áp dụng;Phí tương ứng;Mã quyền lợi con;Phạm vi;Loại trừ",
        "tables": "Bảng quyền lợi bảo hiểm;Danh sách người được bảo hiểm",
    },
    "thue": {
        "titles": ["TỜ KHAI THUẾ GIÁ TRỊ GIA TĂNG", "THÔNG BÁO NỘP THUẾ", "QUYẾT TOÁN THUẾ THU NHẬP CÁ NHÂN"],
        "fields": "Kỳ tính thuế;Người nộp thuế;Mã số thuế người nộp;Cơ quan thuế quản lý;Doanh thu chịu thuế;Doanh thu không chịu thuế;Thuế suất;Thuế đầu ra;Thuế đầu vào được khấu trừ;Thuế phải nộp;Thuế còn được hoàn;Số thuế nộp thừa;Số thuế nộp thiếu;Tiền chậm nộp;Hạn nộp hồ sơ;Hạn nộp tiền;Ngày nộp tờ khai;Lần khai;Nơi nộp thuế;Tài khoản kho bạc;Mã chương;Mã tiểu mục;Mã cơ quan thu;Nội dung khoản nộp;Số quyết định xử phạt;Hành vi vi phạm;Mức xử phạt;Đại lý thuế;Hợp đồng đại lý thuế;Nhân viên đại lý thuế;Người ký tờ khai;Thu nhập từ tiền lương;Thu nhập từ kinh doanh;Các khoản giảm trừ;Thu nhập tính thuế;Thuế đã khấu trừ;Mã giao dịch điện tử;Số biên lai điện tử;Thời hạn gia hạn;Lý do điều chỉnh",
        "cols": "Chỉ tiêu;Mã chỉ tiêu;Giá trị hàng hóa dịch vụ;Thuế giá trị gia tăng;Số ký hiệu hóa đơn;Ngày hóa đơn;Tên người bán;Mã số thuế bên bán",
        "tables": "Bảng kê hóa đơn đầu vào;Chi tiết khoản phải nộp",
    },
    "hanh_chinh": {
        "titles": ["ĐƠN XIN NGHỈ PHÉP", "GIẤY ĐỀ NGHỊ CÔNG TÁC", "TỜ TRÌNH XIN PHÊ DUYỆT"],
        "fields": "Kính gửi ban giám đốc;Người đề nghị;Đơn vị công tác;Vị trí đảm nhiệm;Nội dung đề nghị;Thời gian nghỉ;Số ngày nghỉ phép;Lý do nghỉ;Người thay thế công việc;Người phê duyệt;Ý kiến trưởng bộ phận;Ý kiến phòng nhân sự;Quyết định của giám đốc;Địa điểm công tác;Mục đích công tác;Phương tiện di chuyển;Dự toán kinh phí;Kinh phí tạm ứng;Ngày đi;Ngày về;Số điện thoại liên hệ khi nghỉ;Số văn bản;Trích yếu;Nơi nhận văn bản;Người soạn thảo;Độ khẩn;Độ mật;Thời hạn giải quyết;Căn cứ pháp lý;Đề xuất;Kiến nghị;Cam kết;Đính kèm;Phòng ban đề xuất;Mã hồ sơ nội bộ;Ngày trình ký;Ngày có hiệu lực;Người nhận bàn giao;Lưu hồ sơ tại;Người kiểm tra nội dung",
        "cols": "Nội dung công việc;Thời gian thực hiện;Người phụ trách;Kết quả mong đợi;Đơn vị phối hợp;Kinh phí dự kiến;Mức ưu tiên;Tình trạng xử lý",
        "tables": "Kế hoạch công tác;Danh sách người tham dự",
    },
    "hop_hoi": {
        "titles": ["BIÊN BẢN HỌP HỘI ĐỒNG QUẢN TRỊ", "BIÊN BẢN HỌP TỔ DÂN PHỐ", "THÔNG BÁO TRIỆU TẬP HỌP"],
        "fields": "Chủ trì cuộc họp;Thư ký cuộc họp;Thời gian bắt đầu họp;Thời gian kết thúc;Địa điểm họp;Thành phần tham dự;Số người có mặt;Số người vắng mặt;Lý do vắng mặt;Nội dung chương trình;Ý kiến phát biểu;Kết luận cuộc họp;Nghị quyết thông qua;Tỷ lệ biểu quyết tán thành;Số phiếu không tán thành;Số phiếu không có ý kiến;Giao nhiệm vụ;Hạn hoàn thành nhiệm vụ;Người chịu trách nhiệm;Vấn đề tồn đọng;Đề xuất của cử tri;Kiến nghị lên cấp trên;Cuộc họp tiếp theo;Tài liệu họp;Người ghi biên bản;Người đọc biên bản;Đại diện chủ tọa;Đại biểu mời;Số lượng cổ phần tham dự;Tổng số cổ phần;Quyền biểu quyết;Phiên họp thứ;Hình thức họp;Ngày triệu tập;Người triệu tập;Địa chỉ nhận thông báo;Hạn xác nhận tham dự;Trang phục dự họp;Bố trí chỗ ngồi;Phụ lục biên bản",
        "cols": "Họ và tên đại biểu;Chức vụ đại biểu;Đơn vị đại biểu;Có mặt;Ý kiến biểu quyết;Chữ ký đại biểu;Nội dung phát biểu;Số thứ tự phát biểu",
        "tables": "Danh sách đại biểu tham dự;Nội dung biểu quyết",
    },
    "khach_san": {
        "titles": ["PHIẾU ĐĂNG KÝ LƯU TRÚ", "HÓA ĐƠN DỊCH VỤ KHÁCH SẠN", "PHIẾU ĐẶT PHÒNG"],
        "fields": "Họ tên khách lưu trú;Số hộ chiếu;Quốc tịch khách;Mục đích nhập cảnh;Số phòng;Loại phòng;Hạng phòng;Giá phòng mỗi đêm;Số đêm lưu trú;Ngày nhận phòng;Ngày trả phòng;Giờ nhận phòng;Giờ trả phòng;Số khách đi cùng;Số trẻ em;Giường phụ;Bữa sáng;Tiền đặt cọc phòng;Phụ thu trả phòng muộn;Dịch vụ giặt ủi;Dịch vụ minibar;Dịch vụ spa;Dịch vụ đưa đón sân bay;Phí dịch vụ;Thuế phòng;Tổng cộng thanh toán;Hình thức thanh toán;Mã đặt phòng;Nguồn đặt phòng;Yêu cầu đặc biệt;Tầng phòng;Hướng phòng;Lễ tân;Quản lý ca;Nơi khách đến từ;Nơi khách đi tiếp;Phương tiện đến;Biển số xe gửi;Chữ ký khách lưu trú;Mã thẻ phòng",
        "cols": "Dịch vụ sử dụng;Ngày sử dụng;Số lượng dịch vụ;Đơn giá dịch vụ;Phụ thu;Nhân viên phục vụ;Số phòng sử dụng;Thành tiền dịch vụ",
        "tables": "Chi tiết dịch vụ phát sinh;Danh sách khách lưu trú",
    },
    "du_lich": {
        "titles": ["VÉ MÁY BAY ĐIỆN TỬ", "HỢP ĐỒNG DỊCH VỤ DU LỊCH", "LỊCH TRÌNH TOUR"],
        "fields": "Tên hành khách;Mã đặt chỗ;Số hiệu chuyến bay;Hãng hàng không;Sân bay đi;Sân bay đến;Giờ khởi hành;Giờ hạ cánh;Cổng lên máy bay;Số ghế;Hạng vé;Hành lý xách tay;Hành lý ký gửi;Giá vé cơ bản;Thuế phí sân bay;Phụ thu nhiên liệu;Phí xuất vé;Tên tour;Mã tour;Ngày khởi hành tour;Số ngày tham quan;Điểm tập trung;Hướng dẫn viên;Số điện thoại hướng dẫn viên;Phương tiện tham quan;Khách sạn lưu trú;Bữa ăn bao gồm;Chi phí không bao gồm;Điều kiện hủy tour;Tiền phạt hủy;Số lượng khách đoàn;Trưởng đoàn;Visa nhập cảnh;Bảo hiểm du lịch;Tiền đặt cọc tour;Hạn thanh toán còn lại;Điểm đến chính;Chương trình tham quan;Ngày đoàn trở về;Ghi chú về giờ giấc",
        "cols": "Ngày trong tour;Hoạt động chính;Bữa ăn;Nơi nghỉ đêm;Phương tiện;Giờ tập trung;Điểm tham quan;Chi phí vào cổng",
        "tables": "Chương trình chi tiết;Danh sách đoàn khách",
    },
    "thu_vien": {
        "titles": ["THẺ THƯ VIỆN", "PHIẾU MƯỢN SÁCH", "GIẤY ĐĂNG KÝ ĐỘC GIẢ"],
        "fields": "Mã độc giả;Họ tên độc giả;Khoa sinh viên;Niên khóa;Ngày cấp thẻ;Ngày hết hạn thẻ;Tên tác giả;Tên sách;Nhà xuất bản;Năm xuất bản;Số lần tái bản;Mã số sách chuẩn quốc tế;Ký hiệu phân loại;Kệ sách;Ngày mượn;Hạn trả sách;Ngày trả thực tế;Số ngày quá hạn;Tiền phạt quá hạn;Tình trạng sách khi trả;Thủ thư;Lý do gia hạn;Số lần gia hạn;Số sách đang mượn;Số sách tối đa được mượn;Phí làm thẻ;Tiền đặt cọc thẻ;Mật khẩu tra cứu;Địa chỉ thư điện tử;Lớp sinh hoạt;Giáo viên hướng dẫn;Đề tài tham khảo;Loại tài liệu;Ngôn ngữ tài liệu;Số trang;Giá bìa;Bản sao thứ;Phòng đọc;Số chỗ ngồi;Giờ vào phòng đọc",
        "cols": "Nhan đề;Tác giả;Mã sách;Ngày mượn sách;Hạn trả;Tình trạng;Số bản;Vị trí lưu trữ",
        "tables": "Danh sách sách đang mượn;Lịch sử mượn trả",
    },
    "nong_nghiep": {
        "titles": ["GIẤY CHỨNG NHẬN KIỂM DỊCH ĐỘNG VẬT", "PHIẾU THEO DÕI VỤ MÙA", "SỔ NHẬT KÝ CHĂN NUÔI"],
        "fields": "Chủ trang trại;Địa điểm trang trại;Loại cây trồng;Giống lúa;Diện tích canh tác;Ngày gieo sạ;Ngày thu hoạch;Năng suất bình quân;Sản lượng thu hoạch;Loại phân bón;Lượng phân bón sử dụng;Thuốc bảo vệ thực vật;Thời gian cách ly;Nguồn nước tưới;Loại đất;Độ pH đất;Sâu bệnh hại;Mức độ nhiễm bệnh;Biện pháp phòng trừ;Loài vật nuôi;Số lượng đàn;Ngày nhập con giống;Nơi cung cấp giống;Trọng lượng xuất chuồng;Thức ăn chăn nuôi;Vắc xin đã tiêm;Ngày tiêm phòng;Bác sĩ thú y;Số giấy kiểm dịch;Nơi đến của lô hàng;Phương tiện vận chuyển động vật;Tỷ lệ hao hụt;Hợp tác xã;Mã vùng trồng;Chứng nhận VietGAP;Mã số cơ sở nuôi;Tên người thu mua;Giá bán nông sản;Thu nhập sau vụ;Đánh giá chất lượng",
        "cols": "Loại vật tư;Ngày bón phân;Liều lượng;Nhà sản xuất;Công dụng;Người thực hiện;Diện tích xử lý;Chi phí vật tư",
        "tables": "Nhật ký sử dụng vật tư;Lịch tiêm phòng đàn",
    },
    "thiet_bi": {
        "titles": ["BIÊN BẢN BẢO TRÌ THIẾT BỊ", "PHIẾU KIỂM ĐỊNH ĐO LƯỜNG", "LÝ LỊCH MÁY MÓC THIẾT BỊ"],
        "fields": "Tên thiết bị;Mã tài sản cố định;Hãng sản xuất;Năm đưa vào sử dụng;Công suất định mức;Điện áp định mức;Tần số làm việc;Vị trí lắp đặt;Bộ phận quản lý;Người vận hành;Chu kỳ bảo trì;Ngày bảo trì gần nhất;Ngày bảo trì tiếp theo;Giờ chạy máy;Tình trạng hoạt động;Sự cố ghi nhận;Nguyên nhân hỏng hóc;Biện pháp sửa chữa;Thời gian ngừng máy;Thời gian sửa chữa;Chi phí bảo dưỡng;Nhà thầu bảo trì;Giấy chứng nhận hiệu chuẩn;Ngày hiệu chuẩn;Sai số cho phép;Sai số đo được;Kết luận kiểm định;Tem kiểm định số;Phạm vi đo;Độ chính xác;Nhiệt độ môi trường;Độ ẩm môi trường;Áp suất làm việc;Mức rung động;Mức ồn;Hệ thống làm mát;Dầu bôi trơn;Thời gian bảo hành còn lại;Đề xuất nâng cấp;Người xác nhận",
        "cols": "Bộ phận kiểm tra;Thông số;Giá trị chuẩn;Giá trị đo thực tế;Kết quả đạt;Dụng cụ sử dụng;Người đo;Hành động khắc phục",
        "tables": "Bảng thông số kiểm tra;Danh mục phụ tùng thay thế",
    },
    "thu_chi": {
        "titles": ["PHIẾU THU", "PHIẾU CHI", "GIẤY ĐỀ NGHỊ TẠM ỨNG"],
        "fields": "Người nộp tiền;Người nhận tiền;Địa chỉ người nộp;Lý do nộp;Lý do chi;Số tiền bằng chữ;Kèm theo chứng từ gốc;Quỹ tiền mặt;Thủ quỹ;Người đề nghị tạm ứng;Số tiền tạm ứng;Thời hạn thanh toán tạm ứng;Số tiền đã tạm ứng;Số tiền thực chi;Số tiền chênh lệch;Hoàn ứng;Tài khoản ghi nợ;Tài khoản ghi có;Đối tượng thu chi;Mã đối tượng;Hạch toán vào;Số quyển;Liên số;Tỷ giá quy đổi;Số tiền quy đổi;Đã nhận đủ số tiền;Người duyệt chi;Kế toán thanh toán;Giám đốc phê duyệt;Ngày hạch toán;Số chứng từ gốc;Khoản mục chi phí;Trung tâm chi phí;Bộ phận đề nghị;Hạn mức chi;Mục đích sử dụng tiền;Ngày hoàn ứng;Người chứng kiến thu chi;Chữ ký người lập phiếu;Ghi sổ ngày",
        "cols": "Nội dung chi;Số hóa đơn;Số tiền chi;Thuế giá trị gia tăng đầu vào;Tài khoản đối ứng;Khoản mục;Người thụ hưởng khoản;Hạn thanh toán khoản",
        "tables": "Bảng kê chứng từ thanh toán;Chi tiết khoản chi",
    },
    "ke_toan": {
        "titles": ["SỔ CHI TIẾT CÔNG NỢ", "BẢNG ĐỐI CHIẾU CÔNG NỢ", "BÁO CÁO KẾT QUẢ KINH DOANH"],
        "fields": "Tên đối tượng công nợ;Mã đối tượng công nợ;Kỳ đối chiếu;Số dư nợ đầu kỳ;Số dư có đầu kỳ;Phát sinh trong kỳ;Số dư nợ cuối kỳ;Số dư có cuối kỳ;Công nợ phải thu;Công nợ phải trả;Doanh thu thuần;Giá vốn hàng bán;Lợi nhuận gộp;Chi phí bán hàng;Chi phí quản lý doanh nghiệp;Lợi nhuận trước thuế;Lợi nhuận sau thuế;Thuế thu nhập doanh nghiệp;Tài sản ngắn hạn;Tài sản dài hạn;Nợ phải trả;Vốn chủ sở hữu;Khấu hao lũy kế;Hàng tồn kho;Tiền và các khoản tương đương tiền;Phải thu khách hàng;Phải trả người bán;Vay ngắn hạn;Vay dài hạn;Quỹ đầu tư phát triển;Lãi cơ bản trên cổ phiếu;Hệ số thanh toán nhanh;Người lập bảng;Kế toán trưởng;Người đại diện doanh nghiệp;Niên độ kế toán;Đơn vị tiền tệ;Phương pháp tính giá xuất kho;Ngày khóa sổ;Ngày xác nhận số dư",
        "cols": "Ngày ghi sổ;Số hiệu chứng từ;Diễn giải nội dung;Tài khoản đối ứng chính;Phát sinh nợ;Phát sinh có;Số dư lũy kế;Hạn thanh toán công nợ",
        "tables": "Chi tiết công nợ phát sinh;Chỉ tiêu báo cáo",
    },
    "tuyen_dung": {
        "titles": ["PHIẾU ỨNG TUYỂN", "SƠ YẾU LÝ LỊCH", "THƯ MỜI NHẬN VIỆC"],
        "fields": "Vị trí ứng tuyển;Mức lương mong muốn;Họ tên ứng viên;Tình trạng hôn nhân của ứng viên;Chiều cao cân nặng;Tình trạng sức khỏe;Trình độ học vấn;Chuyên ngành đào tạo;Trường tốt nghiệp;Năm tốt nghiệp;Xếp loại tốt nghiệp;Chứng chỉ chuyên môn;Trình độ tin học;Trình độ ngoại ngữ;Kinh nghiệm làm việc;Công ty gần nhất;Lý do thôi việc;Người giới thiệu;Sở thích cá nhân;Điểm mạnh;Điểm cần cải thiện;Mục tiêu nghề nghiệp;Thời gian có thể nhận việc;Nơi làm việc mong muốn;Hình thức làm việc;Ngày phỏng vấn;Người phỏng vấn;Kết quả phỏng vấn;Đánh giá của hội đồng;Thời gian thử việc đề xuất;Mức lương đề nghị;Phúc lợi đi kèm;Ngày nhận việc dự kiến;Người liên hệ nhân sự;Hạn phản hồi thư mời;Hồ sơ cần nộp;Khả năng đi công tác;Khả năng làm thêm giờ;Nguồn tuyển dụng;Ngày nộp hồ sơ",
        "cols": "Thời gian làm việc;Tên công ty;Chức vụ đảm nhiệm;Mô tả công việc;Mức lương cuối;Lý do nghỉ việc;Người tham chiếu;Số điện thoại tham chiếu",
        "tables": "Quá trình công tác;Quá trình đào tạo",
    },
    "dang_ky_kinh_doanh": {
        "titles": ["GIẤY CHỨNG NHẬN ĐĂNG KÝ HỘ KINH DOANH", "GIẤY ĐỀ NGHỊ ĐĂNG KÝ DOANH NGHIỆP", "THÔNG BÁO THAY ĐỔI NỘI DUNG ĐĂNG KÝ"],
        "fields": "Tên doanh nghiệp bằng tiếng Việt;Tên doanh nghiệp viết tắt;Tên bằng tiếng nước ngoài;Loại hình doanh nghiệp;Ngành nghề kinh doanh chính;Mã ngành nghề;Vốn điều lệ;Vốn đầu tư;Tỷ lệ góp vốn;Số cổ phần;Mệnh giá cổ phần;Trụ sở chính;Địa chỉ chi nhánh;Địa chỉ nhận thông báo thuế;Người đại diện pháp luật;Chức danh người đại diện;Chủ sở hữu;Thành viên góp vốn;Giám đốc điều hành;Số đăng ký doanh nghiệp;Ngày thành lập;Đăng ký lần đầu;Đăng ký thay đổi lần thứ;Phòng đăng ký kinh doanh;Trưởng phòng;Tình trạng pháp lý;Số lao động dự kiến;Địa điểm kinh doanh;Giờ mở cửa;Quy mô hoạt động;Giấy phép con;Chứng chỉ hành nghề;Ngày hết hạn giấy phép;Lệ phí đăng ký;Phương thức nộp hồ sơ;Mã hồ sơ điện tử;Tên miền website;Thời hạn hoạt động;Nội dung thay đổi;Lý do thay đổi",
        "cols": "Tên thành viên;Giá trị vốn góp;Tỷ lệ vốn;Loại tài sản góp;Thời hạn góp vốn;Số giấy tờ pháp lý;Quốc tịch thành viên;Địa chỉ thường trú",
        "tables": "Danh sách thành viên góp vốn;Ngành nghề đăng ký",
    },
    "dat_dai": {
        "titles": ["GIẤY CHỨNG NHẬN QUYỀN SỬ DỤNG ĐẤT", "HỢP ĐỒNG CHUYỂN NHƯỢNG QUYỀN SỬ DỤNG ĐẤT", "PHIẾU LẤY Ý KIẾN KHU DÂN CƯ"],
        "fields": "Người sử dụng đất;Thửa đất số;Tờ bản đồ số;Địa chỉ thửa đất;Diện tích đất;Hình thức sử dụng;Mục đích sử dụng đất;Thời hạn sử dụng đất;Nguồn gốc sử dụng;Tài sản gắn liền với đất;Loại nhà ở;Diện tích xây dựng;Diện tích sàn;Số tầng nhà;Kết cấu nhà;Năm hoàn thành xây dựng;Sơ đồ thửa đất;Chiều dài cạnh;Mặt tiền;Hẻm vào nhà;Giá chuyển nhượng;Tiền đặt cọc chuyển nhượng;Thuế chuyển nhượng;Lệ phí trước bạ nhà đất;Nghĩa vụ tài chính;Bên chuyển nhượng;Bên nhận chuyển nhượng;Công chứng viên;Văn phòng công chứng;Số công chứng;Quyển số công chứng;Ngày công chứng;Giấy tờ về đất kèm theo;Tình trạng thế chấp;Hạn chế quyền sử dụng;Quy hoạch;Số vào sổ cấp giấy;Cơ quan có thẩm quyền cấp;Thay đổi sau khi cấp;Người ký giấy chứng nhận",
        "cols": "Cạnh thửa;Chiều dài;Giáp ranh;Mốc ranh giới;Tọa độ;Ghi chú ranh;Loại đất;Diện tích từng loại",
        "tables": "Bảng mô tả ranh giới;Chi tiết loại đất",
    },
    "xet_nghiem": {
        "titles": ["PHIẾU KẾT QUẢ XÉT NGHIỆM", "KẾT QUẢ CHẨN ĐOÁN HÌNH ẢNH", "GIẤY CHỨNG NHẬN TIÊM CHỦNG"],
        "fields": "Mã số mẫu xét nghiệm;Loại mẫu bệnh phẩm;Thời gian lấy mẫu;Thời gian nhận mẫu;Thời gian trả kết quả;Người lấy mẫu;Kỹ thuật viên xét nghiệm;Bác sĩ đọc kết quả;Nơi chỉ định;Chẩn đoán lâm sàng;Máy xét nghiệm;Phương pháp thực hiện;Chất lượng mẫu;Nhận xét kết quả;Kết luận chuyên môn;Đề nghị theo dõi;Khoảng tham chiếu;Đơn vị đo;Kết quả bất thường;Tế bào bạch cầu;Hồng cầu;Tiểu cầu;Huyết sắc tố;Đường huyết lúc đói;Men gan;Cholesterol toàn phần;Chức năng thận;Kết quả nuôi cấy;Kháng sinh đồ;Tên vắc xin;Số lô vắc xin;Hạn dùng vắc xin;Mũi tiêm thứ;Vị trí tiêm;Ngày tiêm chủng;Ngày hẹn tiêm tiếp;Phản ứng sau tiêm;Cơ sở tiêm chủng;Người tiêm;Số sổ tiêm chủng quốc gia",
        "cols": "Tên xét nghiệm;Kết quả xét nghiệm;Trị số bình thường;Đơn vị đo lường;Cờ cảnh báo;Phương pháp;Máy thực hiện;Ghi chú xét nghiệm",
        "tables": "Kết quả xét nghiệm máu;Lịch sử tiêm chủng",
    },
    "dao_tao": {
        "titles": ["PHIẾU ĐĂNG KÝ HỌC PHẦN", "THỜI KHÓA BIỂU", "GIẤY BÁO NHẬP HỌC"],
        "fields": "Mã số sinh viên;Họ tên sinh viên;Ngành đào tạo;Chuyên ngành hẹp;Khóa tuyển sinh;Hệ đào tạo;Cố vấn học tập;Học kỳ đăng ký;Tổng số tín chỉ đăng ký;Số tín chỉ tích lũy;Điểm trung bình tích lũy;Học phí mỗi tín chỉ;Tổng học phí;Học phí đã nộp;Học phí còn nợ;Miễn giảm học phí;Học bổng;Ký túc xá;Phòng ở ký túc xá;Ngày nhập học;Địa điểm nhập học;Giấy tờ cần mang;Điểm trúng tuyển;Tổ hợp xét tuyển;Điểm ưu tiên khu vực;Số báo danh;Phòng thi;Giờ thi;Giám thị;Hội đồng thi;Đề tài luận văn;Người hướng dẫn khoa học;Ngày bảo vệ;Hội đồng chấm;Kết quả bảo vệ;Chuẩn đầu ra ngoại ngữ;Số hiệu bằng;Số vào sổ cấp bằng;Xếp hạng tốt nghiệp;Hiệu trưởng nhà trường",
        "cols": "Mã học phần;Tên học phần;Số tín chỉ;Lớp học phần;Giảng viên giảng dạy;Phòng học;Thứ trong tuần;Tiết học",
        "tables": "Danh sách học phần đăng ký;Lịch thi kết thúc học phần",
    },
    "vien_thong": {
        "titles": ["HỢP ĐỒNG CUNG CẤP DỊCH VỤ INTERNET", "PHIẾU ĐĂNG KÝ SIM THUÊ BAO", "BIÊN BẢN LẮP ĐẶT THIẾT BỊ MẠNG"],
        "fields": "Số thuê bao;Gói cước đăng ký;Tốc độ đường truyền;Cước hòa mạng;Cước sử dụng hàng tháng;Chu kỳ thanh toán cước;Thời gian cam kết sử dụng;Địa chỉ lắp đặt;Điểm đấu nối;Thiết bị đầu cuối;Số sê-ri modem;Địa chỉ MAC;Địa chỉ IP tĩnh;Tên đăng nhập;Nhân viên lắp đặt;Ngày hẹn lắp đặt;Thời gian lắp đặt hoàn tất;Kết quả đo tốc độ;Độ trễ đường truyền;Mức suy hao tín hiệu;Trạng thái kích hoạt;Số điện thoại chuyển đổi;Nhà mạng cũ;Mã xác thực chuyển mạng;Loại thuê bao;Dung lượng dữ liệu;Số phút gọi miễn phí;Số tin nhắn miễn phí;Ngày kích hoạt SIM;Số seri SIM;Mã PUK;Gói roaming;Địa chỉ nhận hóa đơn;Phương thức gửi hóa đơn;Người đại diện ký hợp đồng;Mã giới thiệu;Điều khoản chấm dứt sớm;Phí hủy hợp đồng;Phí phát sinh khi di dời;Kênh hỗ trợ kỹ thuật",
        "cols": "Tên dịch vụ;Mã gói;Cước hàng tháng;Cước lắp đặt;Khuyến mại;Thời gian ưu đãi;Mức cam kết;Số lượng thuê bao",
        "tables": "Danh sách dịch vụ đăng ký;Bảng giá dịch vụ",
    },
    "cong_an": {
        "titles": ["GIẤY XÁC NHẬN ĐĂNG KÝ TẠM TRÚ", "BIÊN NHẬN HỒ SƠ", "PHIẾU KHAI BÁO TẠM VẮNG"],
        "fields": "Họ và tên chủ hộ;Quan hệ với chủ hộ;Nơi thường trú;Nơi tạm trú;Thời hạn tạm trú;Mục đích tạm trú;Số sổ tạm trú;Nơi đăng ký thường trú trước đây;Công an phường tiếp nhận;Cán bộ tiếp nhận;Ngày hẹn trả kết quả;Mã số biên nhận;Loại thủ tục;Lệ phí thủ tục;Thành phần hồ sơ;Số bộ hồ sơ;Tình trạng giải quyết;Lý do từ chối;Nơi đến tạm vắng;Thời gian tạm vắng;Lý do tạm vắng;Người chứng thực;Người khai báo;Xác nhận của công an xã;Xác nhận của chủ nhà;Số căn cước công dân;Ngày cấp căn cước công dân;Nơi cấp căn cước công dân;Có giá trị đến;Đặc điểm nhận dạng;Họ tên cha mẹ;Nhóm máu;Vân tay;Dân tộc;Tôn giáo;Quê quán gốc;Nơi sinh;Họ tên đệm;Tên gọi khác;Ngày hoàn thành thủ tục",
        "cols": "Họ tên thành viên;Ngày sinh;Quan hệ;Số định danh;Thời gian cư trú;Nơi ở hiện nay;Ghi chú xác minh;Tình trạng đăng ký",
        "tables": "Danh sách người đăng ký tạm trú;Thành phần hồ sơ nộp",
    },
    "the_thao_cau_lac_bo": {
        "titles": ["THẺ HỘI VIÊN CÂU LẠC BỘ", "PHIẾU ĐĂNG KÝ GIẢI ĐẤU", "GIẤY XÁC NHẬN THAM GIA TẬP LUYỆN"],
        "fields": "Mã hội viên;Họ tên hội viên;Gói tập luyện;Thời hạn gói tập;Ngày bắt đầu tập;Huấn luyện viên phụ trách;Lịch tập trong tuần;Môn thể thao đăng ký;Cấp đai;Đội thi đấu;Vị trí thi đấu;Số áo;Chiều cao thi đấu;Giải đấu tham dự;Ngày thi đấu;Sân thi đấu;Hạng cân;Bảng đấu;Vòng thi;Thành tích đạt được;Huy chương;Giấy khám sức khỏe;Người bảo lãnh;Phí hội viên;Phí gia nhập;Phí huấn luyện cá nhân;Số buổi còn lại;Số buổi đã tập;Tủ để đồ số;Khăn tập;Bảo lưu gói tập;Ngày bảo lưu;Lý do bảo lưu;Điều khoản miễn trừ trách nhiệm;Người liên hệ khẩn cấp;Chấn thương cũ;Cam kết sức khỏe;Chi nhánh đăng ký;Nhân viên tư vấn;Quy định khi tập luyện",
        "cols": "Tên vận động viên;Ngày sinh vận động viên;Đơn vị cử đi;Nội dung thi;Thành tích đăng ký;Cân nặng thi đấu;Kết quả thi;Xếp hạng chung",
        "tables": "Danh sách vận động viên;Lịch thi đấu",
    },
    "buu_dien_chuyen_phat": {
        "titles": ["PHIẾU GỬI BƯU PHẨM", "GIẤY BÁO PHÁT", "BIÊN LAI CHUYỂN TIỀN"],
        "fields": "Số hiệu bưu gửi;Loại bưu phẩm;Dịch vụ cộng thêm;Khối lượng bưu phẩm;Cước chính;Cước cộng thêm;Phí thu hộ;Phí hoàn;Họ tên người gửi;Địa chỉ người gửi;Mã bưu chính nơi gửi;Họ tên người nhận;Mã bưu chính nơi nhận;Số điện thoại người nhận;Giờ chấp nhận;Bưu cục chấp nhận;Giao dịch viên nhận;Bưu tá phát;Lần phát thứ;Kết quả phát;Lý do không phát được;Hướng xử lý hàng tồn;Cam kết hoàn trả;Thời gian lưu giữ;Số tiền chuyển;Phí chuyển tiền;Người nhận tiền;Số giấy tờ người nhận;Mã số bí mật;Ngày nhận tiền;Thời gian toàn trình;Chỉ dẫn nghiệp vụ;Tem bưu chính;Dấu bưu cục;Mã túi;Mã chuyến thư;Số phiếu công văn;Chiều dài;Chiều rộng;Chiều cao",
        "cols": "Mã bưu gửi;Dịch vụ;Khối lượng quy đổi;Cước phí;Tiền thu hộ;Trạng thái phát;Thời gian phát;Người ký nhận",
        "tables": "Danh sách bưu gửi;Bảng kê phát hàng",
    },
    "bat_dong_san": {
        "titles": ["PHIẾU ĐĂNG KÝ MUA CĂN HỘ", "BẢNG TÍNH GIÁ BÁN CĂN HỘ", "THỎA THUẬN ĐẶT CHỖ DỰ ÁN"],
        "fields": "Tên dự án;Chủ đầu tư dự án;Mã căn hộ;Tòa nhà;Tầng;Diện tích thông thủy;Diện tích tim tường;Số phòng ngủ;Hướng ban công;Giá bán chưa thuế;Giá bán đã gồm thuế;Kinh phí bảo trì;Tiền đặt chỗ;Tiến độ thanh toán;Đợt thanh toán đầu;Chiết khấu thanh toán sớm;Chiết khấu theo chính sách;Hỗ trợ lãi suất;Ngân hàng cho vay;Thời gian ân hạn nợ gốc;Dự kiến bàn giao;Tình trạng bàn giao;Nội thất bàn giao;Nhân viên kinh doanh;Sàn giao dịch;Mã giữ chỗ;Số thứ tự bốc thăm;Lịch ký hợp đồng mua bán;Pháp lý dự án;Quyền sở hữu;Thời hạn sở hữu;Vị trí chỗ đậu xe;Phí gửi xe;Phí dịch vụ quản lý;Diện tích sân vườn;Cam kết cho thuê;Lợi nhuận cam kết;Thông tin người mua;Người đồng sở hữu;Điều khoản hoàn cọc",
        "cols": "Đợt thanh toán;Tỷ lệ thanh toán;Số tiền đợt;Thời điểm thanh toán;Điều kiện thanh toán;Lãi phạt chậm;Tiện ích;Mô tả tiện ích",
        "tables": "Tiến độ thanh toán;Danh mục tiện ích dự án",
    },
    "khao_sat_phieu_dieu_tra": {
        "titles": ["PHIẾU KHẢO SÁT HÀI LÒNG KHÁCH HÀNG", "PHIẾU ĐIỀU TRA HỘ GIA ĐÌNH", "BIỂU MẪU GÓP Ý"],
        "fields": "Họ tên người trả lời;Độ tuổi người trả lời;Khu vực sinh sống;Thu nhập bình quân hộ;Số thành viên trong hộ;Số trẻ dưới mười sáu tuổi;Tình trạng nhà ở;Nguồn nước sinh hoạt;Nhiên liệu nấu ăn;Loại hố xí;Tài sản có giá trị;Phương tiện đi lại;Mức độ hài lòng chung;Đánh giá chất lượng phục vụ;Thái độ nhân viên;Thời gian chờ đợi;Cơ sở vật chất;Điều chưa hài lòng;Điều hài lòng nhất;Ý kiến đóng góp;Đề xuất cải thiện;Khả năng giới thiệu cho người khác;Tần suất sử dụng dịch vụ;Kênh biết đến dịch vụ;Người phỏng vấn;Điều tra viên;Giám sát viên;Mã phiếu điều tra;Thời gian bắt đầu phỏng vấn;Thời gian kết thúc phỏng vấn;Số lần liên hệ;Lý do từ chối trả lời;Kiểm tra logic;Người nhập liệu;Ngày nhập liệu;Địa bàn điều tra;Mã hộ;Mã xã phường;Mã huyện quận;Mã tỉnh thành",
        "cols": "Tiêu chí đánh giá;Rất hài lòng;Hài lòng;Bình thường;Không hài lòng;Rất không hài lòng;Điểm số;Nhận xét thêm",
        "tables": "Bảng đánh giá tiêu chí;Danh sách thành viên hộ",
    },
    "nha_hang_cafe": {
        "titles": ["HÓA ĐƠN THANH TOÁN BÀN ĂN", "PHIẾU GỌI MÓN", "THỰC ĐƠN TIỆC CƯỚI"],
        "fields": "Số bàn;Khu vực phục vụ;Số lượng thực khách;Giờ vào bàn;Giờ thanh toán;Nhân viên phục vụ;Thu ngân;Ca làm việc;Món khai vị;Món chính;Món tráng miệng;Đồ uống;Phí phục vụ;Phụ thu ngày lễ;Giảm giá thành viên;Mã khuyến mãi;Tiền thối lại;Tiền khách đưa;Hình thức thanh toán thẻ;Số thẻ cuối;Mã y tế cơ sở;Ghi chú món ăn;Yêu cầu đặc biệt;Dị ứng thực phẩm;Mức độ cay;Số mâm tiệc;Giá mỗi mâm;Tiền đặt cọc tiệc;Sảnh tiệc;Ngày tổ chức tiệc;Giờ đón khách;Tên cô dâu;Tên chú rể;Người đặt tiệc;Quản lý nhà hàng;Bếp trưởng;Số hóa đơn điện tử;Mã tra cứu hóa đơn;Điện thoại đặt bàn;Giờ mở cửa;Chương trình ưu đãi",
        "cols": "Tên món;Phần ăn;Số lượng món;Đơn giá món;Giảm giá món;Thành tiền món;Thời gian lên món;Ghi chú chế biến",
        "tables": "Danh sách món đã gọi;Thực đơn đặt tiệc",
    },
    "cong_nghe_thong_tin": {
        "titles": ["PHIẾU YÊU CẦU HỖ TRỢ KỸ THUẬT", "BÁO CÁO SỰ CỐ HỆ THỐNG", "BIÊN BẢN BÀN GIAO PHẦN MỀM"],
        "fields": "Mã phiếu hỗ trợ;Người yêu cầu hỗ trợ;Phòng ban yêu cầu;Mức độ ưu tiên xử lý;Loại sự cố;Mô tả sự cố;Thời điểm xảy ra sự cố;Hệ thống bị ảnh hưởng;Phạm vi ảnh hưởng;Số người dùng bị ảnh hưởng;Nguyên nhân gốc rễ;Giải pháp tạm thời;Giải pháp triệt để;Người xử lý;Thời gian phản hồi;Thời gian khắc phục;Cam kết mức dịch vụ;Phiên bản phần mềm;Phiên bản cơ sở dữ liệu;Môi trường triển khai;Máy chủ vận hành;Địa chỉ máy chủ;Cổng kết nối;Tài khoản quản trị;Quyền truy cập;Nhật ký lỗi;Bản vá áp dụng;Thời gian ngừng dịch vụ;Kế hoạch sao lưu;Dung lượng lưu trữ;Giấy phép bản quyền;Hạn bản quyền;Số lượng người dùng đồng thời;Tài liệu hướng dẫn sử dụng;Đào tạo người dùng;Kiểm thử chấp nhận;Kết quả kiểm thử;Lỗi tồn đọng;Đánh giá của khách hàng;Chữ ký bàn giao",
        "cols": "Tên chức năng;Mô tả chức năng;Trạng thái hoàn thành;Mức độ lỗi;Người kiểm thử;Ngày kiểm thử;Kết quả mong đợi;Kết quả thực tế",
        "tables": "Danh sách chức năng bàn giao;Danh sách lỗi ghi nhận",
    },
    "moi_truong_an_toan": {
        "titles": ["BIÊN BẢN KIỂM TRA AN TOÀN PHÒNG CHÁY CHỮA CHÁY", "PHIẾU QUAN TRẮC MÔI TRƯỜNG", "GIẤY PHÉP XẢ THẢI"],
        "fields": "Cơ sở được kiểm tra;Người đại diện cơ sở;Đoàn kiểm tra;Trưởng đoàn kiểm tra;Thời gian kiểm tra;Căn cứ kiểm tra;Hồ sơ phòng cháy;Hệ thống báo cháy tự động;Hệ thống chữa cháy;Bình chữa cháy;Lối thoát hiểm;Đèn chiếu sáng sự cố;Phương án chữa cháy;Lực lượng phòng cháy tại chỗ;Tồn tại phát hiện;Mức độ nguy cơ;Thời hạn khắc phục;Kết luận kiểm tra;Vị trí lấy mẫu;Thông số quan trắc;Nồng độ bụi;Nồng độ khí thải;Độ ồn khu vực;Nhiệt độ không khí;Lưu lượng nước thải;Nguồn tiếp nhận nước thải;Chất lượng nước thải;Giới hạn cho phép theo quy chuẩn;Đơn vị quan trắc;Mã số mẫu quan trắc;Phương pháp lấy mẫu;Thời gian bảo quản mẫu;Chất thải nguy hại;Mã chất thải;Khối lượng chất thải;Đơn vị thu gom;Đơn vị xử lý;Hợp đồng xử lý;Giấy phép môi trường;Thời hạn giấy phép",
        "cols": "Hạng mục;Yêu cầu;Hiện trạng;Đánh giá đạt không đạt;Biện pháp xử lý;Thời hạn khắc phục từng mục;Người chịu trách nhiệm xử lý;Hình ảnh minh chứng",
        "tables": "Danh sách hạng mục kiểm tra;Kết quả quan trắc",
    },
    "tai_chinh_ca_nhan_the": {
        "titles": ["GIẤY ĐỀ NGHỊ MỞ THẺ TÍN DỤNG", "BIÊN LAI THU HỌC PHÍ", "GIẤY ĐĂNG KÝ DỊCH VỤ NGÂN HÀNG ĐIỆN TỬ"],
        "fields": "Loại thẻ đăng ký;Hạng thẻ;Tên in trên thẻ;Hạn mức đề nghị;Nguồn trả nợ;Thu nhập hàng năm;Nơi làm việc hiện tại;Thời gian công tác;Địa chỉ cơ quan;Tên người tham chiếu;Quan hệ người tham chiếu;Phương thức nhận thẻ;Địa chỉ nhận thẻ;Ngày kích hoạt thẻ;Sao kê gửi qua;Ngày sao kê;Ngày đến hạn thanh toán;Mức thanh toán tối thiểu;Số tiền thanh toán tối thiểu;Lãi suất thẻ;Phí rút tiền mặt;Phí chuyển đổi ngoại tệ;Tên học sinh nộp học phí;Lớp đang học;Khoản thu học phí;Khoản thu bán trú;Khoản thu đồng phục;Khoản thu bảo hiểm học sinh;Tổng số tiền đã thu;Số tiền miễn giảm;Người thu tiền;Quyển biên lai;Tên đăng nhập ngân hàng số;Phương thức xác thực;Hạn mức chuyển tiền mỗi ngày;Số điện thoại nhận mã xác nhận;Địa chỉ thư điện tử nhận thông báo;Gói dịch vụ;Phí duy trì dịch vụ;Ngày có hiệu lực dịch vụ",
        "cols": "Khoản thu;Kỳ thu;Số tiền phải nộp;Số tiền miễn giảm khoản;Số tiền đã nộp;Số còn nợ;Hạn nộp khoản thu;Ghi chú khoản thu",
        "tables": "Các khoản thu trong kỳ;Danh mục dịch vụ đăng ký",
    },
}

# generic fallback phrases for free-text labels
_TEXT_POOL = [
    "Đạt yêu cầu", "Theo hợp đồng", "Không có", "Đã xác nhận", "Hoàn thành đúng hạn", "Thực hiện theo quy định",
    "Bình thường", "Cần theo dõi thêm", "Đã kiểm tra", "Loại A", "Loại B", "Đồng ý", "Chưa phát sinh",
    "Theo thỏa thuận hai bên", "Đang xử lý", "Đã bàn giao", "Hạng nhất", "Phù hợp tiêu chuẩn",
    "Xem phụ lục đính kèm", "Cấp trên phê duyệt",
]
_NOTE_POOL = [
    "Đã đối chiếu đầy đủ với chứng từ gốc.",
    "Đề nghị bộ phận liên quan xử lý trong tuần này.",
    "Thông tin được ghi nhận theo đúng hồ sơ nộp.",
    "Hai bên thống nhất thực hiện như nội dung trên.",
    "Khách hàng đã được hướng dẫn đầy đủ trước khi ký.",
    "Sẽ cập nhật lại khi có thay đổi mới.",
]
_FOOTERS = [
    "Giấy này có giá trị khi có đầy đủ chữ ký và con dấu.",
    "Mọi thắc mắc xin liên hệ bộ phận chăm sóc khách hàng.",
    "Vui lòng giữ lại chứng từ để đối chiếu khi cần thiết.",
    "Bản sao không có giá trị pháp lý nếu không có xác nhận.",
    "Chứng từ được lập thành hai bản, mỗi bên giữ một bản.",
    "Người lập phiếu chịu trách nhiệm về tính chính xác của thông tin.",
    "Đề nghị kiểm tra lại thông tin trước khi rời quầy.",
]

_MONEY_HEADS = {"tien", "phi", "luong", "thue", "gia", "thuong", "von", "no", "cuoc", "doanh", "tam", "hoan", "phat", "khau", "tru"}


def _split(s: str) -> list[str]:
    return [x.strip() for x in s.split(";") if x.strip()]


def _value_for(label: str, fk: ViFaker, rng: random.Random, in_table: bool = False) -> str:
    """Pick a plausible value from keywords in the normalized label (value only; never influences the key)."""
    k = normalize_key(label)
    w = set(k.split("_"))

    def has(*xs: str) -> bool:
        return any(x in w for x in xs)

    def starts(*xs: str) -> bool:
        return any(k.startswith(x) for x in xs)

    if k == "stt":
        return str(rng.randint(1, 12))
    if starts("ngay", "han_nop", "han_thanh", "han_tra", "han_xac", "han_phan", "han_dung", "han_su") or (k.endswith("_ngay") and not starts("so_")):
        return fk.date()
    if (starts("gio_") and not has("chay", "lam", "mo", "tap", "thi")) or starts("thoi_gian_bat_dau", "thoi_gian_ket_thuc", "thoi_diem") :
        return f"{rng.randint(6, 21):02d}:{rng.choice(['00', '15', '30', '45'])}"
    if has("email") or "thu_dien_tu" in k:
        return fk.email()
    if has("dien") and has("thoai") or has("sdt", "hotline") or "tong_dai" in k:
        return fk.phone()
    if "ma_so_thue" in k or has("mst"):
        return fk.mst()
    if has("cccd") or "can_cuoc" in k or "dinh_danh" in k:
        return fk.cccd()
    if "tai_khoan" in k and has("so") or has("stk"):
        return fk.bank_account()
    if has("bien") and has("so") and "xe" in k or k.startswith("bien_so"):
        return _gen_val_for_kind(fk, "plate")
    if has("ty", "phan") and has("le", "tram") or has("suat") or "ti_le" in k or "muc_huong" in k:
        return rng.choice(["5%", "8%", "10%", "12%", "70%", "80%", "100%"])
    if has("trong", "khoi") and has("luong") or has("can") and has("nang"):
        return _gen_val_for_kind(fk, "weight")
    if (starts("so_") or starts("thanh_")) and has("tien", "thue", "phi") and not has("ma", "hieu", "tai"):
        return fk.money(rng.randint(50, 90000) * 1000)
    if starts("so_") and has("luong", "kien", "nguoi", "ngay", "gio", "lan", "tin", "phut", "ban", "tang", "phong", "thanh", "tin", "buoi", "quyen", "trang", "mau", "tiet", "cho", "dem", "giuong", "mam", "tin", "tin_chi", "tien_chi"):
        return str(rng.randint(1, 40))
    if has("tin") and has("chi"):
        return str(rng.randint(10, 24))
    head = k.split("_")[0]
    if head in _MONEY_HEADS or starts("so_tien", "so_du", "muc_luong", "muc_phat", "gia_tri", "kinh_phi", "chiet_khau", "phu_cap", "phu_thu", "thu_nhap", "hoc_phi", "thuc_linh", "tam_ung", "tien_", "chi_phi", "tong_cong", "tong_tien", "tong_gia", "tong_vien", "tong_hoc", "tong_cuoc", "tong_thu", "tong_gia_tri", "tong_phat", "tong_so_tien", "lai_suat") and not starts("tien_ich", "tien_do", "tien_hanh", "tien_su", "ngay", "hinh_thuc", "loai_tien", "phuong_thuc", "ma_", "gia_han", "ke_toan", "thue_suat", "lai_suat", "luong_"):
        return fk.money(rng.randint(50, 90000) * 1000)
    if starts("ho_ten", "ho_va_ten", "ten_nguoi", "ten_chu", "ten_khach", "ten_hanh", "ten_hoc", "ten_sinh", "ten_ung", "ten_doc", "ten_benh") or starts("nguoi_") and not has("thu", "ho", "huong") and "so_" not in k:
        return fk.full_name()
    if starts("nguoi", "ben_", "ke_toan", "giam_doc", "chu_", "thu_quy", "thu_kho", "bac_si", "giao_vien", "huan_luyen", "ky_thuat", "ban_", "tai_xe", "can_bo", "giao_dich", "thu_ngan", "hieu_truong", "truong_", "chi_huy", "dang_kiem", "cong_chung", "thu_ky", "giam_dinh", "ky_su", "nhan_vien", "dieu_tra", "huong_dan_vien"):
        return fk.full_name()
    if starts("dia_chi", "noi_cu", "noi_o", "noi_tam", "noi_thuong", "que_quan", "dia_diem", "tru_so", "dia_chi"):
        return fk.address(short=rng.random() < 0.5)
    if starts("noi_sinh", "noi_cap", "noi_dang_ky", "noi_nhan", "noi_nop", "co_quan", "don_vi", "cong_ty", "ten_cong_ty", "ten_doanh", "nha_thau", "chu_dau", "nha_cung", "nha_thuoc", "benh_vien", "truong_"):
        return rng.choice([fk.company_name(), "Ủy ban nhân dân phường", "Sở Kế hoạch và Đầu tư", "Công an quận"])
    if starts("ma_", "so_hieu", "so_hop", "so_phieu", "so_quyet", "so_van", "so_ma", "so_serie", "so_sri", "so_se", "so_khung", "so_may", "so_the", "so_giay", "so_ho", "so_bien", "so_cong", "so_dang", "so_vao", "so_cong_chung", "so_") or has("seri", "imei", "model"):
        return fk.doc_code(rng.choice(["HS", "PH", "BB", "TB", "CT", "GP", "KH", "HD"]))
    if starts("ghi_chu", "ly_do", "noi_dung", "mo_ta", "yeu_cau", "kien_nghi", "nhan_xet", "ket_luan", "dien_giai", "y_kien", "de_xuat", "luu_y", "cam_ket", "dieu_khoan", "bien_phap", "huong_xu", "tinh_trang", "nguyen_nhan"):
        return rng.choice(_NOTE_POOL)
    if starts("nam_", "nam_sinh", "nam_san", "nam_hoc", "nam_tot", "nien"):
        return str(rng.randint(1975, 2026)) if not starts("nam_hoc", "nien") else f"{rng.randint(2020, 2025)}-{rng.randint(2021, 2026)}"
    if starts("gioi_tinh"):
        return rng.choice(["Nam", "Nữ"])
    if starts("quoc_tich"):
        return rng.choice(["Việt Nam", "Việt Nam", "Hàn Quốc", "Nhật Bản"])
    if starts("dan_toc"):
        return rng.choice(["Kinh", "Tày", "Hoa", "Khmer"])
    if starts("don_vi_tinh", "dvt", "don_vi_do") or k in {"don_vi", "don_vi_tinh"}:
        return rng.choice(["Cái", "Bộ", "Hộp", "Kg", "Mét", "Lô"])
    return rng.choice(_TEXT_POOL)


def _col_value(label: str, fk: ViFaker, rng: random.Random) -> str:
    v = _value_for(label, fk, rng, in_table=True)
    return v


def _all_labels() -> list[str]:
    out: list[str] = []
    for t in BANK.values():
        out += _split(t["fields"]) + _split(t["cols"]) + _split(t["tables"])
    return out


def label_bank_stats() -> dict[str, Any]:
    labs = _all_labels()
    return {
        "topics": len(BANK),
        "labels_total": len(labs),
        "distinct_labels": len(set(labs)),
        "distinct_keys": len({normalize_key(x) for x in labs}),
    }


def _pick_least_used(pool: list[str], n: int, usage: Counter, rng: random.Random, taken_keys: set[str]) -> list[str]:
    cand = [x for x in pool if normalize_key(x) not in taken_keys]
    rng.shuffle(cand)
    cand.sort(key=lambda x: usage[x])
    chosen: list[str] = []
    for x in cand:
        nk = normalize_key(x)
        if not nk or nk in taken_keys:
            continue
        chosen.append(x)
        taken_keys.add(nk)
        if len(chosen) >= n:
            break
    return chosen


def _header_quotas(n: int) -> list[str]:
    """Exact quotas: 60% header+title, 17% header+title+footer, 12% title only, 10% none (remainder -> header+title)."""
    n_htf = round(n * 0.17)
    n_t = round(n * 0.12)
    n_none = round(n * 0.10)
    n_ht = n - n_htf - n_t - n_none
    return ["ht"] * n_ht + ["htf"] * n_htf + ["t"] * n_t + ["none"] * n_none


def build_spec(topic: str, kind: str, fk: ViFaker, rng: random.Random, usage: Counter, idx: int) -> tuple[DocumentSpec, list[str]]:
    b = BANK[topic]
    n_labels = rng.randint(6, 14)
    has_table = rng.random() < 0.40
    taken: set[str] = {"header_info", "document_title", "footer_note"}
    tbl = None
    printed: list[str] = []

    n_cols = 0
    if has_table:
        n_cols = rng.randint(3, 5)
        n_cols = min(n_cols, n_labels - 3)
        n_cols = max(n_cols, 2)
    cols = _pick_least_used(_split(b["cols"]), n_cols, usage, rng, taken) if has_table else []
    if has_table and len(cols) >= 2:
        title_vn = _pick_least_used(_split(b["tables"]), 1, usage, rng, taken)[0]
        n_rows = rng.randint(2, 5)
        rows = [[_col_value(c, fk, rng) for c in cols] for _ in range(n_rows)]
        tbl = TableSpec(
            title_vn=title_vn,
            part1_key=normalize_key(title_vn),
            columns=[(c, normalize_key(c)) for c in cols],
            rows=rows,
        )
        printed += [title_vn] + cols
    n_flat = max(3, n_labels - len(cols))
    flat_labels = _pick_least_used(_split(b["fields"]), n_flat, usage, rng, taken)
    fields: list[FieldItem] = []
    non_null = 0
    for i, lbl in enumerate(flat_labels):
        val = _value_for(lbl, fk, rng)
        is_empty = rng.random() < 0.18 and (non_null >= 2 or i > 0)
        if is_empty:
            fields.append(FieldItem(lbl, None, normalize_key(lbl), fk.empty_placeholder()))
        else:
            fields.append(FieldItem(lbl, val, normalize_key(lbl)))
            non_null += 1
    printed += flat_labels

    title = rng.choice(b["titles"]) if kind != "none" else ""
    header = None
    if kind in ("ht", "htf"):
        header = f"{fk.company_name()} {fk.address(short=True)}"
    footer = rng.choice(_FOOTERS) if kind == "htf" else None
    if kind == "none":
        title = ""

    spec = DocumentSpec(
        domain=DOMAIN,
        domain_group="p2_labels",
        difficulty="L2",
        preferred_themes=[],
        document_title=title,
        header_info=header,
        flat_fields=fields,
        table=tbl,
        footer_note=footer,
        ignored_slogan=fk.slogan() if rng.random() < 0.15 else None,
        ignored_page_num=fk.page_number() if rng.random() < 0.15 else None,
        challenges=["open_vocab_labels", "label_transliteration", f"topic:{topic}"],
        split="train",
    )
    if kind == "t":
        spec.header_info = None
    return spec, printed


def generate_p2_labels(
    out_dir: str | Path = "data/p2_labels",
    n_docs: int = 500,
    seed: int = 20180,
    use_playwright: bool = True,
    check_no_leak_against: list[str | Path] | None = None,
) -> dict[str, Any]:
    out_path = Path(out_dir)
    img_dir = out_path / "images"
    clean_dir = out_path / "images_clean"
    img_dir.mkdir(parents=True, exist_ok=True)
    clean_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    fk = ViFaker(seed=seed + 11, split="train")
    augmentor = DocumentAugmentor(seed=seed + 22, rotation_prob=0.0)
    topics = sorted(BANK)
    kinds = _header_quotas(n_docs)
    rng.shuffle(kinds)
    # even topic coverage
    topic_seq = [topics[i % len(topics)] for i in range(n_docs)]
    rng.shuffle(topic_seq)

    usage: Counter = Counter()
    rows: list[dict[str, Any]] = []
    theme_counts: Counter = Counter()
    topic_counts: Counter = Counter()
    layout_counts: Counter = Counter()
    kind_counts: Counter = Counter()
    sample_labels: dict[str, list[str]] = {}

    # Georgia detaches stacked Vietnamese accents on Windows ("Kê´ hoạch"), which would teach wrong letters.
    templates._VN_FONTS_SERIF[:] = [f for f in templates._VN_FONTS_SERIF if "Georgia" not in f]
    with HtmlRenderer(use_playwright=use_playwright) as renderer:
        for i in range(n_docs):
            topic = topic_seq[i]
            kind = kinds[i]
            spec, printed = build_spec(topic, kind, fk, rng, usage, i)
            for lbl in printed:
                usage[lbl] += 1
            theme = ALL_THEMES[i % len(ALL_THEMES)] if rng.random() < 0.7 else rng.choice(ALL_THEMES)
            clean_img, theme_used = renderer.render(spec, rng=rng, theme=theme, diverse_layout=True)
            # No hard degradation: letters must stay readable for letter-level learning.
            dirty_img, meta = augmentor.augment(clean_img, allow_hard_rotation=False)
            clean_file = clean_dir / f"p2lab_clean_{i:05d}.jpg"
            dirty_file = img_dir / f"p2lab_{i:05d}.jpg"
            clean_img.save(clean_file, format="JPEG", quality=94)
            dirty_img.save(dirty_file, format="JPEG", quality=92)

            ch = list(dict.fromkeys(list(spec.challenges) + [f"theme:{theme_used}", f"layout_kind:{kind}"] + list(meta["applied"])))
            rec = _make_record_for_spec(
                sample_id=f"p2lab_{i:05d}_p2",
                task="part2_schema_induction",
                spec=spec,
                img_path=dirty_file,
                clean_image_path=clean_file,
                rng=rng,
                challenges=ch,
                source=SOURCE,
            )
            rec["domain"] = f"p2_labels_{topic}"
            rec["domain_group"] = "p2_labels"
            rows.append(rec)
            theme_counts[theme_used] += 1
            topic_counts[topic] += 1
            kind_counts[kind] += 1
            layout_counts[("table" if spec.table else "flat") + "/" + theme_used] += 1
            sample_labels[rec["sample_id"]] = printed
        backend = renderer.backend_used

    if check_no_leak_against:
        _assert_no_val_leakage(rows, check_no_leak_against)

    raw_path = out_path / "raw.jsonl"
    with raw_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # sidecar: printed labels per row, used by tests/inspection
    (out_path / "printed_labels.json").write_text(json.dumps(sample_labels, ensure_ascii=False, indent=0), encoding="utf-8")

    used = Counter(l for ls in sample_labels.values() for l in ls)
    keys_used = {normalize_key(l) for l in used}
    uses = sorted(used.values())
    summary = {
        "out_dir": out_path.as_posix(),
        "renderer_backend": backend,
        "seed": seed,
        "rows": len(rows),
        "paired_clean": sum(1 for r in rows if r.get("clean_image_path")),
        "distinct_labels": len(used),
        "distinct_keys": len(keys_used),
        "label_uses_total": sum(used.values()),
        "label_uses_min_median_max": [uses[0], uses[len(uses) // 2], uses[-1]],
        "bank": label_bank_stats(),
        "topics": len(topic_counts),
        "topic_counts": dict(sorted(topic_counts.items())),
        "theme_counts": dict(sorted(theme_counts.items())),
        "layout_counts": dict(sorted(layout_counts.items())),
        "header_title_footer_mix": {
            "header+title": kind_counts["ht"], "header+title+footer": kind_counts["htf"],
            "title_only": kind_counts["t"], "none": kind_counts["none"],
        },
        "rows_with_table": sum(1 for r in rows if any(isinstance(v, list) for v in json.loads(r["ground_truth_json"]).values())),
        "leak_check_against": [Path(p).as_posix() for p in (check_no_leak_against or [])],
        "leak_check": "passed" if check_no_leak_against else "not_run",
    }
    (out_path / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate the Part-2 label-transliteration dataset.")
    ap.add_argument("--out-dir", default="data/p2_labels")
    ap.add_argument("--n-docs", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20180)
    ap.add_argument("--no-playwright", action="store_true")
    ap.add_argument("--check-no-leak-against", nargs="+", default=None)
    args = ap.parse_args()
    s = generate_p2_labels(
        out_dir=args.out_dir,
        n_docs=args.n_docs,
        seed=args.seed,
        use_playwright=not args.no_playwright,
        check_no_leak_against=args.check_no_leak_against,
    )
    print(json.dumps(s, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
