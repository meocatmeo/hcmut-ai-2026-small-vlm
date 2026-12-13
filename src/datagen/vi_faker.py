"""Self-contained Vietnamese realistic fake data generator with train/val entity splitting."""

from __future__ import annotations

import random
import unicodedata
from dataclasses import dataclass, field
from typing import Sequence, TypeVar

T = TypeVar("T")

_LAST_NAMES = [
    "Nguyễn", "Trần", "Lê", "Phạm", "Hoàng", "Huỳnh", "Phan", "Vũ", "Võ", "Đặng",
    "Bùi", "Đỗ", "Hồ", "Ngô", "Dương", "Lý", "Đinh", "Trịnh", "Đoàn", "Tạ",
    "Lưu", "Trương", "Mai", "Lâm",
]
_MIDDLE_NAMES = [
    "Văn", "Thị", "Hoàng", "Minh", "Quốc", "Thanh", "Ngọc", "Hữu", "Đức", "Gia",
    "Anh", "Xuân", "Phương", "Tấn", "Bảo", "Nhật", "Kim", "Thùy",
]
_FIRST_NAMES = [
    "An", "Bình", "Cường", "Dũng", "Duyên", "Giang", "Hà", "Hải", "Hạnh", "Hiếu",
    "Hùng", "Huy", "Khánh", "Khoa", "Lan", "Linh", "Long", "Mai", "Minh", "Nam",
    "Ngân", "Nghĩa", "Nhung", "Phúc", "Phương", "Quân", "Quỳnh", "Sơn", "Tâm",
    "Thảo", "Thịnh", "Thư", "Trang", "Trí", "Trung", "Tú", "Tuấn", "Uyên", "Vinh", "Vy",
]

_COMPANY_PREFIXES = [
    "CÔNG TY TNHH", "CÔNG TY CỔ PHẦN", "CÔNG TY TNHH MTV", "DOANH NGHIỆP TƯ NHÂN",
]
# Disjoint from BTC Golden Samples ("BẤT ĐỘNG SẢN SÀI GÒN" excluded)
_COMPANY_CORES = [
    # Train slice (~75%)
    "THƯƠNG MẠI DỊCH VỤ MINH AN", "CÔNG NGHỆ BÁCH KHOA", "VẬN TẢI PHƯƠNG NAM",
    "XÂY DỰNG ĐẠI PHÁT", "THỰC PHẨM HÒA BÌNH", "DƯỢC PHẨM TÂM ĐỨC",
    "THIẾT BỊ Y TẾ GIA ĐỊNH", "LOGISTICS TÂN CẢNG", "TÀI CHÍNH HƯNG THỊNH",
    "GIẢI PHÁP SỐ LẠC VIỆT", "THƯƠNG MẠI Á CHÂU", "CƠ KHÍ ĐÔNG Á",
    "NỘI THẤT HOÀNG GIA", "DỊCH VỤ VIỄN THÔNG NAM VIỆT", "ĐIỆN TỬ TIÊN PHONG",
    "KỸ THUẬT MÔI TRƯỜNG XANH", "THƯƠNG MẠI TÂN BÌNH", "VẬT LIỆU XÂY DỰNG AN LỘC",
    "CÔNG NGHỆ SINH HỌC BÌNH AN", "DU LỊCH LỮ HÀNH VIỆT MỸ", "XUẤT NHẬP KHẨU CỬU LONG",
    # Val unseen slice (~25%)
    "TƯ VẤN ĐẦU TƯ PHÚ MỸ HƯNG", "KỸ THUẬT TỰ ĐỘNG HÓA HẢI ÂU", "THƯƠNG MẠI THỦ ĐÔ XANH",
    "DỊCH VỤ KHO BÃI MIỀN TÂY", "CÔNG NGHỆ ĐÁM MÂY SÔNG HỒNG", "SẢN XUẤT BAO BÌ TRƯỜNG THÀNH",
    "NÔNG SẢN XUẤT KHẨU ĐỒNG NAI",
]
_RETAIL_STORES = [
    # Train slice
    "SIÊU THỊ MINH AN", "CỬA HÀNG TIỆN LỢI BÁCH HÓA XANH", "TIỆM CÀ PHÊ PHỐ XƯA",
    "NHÀ SÁCH TRI THỨC", "SIÊU THỊ CO.OP MINI", "CỬA HÀNG ĐẶC SẢN MIỀN NAM",
    "QUÁN ĂN GIA ĐÌNH NGỌC LAN", "TRÀ SỮA PHÚC AN", "BÁCH HÓA GIA ĐÌNH 24H",
    "TIỆM BÁNH MÌ NGỌT HẠNH PHÚC", "SIÊU THỊ WINMART+", "CỬA HÀNG TẠP HÓA HÒA LỢI",
    # Val unseen slice
    "SIÊU THỊ SATRAFOODS QUẬN 5", "NHÀ SÁCH PHƯƠNG NAM", "CỬA HÀNG NÔNG SẢN SẠCH ĐÀ LẠT",
    "TRẠM DỪNG CHÂN BẾN TRE",
]
_HOSPITALS = [
    # Train slice
    "BỆNH VIỆN ĐẠI HỌC Y DƯỢC TP.HCM", "PHÒNG KHÁM ĐA KHOA TÂM AN",
    "BỆNH VIỆN CHỢ RẪY - CƠ SỞ 2", "BỆNH VIỆN QUÂN Y 175", "PHÒNG KHÁM ĐA KHOA HOÀN MỸ",
    "BỆNH VIỆN NHÂN DÂN 115", "PHÒNG KHÁM Y KHOA QUỐC TẾ HẠNH PHÚC",
    "BỆNH VIỆN ĐA KHOA KHU VỰC THỦ ĐỨC", "TRUNG TÂM Y KHOA MEDIC HÒA HẢO",
    # Val unseen slice
    "BỆNH VIỆN NHI ĐỒNG THÀNH PHỐ", "PHÒNG KHÁM ĐA KHOA AN BÌNH",
    "BỆNH VIỆN HỮU NGHỊ VIỆT ĐỨC",
]
_UNIVERSITIES = [
    # Train slice
    "TRƯỜNG ĐẠI HỌC BÁCH KHOA - ĐHQG-HCM", "TRƯỜNG ĐẠI HỌC KHOA HỌC TỰ NHIÊN",
    "HỌC VIỆN CÔNG NGHỆ BƯU CHÍNH VIỄN THÔNG", "TRƯỜNG ĐẠI HỌC KINH TẾ TP.HCM",
    "TRƯỜNG ĐẠI HỌC CÔNG NGHỆ THÔNG TIN", "TRƯỜNG ĐẠI HỌC SƯ PHẠM KỸ THUẬT TP.HCM",
    "TRƯỜNG ĐẠI HỌC TÔN ĐỨC THẮNG",
    # Val unseen slice
    "TRƯỜNG ĐẠI HỌC CẦN THƠ", "TRƯỜNG ĐẠI HỌC BÁCH KHOA HÀ NỘI",
    "TRƯỜNG ĐẠI HỌC GIAO THÔNG VẬN TẢI",
]
_BANKS = [
    # Train slice
    "NGÂN HÀNG TMCP NGOẠI THƯƠNG VIỆT NAM (VIETCOMBANK)",
    "NGÂN HÀNG TMCP CÔNG THƯƠNG VIỆT NAM (VIETINBANK)",
    "NGÂN HÀNG TMCP Á CHÂU (ACB)",
    "NGÂN HÀNG TMCP KỸ THƯƠNG VIỆT NAM (TECHCOMBANK)",
    "NGÂN HÀNG TMCP ĐẦU TƯ VÀ PHÁT TRIỂN (BIDV)",
    "NGÂN HÀNG TMCP QUÂN ĐỘI (MB BANK)",
    "NGÂN HÀNG TMCP VIỆT NAM THỊNH VƯỢNG (VPBANK)",
    # Val unseen slice
    "NGÂN HÀNG TMCP SÀI GÒN THƯƠNG TÍN (SACOMBANK)",
    "NGÂN HÀNG TMCP TIÊN PHONG (TPBANK)",
    "NGÂN HÀNG TMCP PHÁT TRIỂN TP.HCM (HDBANK)",
]

_STREETS = [
    # Train slice
    "Lê Lợi", "Lý Thường Kiệt", "Tô Hiến Thành", "Điện Biên Phủ",
    "Cách Mạng Tháng 8", "Võ Văn Ngân", "Nguyễn Thị Minh Khai", "Phan Đăng Lưu",
    "Trần Hưng Đạo", "Hoàng Diệu", "Nguyễn Trãi", "Hai Bà Trưng", "Phạm Văn Đồng",
    "Lê Văn Sỹ", "Nguyễn Văn Cừ", "Võ Thị Sáu", "Đinh Tiên Hoàng", "Ba Tháng Hai",
    # Val unseen slice
    "Hoàng Văn Thụ", "Phan Xích Long", "Lạc Long Quân", "Kha Vạn Cân",
    "Trần Phú", "Nguyễn Văn Linh",
]
_DISTRICTS_CITIES = [
    # Train slice
    ("Phường Bến Nghé", "Quận 1", "TP.HCM"),
    ("Phường 14", "Quận 10", "TP.HCM"),
    ("Phường Linh Trung", "TP. Thủ Đức", "TP.HCM"),
    ("Phường 6", "Quận 3", "TP.HCM"),
    ("Phường Tân Phong", "Quận 7", "TP.HCM"),
    ("Phường Tràng Tiền", "Quận Hoàn Kiếm", "Hà Nội"),
    ("Phường Dịch Vọng", "Quận Cầu Giấy", "Hà Nội"),
    ("Phường Thạch Thang", "Quận Hải Châu", "Đà Nẵng"),
    ("Phường Xuân Khánh", "Quận Ninh Kiều", "Cần Thơ"),
    ("Phường Bến Thành", "Quận 1", "TP.HCM"),
    ("Phường 25", "Quận Bình Thạnh", "TP.HCM"),
    ("Phường Hiệp Phú", "TP. Thủ Đức", "TP.HCM"),
    # Val unseen slice
    ("Phường 12", "Quận Tân Bình", "TP.HCM"),
    ("Phường Tân Định", "Quận 1", "TP.HCM"),
    ("Phường Cát Lái", "TP. Thủ Đức", "TP.HCM"),
    ("Phường Mỹ Đình 1", "Quận Nam Từ Liêm", "Hà Nội"),
]

# Disjoint from BTC Golden Samples ("Cà phê sữa đá", "Bánh mì thịt" excluded)
_RETAIL_ITEMS = [
    # Train slice (16 items)
    ("Trà đen macchiato", "Ly", 39000),
    ("Bánh bao xá xíu", "Cái", 22000),
    ("Sữa tươi tiệt trùng", "Hộp", 15000),
    ("Nước suối Aquafina 500ml", "Chai", 8000),
    ("Trà đào cam sả", "Ly", 45000),
    ("Mì gói Hảo Hảo tôm chua cay", "Gói", 5000),
    ("Gạo ST25 túi 5kg", "Túi", 165000),
    ("Dầu ăn Neptune 1L", "Chai", 58000),
    ("Bánh quy bơ Danisa", "Hộp", 145000),
    ("Nước mắm Nam Ngư 750ml", "Chai", 42000),
    ("Sữa chua uống Yakult lốc 5", "Lốc", 26000),
    ("Nước tương Maggi 700ml", "Chai", 31000),
    ("Trà xanh Không Độ 455ml", "Chai", 11000),
    ("Bột giặt OMO Matic 3.6kg", "Túi", 189000),
    ("Kem đánh răng Colgate 225g", "Tuýp", 44000),
    ("Đường tinh luyện Biên Hòa 1kg", "Gói", 29000),
    # Val unseen slice (6 items)
    ("Matcha latte đá xay", "Ly", 52000),
    ("Xúc xích tiệt trùng Vissan", "Gói", 32000),
    ("Nước yến sào Khánh Hòa", "Lon", 48000),
    ("Dầu gội Clear mát lạnh 630g", "Chai", 159000),
    ("Bánh flan caramel truyền thống", "Hộp", 18000),
    ("Cà phê hòa tan G7 hộp 18 gói", "Hộp", 64000),
]

_B2B_ITEMS = [
    # Train slice
    ("Giấy in A4 Double A 80gsm", "Ram", 75000),
    ("Mực in laser HP 85A chính hãng", "Hộp", 1250000),
    ("Dịch vụ bảo trì hệ thống mạng", "Gói", 3500000),
    ("Thiết bị chuyển mạch Switch 24 cổng", "Cái", 4200000),
    ("Cáp mạng Cat6 UTP (cuộn 305m)", "Cuộn", 2400000),
    ("Bàn làm việc gỗ công nghiệp 1m4", "Cái", 1850000),
    ("Ghế xoay văn phòng lưới lưng cao", "Cái", 1450000),
    ("Bóng đèn LED tuýp 1m2 18W", "Bóng", 95000),
    ("Ổ cứng SSD NVMe 1TB Samsung", "Chiếc", 2150000),
    ("Bộ lưu điện UPS Santak 1000VA", "Bộ", 2650000),
    ("Phần mềm kế toán bản quyền 1 năm", "Gói", 4800000),
    ("Bìa còng F4 Thiên Long", "Cái", 45000),
    # Val unseen slice
    ("Màn hình Dell UltraSharp 24 inch", "Chiếc", 5450000),
    ("Máy quét mã vạch Zebra 2D", "Bộ", 1950000),
    ("Tủ hồ sơ sắt văn phòng 2 cánh", "Cái", 3100000),
    ("Dịch vụ thuê máy chủ GPU tháng", "Tháng", 7500000),
]

_MEDS = [
    # Train slice
    ("Paracetamol 500mg", "Viên", 1500, "Ngày uống 2 lần, mỗi lần 1 viên sau ăn"),
    ("Amoxicillin 500mg", "Viên", 3000, "Sáng 1 viên, chiều 1 viên sau ăn"),
    ("Vitamin C 500mg", "Viên", 2000, "Ngày uống 1 viên buổi sáng"),
    ("Omeprazol 20mg", "Viên", 4000, "Uống 1 viên trước ăn sáng 30 phút"),
    ("Cefuroxim 500mg", "Viên", 8500, "Ngày uống 2 lần, mỗi lần 1 viên"),
    ("Oresol 27.9g", "Gói", 5000, "Pha 1 gói với 1 lít nước sôi để nguội"),
    ("Cetirizin 10mg", "Viên", 2500, "Uống 1 viên buổi tối trước khi ngủ"),
    ("Acetylcystein 200mg", "Gói", 4500, "Hòa tan 1 gói trong nước, ngày 2 lần"),
    ("Berberin 100mg", "Viên", 1200, "Uống 2 viên/lần, ngày 2 lần sau ăn"),
    # Val unseen slice
    ("Azithromycin 500mg", "Viên", 11000, "Uống 1 viên/ngày trong 3 ngày"),
    ("Esomeprazol 40mg", "Viên", 9000, "Uống 1 viên trước bữa sáng"),
    ("Dung dịch nước muối sinh lý 0.9%", "Chai", 12000, "Rửa mũi ngày 2-3 lần"),
]

_LAB_TESTS = [
    # Train slice
    ("Glucose (Đường huyết đói)", "5.2", "mmol/L", "3.9 - 6.4"),
    ("Cholesterol toàn phần", "4.8", "mmol/L", "< 5.2"),
    ("Triglyceride", "1.4", "mmol/L", "< 1.7"),
    ("AST (GOT)", "26", "U/L", "< 37"),
    ("ALT (GPT)", "29", "U/L", "< 40"),
    ("Creatinine", "84", "umol/L", "62 - 106"),
    ("Hemoglobin (Hb)", "142", "g/L", "130 - 170"),
    ("Bạch cầu (WBC)", "6.8", "G/L", "4.0 - 10.0"),
    ("Acid Uric", "340", "umol/L", "200 - 420"),
    # Val unseen slice
    ("HbA1c", "5.5", "%", "4.0 - 6.2"),
    ("HDL-Cholesterol", "1.35", "mmol/L", "> 1.03"),
    ("Tiểu cầu (PLT)", "245", "G/L", "150 - 400"),
]

_COURSES = [
    # Train slice
    ("CO3001", "Công nghệ Phần mềm", "3", "8.5"),
    ("CO3005", "Nguyên lý Ngôn ngữ Lập trình", "4", "8.0"),
    ("CO3093", "Mạng Máy tính", "3", "9.0"),
    ("CO3061", "Nhập môn Trí tuệ Nhân tạo", "3", "9.2"),
    ("CO2013", "Hệ Cơ sở Dữ liệu", "4", "7.8"),
    ("MT2013", "Xác suất và Thống kê", "4", "8.4"),
    ("CO3109", "Thị giác Máy tính", "3", "9.5"),
    ("CO2039", "Lập trình Nâng cao", "3", "8.2"),
    ("CO3011", "Quản lý Dự án Phần mềm", "3", "8.8"),
    ("CO3091", "Học máy", "3", "9.1"),
    # Val unseen slice
    ("CO3115", "Xử lý Ngôn ngữ Tự nhiên", "3", "8.9"),
    ("CO3033", "Bảo mật Hệ thống Thông tin", "3", "8.7"),
    ("CO2017", "Hệ điều hành", "3", "7.9"),
    ("CO3083", "Mật mã và An ninh mạng", "3", "8.6"),
]

_WAREHOUSE_ITEMS = [
    # Train slice
    ("Thép hộp vuông 40x40x1.4mm", "Cây", 195000),
    ("Xi măng Hà Tiên PCB40", "Bao", 92000),
    ("Sơn nước nội thất 18L", "Thùng", 1350000),
    ("Ống nhựa PVC phi 60", "Ống", 115000),
    ("Gạch men lát nền 60x60", "Hộp", 240000),
    ("Dây điện Cadivi 2x2.5", "Cuộn", 1680000),
    ("Tôn lạnh mạ màu 0.45mm", "Tấm", 285000),
    ("Bản lề inox 304 loại dày", "Bộ", 85000),
    ("Ván ép phủ phim 18mm", "Tấm", 390000),
    # Val unseen slice
    ("Máy khoan cầm tay Bosch 650W", "Chiếc", 1420000),
    ("Keo dán gạch Weber 25kg", "Bao", 245000),
    ("Đèn pha LED ngoài trời 100W", "Bộ", 480000),
]

_SLOGANS = [
    "Cảm ơn quý khách!",
    "Cảm ơn quý khách và hẹn gặp lại!",
    "Hân hạnh được phục vụ quý khách!",
    "Sự hài lòng của bạn là thành công của chúng tôi.",
    "Kính chúc quý khách một ngày tốt lành!",
    "Phục vụ tận tâm - Chất lượng hàng đầu.",
    "Cảm ơn sự tin tưởng của quý đối tác!",
    "Luôn đồng hành cùng bạn trên mọi chặng đường.",
    "Chất lượng tạo nên uy tín.",
    "Cam kết chính hãng 100%.",
]

_FOOTER_NOTES = [
    "Chứng từ có giá trị đối chiếu trong vòng 30 ngày kể từ ngày phát hành.",
    "Mọi sai sót xin vui lòng phản hồi qua tổng đài CSKH trong 7 ngày.",
    "Đã kiểm tra và xác nhận thông tin hợp lệ theo quy định hiện hành.",
    "Vui lòng xuất trình phiếu này khi đến làm thủ tục tiếp theo.",
    "Bản in điện tử không cần đóng dấu khi tra cứu mã chứng từ trực tuyến.",
    "Hồ sơ được lưu trữ điện tử tại phòng lưu trữ của đơn vị.",
    "Xin lưu ý giữ nguyên hiện trạng tem niêm phong khi bảo hành.",
    "Thông tin có hiệu lực kể từ thời điểm ký xác nhận.",
]

_WATERMARKS = [
    "BẢN SAO", "SAO Y BẢN CHÍNH", "ĐÃ THANH TOÁN", "MẪU THỬ",
    "LƯU NỘI BỘ", "CHÍNH THỨC", "ĐÃ ĐỐI SOÁT", "BẢN GỐC",
]

_EMPTY_PLACEHOLDERS = [
    "..............................",
    "...................",
    "---",
    "",
    "________",
]


def _split_pool(pool: Sequence[T], split: str, train_ratio: float = 0.72) -> list[T]:
    n = len(pool)
    if split == "all" or n < 4:
        return list(pool)
    cut = max(1, min(n - 1, int(round(n * train_ratio))))
    if split == "val":
        return list(pool[cut:])
    return list(pool[:cut])


@dataclass
class ViFaker:
    """Deterministic Vietnamese content generator with strict train/val entity partitioning."""

    seed: int = 42
    split: str = "train"  # "train" | "val" | "all"
    rng: random.Random = field(init=False)

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)

    def full_name(self) -> str:
        return f"{self.rng.choice(_LAST_NAMES)} {self.rng.choice(_MIDDLE_NAMES)} {self.rng.choice(_FIRST_NAMES)}"

    def company_name(self) -> str:
        cores = _split_pool(_COMPANY_CORES, self.split)
        return f"{self.rng.choice(_COMPANY_PREFIXES)} {self.rng.choice(cores)}"

    def retail_store(self) -> str:
        return self.rng.choice(_split_pool(_RETAIL_STORES, self.split))

    def hospital_name(self) -> str:
        return self.rng.choice(_split_pool(_HOSPITALS, self.split))

    def university_name(self) -> str:
        return self.rng.choice(_split_pool(_UNIVERSITIES, self.split))

    def bank_name(self) -> str:
        return self.rng.choice(_split_pool(_BANKS, self.split))

    def address(self, short: bool = False) -> str:
        num = self.rng.randint(1, 560)
        street = self.rng.choice(_split_pool(_STREETS, self.split))
        ward, dist, city = self.rng.choice(_split_pool(_DISTRICTS_CITIES, self.split))
        if short:
            return f"{num} {street}, {dist}, {city}"
        return f"{num} {street}, {ward}, {dist}, {city}"

    def email(self, name: str | None = None) -> str:
        raw = (name or self.full_name()).lower().replace("đ", "d")
        norm = "".join(c for c in unicodedata.normalize("NFD", raw) if unicodedata.category(c) != "Mn")
        slug = ".".join(p for p in norm.split() if p.isalnum()) or "lienhe"
        dom = self.rng.choice(["gmail.com", "company.vn", "outlook.com", "corp.vn"])
        return f"{slug}{self.rng.randint(10, 99)}@{dom}"

    def promo_code(self) -> str:
        prefix = self.rng.choice(["KM", "VIP", "SUMMER", "TET", "MEMBER"])
        return f"{prefix}{self.rng.randint(100, 999)}"

    def mst(self) -> str:
        base = "0" + "".join(str(self.rng.randint(0, 9)) for _ in range(9))
        if self.rng.random() < 0.2:
            return f"{base}-{self.rng.randint(1, 9):03d}"
        return base

    def cccd(self) -> str:
        prefix = self.rng.choice(["079", "001", "048", "092", "075", "077"])
        return prefix + "".join(str(self.rng.randint(0, 9)) for _ in range(9))

    def phone(self) -> str:
        prefix = self.rng.choice(["090", "091", "093", "098", "097", "038", "086", "028"])
        if prefix == "028":
            return f"028-{self.rng.randint(3000, 3999)}{self.rng.randint(1000, 9999)}"
        return prefix + "".join(str(self.rng.randint(0, 9)) for _ in range(7))

    def bank_account(self) -> str:
        length = self.rng.choice([10, 12, 14])
        return "".join(str(self.rng.randint(0, 9)) for _ in range(length))

    def date(self) -> str:
        d = self.rng.randint(1, 28)
        m = self.rng.randint(1, 12)
        y = self.rng.choice([2024, 2025, 2026])
        style = self.rng.choice(["slash", "dash", "vi_words"])
        if style == "slash":
            return f"{d:02d}/{m:02d}/{y}"
        if style == "dash":
            return f"{d:02d}-{m:02d}-{y}"
        return f"Ngày {d:02d} tháng {m:02d} năm {y}"

    def time_hm(self) -> str:
        return f"{self.rng.randint(7, 21):02d}:{self.rng.randint(0, 59):02d}"

    def doc_code(self, prefix: str = "HD") -> str:
        return f"{prefix}-{self.rng.choice([24, 25, 26])}-{self.rng.randint(1001, 9999)}"

    def money(self, amount: int, style: str | None = None) -> str:
        st = style or self.rng.choice(["comma_d", "dot_vnd", "comma_only", "dot_d", "comma_vnd"])
        if st == "comma_d":
            return f"{amount:,} đ"
        if st == "dot_vnd":
            return f"{amount:,}".replace(",", ".") + " VNĐ"
        if st == "dot_d":
            return f"{amount:,}".replace(",", ".") + "đ"
        if st == "comma_vnd":
            return f"{amount:,} VNĐ"
        return f"{amount:,}"

    def empty_placeholder(self) -> str:
        return self.rng.choice(_EMPTY_PLACEHOLDERS)

    def slogan(self) -> str:
        return self.rng.choice(_SLOGANS)

    def footer_note(self) -> str:
        return self.rng.choice(_FOOTER_NOTES)

    def watermark(self) -> str:
        return self.rng.choice(_WATERMARKS)

    def page_number(self) -> str:
        cur = self.rng.randint(1, 3)
        tot = self.rng.randint(cur, 4)
        return self.rng.choice([f"Trang {cur}/{tot}", f"Page {cur} of {tot}"])

    def retail_items(self, n: int) -> list[tuple[str, str, int, int]]:
        pool = _split_pool(_RETAIL_ITEMS, self.split)
        chosen = self.rng.sample(pool, k=min(n, len(pool)))
        return [(name, unit, self.rng.randint(1, 5), price) for name, unit, price in chosen]

    def b2b_items(self, n: int) -> list[tuple[str, str, int, int]]:
        pool = _split_pool(_B2B_ITEMS, self.split)
        chosen = self.rng.sample(pool, k=min(n, len(pool)))
        return [(name, unit, self.rng.randint(1, 10), price) for name, unit, price in chosen]

    def med_items(self, n: int) -> list[tuple[str, str, int, int, str]]:
        pool = _split_pool(_MEDS, self.split)
        chosen = self.rng.sample(pool, k=min(n, len(pool)))
        return [(name, unit, self.rng.randint(6, 20), price, note) for name, unit, price, note in chosen]

    def lab_tests(self, n: int) -> list[tuple[str, str, str, str]]:
        pool = _split_pool(_LAB_TESTS, self.split)
        return self.rng.sample(pool, k=min(n, len(pool)))

    def courses(self, n: int) -> list[tuple[str, str, str, str]]:
        pool = _split_pool(_COURSES, self.split)
        return self.rng.sample(pool, k=min(n, len(pool)))

    def warehouse_items(self, n: int) -> list[tuple[str, str, int, int]]:
        pool = _split_pool(_WAREHOUSE_ITEMS, self.split)
        chosen = self.rng.sample(pool, k=min(n, len(pool)))
        return [(name, unit, self.rng.randint(2, 30), price) for name, unit, price in chosen]
