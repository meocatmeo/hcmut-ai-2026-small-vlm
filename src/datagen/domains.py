"""30 Vietnamese document domains & deterministic Hybrid Rulebook GT/Schema builders."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Any

from src.eval.scorer import normalize_key

from .vi_faker import ViFaker

DOMAIN_GROUPS: dict[str, list[str]] = {
    "thuong_mai_hoa_don": [
        "bien_nhan_dat_coc",
        "sieu_thi_in_nhiet",
        "hoa_don_gtgt",
        "phieu_thu_chi",
        "bao_gia_san_pham",
    ],
    "hanh_chinh_phap_ly": [
        "hop_dong_thue_nha",
        "hop_dong_lao_dong",
        "giay_uy_quyen",
        "bien_ban_ban_giao",
        "don_xin_nghi_phep",
    ],
    "tai_chinh_ngan_hang": [
        "uy_nhiem_chi",
        "giay_nop_tien",
        "sao_ke_giao_dich",
        "thong_bao_cuoc_dien_nuoc",
        "phieu_luong_nhan_vien",
    ],
    "y_te_bao_hiem": [
        "don_thuoc",
        "phieu_ket_qua_xet_nghiem",
        "bang_ke_chi_phi_kcb",
        "giay_ra_vien",
        "giay_chung_nhan_bao_hiem",
    ],
    "giao_duc_nhan_su": [
        "bang_diem_sinh_vien",
        "giay_bao_trung_tuyen",
        "phieu_dang_ky_hoc_phan",
        "chung_chi_dao_tao",
        "phieu_danh_gia_nhan_su",
    ],
    "van_tai_kho_van": [
        "van_don_giao_hang",
        "phieu_xuat_nhap_kho",
        "ve_xe_ve_tau",
        "phieu_dat_phong_khach_san",
        "phieu_bao_hanh_sua_chua",
    ],
}

ALL_DOMAINS: list[str] = [d for ds in DOMAIN_GROUPS.values() for d in ds]

# 5 out-of-domain validation topics (never seen during training when split by unseen val)
UNSEEN_VAL_DOMAINS: set[str] = {
    "bao_gia_san_pham",
    "don_xin_nghi_phep",
    "phieu_luong_nhan_vien",
    "giay_chung_nhan_bao_hiem",
    "phieu_bao_hanh_sua_chua",
}

_TRAIN_TRAP_KEYS: list[tuple[str, str]] = [
    ("bank_swift_code", "string | null"),
    ("branch_code", "string | null"),
    ("approver_name", "string | null"),
    ("iban_number", "string | null"),
    ("tax_authority_code", "string | null"),
    ("audit_reference_id", "string | null"),
    ("internal_pin", "string | null"),
    ("discount_voucher_code", "string | null"),
    ("fax_number", "string | null"),
    ("email", "string | null"),
    ("currency_code", "string | null"),
    ("warehouse_zone", "string | null"),
    ("contract_addendum", "string | null"),
    ("inspector_id", "string | null"),
    ("ma_tra_cuu", "string | null"),
    ("nguoi_phe_duyet", "string | null"),
    ("so_fax", "string | null"),
    ("chi_nhanh_phat_hanh", "string | null"),
    ("ma_khuyen_mai", "string | null"),
    ("ghi_chu_noi_bo", "string | null"),
]

_VAL_TRAP_KEYS: list[tuple[str, str]] = [
    ("cost_center_code", "string | null"),
    ("secondary_phone", "string | null"),
    ("verifier_signature", "string | null"),
    ("vat_registration_no", "string | null"),
    ("customs_declaration_id", "string | null"),
    ("ma_ho_so_phu", "string | null"),
    ("phong_giao_dich", "string | null"),
    ("nguoi_kiem_soat", "string | null"),
    ("so_tai_khoan_phu", "string | null"),
    ("han_thanh_toan", "string | null"),
]


@dataclass
class FieldItem:
    label_vn: str
    value: str | None
    part1_key: str
    placeholder: str = ".............................."


@dataclass
class NestedSection:
    section_label_vn: str
    part1_key: str
    fields: list[FieldItem]


@dataclass
class TableSpec:
    title_vn: str
    part1_key: str
    columns: list[tuple[str, str]]  # (col_vn, col_en)
    rows: list[list[str]]
    total_label_vn: str | None = None
    total_part1_key: str | None = None
    total_value_str: str | None = None
    is_total_valid: bool | None = None
    arithmetic_scratchpad: str | None = None


@dataclass
class DocumentSpec:
    domain: str
    domain_group: str
    difficulty: str
    preferred_themes: list[str]
    document_title: str
    header_info: str | None = None
    header_labeled_fields: list[FieldItem] = field(default_factory=list)
    flat_fields: list[FieldItem] = field(default_factory=list)
    nested_sections: list[NestedSection] = field(default_factory=list)
    table: TableSpec | None = None
    footer_note: str | None = None
    ignored_slogan: str | None = None
    ignored_page_num: str | None = None
    ignored_watermark: str | None = None
    challenges: list[str] = field(default_factory=list)
    split: str = "train"


def _domain_to_group(domain: str) -> str:
    for grp, doms in DOMAIN_GROUPS.items():
        if domain in doms:
            return grp
    raise ValueError(f"Unknown domain: {domain}")


def _maybe_empty(faker: ViFaker, value: str, prob: float = 0.25) -> tuple[str | None, str]:
    if faker.rng.random() < prob:
        return None, faker.empty_placeholder()
    return value, value


_LABEL_SYNONYMS: dict[str, list[str]] = {
    "invoice_num": ["Số HĐ", "Số hóa đơn", "Mã hóa đơn", "Số CT"],
    "receipt_num": ["Số phiếu", "Mã phiếu", "Số biên nhận", "Số chứng từ"],
    "issue_date": ["Ngày lập", "Ngày", "Ngày phát hành", "Ngày CT"],
    "phone": ["SĐT", "SĐT liên hệ", "Điện thoại", "Số điện thoại", "Tel"],
    "customer": ["Khách hàng", "Họ tên khách hàng", "Người mua", "Tên khách hàng"],
    "note": ["Ghi chú", "Chú thích", "Lưu ý"],
    "tax_id": ["MST", "Mã số thuế"],
    "total": ["Tổng cộng", "Tổng tiền", "Tổng thanh toán", "Cộng tiền hàng"],
    "qty_col": ["SL", "Số lượng", "S.Lượng"],
    "price_col": ["Đơn giá", "Đơn giá (VNĐ)", "Đ.Giá"],
    "amount_col": ["Thành tiền", "Thành tiền (VNĐ)", "Tổng dòng"],
    "item_col": ["Tên hàng", "Tên hàng hóa", "Sản phẩm", "Mặt hàng"],
    "full_name": ["Họ và tên", "Họ tên", "Tên"],
}


def _lbl(rng: random.Random, key: str) -> str:
    return rng.choice(_LABEL_SYNONYMS[key])


def _header_text(fk: ViFaker, org_name: str, force: bool = False) -> str | None:
    if not force and fk.rng.random() >= 0.65:
        return None
    sep = "\n" if fk.rng.random() < 0.55 else " "
    return f"{org_name}{sep}{fk.address(short=True)}"


def _corrupt_amount(rng: random.Random, true_total: int) -> int:
    """Create plausible wrong invoice/table totals (both subtle and obvious)."""
    if true_total >= 20000 and rng.random() < 0.5:
        delta = rng.choice([-10000, 10000, -20000, 20000, 50000, -50000])
        cand = max(1000, true_total + delta)
        if cand != true_total:
            return cand
    factor = rng.choice([0.85, 0.9, 1.1, 1.25])
    cand = max(1000, int(round(true_total * factor / 1000.0) * 1000))
    return cand if cand != true_total else true_total + 15000


def _build_arithmetic_table(
    faker: ViFaker,
    title_vn: str,
    part1_key: str,
    items: list[tuple[str, str, int, int]],
    total_label_vn: str = "Tổng cộng",
    total_part1_key: str = "total_amount",
    include_unit_col: bool = False,
    money_style: str | None = None,
) -> TableSpec:
    rng = faker.rng
    st = money_style or rng.choice(["comma_d", "dot_vnd", "comma_only"])
    rows: list[list[str]] = []
    line_totals: list[int] = []

    corrupt_mode = rng.choice(["valid", "valid", "bad_sum", "bad_line"])
    bad_line_idx = rng.randrange(len(items)) if corrupt_mode == "bad_line" else -1

    for idx, (name, unit, qty, unit_price) in enumerate(items):
        line_sum = qty * unit_price
        shown_line_sum = _corrupt_amount(rng, line_sum) if idx == bad_line_idx else line_sum
        line_totals.append(shown_line_sum)
        if include_unit_col:
            rows.append([name, unit, str(qty), faker.money(unit_price, st), faker.money(shown_line_sum, st)])
        else:
            rows.append([name, str(qty), faker.money(unit_price, st), faker.money(shown_line_sum, st)])

    exact_sum = sum(qty * unit_price for _, _, qty, unit_price in items)
    shown_sum_of_lines = sum(line_totals)
    if corrupt_mode == "valid":
        shown_total = exact_sum
        is_valid = True
    elif corrupt_mode == "bad_sum":
        shown_total = _corrupt_amount(rng, shown_sum_of_lines)
        is_valid = False
    else:
        shown_total = exact_sum if rng.random() < 0.5 else shown_sum_of_lines
        is_valid = False

    if include_unit_col:
        cols = [
            (_lbl(rng, "item_col"), "item_name"),
            ("ĐVT", "unit"),
            (_lbl(rng, "qty_col"), "quantity"),
            (_lbl(rng, "price_col"), "unit_price"),
            (_lbl(rng, "amount_col"), "amount"),
        ]
    else:
        cols = [
            (_lbl(rng, "item_col"), "item_name"),
            (_lbl(rng, "qty_col"), "quantity"),
            (_lbl(rng, "price_col"), "unit_price"),
            (_lbl(rng, "amount_col"), "amount"),
        ]

    terms = "+".join(str(qty * up) for _, _, qty, up in items)
    scratch = f"{terms}={exact_sum};doc={shown_total};ok={1 if is_valid else 0}"
    return TableSpec(
        title_vn=title_vn,
        part1_key=part1_key,
        columns=cols,
        rows=rows,
        total_label_vn=total_label_vn,
        total_part1_key=total_part1_key,
        total_value_str=faker.money(shown_total, st),
        is_total_valid=is_valid,
        arithmetic_scratchpad=scratch,
    )


def generate_domain_spec(domain: str, seed: int | None = None, faker: ViFaker | None = None) -> DocumentSpec:
    """Generate a realistic structured DocumentSpec for any of the 30 Vietnamese domains."""
    fk = faker if faker is not None else ViFaker(seed if seed is not None else 42)
    rng = fk.rng
    grp = _domain_to_group(domain)

    slogan = fk.slogan() if rng.random() < 0.6 else None
    page_num = fk.page_number() if rng.random() < 0.5 else None
    watermark = fk.watermark() if rng.random() < 0.35 else None

    if domain == "bien_nhan_dat_coc":
        note_v, note_p = _maybe_empty(fk, rng.choice(["Đã nhận đủ tiền cọc bằng chuyển khoản", "Đặt cọc giữ chỗ 30%", "Thanh toán phần còn lại khi nhận bàn giao"]), 0.5)
        spec = DocumentSpec(
            domain=domain,
            domain_group=grp,
            difficulty="L1",
            preferred_themes=["horizontal_compact_card", "compact_slip", "modern_invoice"],
            document_title=rng.choice(["BIÊN NHẬN ĐẶT CỌC", "PHIẾU ĐẶT CỌC", "GIẤY BIÊN NHẬN TIỀN CỌC"]),
            header_info=_header_text(fk, fk.company_name(), force=False),
            flat_fields=[
                FieldItem(_lbl(rng, "receipt_num"), fk.doc_code("BN"), "receipt_number"),
                FieldItem(_lbl(rng, "issue_date"), fk.date(), "issue_date"),
                FieldItem(_lbl(rng, "customer"), fk.full_name(), "customer_name"),
                FieldItem(_lbl(rng, "phone"), fk.phone(), "customer_phone"),
                FieldItem("Số tiền cọc", fk.money(rng.choice([1000000, 2000000, 3500000, 5000000, 10000000])), "deposit_amount"),
                FieldItem(_lbl(rng, "note"), note_v, "note", note_p),
            ],
            footer_note=fk.footer_note() if rng.random() < 0.45 else None,
            ignored_slogan=slogan,
            ignored_page_num=page_num,
            ignored_watermark=watermark,
        )
    elif domain == "sieu_thi_in_nhiet":
        note_v, note_p = _maybe_empty(fk, rng.choice(["Khách hàng thành viên", "Tích điểm thẻ thành viên", "Xuất hóa đơn điện tử trong ngày"]), 0.4)
        tbl = _build_arithmetic_table(
            fk,
            "Chi tiết hàng hóa",
            "items",
            fk.retail_items(rng.randint(2, 5)),
            total_label_vn=_lbl(rng, "total"),
            money_style=rng.choice(["comma_d", "dot_vnd"]),
        )
        spec = DocumentSpec(
            domain=domain,
            domain_group=grp,
            difficulty="L3",
            preferred_themes=["borderless_pos_receipt", "thermal_pos"],
            document_title=rng.choice(["HÓA ĐƠN BÁN LẺ", "PHIẾU THANH TOÁN", "BIÊN LAI BÁN HÀNG"]),
            header_info=_header_text(fk, fk.retail_store(), force=True),
            header_labeled_fields=[FieldItem(_lbl(rng, "tax_id"), fk.mst(), "tax_id")] if rng.random() < 0.7 else [],
            flat_fields=[
                FieldItem(_lbl(rng, "invoice_num"), fk.doc_code("HD"), "invoice_number"),
                FieldItem(_lbl(rng, "issue_date"), fk.date(), "invoice_date"),
                FieldItem(_lbl(rng, "phone"), fk.phone(), "customer_phone"),
                FieldItem(_lbl(rng, "note"), note_v, "note", note_p),
            ],
            table=tbl,
            footer_note=fk.footer_note() if rng.random() < 0.7 else None,
            ignored_slogan=slogan,
            ignored_page_num=page_num,
            ignored_watermark=watermark,
            challenges=["table_extraction", "arithmetic_check"],
        )
    elif domain == "hoa_don_gtgt":
        tbl = _build_arithmetic_table(
            fk,
            "Chi tiết hàng hóa dịch vụ",
            "items",
            fk.b2b_items(rng.randint(2, 5)),
            total_label_vn="Tổng tiền thanh toán",
            total_part1_key="total_amount",
            include_unit_col=True,
        )
        spec = DocumentSpec(
            domain=domain,
            domain_group=grp,
            difficulty="L4",
            preferred_themes=["modern_invoice", "classic_admin_a4"],
            document_title="HÓA ĐƠN GIÁ TRỊ GIA TĂNG",
            header_labeled_fields=[
                FieldItem("Ký hiệu", f"1C26T{rng.choice(['AA', 'BB', 'CD'])}", "serial_number"),
                FieldItem("Số hóa đơn", f"{rng.randint(100001, 999999)}", "invoice_number"),
            ],
            nested_sections=[
                NestedSection(
                    "Bên bán",
                    "seller",
                    [
                        FieldItem("Đơn vị", fk.company_name(), "company_name"),
                        FieldItem("MST", fk.mst(), "tax_id"),
                        FieldItem("Địa chỉ", fk.address(short=True), "address"),
                    ],
                ),
                NestedSection(
                    "Bên mua",
                    "buyer",
                    [
                        FieldItem("Đơn vị", fk.company_name(), "company_name"),
                        FieldItem("MST", fk.mst(), "tax_id"),
                        FieldItem("Địa chỉ", fk.address(short=True), "address"),
                    ],
                ),
            ],
            flat_fields=[
                FieldItem("Ngày lập", fk.date(), "issue_date"),
                FieldItem("Hình thức thanh toán", rng.choice(["Chuyển khoản", "Tiền mặt", "TM/CK"]), "payment_method"),
            ],
            table=tbl,
            ignored_slogan=slogan,
            ignored_page_num=page_num,
            ignored_watermark=watermark,
            challenges=["table_extraction", "nested_duplicate_labels", "arithmetic_check"],
        )
    elif domain == "phieu_thu_chi":
        is_thu = rng.random() < 0.5
        note_v, note_p = _maybe_empty(fk, "Kèm 02 chứng từ gốc", 0.35)
        spec = DocumentSpec(
            domain=domain,
            domain_group=grp,
            difficulty="L1",
            preferred_themes=["boxed_form", "compact_slip"],
            document_title="PHIẾU THU" if is_thu else "PHIẾU CHI",
            header_info=f"{fk.company_name()} {fk.address(short=True)}",
            header_labeled_fields=[FieldItem("MST", fk.mst(), "tax_id")],
            flat_fields=[
                FieldItem("Số phiếu", fk.doc_code("PT" if is_thu else "PC"), "voucher_number"),
                FieldItem("Ngày", fk.date(), "voucher_date"),
                FieldItem("Họ tên người nộp" if is_thu else "Họ tên người nhận", fk.full_name(), "payer_name"),
                FieldItem("Địa chỉ", fk.address(short=True), "address"),
                FieldItem("Lý do", rng.choice(["Thanh toán tiền hàng", "Tạm ứng công tác", "Thu hồi công nợ"]), "reason"),
                FieldItem("Số tiền", fk.money(rng.randint(500, 15000) * 1000), "amount"),
                FieldItem("Kèm theo", note_v, "attachment", note_p),
            ],
            ignored_slogan=slogan,
            ignored_page_num=page_num,
            ignored_watermark=watermark,
        )
    elif domain == "bao_gia_san_pham":
        tbl = _build_arithmetic_table(
            fk,
            "Danh mục báo giá",
            "items",
            fk.b2b_items(rng.randint(2, 4)),
            total_label_vn="Tổng giá trị báo giá",
            total_part1_key="total_amount",
            include_unit_col=True,
        )
        spec = DocumentSpec(
            domain=domain,
            domain_group=grp,
            difficulty="L3",
            preferred_themes=["modern_invoice"],
            document_title="BẢNG BÁO GIÁ",
            header_info=f"{fk.company_name()} {fk.address(short=True)}",
            header_labeled_fields=[FieldItem("Hotline", fk.phone(), "hotline")],
            flat_fields=[
                FieldItem("Số báo giá", fk.doc_code("BG"), "quote_number"),
                FieldItem("Ngày báo giá", fk.date(), "quote_date"),
                FieldItem("Kính gửi", fk.company_name(), "recipient_company"),
                FieldItem("Người liên hệ", fk.full_name(), "contact_person"),
            ],
            table=tbl,
            footer_note="Báo giá có hiệu lực trong vòng 15 ngày kể từ ngày phát hành.",
            ignored_slogan=slogan,
            ignored_page_num=page_num,
            challenges=["table_extraction", "arithmetic_check"],
        )
    elif domain == "hop_dong_thue_nha":
        note_v, note_p = _maybe_empty(fk, "Thanh toán vào ngày 05 hàng tháng", 0.35)
        spec = DocumentSpec(
            domain=domain,
            domain_group=grp,
            difficulty="L2",
            preferred_themes=["two_column_contract", "vn_quoc_hieu_admin", "classic_admin_a4"],
            document_title="HỢP ĐỒNG THUÊ MẶT BẰNG",
            header_info=_header_text(fk, fk.company_name(), force=True),
            header_labeled_fields=[FieldItem(_lbl(rng, "tax_id"), fk.mst(), "tax_id")],
            flat_fields=[
                FieldItem("Số hợp đồng", fk.doc_code("HDTN"), "contract_number"),
                FieldItem(_lbl(rng, "issue_date"), fk.date(), "sign_date"),
                FieldItem("Giá thuê", fk.money(rng.randint(8, 35) * 1000000), "rent_amount"),
                FieldItem(_lbl(rng, "note"), note_v, "note", note_p),
            ],
            nested_sections=[
                NestedSection(
                    "Bên A",
                    "ben_a",
                    [
                        FieldItem(_lbl(rng, "full_name"), fk.full_name(), "full_name"),
                        FieldItem("CCCD", fk.cccd(), "id_number"),
                        FieldItem(_lbl(rng, "phone"), fk.phone(), "phone"),
                    ],
                ),
                NestedSection(
                    "Bên B",
                    "ben_b",
                    [
                        FieldItem(_lbl(rng, "full_name"), fk.full_name(), "full_name"),
                        FieldItem("CCCD", fk.cccd(), "id_number"),
                        FieldItem(_lbl(rng, "phone"), fk.phone(), "phone"),
                    ],
                ),
            ],
            ignored_page_num=page_num,
            ignored_watermark=watermark,
            challenges=["nested_duplicate_labels"],
        )
    elif domain == "hop_dong_lao_dong":
        spec = DocumentSpec(
            domain=domain,
            domain_group=grp,
            difficulty="L2",
            preferred_themes=["classic_admin_a4", "two_column_contract"],
            document_title="HỢP ĐỒNG LAO ĐỘNG",
            header_info=f"{fk.company_name()} {fk.address(short=True)}",
            header_labeled_fields=[FieldItem("MST", fk.mst(), "tax_id")],
            flat_fields=[
                FieldItem("Số HĐLĐ", fk.doc_code("HDLD"), "contract_number"),
                FieldItem("Ngày hiệu lực", fk.date(), "effective_date"),
                FieldItem("Chức danh", rng.choice(["Kỹ sư AI", "Chuyên viên Kiểm thử", "Kế toán Tổng hợp", "Kỹ sư Phần mềm", "Chuyên viên Phân tích Dữ liệu", "Trưởng nhóm Vận hành"]), "job_title"),
                FieldItem("Mức lương cơ bản", fk.money(rng.randint(12, 30) * 1000000), "base_salary"),
            ],
            nested_sections=[
                NestedSection(
                    "Bên A",
                    "employer",
                    [
                        FieldItem("Người đại diện", fk.full_name(), "representative_name"),
                        FieldItem("SĐT", fk.phone(), "phone"),
                    ],
                ),
                NestedSection(
                    "Bên B",
                    "employee",
                    [
                        FieldItem("Họ và tên", fk.full_name(), "full_name"),
                        FieldItem("CCCD", fk.cccd(), "id_number"),
                        FieldItem("SĐT", fk.phone(), "phone"),
                    ],
                ),
            ],
            ignored_page_num=page_num,
            ignored_watermark=watermark,
            challenges=["nested_duplicate_labels"],
        )
    elif domain == "giay_uy_quyen":
        spec = DocumentSpec(
            domain=domain,
            domain_group=grp,
            difficulty="L2",
            preferred_themes=["classic_admin_a4"],
            document_title="GIẤY ỦY QUYỀN",
            flat_fields=[
                FieldItem("Số hồ sơ", fk.doc_code("UQ"), "document_number"),
                FieldItem("Ngày lập", fk.date(), "issue_date"),
                FieldItem("Nội dung ủy quyền", rng.choice(["Nhận hồ sơ và ký biên bản nghiệm thu", "Đại diện nộp và nhận kết quả hồ sơ hành chính", "Thực hiện giao dịch thanh toán và đối chiếu công nợ", "Thay mặt ký kết hợp đồng cung cấp dịch vụ"]), "authorization_scope"),
                FieldItem("Thời hạn", f"Đến hết {fk.date()}", "valid_until"),
            ],
            nested_sections=[
                NestedSection(
                    "Bên ủy quyền",
                    "principal",
                    [
                        FieldItem("Họ và tên", fk.full_name(), "full_name"),
                        FieldItem("CCCD", fk.cccd(), "id_number"),
                    ],
                ),
                NestedSection(
                    "Bên được ủy quyền",
                    "agent",
                    [
                        FieldItem("Họ và tên", fk.full_name(), "full_name"),
                        FieldItem("CCCD", fk.cccd(), "id_number"),
                    ],
                ),
            ],
            ignored_page_num=page_num,
            challenges=["nested_duplicate_labels"],
        )
    elif domain == "bien_ban_ban_giao":
        items = fk.b2b_items(rng.randint(2, 4))
        tbl = TableSpec(
            title_vn="Danh mục tài sản bàn giao",
            part1_key="assets",
            columns=[("Tên tài sản", "asset_name"), ("ĐVT", "unit"), ("Số lượng", "quantity"), ("Tình trạng", "condition")],
            rows=[[n, u, str(q), rng.choice(["Mới 100%", "Hoạt động tốt"])] for n, u, q, _ in items],
        )
        spec = DocumentSpec(
            domain=domain,
            domain_group=grp,
            difficulty="L4",
            preferred_themes=["classic_admin_a4", "boxed_form"],
            document_title="BIÊN BẢN BÀN GIAO TÀI SẢN",
            flat_fields=[
                FieldItem("Số biên bản", fk.doc_code("BB"), "minutes_number"),
                FieldItem("Ngày bàn giao", fk.date(), "handover_date"),
            ],
            nested_sections=[
                NestedSection("Bên giao", "sender", [FieldItem("Họ tên", fk.full_name(), "full_name"), FieldItem("Bộ phận", rng.choice(["Phòng IT", "Phòng Kỹ thuật", "Ban Quản lý Dự án"]), "department")]),
                NestedSection("Bên nhận", "receiver", [FieldItem("Họ tên", fk.full_name(), "full_name"), FieldItem("Bộ phận", rng.choice(["Phòng Hành chính", "Phòng Kinh doanh", "Phòng Vận hành"]), "department")]),
            ],
            table=tbl,
            ignored_page_num=page_num,
            challenges=["table_extraction", "nested_duplicate_labels"],
        )
    elif domain == "don_xin_nghi_phep":
        note_v, note_p = _maybe_empty(fk, "Đã bàn giao công việc cho anh Minh", 0.35)
        spec = DocumentSpec(
            domain=domain,
            domain_group=grp,
            difficulty="L1",
            preferred_themes=["classic_admin_a4", "boxed_form"],
            document_title="ĐƠN XIN NGHỈ PHÉP",
            flat_fields=[
                FieldItem("Họ và tên", fk.full_name(), "employee_name"),
                FieldItem("Mã nhân viên", f"NV{rng.randint(1001, 9999)}", "employee_id"),
                FieldItem("Phòng ban", rng.choice(["Kỹ thuật", "Kinh doanh", "Nhân sự"]), "department"),
                FieldItem("Từ ngày", fk.date(), "start_date"),
                FieldItem("Đến ngày", fk.date(), "end_date"),
                FieldItem("Lý do nghỉ", rng.choice(["Việc gia đình", "Khám sức khỏe", "Nghỉ phép năm"]), "reason"),
                FieldItem("Ghi chú", note_v, "note", note_p),
            ],
            ignored_page_num=page_num,
        )
    elif domain == "uy_nhiem_chi":
        spec = DocumentSpec(
            domain=domain,
            domain_group=grp,
            difficulty="L2",
            preferred_themes=["boxed_form", "modern_invoice"],
            document_title="ỦY NHIỆM CHI",
            header_info=fk.bank_name(),
            flat_fields=[
                FieldItem("Số chứng từ", fk.doc_code("UNC"), "transaction_id"),
                FieldItem("Ngày giao dịch", fk.date(), "transaction_date"),
                FieldItem("Số tiền", fk.money(rng.randint(1000, 50000) * 1000), "amount"),
                FieldItem("Nội dung chuyển tiền", rng.choice(["Thanh toán hóa đơn dịch vụ định kỳ", "Thanh toán tiền hàng theo hợp đồng", "Chuyển khoản tạm ứng chi phí dự án", "Thanh toán phí bảo trì hệ thống"]), "description"),
            ],
            nested_sections=[
                NestedSection("Đơn vị trả tiền", "payer", [FieldItem("Tên tài khoản", fk.company_name(), "account_name"), FieldItem("Số tài khoản", fk.bank_account(), "account_number")]),
                NestedSection("Đơn vị thụ hưởng", "beneficiary", [FieldItem("Tên tài khoản", fk.company_name(), "account_name"), FieldItem("Số tài khoản", fk.bank_account(), "account_number")]),
            ],
            ignored_watermark=watermark,
            challenges=["nested_duplicate_labels"],
        )
    elif domain == "giay_nop_tien":
        note_v, note_p = _maybe_empty(fk, "Nộp tiền mặt tại quầy", 0.35)
        spec = DocumentSpec(
            domain=domain,
            domain_group=grp,
            difficulty="L1",
            preferred_themes=["boxed_form", "compact_slip"],
            document_title="GIẤY NỘP TIỀN",
            header_info=fk.bank_name(),
            flat_fields=[
                FieldItem("Mã giao dịch", fk.doc_code("GNT"), "transaction_id"),
                FieldItem("Ngày lập", fk.date(), "date"),
                FieldItem("Người nộp", fk.full_name(), "depositor_name"),
                FieldItem("Số tài khoản nhận", fk.bank_account(), "account_number"),
                FieldItem("Số tiền nộp", fk.money(rng.randint(500, 20000) * 1000), "deposit_amount"),
                FieldItem("Ghi chú", note_v, "note", note_p),
            ],
            ignored_slogan=slogan,
        )
    elif domain == "sao_ke_giao_dich":
        tx_rows = []
        for _ in range(rng.randint(3, 5)):
            tx_rows.append([fk.date(), fk.doc_code("FT"), rng.choice(["Thanh toán QR", "Chuyển khoản đến", "Phí dịch vụ"]), fk.money(rng.randint(50, 3000) * 1000)])
        tbl = TableSpec(
            title_vn="Chi tiết phát sinh",
            part1_key="transactions",
            columns=[("Ngày", "date"), ("Mã GD", "tx_code"), ("Nội dung", "description"), ("Số tiền", "amount")],
            rows=tx_rows,
        )
        spec = DocumentSpec(
            domain=domain,
            domain_group=grp,
            difficulty="L3",
            preferred_themes=["modern_invoice", "classic_admin_a4"],
            document_title="SAO KÊ TÀI KHOẢN",
            header_info=fk.bank_name(),
            flat_fields=[
                FieldItem("Chủ tài khoản", fk.full_name(), "account_holder"),
                FieldItem("Số tài khoản", fk.bank_account(), "account_number"),
                FieldItem("Số dư cuối kỳ", fk.money(rng.randint(2000, 45000) * 1000), "ending_balance"),
            ],
            table=tbl,
            footer_note="Sao kê được xuất tự động từ hệ thống ngân hàng.",
            ignored_page_num=page_num,
            challenges=["table_extraction"],
        )
    elif domain == "thong_bao_cuoc_dien_nuoc":
        is_elec = rng.random() < 0.5
        old_idx = rng.randint(400, 4800)
        consumption = rng.randint(75, 460) if is_elec else rng.randint(8, 52)
        new_idx = old_idx + consumption
        unit_rate = rng.choice([2450, 2700, 2950]) if is_elec else rng.choice([10500, 12000, 14500])
        bill_amount = consumption * unit_rate
        tbl = TableSpec(
            title_vn="Chi tiết chỉ số tiêu thụ",
            part1_key="usage_details",
            columns=[("Chỉ số cũ", "old_index"), ("Chỉ số mới", "new_index"), ("Tiêu thụ", "consumption"), ("Thành tiền", "amount")],
            rows=[[str(old_idx), str(new_idx), f"{consumption} kWh" if is_elec else f"{consumption} m3", fk.money(bill_amount)]],
            total_label_vn="Tổng tiền thanh toán",
            total_part1_key="total_amount",
            total_value_str=fk.money(bill_amount),
        )
        spec = DocumentSpec(
            domain=domain,
            domain_group=grp,
            difficulty="L3",
            preferred_themes=["compact_slip", "thermal_pos"],
            document_title="THÔNG BÁO TIỀN ĐIỆN" if is_elec else "THÔNG BÁO TIỀN NƯỚC",
            header_info=(
                rng.choice(["TỔNG CÔNG TY ĐIỆN LỰC TP.HCM", "CÔNG TY ĐIỆN LỰC MIỀN NAM", "CÔNG TY ĐIỆN LỰC HÀ NỘI"])
                if is_elec
                else rng.choice(["CÔNG TY CẤP NƯỚC SÀI GÒN", "CÔNG TY CẤP NƯỚC THỦ ĐỨC", "CÔNG TY NƯỚC SẠCH HÀ NỘI"])
            ),
            flat_fields=[
                FieldItem("Mã khách hàng", f"{'PE' if is_elec else 'NW'}{rng.randint(100000, 999999)}", "customer_code"),
                FieldItem("Tên khách hàng", fk.full_name(), "customer_name"),
                FieldItem("Địa chỉ", fk.address(short=True), "address"),
                FieldItem("Kỳ hóa đơn", f"Tháng {rng.randint(1, 12):02d}/{rng.choice([2025, 2026])}", "billing_period"),
            ],
            table=tbl,
            ignored_slogan=slogan,
            challenges=["table_extraction"],
        )
    elif domain == "phieu_luong_nhan_vien":
        base = rng.randint(12, 25) * 1000000
        allowance = rng.randint(1, 3) * 1000000
        deduct = rng.randint(1, 2) * 1000000
        net = base + allowance - deduct
        spec = DocumentSpec(
            domain=domain,
            domain_group=grp,
            difficulty="L2",
            preferred_themes=["boxed_form", "modern_invoice"],
            document_title="PHIẾU LƯƠNG NHÂN VIÊN",
            header_info=fk.company_name(),
            flat_fields=[
                FieldItem("Kỳ lương", f"{rng.randint(1, 12):02d}/2026", "pay_period"),
                FieldItem("Họ và tên", fk.full_name(), "employee_name"),
                FieldItem("Mã NV", f"EMP-{rng.randint(101, 999)}", "employee_id"),
                FieldItem("Lương cơ bản", fk.money(base), "base_salary"),
                FieldItem("Phụ cấp", fk.money(allowance), "allowance"),
                FieldItem("Khấu trừ BHXH", fk.money(deduct), "deduction"),
                FieldItem("Thực lĩnh", fk.money(net), "net_salary"),
            ],
            ignored_watermark=watermark,
        )
    elif domain == "don_thuoc":
        meds = fk.med_items(rng.randint(2, 4))
        tbl = TableSpec(
            title_vn="Danh mục thuốc",
            part1_key="medications",
            columns=[("Tên thuốc", "drug_name"), ("SL", "quantity"), ("ĐVT", "unit"), ("Cách dùng", "dosage")],
            rows=[[n, str(q), u, note] for n, u, q, _, note in meds],
        )
        note_v, note_p = _maybe_empty(fk, "Tái khám sau 7 ngày", 0.3)
        spec = DocumentSpec(
            domain=domain,
            domain_group=grp,
            difficulty="L3",
            preferred_themes=["classic_admin_a4", "compact_slip"],
            document_title="ĐƠN THUỐC",
            header_info=f"{fk.hospital_name()} {fk.address(short=True)}",
            flat_fields=[
                FieldItem("Mã bệnh nhân", f"BN{rng.randint(10000, 99999)}", "patient_id"),
                FieldItem("Họ tên bệnh nhân", fk.full_name(), "patient_name"),
                FieldItem("Tuổi", f"{rng.randint(18, 72)}", "age"),
                FieldItem("Chẩn đoán", rng.choice(["Viêm họng cấp", "Rối loạn tiêu hóa", "Cảm cúm thông thường"]), "diagnosis"),
                FieldItem("Lời dặn bác sĩ", note_v, "doctor_note", note_p),
            ],
            table=tbl,
            ignored_page_num=page_num,
            challenges=["table_extraction"],
        )
    elif domain == "phieu_ket_qua_xet_nghiem":
        tests = fk.lab_tests(rng.randint(3, 5))
        tbl = TableSpec(
            title_vn="Kết quả xét nghiệm",
            part1_key="test_results",
            columns=[("Tên xét nghiệm", "test_name"), ("Kết quả", "result"), ("Đơn vị", "unit"), ("Trị số bình thường", "reference_range")],
            rows=[[n, val, u, ref] for n, val, u, ref in tests],
        )
        spec = DocumentSpec(
            domain=domain,
            domain_group=grp,
            difficulty="L3",
            preferred_themes=["modern_invoice", "classic_admin_a4"],
            document_title="PHIẾU KẾT QUẢ XÉT NGHIỆM",
            header_info=fk.hospital_name(),
            flat_fields=[
                FieldItem("Mã xét nghiệm", fk.doc_code("XN"), "lab_code"),
                FieldItem("Họ tên", fk.full_name(), "patient_name"),
                FieldItem("Ngày lấy mẫu", fk.date(), "sample_date"),
                FieldItem("Bác sĩ chỉ định", fk.full_name(), "doctor_name"),
            ],
            table=tbl,
            footer_note="Kết quả chỉ có giá trị trên mẫu bệnh phẩm tại thời điểm xét nghiệm.",
            challenges=["table_extraction"],
        )
    elif domain == "bang_ke_chi_phi_kcb":
        meds = fk.med_items(rng.randint(2, 4))
        items_for_calc = [(n, u, q, price) for n, u, q, price, _ in meds]
        tbl = _build_arithmetic_table(
            fk,
            "Chi tiết chi phí khám chữa bệnh",
            "items",
            items_for_calc,
            total_label_vn="Tổng chi phí",
            total_part1_key="total_amount",
            include_unit_col=True,
        )
        spec = DocumentSpec(
            domain=domain,
            domain_group=grp,
            difficulty="L4",
            preferred_themes=["classic_admin_a4", "modern_invoice"],
            document_title="BẢNG KÊ CHI PHÍ KHÁM CHỮA BỆNH",
            header_info=fk.hospital_name(),
            flat_fields=[
                FieldItem("Số phiếu", fk.doc_code("KCB"), "statement_number"),
                FieldItem("Họ tên người bệnh", fk.full_name(), "patient_name"),
                FieldItem("Mã thẻ BHYT", f"DN479{rng.randint(1000000000, 9999999999)}", "insurance_card"),
                FieldItem("Ngày ra viện", fk.date(), "discharge_date"),
            ],
            table=tbl,
            ignored_page_num=page_num,
            challenges=["table_extraction", "arithmetic_check"],
        )
    elif domain == "giay_ra_vien":
        note_v, note_p = _maybe_empty(fk, "Nghỉ dưỡng 05 ngày tại nhà", 0.35)
        spec = DocumentSpec(
            domain=domain,
            domain_group=grp,
            difficulty="L1",
            preferred_themes=["classic_admin_a4"],
            document_title="GIẤY RA VIỆN",
            header_info=fk.hospital_name(),
            flat_fields=[
                FieldItem("Số lưu trữ", fk.doc_code("RV"), "archive_number"),
                FieldItem("Họ tên người bệnh", fk.full_name(), "patient_name"),
                FieldItem("Ngày vào viện", fk.date(), "admission_date"),
                FieldItem("Ngày ra viện", fk.date(), "discharge_date"),
                FieldItem("Chẩn đoán", rng.choice(["Sốt xuất huyết Dengue", "Viêm phế quản cấp"]), "diagnosis"),
                FieldItem("Ghi chú", note_v, "note", note_p),
            ],
            ignored_watermark=watermark,
        )
    elif domain == "giay_chung_nhan_bao_hiem":
        spec = DocumentSpec(
            domain=domain,
            domain_group=grp,
            difficulty="L2",
            preferred_themes=["boxed_form", "modern_invoice"],
            document_title=rng.choice(["GIẤY CHỨNG NHẬN BẢO HIỂM", "CHỨNG NHẬN BẢO HIỂM SỨC KHỎE"]),
            header_info=rng.choice(["TỔNG CÔNG TY BẢO HIỂM BẢO VIỆT", "TỔNG CÔNG TY BẢO HIỂM PVI", "BẢO HIỂM BƯU ĐIỆN PTI", "BẢO HIỂM QUÂN ĐỘI MIC"]),
            flat_fields=[
                FieldItem("Số giấy chứng nhận", fk.doc_code("BH"), "policy_number"),
                FieldItem("Chủ hợp đồng", fk.full_name(), "policy_holder"),
                FieldItem("CCCD", fk.cccd(), "id_number"),
                FieldItem("Phí bảo hiểm", fk.money(rng.randint(800, 5000) * 1000), "premium_amount"),
                FieldItem("Hiệu lực từ ngày", fk.date(), "effective_date"),
            ],
            ignored_watermark=watermark,
        )
    elif domain == "bang_diem_sinh_vien":
        courses = fk.courses(rng.randint(3, 5))
        tbl = TableSpec(
            title_vn="Kết quả học tập",
            part1_key="courses",
            columns=[("Mã MH", "course_code"), ("Tên môn học", "course_name"), ("Số TC", "credits"), ("Điểm tổng kết", "grade")],
            rows=[[c, n, cr, gr] for c, n, cr, gr in courses],
        )
        spec = DocumentSpec(
            domain=domain,
            domain_group=grp,
            difficulty="L3",
            preferred_themes=["classic_admin_a4", "modern_invoice"],
            document_title="BẢNG ĐIỂM HỌC TẬP",
            header_info=fk.university_name(),
            flat_fields=[
                FieldItem("MSSV", f"{rng.choice([22, 23, 24])}{rng.randint(10000, 99999)}", "student_id"),
                FieldItem("Họ và tên", fk.full_name(), "student_name"),
                FieldItem("Ngành học", rng.choice(["Khoa học Máy tính", "Kỹ thuật Máy tính", "Hệ thống Thông tin", "Trí tuệ Nhân tạo"]), "major"),
                FieldItem("Điểm trung bình tích lũy", f"{rng.uniform(7.2, 9.5):.2f}", "gpa"),
            ],
            table=tbl,
            ignored_page_num=page_num,
            challenges=["table_extraction"],
        )
    elif domain == "giay_bao_trung_tuyen":
        spec = DocumentSpec(
            domain=domain,
            domain_group=grp,
            difficulty="L1",
            preferred_themes=["classic_admin_a4"],
            document_title="GIẤY BÁO TRÚNG TUYỂN ĐẠI HỌC",
            header_info=fk.university_name(),
            flat_fields=[
                FieldItem("Số báo danh", f"BKA{rng.randint(10000, 99999)}", "candidate_id"),
                FieldItem("Họ và tên thí sinh", fk.full_name(), "student_name"),
                FieldItem("Ngành trúng tuyển", "Kỹ thuật Máy tính", "major"),
                FieldItem("Điểm xét tuyển", f"{rng.uniform(25.0, 29.2):.2f}", "admission_score"),
                FieldItem("Ngày nhập học", fk.date(), "enrollment_date"),
            ],
            footer_note="Thí sinh mang theo bản chính CCCD khi làm thủ tục nhập học.",
        )
    elif domain == "phieu_dang_ky_hoc_phan":
        courses = fk.courses(rng.randint(3, 4))
        tbl = TableSpec(
            title_vn="Danh sách học phần đăng ký",
            part1_key="registered_courses",
            columns=[("Mã HP", "course_code"), ("Tên học phần", "course_name"), ("Số TC", "credits"), ("Nhóm lớp", "class_group")],
            rows=[[c, n, cr, f"L0{rng.randint(1, 5)}"] for c, n, cr, _ in courses],
        )
        spec = DocumentSpec(
            domain=domain,
            domain_group=grp,
            difficulty="L3",
            preferred_themes=["boxed_form", "modern_invoice"],
            document_title="PHIẾU ĐĂNG KÝ HỌC PHẦN",
            header_info=fk.university_name(),
            flat_fields=[
                FieldItem("Học kỳ", "HK261", "semester"),
                FieldItem("MSSV", f"23{rng.randint(10000, 99999)}", "student_id"),
                FieldItem("Họ tên sinh viên", fk.full_name(), "student_name"),
            ],
            table=tbl,
            challenges=["table_extraction"],
        )
    elif domain == "chung_chi_dao_tao":
        spec = DocumentSpec(
            domain=domain,
            domain_group=grp,
            difficulty="L1",
            preferred_themes=["classic_admin_a4"],
            document_title="CHỨNG CHỈ HOÀN THÀNH KHÓA HỌC",
            header_info=fk.university_name(),
            flat_fields=[
                FieldItem("Số hiệu", fk.doc_code("CC"), "certificate_number"),
                FieldItem("Học viên", fk.full_name(), "trainee_name"),
                FieldItem("Khóa đào tạo", rng.choice(["Kỹ thuật Fine-tune Mô hình Thị giác Ngôn ngữ", "Phân tích Dữ liệu Doanh nghiệp", "Kiến trúc Hệ thống Phân tán", "Quản trị An toàn Thông tin"]), "course_title"),
                FieldItem("Xếp loại", rng.choice(["Xuất sắc", "Giỏi", "Khá"]), "grade"),
                FieldItem("Ngày cấp", fk.date(), "issue_date"),
            ],
            ignored_watermark=watermark,
        )
    elif domain == "phieu_danh_gia_nhan_su":
        note_v, note_p = _maybe_empty(fk, rng.choice(["Hoàn thành vượt mức KPI quý", "Đáp ứng tốt tiến độ dự án", "Cần tăng cường phối hợp liên phòng ban"]), 0.35)
        spec = DocumentSpec(
            domain=domain,
            domain_group=grp,
            difficulty="L2",
            preferred_themes=["boxed_form", "classic_admin_a4"],
            document_title="PHIẾU ĐÁNH GIÁ NHÂN SỰ",
            header_info=fk.company_name(),
            flat_fields=[
                FieldItem("Kỳ đánh giá", rng.choice(["Quý I/2026", "Quý II/2026", "Quý III/2026", "Quý IV/2026"]), "review_period"),
                FieldItem("Nhân viên", fk.full_name(), "employee_name"),
                FieldItem("Chức vụ", rng.choice(["Kỹ sư AI", "Chuyên viên Phát triển Phần mềm", "Chuyên viên Phân tích Nghiệp vụ", "Kế toán Viên"]), "position"),
                FieldItem("Điểm KPI", f"{rng.randint(80, 99)}/100", "kpi_score"),
                FieldItem("Nhận xét", note_v, "comment", note_p),
            ],
        )
    elif domain == "van_don_giao_hang":
        spec = DocumentSpec(
            domain=domain,
            domain_group=grp,
            difficulty="L2",
            preferred_themes=["compact_slip", "thermal_pos", "boxed_form"],
            document_title="VẬN ĐƠN GIAO HÀNG",
            header_info=rng.choice(["GIAO HÀNG NHANH EXPRESS", "VIETTEL POST", "GIAO HÀNG TIẾT KIỆM", "J&T EXPRESS VIỆT NAM"]),
            flat_fields=[
                FieldItem("Mã vận đơn", f"GHN{rng.randint(10000000, 99999999)}", "tracking_number"),
                FieldItem("Ngày gửi", fk.date(), "ship_date"),
                FieldItem("Thu hộ COD", fk.money(rng.randint(150, 1200) * 1000), "cod_amount"),
            ],
            nested_sections=[
                NestedSection("Người gửi", "sender", [FieldItem("Họ tên", fk.full_name(), "name"), FieldItem("SĐT", fk.phone(), "phone")]),
                NestedSection("Người nhận", "receiver", [FieldItem("Họ tên", fk.full_name(), "name"), FieldItem("SĐT", fk.phone(), "phone"), FieldItem("Địa chỉ", fk.address(short=True), "address")]),
            ],
            ignored_slogan=slogan,
            challenges=["nested_duplicate_labels"],
        )
    elif domain == "phieu_xuat_nhap_kho":
        is_xuat = rng.random() < 0.5
        tbl = _build_arithmetic_table(
            fk,
            "Chi tiết vật tư",
            "items",
            fk.warehouse_items(rng.randint(2, 4)),
            total_label_vn="Tổng thành tiền",
            total_part1_key="total_amount",
            include_unit_col=True,
        )
        spec = DocumentSpec(
            domain=domain,
            domain_group=grp,
            difficulty="L4",
            preferred_themes=["boxed_form", "classic_admin_a4"],
            document_title="PHIẾU XUẤT KHO" if is_xuat else "PHIẾU NHẬP KHO",
            header_info=fk.company_name(),
            flat_fields=[
                FieldItem("Số phiếu", fk.doc_code("PXK" if is_xuat else "PNK"), "slip_number"),
                FieldItem("Ngày lập", fk.date(), "issue_date"),
                FieldItem("Thủ kho", fk.full_name(), "warehouse_keeper"),
                FieldItem("Kho", rng.choice(["Kho Bình Dương", "Kho Thủ Đức", "Kho Tân Bình"]), "warehouse_name"),
            ],
            table=tbl,
            ignored_page_num=page_num,
            challenges=["table_extraction", "arithmetic_check"],
        )
    elif domain == "ve_xe_ve_tau":
        spec = DocumentSpec(
            domain=domain,
            domain_group=grp,
            difficulty="L1",
            preferred_themes=["thermal_pos", "compact_slip"],
            document_title=rng.choice(["VÉ XE KHÁCH", "VÉ TÀU HỎA ĐIỆN TỬ"]),
            header_info=rng.choice(["NHÀ XE PHƯƠNG TRANG FUTA BUS LINES", "NHÀ XE THÀNH BƯỞI", "TỔNG CÔNG TY ĐƯỜNG SẮT VIỆT NAM", "NHÀ XE KUMHO SAMCO"]),
            flat_fields=[
                FieldItem("Mã vé", fk.doc_code("VX"), "ticket_code"),
                FieldItem("Hành khách", fk.full_name(), "passenger_name"),
                FieldItem("SĐT", fk.phone(), "phone"),
                FieldItem("Tuyến đường", rng.choice(["TP.HCM - Đà Lạt", "TP.HCM - Cần Thơ", "TP.HCM - Nha Trang", "Hà Nội - Hải Phòng", "Đà Nẵng - Huế"]), "route"),
                FieldItem("Giờ khởi hành", f"{fk.time_hm()} {fk.date()}", "departure_time"),
                FieldItem("Số ghế", f"{rng.choice(['A', 'B', 'C'])}{rng.randint(1, 34):02d}", "seat_number"),
                FieldItem("Giá vé", fk.money(rng.choice([180000, 220000, 250000, 320000, 450000])), "ticket_price"),
            ],
            ignored_slogan=slogan,
        )
    elif domain == "phieu_dat_phong_khach_san":
        note_v, note_p = _maybe_empty(fk, rng.choice(["Yêu cầu phòng không hút thuốc", "Nhận phòng sớm sau 12h", "Phòng tầng cao yên tĩnh"]), 0.35)
        spec = DocumentSpec(
            domain=domain,
            domain_group=grp,
            difficulty="L2",
            preferred_themes=["modern_invoice", "compact_slip"],
            document_title="PHIẾU XÁC NHẬN ĐẶT PHÒNG",
            header_info=f"{rng.choice(['KHÁCH SẠN REX SÀI GÒN', 'KHÁCH SẠN MAJESTIC', 'KHÁCH SẠN MƯỜNG THANH', 'KHÁCH SẠN NIKKO'])} {fk.address(short=True)}",
            flat_fields=[
                FieldItem("Mã đặt phòng", fk.doc_code("BK"), "booking_code"),
                FieldItem("Khách hàng", fk.full_name(), "guest_name"),
                FieldItem("Ngày nhận phòng", fk.date(), "checkin_date"),
                FieldItem("Ngày trả phòng", fk.date(), "checkout_date"),
                FieldItem("Loại phòng", rng.choice(["Deluxe Double", "Superior Twin", "Executive Suite", "Standard Queen"]), "room_type"),
                FieldItem("Tổng tiền phòng", fk.money(rng.randint(1500, 6500) * 1000), "total_amount"),
                FieldItem("Yêu cầu đặc biệt", note_v, "special_request", note_p),
            ],
            ignored_slogan=slogan,
        )
    elif domain == "phieu_bao_hanh_sua_chua":
        note_v, note_p = _maybe_empty(fk, rng.choice(["Đã thay thế linh kiện chính hãng", "Bảo hành miễn phí theo tiêu chuẩn NSX", "Khách hàng nhận lại máy sau kiểm tra"]), 0.35)
        spec = DocumentSpec(
            domain=domain,
            domain_group=grp,
            difficulty="L2",
            preferred_themes=["boxed_form", "compact_slip"],
            document_title="PHIẾU BẢO HÀNH - SỬA CHỮA",
            header_info=f"{rng.choice(['TRUNG TÂM BẢO HÀNH ĐIỆN TỬ TÂN PHÁT', 'TRUNG TÂM DỊCH VỤ KỸ THUẬT AN TÂM', 'BẢO HÀNH ỦY QUYỀN VIỆT NAM'])} {fk.address(short=True)}",
            header_labeled_fields=[FieldItem("Hotline", fk.phone(), "hotline")],
            flat_fields=[
                FieldItem("Số phiếu", fk.doc_code("BHSC"), "ticket_number"),
                FieldItem("Ngày tiếp nhận", fk.date(), "received_date"),
                FieldItem("Khách hàng", fk.full_name(), "customer_name"),
                FieldItem("SĐT", fk.phone(), "phone"),
                FieldItem("Thiết bị", rng.choice(["Laptop Dell XPS 15", "Máy in Canon LBP2900", "Màn hình LG 27 inch", "Tủ lạnh Panasonic Inverter", "Điều hòa Daikin 1.5HP"]), "device_name"),
                FieldItem("Chi phí sửa chữa", fk.money(rng.choice([0, 250000, 350000, 650000, 850000])), "repair_cost"),
                FieldItem("Ghi chú", note_v, "note", note_p),
            ],
            ignored_slogan=slogan,
        )
    else:
        raise ValueError(f"Unsupported domain: {domain}")

    if any(f.value is None for f in spec.flat_fields) and "null_fields" not in spec.challenges:
        spec.challenges.append("null_fields")

    # Anti-trap-key shortcut: 20% of docs populate an optional field whose key matches a realistic trap name
    if rng.random() < 0.20:
        existing_p1 = {f.part1_key for f in (spec.header_labeled_fields + spec.flat_fields)}
        optional_cands = [
            ("Email", fk.email(), "email"),
            ("Người phê duyệt", fk.full_name(), "approver_name"),
            ("Mã chi nhánh", f"CN-{rng.randint(10, 99)}", "branch_code"),
            ("Mã khuyến mãi", fk.promo_code(), "discount_voucher_code"),
            ("Số tham chiếu", fk.doc_code("REF"), "audit_reference_id"),
            ("Số Fax", fk.phone(), "fax_number"),
        ]
        avail_opt = [c for c in optional_cands if c[2] not in existing_p1]
        if avail_opt:
            lbl_vn, val_str, p1_k = rng.choice(avail_opt)
            spec.flat_fields.append(FieldItem(lbl_vn, val_str, p1_k))

    spec.split = fk.split
    return spec


def build_part2_gt(doc: DocumentSpec) -> dict[str, Any]:
    """Deterministically build Hybrid Rulebook Part 2 Ground Truth JSON."""
    gt: dict[str, Any] = {}
    if doc.header_info:
        gt["header_info"] = " ".join(doc.header_info.split())
    if doc.document_title:
        gt["document_title"] = doc.document_title

    for fld in doc.header_labeled_fields:
        gt[normalize_key(fld.label_vn)] = fld.value

    for fld in doc.flat_fields:
        gt[normalize_key(fld.label_vn)] = fld.value

    for sec in doc.nested_sections:
        sec_dict: dict[str, Any] = {}
        for fld in sec.fields:
            sec_dict[normalize_key(fld.label_vn)] = fld.value
        gt[normalize_key(sec.section_label_vn)] = sec_dict

    if doc.table is not None:
        col_keys = [normalize_key(c_vn) for c_vn, _ in doc.table.columns]
        tbl_rows = []
        for row in doc.table.rows:
            tbl_rows.append({ck: val for ck, val in zip(col_keys, row)})
        gt[normalize_key(doc.table.title_vn)] = tbl_rows
        if doc.table.total_label_vn and doc.table.total_value_str is not None:
            gt[normalize_key(doc.table.total_label_vn)] = doc.table.total_value_str

    if doc.footer_note:
        gt["footer_note"] = doc.footer_note

    return gt


def build_part1_schema_and_gt(
    doc: DocumentSpec,
    rng: random.Random,
    permute_keys: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Build dynamic Part 1 schema_json, ground_truth_json, and optional arithmetic scratchpad."""
    use_vn_key_prob = 0.25
    pairs: list[tuple[str, Any, Any]] = []  # (key, schema_type, gt_val)

    for fld in doc.header_labeled_fields + doc.flat_fields:
        key = normalize_key(fld.label_vn) if rng.random() < use_vn_key_prob else fld.part1_key
        pairs.append((key, "string | null", fld.value))

    # Randomly subsample a subset of flat fields so model must obey requested schema only
    if len(pairs) > 4 and rng.random() < 0.5:
        keep_n = rng.randint(3, len(pairs))
        pairs = rng.sample(pairs, k=keep_n)

    for sec in doc.nested_sections:
        sec_schema: dict[str, str] = {}
        sec_gt: dict[str, Any] = {}
        for fld in sec.fields:
            sec_schema[fld.part1_key] = "string | null"
            sec_gt[fld.part1_key] = fld.value
        pairs.append((sec.part1_key, sec_schema, sec_gt))

    if doc.table is not None:
        row_schema = {c_en: "string" for _, c_en in doc.table.columns}
        row_gts = [
            {c_en: val for (_, c_en), val in zip(doc.table.columns, row)}
            for row in doc.table.rows
        ]
        pairs.append((doc.table.part1_key, [row_schema], row_gts))
        if doc.table.total_part1_key and doc.table.total_value_str is not None:
            pairs.append((doc.table.total_part1_key, "string | null", doc.table.total_value_str))

    # Add 1-3 trap non-existent keys that MUST return null (disjoint pool for val!)
    existing_keys = {k for k, _, _ in pairs}
    trap_pool = _VAL_TRAP_KEYS if doc.split == "val" else _TRAIN_TRAP_KEYS
    traps = [t for t in trap_pool if t[0] not in existing_keys]
    for trap_k, trap_t in rng.sample(traps, k=min(rng.randint(1, 3), len(traps))):
        pairs.append((trap_k, trap_t, None))

    if permute_keys:
        rng.shuffle(pairs)

    # Place is_total_valid at the end of schema when arithmetic table is present
    micro_think = ""
    if doc.table is not None and doc.table.is_total_valid is not None and rng.random() < 0.85:
        pairs.append(("is_total_valid", "boolean", bool(doc.table.is_total_valid)))
        if doc.table.arithmetic_scratchpad:
            micro_think = doc.table.arithmetic_scratchpad

    schema_dict: dict[str, Any] = {}
    gt_dict: dict[str, Any] = {}
    for k, stype, gval in pairs:
        schema_dict[k] = stype
        gt_dict[k] = gval

    return schema_dict, gt_dict, micro_think


def make_counterfactual_erased_spec(
    doc: DocumentSpec,
    rng: random.Random,
) -> tuple[DocumentSpec, list[tuple[str, str]], list[tuple[str, str]]] | None:
    """Clone doc and erase 1-2 populated flat/header fields to blank placeholders for mDPO."""
    cloned = copy.deepcopy(doc)
    candidates: list[FieldItem] = [
        f for f in (cloned.header_labeled_fields + cloned.flat_fields) if f.value is not None
    ]
    if not candidates:
        return None
    chosen_erased = rng.sample(candidates, k=min(rng.randint(1, 2), len(candidates)))
    erased_meta: list[tuple[str, str]] = []
    for fld in chosen_erased:
        orig_val = str(fld.value)
        erased_meta.append((normalize_key(fld.label_vn), orig_val))
        fld.value = None
        fld.placeholder = rng.choice(["..............................", "...................", "---"])
    if "null_fields" not in cloned.challenges:
        cloned.challenges.append("null_fields")
    return cloned, erased_meta, [(f.part1_key, str(orig)) for f, (_, orig) in zip(chosen_erased, erased_meta)]
