"""Surgical zero-leakage patch generator targeting SFT unseen Part 2, arithmetic <think>, and hard rotations."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

from src.eval.scorer import normalize_key

from .augment import DocumentAugmentor, generate_negative_image
from .domains import (
    ALL_DOMAINS,
    UNSEEN_VAL_DOMAINS,
    DocumentSpec,
    FieldItem,
    _domain_to_group,
    _maybe_empty,
    build_part1_schema_and_gt,
    build_part2_gt,
    generate_domain_spec,
    make_counterfactual_erased_spec,
)
from .templates import HtmlRenderer
from .vi_faker import ViFaker

_ASCII_KEY_RE = re.compile(r"^[a-z0-9_]+$")

_GENERIC_FLAT_TITLES: list[str] = [
    "BIÊN BẢN KIỂM TRA CHẤT LƯỢNG",
    "GIẤY XÁC NHẬN CÔNG TÁC",
    "PHIẾU YÊU CẦU CẤP VẬT TƯ",
    "THÔNG BÁO ĐIỀU CHỈNH CƯỚC",
    "ĐƠN ĐĂNG KÝ DỊCH VỤ",
    "PHIẾU ĐỐI CHIẾU CÔNG NỢ",
    "GIẤY ĐỀ NGHỊ THANH TOÁN",
    "CHỨNG NHẬN ĐĂNG KÝ KINH DOANH",
    "PHIẾU TIẾP NHẬN HỒ SƠ",
    "BẢNG TỔNG HỢP CHI PHÍ",
    "GIẤY GIỚI THIỆU",
    "BIÊN BẢN NGHIỆM THU DỊCH VỤ",
    "PHIẾU BÀN GIAO THIẾT BỊ",
    "THÔNG BÁO PHÁT HÀNH THẺ",
    "ĐƠN XIN XÁC NHẬN TẠM TRÚ",
    "PHIẾU KÊ KHAI THÔNG TIN",
    "GIẤY CHỨNG NHẬN QUYỀN SỬ DỤNG",
    "BẢN KÊ CHI TIẾT DỊCH VỤ",
]

_FLAT_BOX_THEMES: list[str] = [
    "boxed_form",
    "modern_invoice",
    "classic_admin_a4",
    "compact_slip",
    "corporate_sidebar_invoice",
    "dotted_handfill_form",
]

_TRICKY_LABEL_SPECS: list[tuple[str, str]] = [
    ("Kính gửi", "company"),
    ("Lý do đề nghị", "reason"),
    ("Lý do xác nhận", "reason"),
    ("Lý do điều chỉnh", "reason"),
    ("Từ ngày", "date"),
    ("Đến ngày", "date"),
    ("Hiệu lực từ ngày", "date"),
    ("Hiệu lực đến ngày", "date"),
    ("Ngày tiếp nhận", "date"),
    ("Ngày bàn giao", "date"),
    ("Ngày nghiệm thu", "date"),
    ("Ngày thanh toán", "date"),
    ("Ngày phát hành", "date"),
    ("Ngày hiệu lực", "date"),
    ("Ngày hết hạn", "date"),
    ("Số giấy xác nhận", "code"),
    ("Số chứng từ", "code"),
    ("Số biên bản", "code"),
    ("Số quyết định", "code"),
    ("Số hồ sơ", "code"),
    ("Số hợp đồng", "code"),
    ("Số phụ lục", "code"),
    ("Số phiếu yêu cầu", "code"),
    ("Số tài khoản thụ hưởng", "acct"),
    ("Số tài khoản phụ", "acct"),
    ("Chủ tài khoản", "person"),
    ("Chủ sở hữu", "person"),
    ("Chủ phương tiện", "person"),
    ("Người đại diện", "person"),
    ("Người phụ trách", "person"),
    ("Người kiểm tra", "person"),
    ("Người xác nhận", "person"),
    ("Người đề nghị", "person"),
    ("Người tiếp nhận", "person"),
    ("Người lập biểu", "person"),
    ("Họ và tên", "person"),
    ("Họ tên cán bộ", "person"),
    ("Tên khách hàng", "person"),
    ("Tên đơn vị", "company"),
    ("Đơn vị tiếp nhận", "company"),
    ("Đơn vị chủ quản", "company"),
    ("Đơn vị thực hiện", "company"),
    ("Cơ quan cấp", "company"),
    ("Chi nhánh phát hành", "branch"),
    ("Phòng giao dịch", "branch"),
    ("Bộ phận công tác", "dept"),
    ("Phòng ban", "dept"),
    ("Chức vụ hiện tại", "role"),
    ("Vị trí đảm nhiệm", "role"),
    ("Trình độ chuyên môn", "edu"),
    ("Mã số thuế", "tax"),
    ("Mã nhân sự", "code"),
    ("Mã khách hàng", "code"),
    ("Mã dịch vụ", "code"),
    ("Mã thiết bị", "code"),
    ("Mã khu vực", "code"),
    ("Mã kiểm soát", "code"),
    ("Mã tra cứu", "code"),
    ("Số CCCD", "cccd"),
    ("Ngày cấp CCCD", "date"),
    ("Nơi cấp CCCD", "city"),
    ("Địa chỉ thường trú", "addr"),
    ("Địa chỉ liên hệ", "addr"),
    ("Địa điểm thực hiện", "addr"),
    ("Số điện thoại", "phone"),
    ("Điện thoại di động", "phone"),
    ("Hotline hỗ trợ", "phone"),
    ("Hộp thư điện tử", "email"),
    ("Tổng giá trị hợp đồng", "money"),
    ("Tổng giá trị nghiệm thu", "money"),
    ("Tổng số tiền đề nghị", "money"),
    ("Tổng chi phí phát sinh", "money"),
    ("Số tiền tạm ứng", "money"),
    ("Số tiền còn lại", "money"),
    ("Mức đóng bảo hiểm", "money"),
    ("Phí dịch vụ định kỳ", "money"),
    ("Phí quản lý tài khoản", "money"),
    ("Phụ cấp trách nhiệm", "money"),
    ("Phụ cấp ăn trưa", "money"),
    ("Khấu trừ thuế TNCN", "money"),
    ("Khấu trừ bảo hiểm", "money"),
    ("Tiền thưởng hiệu suất", "money"),
    ("Thực nhận kỳ này", "money"),
    ("Thuế suất GTGT", "pct"),
    ("Tỷ lệ chiết khấu", "pct"),
    ("Thời hạn bảo hành", "period"),
    ("Thời hạn hiệu lực", "period"),
    ("Thời hạn thanh toán", "period"),
    ("Kỳ kê khai", "month"),
    ("Kỳ đối soát", "month"),
    ("Phương thức thanh toán", "pay"),
    ("Hình thức bàn giao", "delivery"),
    ("Hình thức sử dụng", "usage"),
    ("Tình trạng thiết bị", "status"),
    ("Trạng thái xử lý", "status"),
    ("Kết quả kiểm định", "result"),
    ("Loại dịch vụ", "service"),
    ("Loại giấy tờ", "doc_kind"),
    ("Gói cước đăng ký", "plan"),
    ("Hạng mục kiểm tra", "item"),
    ("Nội dung đề xuất", "note"),
    ("Nội dung điều chỉnh", "note"),
    ("Ý kiến phê duyệt", "note"),
    ("Ghi chú bổ sung", "note"),
    ("Điều khoản đặc biệt", "note"),
    ("Số seri sản phẩm", "code"),
    ("Năm sản xuất", "year"),
    ("Biển số kiểm soát", "plate"),
    ("Số khung", "code"),
    ("Số máy", "code"),
    ("Trọng lượng tịnh", "weight"),
    ("Số lượng bàn giao", "qty"),
    ("Đơn vị tính", "unit"),
    ("Thời gian có mặt", "time"),
    ("Giờ tiếp nhận", "time"),
    ("Ngân hàng mở tài khoản", "bank"),
    ("Mã vùng lưu trữ", "zone"),
    ("Số lưu trữ hồ sơ", "code"),
    ("Mức độ ưu tiên", "prio"),
    ("Phân loại rủi ro", "risk"),
    ("Cấp phê duyệt", "tier"),
]


def _gen_val_for_kind(fk: ViFaker, kind: str) -> str:
    r = fk.rng
    if kind == "company":
        return fk.company_name()
    if kind == "person":
        return fk.full_name()
    if kind == "date":
        return fk.date()
    if kind == "code":
        return fk.doc_code(r.choice(["HS", "XN", "DT", "VB", "BB", "TB", "PYC"]))
    if kind == "acct":
        return "".join(str(r.randint(0, 9)) for _ in range(r.choice([10, 12, 14])))
    if kind == "branch":
        return r.choice(["Chi nhánh TP.HCM", "Phòng giao dịch Thủ Đức", "Chi nhánh Hà Nội", "PGD Đà Nẵng"])
    if kind == "dept":
        return r.choice(["Phòng Kỹ thuật", "Phòng Hành chính Nhân sự", "Phòng Tài chính Kế toán", "Ban Quản lý Dự án"])
    if kind == "role":
        return r.choice(["Kỹ sư Hệ thống", "Trưởng nhóm Vận hành", "Chuyên viên Kiểm định", "Phó phòng Nghiệp vụ"])
    if kind == "edu":
        return r.choice(["Đại học Bách khoa", "Thạc sĩ Khoa học Máy tính", "Kỹ sư Công nghệ Thông tin"])
    if kind == "tax":
        return fk.mst()
    if kind == "cccd":
        return fk.cccd()
    if kind == "city":
        return r.choice(["Cục CSQLHC về TTXH", "Công an TP.HCM", "Công an TP. Hà Nội"])
    if kind == "addr":
        return fk.address(short=r.random() < 0.5)
    if kind == "phone":
        return fk.phone()
    if kind == "email":
        return fk.email()
    if kind == "money":
        return fk.money(r.randint(150, 150000) * 1000)
    if kind == "pct":
        return r.choice(["5%", "8%", "10%", "12%", "15%"])
    if kind == "period":
        return r.choice(["12 tháng", "24 tháng", "06 tháng", "36 tháng"])
    if kind == "month":
        return f"Tháng {r.randint(1, 12):02d}/2026"
    if kind == "pay":
        return r.choice(["Chuyển khoản ngân hàng", "Tiền mặt", "Ủy nhiệm chi"])
    if kind == "delivery":
        return r.choice(["Giao nhận trực tiếp", "Chuyển phát nhanh", "Bàn giao tại kho"])
    if kind == "usage":
        return r.choice(["Sử dụng nội bộ", "Dùng riêng dự án", "Lưu hành chính thức"])
    if kind == "status":
        return r.choice(["Hoạt động bình thường", "Đã kiểm tra đạt chuẩn", "Hoàn thành đúng hạn"])
    if kind == "result":
        return r.choice(["Đạt yêu cầu kỹ thuật", "Đạt tiêu chuẩn loại A", "Chấp thuận nghiệm thu"])
    if kind == "service":
        return r.choice(["Bảo trì hệ thống máy chủ", "Kiểm định an toàn thiết bị", "Cung ứng vật tư kỹ thuật"])
    if kind == "doc_kind":
        return r.choice(["Bản chính có dấu đỏ", "Bản sao y chứng thực", "Chứng từ điện tử"])
    if kind == "plan":
        return r.choice(["Gói Doanh nghiệp Pro", "Gói Tiêu chuẩn B2B", "Gói Mở rộng 100Mbps"])
    if kind == "item":
        return r.choice(["Hệ thống lưu trữ NAS", "Tủ điện phân phối 3 pha", "Cảm biến nhiệt độ công nghiệp"])
    if kind == "note":
        return r.choice([
            "Thực hiện đầy đủ theo quy định hiện hành.",
            "Đã kiểm tra chéo với bộ phận kế toán.",
            "Vui lòng đối chiếu chứng từ gốc trước khi lưu kho.",
        ])
    if kind == "year":
        return str(r.choice([2023, 2024, 2025, 2026]))
    if kind == "plate":
        return f"51H-{r.randint(100, 999)}.{r.randint(10, 99)}"
    if kind == "weight":
        return f"{r.uniform(1.5, 48.0):.1f} kg"
    if kind == "qty":
        return f"{r.randint(2, 50)} bộ"
    if kind == "unit":
        return r.choice(["Bộ", "Chiếc", "Tháng", "Hồ sơ"])
    if kind == "time":
        return f"{fk.time_hm()} {fk.date()}"
    if kind == "bank":
        return r.choice(["Vietcombank CN TP.HCM", "BIDV CN Sài Gòn", "Techcombank CN Thủ Đức"])
    if kind == "zone":
        return f"K{r.randint(1, 9)}-T{r.randint(1, 5)}"
    if kind == "prio":
        return r.choice(["Khẩn", "Ưu tiên cao", "Bình thường"])
    if kind == "risk":
        return r.choice(["Mức độ thấp", "Kiểm soát chuẩn", "Đã xác minh"])
    return r.choice(["Cấp 1", "Ban Giám đốc", "Trưởng bộ phận"])


def _apply_exact_rotation(img: Any, rot_deg: int) -> Any:
    if rot_deg == 90:
        return img.rotate(-90, expand=True)
    if rot_deg == 180:
        return img.rotate(180, expand=True)
    if rot_deg == 270:
        return img.rotate(90, expand=True)
    return img


def _assert_pure_ascii_keys(obj: Any) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not _ASCII_KEY_RE.match(str(k)):
                raise AssertionError(f"Non-ASCII key detected in Part 2 GT: {k!r}")
            _assert_pure_ascii_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_pure_ascii_keys(item)


def generate_surgical_patch(
    out_dir: str | Path = "data/patch_v2",
    seed: int = 2026,
    n_rand_flat: int = 420,
    n_rot_nested: int = 180,
    n_arith_p1: int = 240,
    n_null_neg: int = 120,
    use_playwright: bool = True,
) -> dict[str, Any]:
    """Generate zero-leakage surgical training samples for the 4 measured SFT failure modes."""
    out_path = Path(out_dir)
    img_dir = out_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    fk = ViFaker(seed=seed + 77777, split="train")
    augmentor = DocumentAugmentor(seed=seed + 3333, rotation_prob=0.0)

    seen_domains = [d for d in ALL_DOMAINS if d not in UNSEEN_VAL_DOMAINS]
    nested_prio = [
        d for d in seen_domains
        if d in {
            "hop_dong_thue_nha",
            "hop_dong_lao_dong",
            "giay_uy_quyen",
            "bien_ban_ban_giao",
            "van_don_giao_hang",
            "hoa_don_gtgt",
            "bang_diem_sinh_vien",
            "don_thuoc",
            "phieu_ket_qua_xet_nghiem",
        }
    ] or seen_domains
    arith_domains = [
        d for d in seen_domains
        if d in {"sieu_thi_in_nhiet", "hoa_don_gtgt", "bang_ke_chi_phi_kcb", "phieu_xuat_nhap_kho"}
    ]

    rows: list[dict[str, Any]] = []
    rot_weights = [180, 180, 270, 270, 90]

    with HtmlRenderer(use_playwright=use_playwright) as renderer:
        # 1. Randomized flat/boxed Part 2 docs (anti-nesting, pure ASCII snake_case, hard rotations)
        for i in range(n_rand_flat):
            title = _GENERIC_FLAT_TITLES[i % len(_GENERIC_FLAT_TITLES)]
            header = f"{fk.company_name()} {fk.address(short=True)}" if rng.random() < 0.85 else None
            chosen_specs = rng.sample(_TRICKY_LABEL_SPECS, k=rng.randint(6, 9))
            seen_norm: set[str] = set()
            fields: list[FieldItem] = []
            for lbl_vn, kind in chosen_specs:
                nk = normalize_key(lbl_vn)
                if not nk or nk in seen_norm:
                    continue
                seen_norm.add(nk)
                raw_v = _gen_val_for_kind(fk, kind)
                val, ph = _maybe_empty(fk, raw_v, prob=0.25)
                fields.append(FieldItem(lbl_vn, val, nk, ph))

            footer = (
                rng.choice([
                    "Tài liệu lưu hành nội bộ và đối chiếu chứng từ gốc.",
                    "Mọi thắc mắc vui lòng liên hệ bộ phận tiếp nhận.",
                ])
                if rng.random() < 0.35
                else None
            )
            theme = _FLAT_BOX_THEMES[i % len(_FLAT_BOX_THEMES)]
            spec = DocumentSpec(
                domain="surgical_flat_unseen_style",
                domain_group="surgical_patch",
                difficulty="L2",
                preferred_themes=[theme],
                document_title=title,
                header_info=header,
                flat_fields=fields,
                footer_note=footer,
                challenges=["randomized_flat_labels"],
                split="train",
            )
            clean_img, used_theme = renderer.render(spec, rng=rng, theme=theme)
            aug_img, _ = augmentor.augment(clean_img, allow_hard_rotation=False)
            rot_deg = rng.choice(rot_weights) if rng.random() < 0.30 else 0
            aug_img = _apply_exact_rotation(aug_img, rot_deg)
            img_file = f"patch_flat_{i:05d}.jpg"
            aug_img.save(img_dir / img_file, format="JPEG", quality=92)

            p2_gt = build_part2_gt(spec)
            _assert_pure_ascii_keys(p2_gt)
            ch = ["randomized_flat_labels"] + ([f"rot_{rot_deg}"] if rot_deg else [])
            rows.append(
                {
                    "sample_id": f"patch_flat_{i:05d}_p2",
                    "task": "part2_schema_induction",
                    "image_path": (img_dir / img_file).as_posix(),
                    "schema_json": "",
                    "ground_truth_json": json.dumps(p2_gt, ensure_ascii=False, separators=(",", ":")),
                    "domain": "surgical_flat_unseen_style",
                    "domain_group": "surgical_patch",
                    "difficulty": "L2",
                    "source": "synthetic_patch",
                    "challenges": ch,
                    "micro_think": f"rot:{rot_deg};doc:1" if rot_deg else "",
                }
            )

        # 2. Seen-domain nested & table Part 2 with heavy 180/270/90 rotations
        for i in range(n_rot_nested):
            dom = nested_prio[i % len(nested_prio)]
            spec = generate_domain_spec(dom, faker=fk)
            clean_img, _ = renderer.render(spec, rng=rng)
            aug_img, _ = augmentor.augment(clean_img, allow_hard_rotation=False)
            rot_deg = rng.choice(rot_weights) if rng.random() < 0.45 else 0
            aug_img = _apply_exact_rotation(aug_img, rot_deg)
            img_file = f"patch_rot_{i:05d}_{dom}.jpg"
            aug_img.save(img_dir / img_file, format="JPEG", quality=92)

            p2_gt = build_part2_gt(spec)
            _assert_pure_ascii_keys(p2_gt)
            ch = list(spec.challenges) + ([f"rot_{rot_deg}"] if rot_deg else [])
            rows.append(
                {
                    "sample_id": f"patch_rot_{i:05d}_p2",
                    "task": "part2_schema_induction",
                    "image_path": (img_dir / img_file).as_posix(),
                    "schema_json": "",
                    "ground_truth_json": json.dumps(p2_gt, ensure_ascii=False, separators=(",", ":")),
                    "domain": spec.domain,
                    "domain_group": spec.domain_group,
                    "difficulty": spec.difficulty,
                    "source": "synthetic_patch",
                    "challenges": ch,
                    "micro_think": f"rot:{rot_deg};doc:1" if rot_deg else "",
                }
            )

        # 3. Balanced 50/50 is_total_valid Part 1 arithmetic docs with mandatory <think>
        target_true = n_arith_p1 // 2
        target_false = n_arith_p1 - target_true
        c_true = 0
        c_false = 0
        idx_arith = 0
        while (c_true + c_false) < n_arith_p1:
            dom = arith_domains[idx_arith % len(arith_domains)]
            spec = generate_domain_spec(dom, faker=fk)
            idx_arith += 1
            if spec.table is None or spec.table.is_total_valid is None:
                continue
            is_v = bool(spec.table.is_total_valid)
            if is_v and c_true >= target_true:
                continue
            if (not is_v) and c_false >= target_false:
                continue
            if is_v:
                c_true += 1
            else:
                c_false += 1

            clean_img, _ = renderer.render(spec, rng=rng)
            aug_img, _ = augmentor.augment(clean_img, allow_hard_rotation=False)
            rot_deg = rng.choice(rot_weights) if rng.random() < 0.25 else 0
            aug_img = _apply_exact_rotation(aug_img, rot_deg)
            img_idx = c_true + c_false - 1
            img_file = f"patch_arith_{img_idx:05d}_{dom}.jpg"
            aug_img.save(img_dir / img_file, format="JPEG", quality=92)

            p1_schema, p1_gt, p1_arith = build_part1_schema_and_gt(spec, rng=rng, permute_keys=True)
            # Guarantee is_total_valid and explicit <think> arithmetic scratchpad are always present
            p1_schema["is_total_valid"] = "boolean"
            p1_gt["is_total_valid"] = is_v
            think_parts = ([f"rot:{rot_deg}"] if rot_deg else []) + [
                p1_arith or spec.table.arithmetic_scratchpad or f"ok={is_v}"
            ]
            ch = list(spec.challenges) + ([f"rot_{rot_deg}"] if rot_deg else [])
            rows.append(
                {
                    "sample_id": f"patch_arith_{img_idx:05d}_p1",
                    "task": "part1_schema_guided",
                    "image_path": (img_dir / img_file).as_posix(),
                    "schema_json": json.dumps(p1_schema, ensure_ascii=False, separators=(",", ":")),
                    "ground_truth_json": json.dumps(p1_gt, ensure_ascii=False, separators=(",", ":")),
                    "domain": spec.domain,
                    "domain_group": _domain_to_group(spec.domain),
                    "difficulty": spec.difficulty,
                    "source": "synthetic_patch",
                    "challenges": ch,
                    "micro_think": ";".join(think_parts),
                }
            )

        # 4. Null-erased counterfactual + negative {} samples (seen domains only)
        n_cf = (n_null_neg * 2) // 3
        n_neg = n_null_neg - n_cf
        for i in range(n_cf):
            dom = seen_domains[i % len(seen_domains)]
            base_spec = generate_domain_spec(dom, faker=fk)
            cf_out = make_counterfactual_erased_spec(base_spec, rng)
            if cf_out is None:
                continue
            cf_spec, _, _ = cf_out
            clean_img, _ = renderer.render(cf_spec, rng=rng)
            aug_img, _ = augmentor.augment(clean_img, allow_hard_rotation=False)
            img_file = f"patch_cf_{i:05d}_{dom}.jpg"
            aug_img.save(img_dir / img_file, format="JPEG", quality=92)
            p2_gt = build_part2_gt(cf_spec)
            _assert_pure_ascii_keys(p2_gt)
            rows.append(
                {
                    "sample_id": f"patch_cf_{i:05d}_p2",
                    "task": "part2_schema_induction",
                    "image_path": (img_dir / img_file).as_posix(),
                    "schema_json": "",
                    "ground_truth_json": json.dumps(p2_gt, ensure_ascii=False, separators=(",", ":")),
                    "domain": cf_spec.domain,
                    "domain_group": cf_spec.domain_group,
                    "difficulty": cf_spec.difficulty,
                    "source": "synthetic_patch",
                    "challenges": list(cf_spec.challenges),
                    "micro_think": "",
                }
            )

        for i in range(n_neg):
            dom = seen_domains[i % len(seen_domains)]
            base_spec = generate_domain_spec(dom, faker=fk)
            clean_img, _ = renderer.render(base_spec, rng=rng)
            neg_img, neg_kind = generate_negative_image(rng, base_doc_img=clean_img)
            img_file = f"patch_neg_{i:05d}.jpg"
            neg_img.save(img_dir / img_file, format="JPEG", quality=88)
            rows.append(
                {
                    "sample_id": f"patch_neg_{i:05d}_p2",
                    "task": "part2_schema_induction",
                    "image_path": (img_dir / img_file).as_posix(),
                    "schema_json": "",
                    "ground_truth_json": "{}",
                    "domain": "negative_unreadable",
                    "domain_group": "negative",
                    "difficulty": "L4",
                    "source": "synthetic_negative",
                    "challenges": ["negative_sample", neg_kind],
                    "micro_think": "blank;doc:0",
                }
            )

        renderer_backend = renderer.backend_used

    # Guard: assert zero overlap with UNSEEN_VAL_DOMAINS
    bad_doms = {r["domain"] for r in rows} & UNSEEN_VAL_DOMAINS
    if bad_doms:
        raise AssertionError(f"Surgical patch leaked UNSEEN_VAL_DOMAINS: {bad_doms}")

    raw_out = out_path / "surgical_raw.jsonl"
    with raw_out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "out_dir": out_path.as_posix(),
        "renderer_backend": renderer_backend,
        "total_samples": len(rows),
        "n_rand_flat": sum(1 for r in rows if r["sample_id"].startswith("patch_flat_")),
        "n_rot_nested": sum(1 for r in rows if r["sample_id"].startswith("patch_rot_")),
        "n_arith_p1": sum(1 for r in rows if r["sample_id"].startswith("patch_arith_")),
        "n_null_neg": sum(
            1 for r in rows if r["sample_id"].startswith("patch_cf_") or r["sample_id"].startswith("patch_neg_")
        ),
    }
    (out_path / "manifest.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate zero-leakage surgical continuation patch dataset.")
    ap.add_argument("--out-dir", type=str, default="data/patch_v2")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--n-rand-flat", type=int, default=420)
    ap.add_argument("--n-rot-nested", type=int, default=180)
    ap.add_argument("--n-arith-p1", type=int, default=240)
    ap.add_argument("--n-null-neg", type=int, default=120)
    ap.add_argument("--no-playwright", action="store_true")
    args = ap.parse_args()

    summary = generate_surgical_patch(
        out_dir=args.out_dir,
        seed=args.seed,
        n_rand_flat=args.n_rand_flat,
        n_rot_nested=args.n_rot_nested,
        n_arith_p1=args.n_arith_p1,
        n_null_neg=args.n_null_neg,
        use_playwright=not args.no_playwright,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
