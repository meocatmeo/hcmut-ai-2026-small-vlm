"""Part-1 image pairs that differ only in the evidence the answer depends on.

Both images of a pair share text, layout, degradation and schema. Three kinds:
  swap  - two confusable values of the same type change places (amounts, dates, codes, people);
  drop  - one requested field is left blank or not printed at all, so its answer becomes null;
  total - one printed amount changes, so `is_total_valid` flips (labels are recomputed from the printed numbers).
Held-out topics (HELD_OUT) are rendered only for the pair evaluation set. Keys that exist only in the validation sets
(payroll, insurance, quotation, leave, repair) are refused.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from src.eval.scorer import normalize_key

from . import templates
from .augment import DocumentAugmentor
from .build_sft_data import _assert_no_val_leakage
from .domains import DocumentSpec, FieldItem, NestedSection, TableSpec
from .p1_pair_topics import load_extra_topics
from .templates import ALL_THEMES, HtmlRenderer
from .vi_faker import ViFaker

SOURCE = "synthetic_p1_pairs"

# topic -> titles and groups of confusable fields: type -> "label=english_key; ..."
TOPICS: dict[str, dict[str, Any]] = {
    "hoc_phi": {
        "titles": ["THÔNG BÁO HỌC PHÍ", "PHIẾU THU HỌC PHÍ"],
        "money": "Học phí gốc=tuition_base; Số tiền miễn giảm=tuition_discount; Học phí phải nộp=tuition_payable; Đã nộp đợt 1=first_installment; Còn phải nộp=tuition_remaining; Phí ký túc xá=dormitory_fee",
        "code": "Mã sinh viên=student_code; Mã lớp=class_code; Số biên lai=fee_receipt_number",
        "date": "Ngày thông báo=notice_date; Hạn nộp=tuition_due_date; Ngày nhập học=enrollment_date",
        "name": "Họ tên sinh viên=student_name; Người thu tiền=fee_collector; Giáo viên chủ nhiệm=homeroom_teacher",
    },
    "tam_ung": {
        "titles": ["GIẤY THANH TOÁN TẠM ỨNG", "BẢNG QUYẾT TOÁN TẠM ỨNG"],
        "money": "Số tiền tạm ứng=advance_amount; Số tiền đã chi=spent_amount; Số tiền hoàn lại=returned_amount; Số chi vượt=overspent_amount; Dư kỳ trước=previous_advance_balance",
        "code": "Số phiếu tạm ứng=advance_slip_number; Số phiếu chi=payment_slip_number; Mã dự án=project_code",
        "date": "Ngày tạm ứng=advance_date; Ngày quyết toán=settlement_date; Ngày duyệt=approval_date",
        "name": "Người đề nghị=requester_name; Kế toán trưởng=chief_accountant; Thủ quỹ=cashier_name",
    },
    "thue_nha_xuong": {
        "titles": ["PHỤ LỤC HỢP ĐỒNG THUÊ KHO", "HỢP ĐỒNG THUÊ MẶT BẰNG"],
        "money": "Giá thuê tháng=monthly_rent; Tiền cọc=lease_deposit; Phí quản lý=management_fee; Phí gửi xe=parking_fee; Tiền phạt trễ hạn=late_penalty",
        "code": "Số hợp đồng gốc=original_contract_number; Số phụ lục=addendum_number; Mã mặt bằng=unit_code",
        "date": "Ngày ký=signing_date; Ngày bàn giao=handover_date; Ngày hết hạn thuê=lease_expiry_date",
        "name": "Bên cho thuê=lessor_name; Bên thuê=lessee_name; Người làm chứng=witness_name",
    },
    "cong_trinh": {
        "titles": ["BẢNG XÁC NHẬN KHỐI LƯỢNG", "PHIẾU QUYẾT TOÁN CÔNG TRÌNH"],
        "money": "Giá trị hợp đồng=contract_value; Giá trị nghiệm thu=accepted_value; Giá trị phát sinh=variation_value; Đã tạm ứng=advanced_value; Giữ lại bảo hành=retention_value",
        "code": "Số hợp đồng=contract_number; Số biên bản nghiệm thu=acceptance_number; Mã công trình=site_code",
        "date": "Ngày khởi công=commencement_date; Ngày nghiệm thu=acceptance_date; Ngày bàn giao=handover_date",
        "name": "Chỉ huy trưởng=site_manager; Giám sát=supervisor_name; Đại diện chủ đầu tư=owner_representative",
    },
    "van_chuyen": {
        "titles": ["PHIẾU CƯỚC VẬN CHUYỂN", "BIÊN BẢN GIAO NHẬN HÀNG"],
        "money": "Cước chính=main_freight; Phụ phí xăng dầu=fuel_surcharge; Tiền thu hộ=cod_amount; Phí bốc xếp=handling_fee; Giá trị khai báo=declared_value",
        "code": "Mã vận đơn=waybill_code; Mã đơn hàng=order_code; Mã tuyến=route_code",
        "date": "Ngày gửi=sent_date; Ngày giao dự kiến=expected_delivery_date; Ngày giao thực tế=actual_delivery_date",
        "name": "Người gửi=sender_name; Người nhận=receiver_name; Tài xế=driver_name",
    },
    "dien_nuoc": {
        "titles": ["THÔNG BÁO TIỀN ĐIỆN", "GIẤY BÁO TIỀN NƯỚC"],
        "money": "Tiền điện=electricity_charge; Tiền nước=water_charge; Nợ kỳ trước=previous_debt; Phí dịch vụ=service_charge; Số tiền thanh toán=bill_amount",
        "code": "Mã khách hàng=customer_code; Số công tơ=meter_number; Số hóa đơn=invoice_number",
        "date": "Ngày ghi chỉ số=reading_date; Ngày phát hành=issue_date; Hạn đóng tiền=payment_deadline",
        "name": "Chủ hộ=household_owner; Nhân viên ghi số=meter_reader; Người nộp tiền=payer_name",
    },
    "kham_benh": {
        "titles": ["PHIẾU THANH TOÁN VIỆN PHÍ", "BẢNG KÊ VIỆN PHÍ"],
        "money": "Tổng chi phí khám=examination_total; Quỹ bảo hiểm chi trả=insurer_paid; Người bệnh chi trả=patient_paid; Tiền thuốc=medicine_cost; Tiền giường=bed_cost",
        "code": "Mã bệnh nhân=patient_code; Số bệnh án=medical_record_number; Số phiếu thu=receipt_number",
        "date": "Ngày vào viện=admission_date; Ngày ra viện=discharge_date; Ngày tái khám=follow_up_date",
        "name": "Bệnh nhân=patient_name; Bác sĩ điều trị=treating_doctor; Người nhà=relative_name",
    },
    "mua_hang": {
        "titles": ["ĐƠN ĐẶT HÀNG", "PHIẾU MUA HÀNG"],
        "money": "Tiền hàng=goods_amount; Tiền thuế=tax_amount; Chiết khấu=trade_discount; Phí giao hàng=shipping_fee; Đặt cọc trước=prepaid_deposit",
        "code": "Số đơn đặt hàng=purchase_order_number; Mã nhà cung cấp=supplier_code; Số phiếu nhập=goods_receipt_number",
        "date": "Ngày đặt hàng=order_date; Ngày nhận hàng=receiving_date; Ngày xuất hóa đơn=invoice_date",
        "name": "Người mua=buyer_name; Người bán=seller_name; Người lập phiếu=prepared_by",
    },
    "kiem_ke": {
        "titles": ["BIÊN BẢN KIỂM KÊ TÀI SẢN", "PHIẾU ĐIỀU CHUYỂN TÀI SẢN"],
        "money": "Nguyên giá=original_cost; Giá trị còn lại=residual_value; Hao mòn lũy kế=accumulated_depreciation; Giá trị thanh lý=liquidation_value",
        "code": "Mã tài sản=asset_code; Số sê-ri=serial_number; Số biên bản=minutes_number",
        "date": "Ngày mua=purchase_date; Ngày kiểm kê=inventory_date; Ngày sử dụng=in_service_date",
        "name": "Trưởng ban kiểm kê=inventory_head; Người quản lý tài sản=asset_keeper; Thư ký=secretary_name",
    },
    "khoan_vay": {
        "titles": ["THÔNG BÁO NỢ ĐẾN HẠN", "BẢNG KÊ KHOẢN VAY"],
        "money": "Nợ gốc=principal_amount; Tiền lãi=interest_amount; Phí phạt quá hạn=overdue_penalty; Số tiền đã trả=repaid_amount; Dư nợ còn lại=outstanding_debt",
        "code": "Số khế ước=loan_note_number; Mã khách vay=borrower_code; Số tài khoản trả nợ=repayment_account",
        "date": "Ngày giải ngân=disbursement_date; Ngày đáo hạn=maturity_date; Ngày trả lãi=interest_payment_date",
        "name": "Người vay=borrower_name; Người bảo lãnh=guarantor_name; Cán bộ tín dụng=loan_officer",
    },
    "cong_tac_phi": {
        "titles": ["GIẤY ĐI ĐƯỜNG", "BẢNG THANH TOÁN CÔNG TÁC PHÍ"],
        "money": "Tiền vé máy bay=airfare; Tiền khách sạn=hotel_cost; Tiền ăn=meal_cost; Tiền taxi=taxi_cost; Công tác phí được duyệt=approved_travel_cost",
        "code": "Số công lệnh=travel_order_number; Mã chuyến bay=flight_code; Mã phòng ban=department_code",
        "date": "Ngày đi=departure_date; Ngày về=return_date; Ngày nộp chứng từ=document_submission_date",
        "name": "Người đi công tác=traveler_name; Người cử đi=assigned_by; Người kiểm tra chứng từ=document_checker",
    },
}
HELD_OUT = ("khoan_vay", "cong_tac_phi")
EXTRA = load_extra_topics()
EXTRA_HELD_OUT = ("tu_phap", "co_tuc", "tuyen_dung")
# two parties printed with the same labels: (label, key) of each side
PARTIES = {
    "train": [(("Bên A", "ben_a"), ("Bên B", "ben_b")), (("Bên giao", "delivering_party"), ("Bên nhận", "receiving_party")),
              (("Đơn vị bán", "seller"), ("Đơn vị mua", "buyer")), (("Người gửi", "sender"), ("Người nhận", "recipient")),
              (("Bên ủy quyền", "authorizing_party"), ("Bên được ủy quyền", "authorized_party"))],
    "val": [(("Bên cho mượn", "lending_party"), ("Bên mượn", "borrowing_party")), (("Chủ đầu tư", "investor"), ("Nhà thầu", "contractor"))],
}
PARTY_FIELDS = [("Họ tên", "full_name"), ("Điện thoại", "phone"), ("Địa chỉ", "address"), ("Mã số thuế", "tax_id"), ("Chức vụ", "position"), ("Số tài khoản", "bank_account")]
POSITIONS = ["Giám đốc", "Phó giám đốc", "Trưởng phòng", "Kế toán trưởng", "Quản lý", "Nhân viên kinh doanh"]
ITEMS = {
    "train": ["Giấy in A4", "Bút bi xanh", "Ghế xoay", "Bàn gấp", "Xi măng", "Gạch ống", "Sơn nước", "Dây điện", "Ống nhựa", "Bóng đèn", "Khóa cửa",
              "Quạt trần", "Nước suối", "Gạo tẻ", "Dầu ăn", "Đường trắng", "Sữa hộp", "Bánh quy", "Khăn giấy", "Nước rửa chén"],
    "val": ["Thép cuộn", "Tôn lợp", "Cà phê hạt", "Trà túi lọc", "Pin sạc", "Chuột máy tính", "Tai nghe", "Túi vải", "Đèn bàn", "Băng keo"],
}
TABLE_TITLES = {"train": ["Danh sách hàng", "Chi tiết hàng hóa", "Bảng kê"], "val": ["Chi tiết mua bán"]}


def parse_fields(s: str, rng: random.Random | None = None) -> list[tuple[str, str]]:
    """[(label, key)]; with `rng` one of the `|` English names is drawn, otherwise they stay joined."""
    pairs = [tuple(x.strip() for x in p.split("=")) for p in s.split(";")]
    return [(lbl, rng.choice(key.split("|")) if rng else key) for lbl, key in pairs]  # type: ignore[misc]


def all_keys() -> set[str]:
    out: set[str] = set()
    for t in [*TOPICS.values(), *EXTRA.values()]:
        for kind in ("money", "code", "date", "name"):
            for lbl, key in parse_fields(t[kind]):
                out |= {*key.split("|"), normalize_key(lbl)}
    return out


def _values(kind: str, n: int, fk: ViFaker, rng: random.Random) -> list[str]:
    """n distinct values of one type; amounts and codes look alike on purpose."""
    vals: list[str] = []
    style, prefix = rng.choice(["comma_d", "dot_vnd", "comma_only"]), rng.choice(["HD", "PL", "MS", "CT", "KH"])
    base = rng.randint(2, 29)
    guard = 0
    while len(vals) < n:
        guard += 1
        if kind == "money":
            amount = rng.choice([base, base + 10, rng.randint(1, 60)]) * 1_000_000 + rng.choice([0, 0, 500_000, 250_000])
            v = fk.money(amount, style)
        elif kind == "date":
            v = fk.date()
        elif kind == "name":
            v = fk.full_name()
        else:
            v = fk.doc_code(prefix if rng.random() < 0.5 else rng.choice(["HD", "PL", "MS", "CT", "KH"]))
        if v not in vals or guard > 200:
            vals.append(v)
    return vals


def build_field_pair(topic: str, mode: str, fk: ViFaker, rng: random.Random) -> dict[str, Any]:
    """Two specs plus one schema; `changed` lists the requested keys whose answer differs."""
    t = TOPICS.get(topic) or EXTRA[topic]
    kinds = ["money", "code", "date", "name"]
    main = rng.choices(kinds, weights=[5, 2, 2, 2])[0]
    fields: list[dict[str, Any]] = []
    absent: list[str] = []
    for kind in kinds:
        bank = parse_fields(t[kind], rng)
        rng.shuffle(bank)
        n = rng.randint(3, min(5, len(bank))) if kind == main else rng.randint(1, 2)
        n = min(n, len(bank))
        picked = bank[:n]
        for (lbl, en), v in zip(picked, _values(kind, n, fk, rng)):
            key = normalize_key(lbl) if rng.random() < 0.35 else en
            fields.append({"label": lbl, "key": key, "value": v, "kind": kind})
        absent += [en for _, en in bank[n:]]
    rng.shuffle(fields)
    group = [f for f in fields if f["kind"] == main]
    a, b = rng.sample(group, 2)
    second = copy.deepcopy(fields)
    by_key = {f["key"]: f for f in second}
    hidden: set[str] = set()
    if mode == "swap":
        by_key[a["key"]]["value"], by_key[b["key"]]["value"] = b["value"], a["value"]
        changed = [a["key"], b["key"]]
    else:
        by_key[a["key"]]["value"] = None
        changed = [a["key"]]
        if rng.random() < 0.5:
            hidden.add(a["key"])
    asked = list(dict.fromkeys(changed + [f["key"] for f in group] + rng.sample([f["key"] for f in fields], min(3, len(fields)))))
    rng.shuffle(absent)
    asked += [k for k in absent if k not in {f["key"] for f in fields}][: rng.randint(0, 2)]
    rng.shuffle(asked)
    title = rng.choice(t["titles"])
    header = f"{fk.company_name()} {fk.address(short=True)}" if rng.random() < 0.6 else None
    placeholder = fk.empty_placeholder()
    specs, gts = [], []
    for side in (fields, second):
        specs.append(DocumentSpec(
            domain=f"p1_pairs_{topic}", domain_group="p1_pairs", difficulty="L2", preferred_themes=[], document_title=title, header_info=header,
            flat_fields=[FieldItem(f["label"], f["value"], f["key"], placeholder) for f in side if not (side is second and f["key"] in hidden)],
        ))
        vals = {f["key"]: f["value"] for f in side}
        gts.append({k: vals.get(k) for k in asked})
    return {"specs": specs, "schema": {k: "string | null" for k in asked}, "gts": gts, "changed": changed, "mode": mode}


def _digits(s: str) -> int:
    return int(re.sub(r"\D", "", s))


def total_is_valid(rows: list[list[str]], total: str) -> bool:
    """Recompute from the printed strings: every line must multiply and the lines must add up."""
    return all(_digits(q) * _digits(p) == _digits(a) for _, q, p, a in rows) and sum(_digits(r[3]) for r in rows) == _digits(total)


def build_total_pair(split: str, fk: ViFaker, rng: random.Random) -> dict[str, Any]:
    style = rng.choice(["comma_d", "dot_vnd", "comma_only"])
    names = rng.sample(ITEMS[split], rng.randint(2, 4))
    nums = [(rng.randint(1, 9), rng.randint(2, 60) * 5000) for _ in names]
    rows = [[n, str(q), fk.money(p, style), fk.money(q * p, style)] for n, (q, p) in zip(names, nums)]
    total = sum(q * p for q, p in nums)

    def one_digit(x: int) -> int:
        s = list(str(x))
        i = rng.randrange(max(1, len(s) - 3))  # a visible digit, never the trailing thousands zeros
        s[i] = rng.choice([c for c in "123456789" if c != s[i]])
        return int("".join(s))

    rows2, total2, where = copy.deepcopy(rows), total, rng.choice(["line", "total"])
    if where == "line":
        i = rng.randrange(len(rows2))
        rows2[i][3] = fk.money(one_digit(nums[i][0] * nums[i][1]), style)
    else:
        total2 = one_digit(total)
    slip, date, buyer = fk.doc_code("PX"), fk.date(), fk.full_name()
    ttl, tbl_title, ttl_lbl = rng.choice(["HÓA ĐƠN BÁN LẺ", "PHIẾU BÁN HÀNG"]), rng.choice(TABLE_TITLES[split]), rng.choice(["Tổng cộng", "Tổng tiền"])
    cols = [(rng.choice(["Tên hàng", "Mặt hàng"]), "item_name"), (rng.choice(["SL", "Số lượng"]), "quantity"), ("Đơn giá", "unit_price"), ("Thành tiền", "amount")]
    flat = [("Số phiếu", slip, "receipt_number"), ("Ngày", date, "issue_date"), ("Người mua", buyer, "buyer_name")]
    specs, gts = [], []
    for rr, tt in ((rows, total), (rows2, total2)):
        shown = fk.money(tt, style)
        valid = total_is_valid(rr, shown)
        specs.append(DocumentSpec(
            domain="p1_pairs_total", domain_group="p1_pairs", difficulty="L3", preferred_themes=[], document_title=ttl, header_info=None,
            flat_fields=[FieldItem(a, b, c) for a, b, c in flat],
            table=TableSpec(tbl_title, "items", cols, rr, ttl_lbl, "total_amount", shown, valid),
        ))
        gts.append({"receipt_number": slip, "items": [dict(zip((c for _, c in cols), r)) for r in rr], "total_amount": shown, "is_total_valid": valid})
    schema = {"receipt_number": "string | null", "items": [{c: "string" for _, c in cols}], "total_amount": "string | null", "is_total_valid": "boolean"}
    return {"specs": specs, "schema": schema, "gts": gts, "changed": ["is_total_valid"], "mode": f"total_{where}"}


def build_party_pair(split: str, fk: ViFaker, rng: random.Random) -> dict[str, Any]:
    """Two parties with identical labels; one shared field changes sides, so the answer depends on the section heading."""
    (la, ka), (lb, kb) = rng.choice(PARTIES[split])
    picked = rng.sample(PARTY_FIELDS, rng.randint(3, 5))
    make = {
        "full_name": fk.full_name, "phone": fk.phone, "address": lambda: fk.address(short=True), "position": lambda: rng.choice(POSITIONS),
        "tax_id": lambda: f"03{rng.randint(10**7, 10**8 - 1)}", "bank_account": lambda: str(rng.randint(10**9, 10**11)),
    }
    a, b = {}, {}
    for _, k in picked:
        a[k] = make[k]()
        while (v := make[k]()) == a[k]:
            pass
        b[k] = v
    moved = rng.sample([k for _, k in picked], rng.randint(1, 2))
    a2, b2 = ({k: (y if k in moved else x)[k] for k in x} for x, y in ((a, b), (b, a)))
    code, date = fk.doc_code("HD"), fk.date()
    title = rng.choice(["BIÊN BẢN THỎA THUẬN", "HỢP ĐỒNG DỊCH VỤ", "GIẤY GIAO NHẬN"])
    asked = [k for _, k in rng.sample(picked, rng.randint(2, len(picked)))]
    asked += [m for m in moved if m not in asked]
    traps = rng.sample(["bank_swift_code", "branch_code", "approver_name", "fax_number", "contract_addendum"], rng.randint(0, 2))
    specs, gts = [], []
    for pa, pb in ((a, b), (a2, b2)):
        specs.append(DocumentSpec(
            domain="p1_pairs_party", domain_group="p1_pairs", difficulty="L2", preferred_themes=[], document_title=title, header_info=None,
            flat_fields=[FieldItem("Số", code, "document_number"), FieldItem("Ngày lập", date, "issue_date")],
            nested_sections=[NestedSection(lbl, key, [FieldItem(x, side[k], k) for x, k in picked]) for lbl, key, side in ((la, ka, pa), (lb, kb, pb))],
        ))
        gts.append({"document_number": code, "issue_date": date, ka: {k: pa[k] for k in asked}, kb: {k: pb[k] for k in asked}, **{t: None for t in traps}})
    schema = {"document_number": "string | null", "issue_date": "string | null", **{p: {k: "string | null" for k in asked} for p in (ka, kb)},
              **{t: "string | null" for t in traps}}
    return {"specs": specs, "schema": schema, "gts": gts, "changed": [ka, kb], "mode": "party"}


def generate(out_dir: str | Path, n_swap: int, n_drop: int, n_total: int, seed: int, split: str, val_files: list[str], use_playwright: bool = True,
             n_party: int = 0, extra: bool = False) -> dict[str, Any]:
    out = Path(out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "images_clean").mkdir(parents=True, exist_ok=True)
    rng, fk = random.Random(seed), ViFaker(seed=seed + 11, split=split)
    bank, held = (EXTRA, EXTRA_HELD_OUT) if extra else (TOPICS, HELD_OUT)
    topics = [t for t in bank if (t in held) == (split == "val")]
    plan = ["swap"] * n_swap + ["drop"] * n_drop + ["total"] * n_total + ["party"] * n_party
    rng.shuffle(plan)
    templates._VN_FONTS_SERIF[:] = [f for f in templates._VN_FONTS_SERIF if "Georgia" not in f]  # detached accents on Windows
    recs: list[dict[str, Any]] = []
    with HtmlRenderer(use_playwright=use_playwright) as renderer:
        for i, mode in enumerate(plan):
            special = {"total": build_total_pair, "party": build_party_pair}.get(mode)
            p = special(split, fk, rng) if special else build_field_pair(topics[i % len(topics)], mode, fk, rng)
            theme, view_seed = rng.choice(ALL_THEMES), rng.randrange(10**9)
            for side, (spec, gt) in enumerate(zip(p["specs"], p["gts"])):
                clean, used = renderer.render(spec, rng=random.Random(view_seed), theme=theme, diverse_layout=True)
                dirty, _ = DocumentAugmentor(seed=view_seed, rotation_prob=0.0).augment(clean, allow_hard_rotation=False)
                sid = f"p1pair_{split}_{seed}_{i:05d}_{'ab'[side]}"
                f, c = out / "images" / f"{sid}.jpg", out / "images_clean" / f"{sid}.jpg"
                dirty.save(f, quality=92)
                clean.save(c, quality=94)
                recs.append({
                    "sample_id": sid, "task": "part1_schema_guided", "image_path": f.as_posix(),
                    "schema_json": json.dumps(p["schema"], ensure_ascii=False, separators=(",", ":")),
                    "ground_truth_json": json.dumps(gt, ensure_ascii=False, separators=(",", ":")),
                    "domain": spec.domain, "domain_group": "p1_pairs", "difficulty": spec.difficulty, "source": SOURCE,
                    "challenges": [f"pair:{p['mode']}", f"theme:{used}"], "micro_think": "", "clean_image_path": c.as_posix(),
                    "pair_id": f"{split}_{i:05d}", "changed_keys": p["changed"],
                })
        backend = renderer.backend_used
    if val_files:
        _assert_no_val_leakage(recs, val_files)
    (out / "raw.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    return {"backend": backend, "rows": len(recs), "modes": dict(Counter(r["challenges"][0] for r in recs)), "domains": dict(Counter(r["domain"] for r in recs))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-swap", type=int, default=240)
    ap.add_argument("--n-drop", type=int, default=90)
    ap.add_argument("--n-total", type=int, default=70)
    ap.add_argument("--n-party", type=int, default=0)
    ap.add_argument("--extra", action="store_true", help="use the extra topic bank")
    ap.add_argument("--seed", type=int, default=2101)
    ap.add_argument("--split", choices=["train", "val"], default="train")
    ap.add_argument("--no-playwright", action="store_true")
    ap.add_argument("--check-no-leak-against", nargs="+", required=True)
    a = ap.parse_args()
    s = generate(a.out_dir, a.n_swap, a.n_drop, a.n_total, a.seed, a.split, a.check_no_leak_against, not a.no_playwright, a.n_party, a.extra)
    print(json.dumps(s, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
