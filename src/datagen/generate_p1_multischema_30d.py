"""Generate the Part-1 Multi-Schema 30-Domain dataset: ultra-clean real docs, full 27-domain VN+EN synonym bank, and Same-Image Multi-Schema Contrastive Pairs."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from .generate_p1_master import (
    _ENGLISH_DISTRACTOR_POOL,
    _ITEM_COL_SYNONYMS,
    _REAL_KEY_SYNONYMS,
    _compute_real_invoice_arith,
    _maybe_nest_remapped,
    _remap_nested_value,
    assert_zero_val_leakage,
)
from .generate_p1_precision import (
    _REAL_VN_ITEM_COL_SYNONYMS,
    _REAL_VN_KEY_SYNONYMS,
    _VN_DISTRACTOR_POOL,
    _inject_light_distractors_and_permute,
    _is_all_null_or_empty,
)
from .import_public import _infer_schema_from_gt

# Bilingual (EN formal/short vs VN snake_case/shorthand) concept bank across all 27+ document domains
_ALL_DOMAIN_SYNONYMS: dict[str, dict[str, tuple[str, ...]]] = {
    # Finance / Invoices / Receipts / Quotes
    "invoice_number": {"en": ("invoice_number", "invoice_no", "bill_id", "receipt_no"), "vn": ("so_hoa_don", "ma_hd", "so_hd", "so_chung_tu")},
    "receipt_number": {"en": ("receipt_number", "receipt_no", "voucher_no", "ref_no"), "vn": ("so_bien_nhan", "ma_bn", "so_phieu", "ma_gd")},
    "serial_number": {"en": ("serial_number", "serial_no", "invoice_series"), "vn": ("ky_hieu", "so_seri", "ky_hieu_hd")},
    "total_amount": {"en": ("total_amount", "grand_total", "amount_due", "net_total"), "vn": ("tong_tien", "tong_cong", "tong_thanh_toan", "so_tien_tt")},
    "deposit_amount": {"en": ("deposit_amount", "advance_payment", "down_payment"), "vn": ("so_tien_coc", "tien_dat_coc", "tien_nop")},
    "amount": {"en": ("amount", "payment_amount", "sum_amount"), "vn": ("so_tien", "gia_tri", "khoan_tien")},
    "payment_method": {"en": ("payment_method", "pay_mode", "settlement_type"), "vn": ("hinh_thuc_thanh_toan", "pt_thanh_toan", "httt")},
    "tax_id": {"en": ("tax_id", "tax_code", "vat_id", "tin"), "vn": ("ma_so_thue", "mst")},
    "ma_so_thue": {"en": ("tax_id", "tax_code", "vat_number"), "vn": ("mst", "ma_so_thue")},
    "issue_date": {"en": ("issue_date", "document_date", "created_date"), "vn": ("ngay_phat_hanh", "ngay_lap", "ngay_ct")},
    "invoice_date": {"en": ("invoice_date", "bill_date", "issue_date"), "vn": ("ngay_hoa_don", "ngay_hd", "ngay_lap")},
    "ngay_lap": {"en": ("created_date", "issue_date", "prepared_date"), "vn": ("ngay_lap", "ngay_tao", "ngay_ct")},
    "ngay_ct": {"en": ("voucher_date", "document_date", "issue_date"), "vn": ("ngay_ct", "ngay_chung_tu", "ngay_lap")},
    "ngay": {"en": ("date", "document_date", "issue_date"), "vn": ("ngay", "ngay_lap", "ngay_gd")},
    "quote_number": {"en": ("quote_number", "quotation_no", "quote_id"), "vn": ("so_bao_gia", "ma_bg", "so_bg")},
    "quote_date": {"en": ("quote_date", "quotation_date", "issue_date"), "vn": ("ngay_bao_gia", "ngay_bg", "ngay_lap")},
    "recipient_company": {"en": ("recipient_company", "client_company", "customer_org"), "vn": ("cong_ty_nhan", "don_vi_nhan", "khach_hang")},
    "hinh_thuc_thanh_toan": {"en": ("payment_method", "pay_method"), "vn": ("hinh_thuc_thanh_toan", "httt", "pttt")},
    "vat_amount": {"en": ("vat_amount", "tax_amount", "vat_fee"), "vn": ("tien_thue_gtgt", "thue_vat", "tien_thue")},
    "thue_suat_gtgt": {"en": ("vat_rate", "tax_rate"), "vn": ("thue_suat_gtgt", "thue_suat", "vat")},
    # Customer / Contact / Common
    "customer_name": {"en": ("customer_name", "client_name", "buyer_name"), "vn": ("ten_khach_hang", "khach_hang", "ho_ten_kh")},
    "khach_hang": {"en": ("customer_name", "client_name"), "vn": ("khach_hang", "ten_kh", "ten_khach_hang")},
    "customer_phone": {"en": ("customer_phone", "client_phone", "contact_phone"), "vn": ("sdt_khach_hang", "dien_thoai_kh", "sdt")},
    "phone": {"en": ("phone", "phone_number", "contact_no", "tel"), "vn": ("sdt", "so_dien_thoai", "dien_thoai")},
    "dien_thoai": {"en": ("phone", "phone_number", "tel"), "vn": ("dien_thoai", "sdt", "so_dt")},
    "sdt": {"en": ("phone", "mobile_no", "contact_phone"), "vn": ("sdt", "dien_thoai", "so_dt")},
    "ho_ten": {"en": ("full_name", "person_name", "name"), "vn": ("ho_ten", "ho_va_ten", "ten")},
    "ho_va_ten": {"en": ("full_name", "applicant_name", "person_name"), "vn": ("ho_va_ten", "ho_ten")},
    "address": {"en": ("address", "location", "street_address"), "vn": ("dia_chi", "dc", "noi_o")},
    "email": {"en": ("email", "email_address", "contact_email"), "vn": ("email", "hop_thu", "thu_dien_tu")},
    "note": {"en": ("note", "remarks", "comments", "memo"), "vn": ("ghi_chu", "luu_y", "chu_thich")},
    "luu_y": {"en": ("note", "notice", "remarks"), "vn": ("luu_y", "ghi_chu")},
    "reason": {"en": ("reason", "purpose", "cause"), "vn": ("ly_do", "noi_dung", "muc_dich")},
    "ly_do_nghi": {"en": ("leave_reason", "reason"), "vn": ("ly_do_nghi", "ly_do")},
    # Legal / Contracts / Authorization / Handover
    "contract_number": {"en": ("contract_number", "contract_no", "agreement_id"), "vn": ("so_hop_dong", "ma_hd", "so_hd")},
    "rent_amount": {"en": ("rent_amount", "monthly_rent", "lease_fee"), "vn": ("gia_thue", "tien_thue_thang", "muc_thue")},
    "sign_date": {"en": ("sign_date", "signed_date", "execution_date"), "vn": ("ngay_ky", "ngay_ky_ket")},
    "effective_date": {"en": ("effective_date", "valid_from", "start_date"), "vn": ("ngay_hieu_luc", "tu_ngay", "hieu_luc_tu")},
    "ngay_hieu_luc": {"en": ("effective_date", "valid_from"), "vn": ("ngay_hieu_luc", "tu_ngay")},
    "document_number": {"en": ("document_number", "doc_no", "ref_number"), "vn": ("so_van_ban", "so_ho_so", "ma_vb")},
    "so_ho_so": {"en": ("file_number", "dossier_no", "document_no"), "vn": ("so_ho_so", "ma_hs")},
    "valid_until": {"en": ("valid_until", "expiry_date", "end_date"), "vn": ("thoi_han", "hieu_luc_den", "den_ngay")},
    "thoi_han": {"en": ("term_duration", "validity_period", "valid_until"), "vn": ("thoi_han", "hieu_luc")},
    "authorization_scope": {"en": ("authorization_scope", "scope_of_authority", "delegated_task"), "vn": ("noi_dung_uy_quyen", "pham_vi_uq")},
    "noi_dung_uy_quyen": {"en": ("authorization_scope", "delegated_scope"), "vn": ("noi_dung_uy_quyen", "pham_vi_uy_quyen")},
    "minutes_number": {"en": ("minutes_number", "handover_no", "record_id"), "vn": ("so_bien_ban", "ma_bb", "so_bb")},
    "so_bien_ban": {"en": ("minutes_number", "record_no"), "vn": ("so_bien_ban", "ma_bb")},
    "handover_date": {"en": ("handover_date", "delivery_date", "transfer_date"), "vn": ("ngay_ban_giao", "ngay_bg")},
    "ngay_ban_giao": {"en": ("handover_date", "transfer_date"), "vn": ("ngay_ban_giao", "ngay_giao")},
    # HR / Payroll / Leave / Evaluation
    "employee_name": {"en": ("employee_name", "staff_name", "worker_name"), "vn": ("ho_ten_nv", "nhan_vien", "ten_nv")},
    "employee_id": {"en": ("employee_id", "staff_id", "emp_code"), "vn": ("ma_nv", "ma_nhan_vien")},
    "nhan_vien": {"en": ("employee_name", "staff_name"), "vn": ("nhan_vien", "ten_nv")},
    "department": {"en": ("department", "dept_name", "division"), "vn": ("phong_ban", "bo_phan")},
    "job_title": {"en": ("job_title", "position", "role_title"), "vn": ("chuc_danh", "vi_tri", "chuc_vu")},
    "chuc_danh": {"en": ("job_title", "position"), "vn": ("chuc_danh", "chuc_vu")},
    "position": {"en": ("position", "job_title", "designation"), "vn": ("vi_tri", "chuc_vu", "chuc_danh")},
    "base_salary": {"en": ("base_salary", "basic_pay", "fixed_salary"), "vn": ("luong_co_ban", "luong_cb", "muc_luong")},
    "allowance": {"en": ("allowance", "bonus_allowance", "stipend"), "vn": ("phu_cap", "tro_cap")},
    "deduction": {"en": ("deduction", "total_deduction", "withholding"), "vn": ("khau_tru", "giam_tru")},
    "net_salary": {"en": ("net_salary", "take_home_pay", "net_pay"), "vn": ("thuc_linh", "luong_thuc_nhan")},
    "pay_period": {"en": ("pay_period", "salary_month", "payroll_cycle"), "vn": ("ky_luong", "thang_luong")},
    "review_period": {"en": ("review_period", "appraisal_cycle", "eval_period"), "vn": ("ky_danh_gia", "giai_doan_dg")},
    "ky_danh_gia": {"en": ("review_period", "eval_period"), "vn": ("ky_danh_gia", "ky_dg")},
    "kpi_score": {"en": ("kpi_score", "performance_score", "rating_score"), "vn": ("diem_kpi", "ket_qua_kpi")},
    "diem_kpi": {"en": ("kpi_score", "rating"), "vn": ("diem_kpi", "diem_dg")},
    "comment": {"en": ("comment", "manager_feedback", "evaluation_note"), "vn": ("nhan_xet", "danh_gia")},
    "nhan_xet": {"en": ("comment", "feedback", "remarks"), "vn": ("nhan_xet", "y_kien")},
    "start_date": {"en": ("start_date", "from_date", "leave_start"), "vn": ("tu_ngay", "ngay_bat_dau")},
    "end_date": {"en": ("end_date", "to_date", "leave_end"), "vn": ("den_ngay", "ngay_ket_thuc")},
    # Medical / Insurance / Lab / Rx
    "patient_name": {"en": ("patient_name", "insured_person", "beneficiary_name"), "vn": ("ho_ten_benh_nhan", "ten_bn", "nguoi_benh")},
    "ho_ten_benh_nhan": {"en": ("patient_name", "patient_full_name"), "vn": ("ho_ten_benh_nhan", "ten_bn")},
    "ho_ten_nguoi_benh": {"en": ("patient_name", "patient_full_name"), "vn": ("ho_ten_nguoi_benh", "ten_bn")},
    "patient_id": {"en": ("patient_id", "medical_record_no", "patient_code"), "vn": ("ma_benh_nhan", "ma_bn", "so_bn")},
    "ma_benh_nhan": {"en": ("patient_id", "patient_code"), "vn": ("ma_benh_nhan", "ma_bn")},
    "age": {"en": ("age", "patient_age"), "vn": ("tuoi", "so_tuoi")},
    "tuoi": {"en": ("age", "patient_age"), "vn": ("tuoi", "do_tuoi")},
    "diagnosis": {"en": ("diagnosis", "clinical_diagnosis", "condition"), "vn": ("chan_doan", "ket_luan_benh")},
    "chan_doan": {"en": ("diagnosis", "medical_diagnosis"), "vn": ("chan_doan", "ket_luan")},
    "admission_date": {"en": ("admission_date", "admitted_date", "check_in_date"), "vn": ("ngay_vao_vien", "ngay_nhap_vien")},
    "ngay_vao_vien": {"en": ("admission_date", "admit_date"), "vn": ("ngay_vao_vien", "ngay_vv")},
    "discharge_date": {"en": ("discharge_date", "released_date"), "vn": ("ngay_ra_vien", "ngay_xuat_vien")},
    "ngay_ra_vien": {"en": ("discharge_date", "release_date"), "vn": ("ngay_ra_vien", "ngay_rv")},
    "insurance_card": {"en": ("insurance_card", "health_card_no", "bhyt_no"), "vn": ("ma_the_bhyt", "so_the_bh", "the_bhyt")},
    "ma_the_bhyt": {"en": ("insurance_card", "insurance_no"), "vn": ("ma_the_bhyt", "so_the_bhyt")},
    "statement_number": {"en": ("statement_number", "bill_statement_no", "claim_no"), "vn": ("so_bang_ke", "ma_bk", "so_phieu")},
    "lab_code": {"en": ("lab_code", "test_order_id", "sample_code"), "vn": ("ma_xet_nghiem", "ma_xn", "so_xn")},
    "ma_xet_nghiem": {"en": ("lab_code", "lab_id"), "vn": ("ma_xet_nghiem", "ma_xn")},
    "sample_date": {"en": ("sample_date", "collection_date", "test_date"), "vn": ("ngay_lay_mau", "ngay_xn")},
    "ngay_lay_mau": {"en": ("sample_date", "specimen_date"), "vn": ("ngay_lay_mau", "ngay_mau")},
    "doctor_name": {"en": ("doctor_name", "physician_name", "attending_doctor"), "vn": ("bac_si", "ten_bac_si", "bs_kham")},
    "so_luu_tru": {"en": ("archive_number", "record_archive_no"), "vn": ("so_luu_tru", "ma_lt")},
    "archive_number": {"en": ("archive_number", "filing_no"), "vn": ("so_luu_tru", "so_luu")},
    "loi_dan_bac_si": {"en": ("doctor_note", "medical_advice", "instructions"), "vn": ("loi_dan_bac_si", "chi_dan_bs")},
    "policy_number": {"en": ("policy_number", "policy_no", "insurance_policy_id"), "vn": ("so_gcn_bh", "ma_hop_dong_bh", "so_bh")},
    "policy_holder": {"en": ("policy_holder", "insured_name", "subscriber_name"), "vn": ("chu_hop_dong", "nguoi_duoc_bh")},
    "premium_amount": {"en": ("premium_amount", "insurance_fee", "policy_fee"), "vn": ("phi_bao_hiem", "muc_phi_bh")},
    "id_number": {"en": ("id_number", "citizen_id", "national_id"), "vn": ("cccd", "so_cmnd", "so_cccd")},
    # Education / Transcript / Admission / Training
    "student_name": {"en": ("student_name", "learner_name", "pupil_name"), "vn": ("ho_ten_sv", "ten_sinh_vien", "ho_ten_sinh_vien")},
    "ho_ten_sinh_vien": {"en": ("student_name", "learner_name"), "vn": ("ho_ten_sinh_vien", "ten_sv")},
    "student_id": {"en": ("student_id", "roll_no", "enrollment_id"), "vn": ("mssv", "ma_sv", "ma_sinh_vien")},
    "mssv": {"en": ("student_id", "student_code"), "vn": ("mssv", "ma_sv")},
    "major": {"en": ("major", "field_of_study", "specialization"), "vn": ("nganh_hoc", "chuyen_nganh", "nganh")},
    "nganh_hoc": {"en": ("major", "study_program"), "vn": ("nganh_hoc", "nganh")},
    "nganh_trung_tuyen": {"en": ("admitted_major", "major"), "vn": ("nganh_trung_tuyen", "nganh_tt")},
    "gpa": {"en": ("gpa", "cumulative_gpa", "grade_point_avg"), "vn": ("diem_tb", "gpa", "diem_tich_luy")},
    "diem_trung_binh_tich_luy": {"en": ("cumulative_gpa", "gpa"), "vn": ("diem_trung_binh_tich_luy", "diem_tb_tl")},
    "semester": {"en": ("semester", "academic_term", "term"), "vn": ("hoc_ky", "ky_hoc")},
    "hoc_ky": {"en": ("semester", "term"), "vn": ("hoc_ky", "hk")},
    "candidate_id": {"en": ("candidate_id", "examinee_no", "applicant_id"), "vn": ("so_bao_danh", "sbd", "ma_ts")},
    "so_bao_danh": {"en": ("candidate_id", "exam_reg_no"), "vn": ("so_bao_danh", "sbd")},
    "admission_score": {"en": ("admission_score", "entrance_score", "total_score"), "vn": ("diem_trung_tuyen", "diem_chuan", "tong_diem")},
    "enrollment_date": {"en": ("enrollment_date", "registration_date"), "vn": ("ngay_nhap_hoc", "han_nhap_hoc")},
    "trainee_name": {"en": ("trainee_name", "participant_name", "student_name"), "vn": ("hoc_vien", "ten_hoc_vien")},
    "hoc_vien": {"en": ("trainee_name", "learner_name"), "vn": ("hoc_vien", "ten_hv")},
    "certificate_number": {"en": ("certificate_number", "cert_no", "diploma_no"), "vn": ("so_chung_chi", "ma_cc", "so_hieu")},
    "course_title": {"en": ("course_title", "program_name", "training_course"), "vn": ("khoa_dao_tao", "ten_khoa_hoc")},
    "khoa_dao_tao": {"en": ("course_title", "training_program"), "vn": ("khoa_dao_tao", "khoa_hoc")},
    "grade": {"en": ("grade", "classification", "rank_grade"), "vn": ("xep_loai", "loai")},
    "xep_loai": {"en": ("grade", "classification"), "vn": ("xep_loai", "hang")},
    "ngay_cap": {"en": ("issue_date", "issued_on"), "vn": ("ngay_cap", "ngay_phat_hanh")},
    # Logistics / Warehouse / Travel / Hotel / Banking / Utilities
    "tracking_number": {"en": ("tracking_number", "waybill_no", "awb_number"), "vn": ("ma_van_don", "so_van_don", "mvd")},
    "ma_van_don": {"en": ("tracking_number", "waybill_no"), "vn": ("ma_van_don", "so_vd")},
    "ship_date": {"en": ("ship_date", "dispatch_date", "sent_date"), "vn": ("ngay_gui", "ngay_xuat")},
    "ngay_gui": {"en": ("ship_date", "sent_date"), "vn": ("ngay_gui", "ngay_giao")},
    "cod_amount": {"en": ("cod_amount", "cash_on_delivery", "cod_fee"), "vn": ("thu_ho_cod", "tien_cod")},
    "thu_ho_cod": {"en": ("cod_amount", "cod_collection"), "vn": ("thu_ho_cod", "tien_thu_ho")},
    "slip_number": {"en": ("slip_number", "warehouse_slip_no", "voucher_no"), "vn": ("so_phieu", "ma_phieu")},
    "so_phieu": {"en": ("slip_number", "voucher_no"), "vn": ("so_phieu", "ma_phieu")},
    "warehouse_name": {"en": ("warehouse_name", "depot_name", "storehouse"), "vn": ("kho", "ten_kho", "kho_hang")},
    "warehouse_keeper": {"en": ("warehouse_keeper", "storekeeper", "custodian"), "vn": ("thu_kho", "nguoi_giao_nhan")},
    "guest_name": {"en": ("guest_name", "lodger_name", "customer_name"), "vn": ("ten_khach", "khach_hang")},
    "checkin_date": {"en": ("checkin_date", "arrival_date"), "vn": ("ngay_nhan_phong", "nhan_phong")},
    "ngay_nhan_phong": {"en": ("checkin_date", "arrival_date"), "vn": ("ngay_nhan_phong", "ngay_den")},
    "checkout_date": {"en": ("checkout_date", "departure_date"), "vn": ("ngay_tra_phong", "tra_phong")},
    "booking_code": {"en": ("booking_code", "reservation_id", "booking_no"), "vn": ("ma_dat_phong", "ma_booking")},
    "ma_dat_phong": {"en": ("booking_code", "reservation_code"), "vn": ("ma_dat_phong", "so_dat_phong")},
    "room_type": {"en": ("room_type", "room_category", "accommodation_type"), "vn": ("loai_phong", "hang_phong")},
    "loai_phong": {"en": ("room_type", "room_class"), "vn": ("loai_phong", "kieu_phong")},
    "special_request": {"en": ("special_request", "guest_note", "remarks"), "vn": ("yeu_cau_dac_biet", "ghi_chu")},
    "passenger_name": {"en": ("passenger_name", "traveler_name"), "vn": ("hanh_khach", "ten_hanh_khach")},
    "ticket_price": {"en": ("ticket_price", "fare_amount", "price"), "vn": ("gia_ve", "tien_ve")},
    "ticket_code": {"en": ("ticket_code", "ticket_no", "pnr_code"), "vn": ("ma_ve", "so_ve")},
    "ma_ve": {"en": ("ticket_code", "ticket_id"), "vn": ("ma_ve", "so_ve")},
    "route": {"en": ("route", "itinerary", "journey"), "vn": ("tuyen_duong", "hanh_trinh")},
    "seat_number": {"en": ("seat_number", "seat_no", "berth_no"), "vn": ("so_ghe", "vi_tri_ghe")},
    "departure_time": {"en": ("departure_time", "depart_at", "start_time"), "vn": ("gio_khoi_hanh", "gio_di")},
    "voucher_number": {"en": ("voucher_number", "receipt_no", "slip_no"), "vn": ("so_phieu", "so_chung_tu")},
    "voucher_date": {"en": ("voucher_date", "entry_date"), "vn": ("ngay_chung_tu", "ngay_phieu")},
    "payer_name": {"en": ("payer_name", "remitter_name"), "vn": ("ho_ten_nguoi_nop", "nguoi_nop")},
    "ho_ten_nguoi_nop": {"en": ("payer_name", "depositor_name"), "vn": ("ho_ten_nguoi_nop", "nguoi_nop")},
    "attachment": {"en": ("attachment", "attached_docs"), "vn": ("kem_theo", "tai_lieu_kem")},
    "transaction_id": {"en": ("transaction_id", "tx_id", "ref_code"), "vn": ("ma_gd", "ma_giao_dich", "so_ct")},
    "transaction_date": {"en": ("transaction_date", "tx_date", "value_date"), "vn": ("ngay_gd", "ngay_giao_dich")},
    "so_chung_tu": {"en": ("voucher_no", "document_no", "tx_ref"), "vn": ("so_chung_tu", "so_ct")},
    "description": {"en": ("description", "details", "narrative"), "vn": ("noi_dung", "dien_giai")},
    "noi_dung_chuyen_tien": {"en": ("remittance_purpose", "payment_narrative", "description"), "vn": ("noi_dung_chuyen_tien", "noi_dung")},
    "so_tien": {"en": ("amount", "transfer_amount"), "vn": ("so_tien", "khoan_tien")},
    "account_number": {"en": ("account_number", "acct_no", "bank_account"), "vn": ("so_tai_khoan", "stk")},
    "so_tai_khoan": {"en": ("account_number", "acct_no"), "vn": ("so_tai_khoan", "stk")},
    "so_tai_khoan_nhan": {"en": ("recipient_account", "credit_acct_no"), "vn": ("so_tai_khoan_nhan", "stk_nhan")},
    "account_holder": {"en": ("account_holder", "account_name", "owner_name"), "vn": ("chu_tai_khoan", "ten_tk")},
    "chu_tai_khoan": {"en": ("account_holder", "acct_owner"), "vn": ("chu_tai_khoan", "ten_chu_tk")},
    "ending_balance": {"en": ("ending_balance", "closing_balance", "final_balance"), "vn": ("so_du_cuoi_ky", "so_du_ck")},
    "so_du_cuoi_ky": {"en": ("ending_balance", "closing_balance"), "vn": ("so_du_cuoi_ky", "so_du")},
    "depositor_name": {"en": ("depositor_name", "payer_name"), "vn": ("nguoi_nop", "ten_nguoi_nop")},
    "nguoi_nop": {"en": ("depositor_name", "payer_name"), "vn": ("nguoi_nop", "ho_ten_nguoi_nop")},
    "so_tien_nop": {"en": ("deposit_amount", "paid_amount"), "vn": ("so_tien_nop", "tien_nop")},
    "date": {"en": ("date", "transaction_date"), "vn": ("ngay", "ngay_gd")},
    "customer_code": {"en": ("customer_code", "client_id", "meter_code"), "vn": ("ma_khach_hang", "ma_kh")},
    "ma_khach_hang": {"en": ("customer_code", "client_code"), "vn": ("ma_khach_hang", "ma_kh")},
    "billing_period": {"en": ("billing_period", "invoice_cycle", "bill_month"), "vn": ("ky_hoa_don", "ky_cuoc")},
    "ky_hoa_don": {"en": ("billing_period", "bill_period"), "vn": ("ky_hoa_don", "ky_thanh_toan")},
    # Nested containers
    "ben_a": {"en": ("party_a", "first_party", "lessor"), "vn": ("ben_a", "ben_thu_nhat")},
    "ben_b": {"en": ("party_b", "second_party", "lessee"), "vn": ("ben_b", "ben_thu_hai")},
    "seller": {"en": ("seller", "vendor_info", "merchant"), "vn": ("ben_ban", "nha_cung_cap")},
    "buyer": {"en": ("buyer", "customer_info", "client"), "vn": ("ben_mua", "khach_hang")},
    "sender": {"en": ("sender", "shipper_info", "from_party"), "vn": ("nguoi_gui", "ben_giao")},
    "receiver": {"en": ("receiver", "recipient_info", "consignee"), "vn": ("nguoi_nhan", "ben_nhan")},
    "employer": {"en": ("employer", "company_info", "hiring_party"), "vn": ("nguoi_su_dung_ld", "ben_a")},
    "employee": {"en": ("employee", "worker_info", "candidate"), "vn": ("nguoi_lao_dong", "ben_b")},
    "principal": {"en": ("principal", "authorizer"), "vn": ("ben_uy_quyen", "nguoi_uy_quyen")},
    "agent": {"en": ("agent", "authorized_person", "attorney_in_fact"), "vn": ("ben_duoc_uq", "nguoi_nhan_uq")},
    "payer": {"en": ("payer", "remitter_info"), "vn": ("nguoi_chuyen", "ben_tra")},
    "beneficiary": {"en": ("beneficiary", "payee_info"), "vn": ("nguoi_thu_huong", "ben_nhan")},
    # Table top-level list keys
    "items": {"en": ("items", "line_items", "products", "order_items"), "vn": ("chi_tiet", "danh_sach_hang", "hang_hoa")},
    "courses": {"en": ("courses", "subjects", "transcript_rows"), "vn": ("danh_sach_mon", "bang_diem", "hoc_phan")},
    "registered_courses": {"en": ("registered_courses", "enrolled_subjects"), "vn": ("mon_dang_ky", "ds_hoc_phan")},
    "test_results": {"en": ("test_results", "lab_results", "findings"), "vn": ("ket_qua_xn", "chi_so_xet_nghiem")},
    "medications": {"en": ("medications", "prescriptions", "drugs"), "vn": ("don_thuoc", "danh_sach_thuoc")},
    "assets": {"en": ("assets", "equipment_list", "handover_items"), "vn": ("tai_san", "danh_sach_thiet_bi")},
    "usage_details": {"en": ("usage_details", "meter_readings", "consumption_rows"), "vn": ("chi_tiet_su_dung", "chi_so_tieu_thu")},
    "transactions": {"en": ("transactions", "statement_entries", "ledger_rows"), "vn": ("chi_tiet_giao_dich", "sao_ke_gd")},
}

_NESTED_KEY_SYNONYMS: dict[str, dict[str, tuple[str, ...]]] = {
    "full_name": {"en": ("full_name", "name", "contact_name"), "vn": ("ho_ten", "ten")},
    "name": {"en": ("name", "full_name", "entity_name"), "vn": ("ten", "ho_ten")},
    "phone": {"en": ("phone", "phone_number", "contact_phone"), "vn": ("sdt", "dien_thoai")},
    "address": {"en": ("address", "location"), "vn": ("dia_chi", "dc")},
    "id_number": {"en": ("id_number", "citizen_id"), "vn": ("cccd", "so_cmnd")},
    "company_name": {"en": ("company_name", "org_name", "business_name"), "vn": ("ten_cong_ty", "don_vi")},
    "tax_id": {"en": ("tax_id", "tax_code"), "vn": ("mst", "ma_so_thue")},
    "department": {"en": ("department", "division"), "vn": ("phong_ban", "bo_phan")},
    "account_name": {"en": ("account_name", "holder_name"), "vn": ("ten_tk", "chu_tai_khoan")},
    "account_number": {"en": ("account_number", "acct_no"), "vn": ("stk", "so_tai_khoan")},
    "representative_name": {"en": ("representative_name", "rep_name"), "vn": ("nguoi_dai_dien", "dai_dien")},
}

_TABLE_COL_SYNONYMS: dict[str, dict[str, tuple[str, ...]]] = {
    "item_name": {"en": ("item_name", "product_name", "description", "service_name"), "vn": ("ten_hang", "mat_hang", "noi_dung")},
    "quantity": {"en": ("quantity", "qty", "units"), "vn": ("so_luong", "sl")},
    "unit": {"en": ("unit", "uom"), "vn": ("don_vi", "dvt")},
    "unit_price": {"en": ("unit_price", "price", "rate"), "vn": ("don_gia", "gia")},
    "amount": {"en": ("amount", "line_total", "subtotal"), "vn": ("thanh_tien", "so_tien")},
    "course_code": {"en": ("course_code", "subject_id"), "vn": ("ma_mon", "ma_hp")},
    "course_name": {"en": ("course_name", "subject_name"), "vn": ("ten_mon", "ten_hoc_phan")},
    "credits": {"en": ("credits", "credit_hours"), "vn": ("so_tc", "tin_chi")},
    "grade": {"en": ("grade", "score", "mark"), "vn": ("diem", "diem_so")},
    "class_group": {"en": ("class_group", "section"), "vn": ("nhom_lop", "lop")},
    "test_name": {"en": ("test_name", "parameter"), "vn": ("ten_xn", "chi_so")},
    "result": {"en": ("result", "measured_value"), "vn": ("ket_qua", "gia_tri")},
    "reference_range": {"en": ("reference_range", "normal_range"), "vn": ("tri_so_bt", "nguong_bt")},
    "drug_name": {"en": ("drug_name", "medication_name"), "vn": ("ten_thuoc", "biet_duoc")},
    "dosage": {"en": ("dosage", "instruction"), "vn": ("lieu_dung", "cach_dung")},
    "asset_name": {"en": ("asset_name", "equipment_name"), "vn": ("ten_tai_san", "thiet_bi")},
    "condition": {"en": ("condition", "status"), "vn": ("tinh_trang", "trang_thai")},
    "old_index": {"en": ("old_index", "prev_reading"), "vn": ("chi_so_cu", "csc")},
    "new_index": {"en": ("new_index", "curr_reading"), "vn": ("chi_so_moi", "csm")},
    "consumption": {"en": ("consumption", "usage"), "vn": ("tieu_thu", "san_luong")},
}


def _remap_recursive_with_lang(
    obj: dict[str, Any],
    lang: str,
    rng: random.Random,
    subset_ratio: float = 0.0,
) -> dict[str, Any]:
    """Remap top-level, nested dicts, and table columns consistently to 'en' or 'vn' synonyms."""
    mapped: dict[str, Any] = {}
    used_top: set[str] = set()
    sub_lang = {k: v[lang] for k, v in _NESTED_KEY_SYNONYMS.items() if lang in v}
    col_lang = {k: v[lang] for k, v in _TABLE_COL_SYNONYMS.items() if lang in v}

    for k, v in obj.items():
        if k == "is_total_valid":
            mapped[k] = v
            used_top.add(k)
            continue
        syns = _ALL_DOMAIN_SYNONYMS.get(k, {}).get(lang, (k,))
        opts = [c for c in syns if c not in used_top]
        nk = rng.choice(opts) if opts else k
        used_top.add(nk)

        if isinstance(v, dict):
            mapped[nk] = _remap_nested_value(v, sub_lang, rng)
        elif isinstance(v, list):
            mapped[nk] = _remap_nested_value(v, col_lang, rng)
        else:
            mapped[nk] = v

    if subset_ratio > 0.0 and len(mapped) >= 5 and rng.random() < subset_ratio:
        keep_n = rng.randint(3, min(6, len(mapped)))
        keep_special = [k for k in ("is_total_valid",) if k in mapped]
        list_keys = [k for k, v in mapped.items() if isinstance(v, list)]
        chosen: list[str] = list(keep_special)
        if list_keys and rng.random() < 0.65:
            chosen.append(list_keys[0])
        rem = [k for k in mapped if k not in chosen]
        need = max(1, keep_n - len(chosen))
        chosen.extend(rng.sample(rem, k=min(need, len(rem))))
        mapped = {k: mapped[k] for k in chosen}

    return mapped


def _remap_clean_real_row(
    row: dict[str, Any],
    rng: random.Random,
    idx: int,
    include_arith: bool,
) -> dict[str, Any] | None:
    gt_orig = json.loads(row["ground_truth_json"])
    if not isinstance(gt_orig, dict) or not gt_orig:
        return None
    arith_info = _compute_real_invoice_arith(gt_orig) if include_arith else None

    use_vn = rng.random() < 0.40
    key_syns = _REAL_VN_KEY_SYNONYMS if use_vn else _REAL_KEY_SYNONYMS
    col_syns = _REAL_VN_ITEM_COL_SYNONYMS if use_vn else _ITEM_COL_SYNONYMS

    gt_mapped: dict[str, Any] = {}
    used_keys: set[str] = set()
    for orig_k, orig_v in gt_orig.items():
        opts = [c for c in key_syns.get(orig_k, (orig_k,)) if c not in used_keys]
        nk = rng.choice(opts) if opts else orig_k
        used_keys.add(nk)
        gt_mapped[nk] = _remap_nested_value(orig_v, col_syns, rng)

    if arith_info is None and len(gt_mapped) >= 5 and rng.random() < 0.25:
        keep_n = rng.randint(3, min(6, len(gt_mapped)))
        list_keys = [k for k, v in gt_mapped.items() if isinstance(v, list)]
        chosen_k = list_keys[:1] if (list_keys and rng.random() < 0.65) else []
        rem = [k for k in gt_mapped if k not in chosen_k]
        chosen_k.extend(rng.sample(rem, k=min(max(1, keep_n - len(chosen_k)), len(rem))))
        gt_mapped = {k: gt_mapped[k] for k in chosen_k}

    if (not use_vn) and len(gt_mapped) >= 4 and rng.random() < 0.25:
        gt_mapped = _maybe_nest_remapped(gt_mapped, rng)

    if arith_info is not None:
        is_valid, _ = arith_info
        gt_mapped["is_total_valid"] = is_valid

    r_trap = rng.random()
    n_traps = 0 if r_trap < 0.60 else (1 if r_trap < 0.90 else 2)
    pool = _VN_DISTRACTOR_POOL if use_vn else _ENGLISH_DISTRACTOR_POOL
    schema_obj, gt_final = _inject_light_distractors_and_permute(gt_mapped, rng, n_traps=n_traps, pool=pool)

    rec = dict(row)
    rec["sample_id"] = f"p1ms_real_{idx:05d}_{row.get('sample_id', '')}"
    rec["schema_json"] = json.dumps(schema_obj, ensure_ascii=False, separators=(",", ":"))
    rec["ground_truth_json"] = json.dumps(gt_final, ensure_ascii=False, separators=(",", ":"))
    rec["micro_think"] = ""
    return rec


def _filter_clean_real_rows(
    real_inputs: list[str | Path],
    rng: random.Random,
    max_real_inv: int,
    max_real_mcocr: int,
) -> list[dict[str, Any]]:
    inv_rows: list[dict[str, Any]] = []
    mcocr_rows: list[dict[str, Any]] = []
    seen_inv: set[tuple[str, str, str]] = set()
    seen_mcocr: set[tuple[str, str, str]] = set()

    for p in real_inputs:
        fp = Path(p)
        if not fp.exists():
            continue
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r.get("task") != "part1_schema_guided":
                    continue
                src = str(r.get("source", "")).lower()
                # Strictly exclude Wikipedia TableVQA and non-Vietnamese FUNSD/DocILE
                if any(bad in src for bad in ("tablevqa", "funsd", "docile")):
                    continue
                gt = json.loads(r["ground_truth_json"])
                if not isinstance(gt, dict):
                    continue
                if "invoice" in src:
                    sig = (str(gt.get("sohoadon")), str(gt.get("tong")), str(gt.get("ngaynhapkho")))
                    if gt.get("sohoadon") and gt.get("tong") and gt.get("items") and gt.get("nhacungcap") and sig not in seen_inv:
                        seen_inv.add(sig)
                        inv_rows.append(r)
                elif "mcocr" in src:
                    sig = (str(gt.get("ten_cua_hang")), str(gt.get("tong_tien")), str(gt.get("ngay_gio")))
                    if gt.get("ten_cua_hang") and gt.get("tong_tien") and gt.get("dia_chi") and gt.get("ngay_gio") and sig not in seen_mcocr:
                        seen_mcocr.add(sig)
                        mcocr_rows.append(r)

    rng.shuffle(inv_rows)
    rng.shuffle(mcocr_rows)

    # Prioritize balanced arithmetic invoices first
    arith_t: list[dict[str, Any]] = []
    arith_f: list[dict[str, Any]] = []
    other_inv: list[dict[str, Any]] = []
    arith_cap = max(1, min(40, max_real_inv // 4))
    for idx, r in enumerate(inv_rows):
        gt_o = json.loads(r["ground_truth_json"])
        if _compute_real_invoice_arith(gt_o) is not None and (len(arith_t) < arith_cap or len(arith_f) < arith_cap):
            rec = _remap_clean_real_row(r, rng=rng, idx=idx, include_arith=True)
            if rec is not None:
                is_v = json.loads(rec["ground_truth_json"]).get("is_total_valid")
                if is_v is True and len(arith_t) < arith_cap:
                    arith_t.append(rec)
                    continue
                if is_v is False and len(arith_f) < arith_cap:
                    arith_f.append(rec)
                    continue
        if len(other_inv) < max_real_inv:
            rec = _remap_clean_real_row(r, rng=rng, idx=idx, include_arith=False)
            if rec is not None:
                other_inv.append(rec)

    n_bal = min(len(arith_t), len(arith_f))
    chosen_arith = (arith_t[:n_bal] + arith_f[:n_bal]) if n_bal > 0 else (arith_t + arith_f)[:arith_cap]
    chosen_inv = (chosen_arith + other_inv)[:max_real_inv]

    chosen_mcocr: list[dict[str, Any]] = []
    for idx, r in enumerate(mcocr_rows[:max_real_mcocr]):
        rec = _remap_clean_real_row(r, rng=rng, idx=len(inv_rows) + idx, include_arith=False)
        if rec is not None:
            chosen_mcocr.append(rec)

    return chosen_inv + chosen_mcocr


def generate_p1_multischema_30d(
    real_inputs: list[str | Path],
    synth_inputs: list[str | Path],
    out_file: str | Path = "data/p1_multischema/p1_multischema_raw.jsonl",
    check_no_leak_against: list[str | Path] | None = None,
    max_real_inv: int = 220,
    max_real_mcocr: int = 150,
    max_synth_base: int = 1650,
    max_contrastive_pairs: int = 500,
    seed: int = 2038,
) -> dict[str, Any]:
    """Build the ultra-clean 30-domain Multi-Schema Part-1 dataset with contrastive schema views."""
    rng = random.Random(seed)
    chosen_real = _filter_clean_real_rows(real_inputs, rng=rng, max_real_inv=max_real_inv, max_real_mcocr=max_real_mcocr)

    # Load and deduplicate synthetic Part-1 rows by image_path
    by_img: dict[str, dict[str, Any]] = {}
    for p in synth_inputs:
        fp = Path(p)
        if not fp.exists():
            continue
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r.get("task") != "part1_schema_guided":
                    continue
                img_p = str(r.get("image_path") or "")
                if img_p and img_p not in by_img:
                    by_img[img_p] = r

    synth_unique = list(by_img.values())
    rng.shuffle(synth_unique)

    # Stratify L1 / L2 / L3 / L4 prioritizing L1 & L2 nested coverage and balanced arithmetic L3
    l1_rows = [r for r in synth_unique if r.get("difficulty") == "L1"]
    l2_rows = [r for r in synth_unique if r.get("difficulty") == "L2"]
    l3_rows = [r for r in synth_unique if r.get("difficulty") == "L3"]
    l4_rows = [r for r in synth_unique if r.get("difficulty") == "L4"]
    other_rows = [r for r in synth_unique if r.get("difficulty") not in ("L1", "L2", "L3", "L4")]

    picked: list[dict[str, Any]] = []
    seen_picked_imgs: set[str] = set()

    def _take(pool: list[dict[str, Any]], cap: int) -> None:
        taken = 0
        for r in pool:
            if taken >= cap or len(picked) >= max_synth_base:
                break
            im = str(r.get("image_path", ""))
            if im not in seen_picked_imgs:
                seen_picked_imgs.add(im)
                picked.append(r)
                taken += 1

    # Priority: ALL L1, ALL L2 (up to budget), balanced L3 arithmetic + regular, L4 negative/degraded
    _take(l1_rows, len(l1_rows))
    _take(l2_rows, min(len(l2_rows), max(1, int(max_synth_base * 0.42))))

    l3_t = [r for r in l3_rows if "is_total_valid" in (r.get("schema_json") or "") and json.loads(r["ground_truth_json"]).get("is_total_valid") is True]
    l3_f = [r for r in l3_rows if "is_total_valid" in (r.get("schema_json") or "") and json.loads(r["ground_truth_json"]).get("is_total_valid") is False]
    l3_non = [r for r in l3_rows if "is_total_valid" not in (r.get("schema_json") or "")]
    n_l3_bal = min(len(l3_t), len(l3_f), max(1, max_synth_base // 12))
    l3_ordered = l3_t[:n_l3_bal] + l3_f[:n_l3_bal] + l3_non + l3_t[n_l3_bal:] + l3_f[n_l3_bal:]
    _take(l3_ordered, max(1, int(max_synth_base * 0.28)))

    # Prefer negative all-null L4 docs first, then degraded L4
    l4_neg = [r for r in l4_rows if r.get("source") == "synthetic_negative" or _is_all_null_or_empty(json.loads(r["ground_truth_json"]))]
    l4_deg = [r for r in l4_rows if r not in l4_neg]
    _take(l4_neg + l4_deg + other_rows, max_synth_base)
    _take(synth_unique, max_synth_base)

    # View 1 formatting (mix of original schema, 'en' remap, and 'vn' remap)
    synth_view1: list[dict[str, Any]] = []
    view1_meta: list[tuple[dict[str, Any], str, set[str]]] = []
    for idx, r in enumerate(picked):
        gt_orig = json.loads(r["ground_truth_json"])
        if not isinstance(gt_orig, dict):
            continue
        rec = dict(r)
        rec["micro_think"] = ""
        if _is_all_null_or_empty(gt_orig):
            rec["sample_id"] = f"p1ms_v1_neg_{idx:05d}_{r.get('sample_id', '')}"
            synth_view1.append(rec)
            continue

        roll = rng.random()
        if roll < 0.35:
            # Keep original schema verbatim (preserves Golden-like schemas & existing fields)
            rec["sample_id"] = f"p1ms_v1_orig_{idx:05d}_{r.get('sample_id', '')}"
            synth_view1.append(rec)
            view1_meta.append((r, "orig", set(gt_orig.keys())))
        else:
            lang = "en" if roll < 0.75 else "vn"
            gt_mapped = _remap_recursive_with_lang(gt_orig, lang=lang, rng=rng, subset_ratio=0.0)
            n_traps = 1 if rng.random() < 0.35 else 0
            pool = _VN_DISTRACTOR_POOL if lang == "vn" else _ENGLISH_DISTRACTOR_POOL
            sc_obj, gt_final = _inject_light_distractors_and_permute(gt_mapped, rng, n_traps=n_traps, pool=pool)
            rec["sample_id"] = f"p1ms_v1_{lang}_{idx:05d}_{r.get('sample_id', '')}"
            rec["schema_json"] = json.dumps(sc_obj, ensure_ascii=False, separators=(",", ":"))
            rec["ground_truth_json"] = json.dumps(gt_final, ensure_ascii=False, separators=(",", ":"))
            synth_view1.append(rec)
            view1_meta.append((r, lang, set(gt_final.keys())))

    # Contrastive View 2 on L1 / L2 / non-empty L3 images: opposite language pool + subsetting
    pair_candidates = sorted(
        view1_meta,
        key=lambda item: (0 if item[0].get("difficulty") == "L1" else (1 if item[0].get("difficulty") == "L2" else 2), rng.random()),
    )
    contrastive_view2: list[dict[str, Any]] = []
    for pidx, (orig_row, v1_lang, v1_keys) in enumerate(pair_candidates):
        if len(contrastive_view2) >= max_contrastive_pairs:
            break
        gt_orig = json.loads(orig_row["ground_truth_json"])
        non_null_cnt = sum(1 for v in gt_orig.values() if v is not None)
        if non_null_cnt < 2:
            continue
        v2_lang = "vn" if v1_lang in ("en", "orig") else "en"
        gt_v2 = _remap_recursive_with_lang(gt_orig, lang=v2_lang, rng=rng, subset_ratio=0.50)
        n_traps = 1 if rng.random() < 0.35 else 0
        pool = _VN_DISTRACTOR_POOL if v2_lang == "vn" else _ENGLISH_DISTRACTOR_POOL
        sc_v2, gt_final_v2 = _inject_light_distractors_and_permute(gt_v2, rng, n_traps=n_traps, pool=pool)
        # Ensure View 2 actually offers a distinct schema from View 1
        if set(gt_final_v2.keys()) == v1_keys:
            alt_lang = "en" if v2_lang == "vn" else "vn"
            gt_v2 = _remap_recursive_with_lang(gt_orig, lang=alt_lang, rng=rng, subset_ratio=0.80)
            pool = _VN_DISTRACTOR_POOL if alt_lang == "vn" else _ENGLISH_DISTRACTOR_POOL
            sc_v2, gt_final_v2 = _inject_light_distractors_and_permute(gt_v2, rng, n_traps=1, pool=pool)
            v2_lang = alt_lang
        if set(gt_final_v2.keys()) == v1_keys:
            continue
        rec2 = dict(orig_row)
        rec2["sample_id"] = f"p1ms_pair_{v2_lang}_{pidx:05d}_{orig_row.get('sample_id', '')}"
        rec2["schema_json"] = json.dumps(sc_v2, ensure_ascii=False, separators=(",", ":"))
        rec2["ground_truth_json"] = json.dumps(gt_final_v2, ensure_ascii=False, separators=(",", ":"))
        rec2["micro_think"] = ""
        ch = list(rec2.get("challenges") or [])
        if "multi_schema_contrastive" not in ch:
            ch.append("multi_schema_contrastive")
        rec2["challenges"] = ch
        contrastive_view2.append(rec2)

    out_records = chosen_real + synth_view1 + contrastive_view2
    if check_no_leak_against:
        assert_zero_val_leakage(out_records, check_no_leak_against)

    rng.shuffle(out_records)
    out_p = Path(out_file)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        for r in out_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    null_leaves = 0
    total_leaves = 0
    for r in out_records:
        gt = json.loads(r["ground_truth_json"])
        if isinstance(gt, dict):
            total_leaves += len(gt)
            null_leaves += sum(1 for v in gt.values() if v is None)

    return {
        "out_file": out_p.as_posix(),
        "total_rows": len(out_records),
        "clean_real_rows": len(chosen_real),
        "synth_view1_rows": len(synth_view1),
        "contrastive_pair_rows": len(contrastive_view2),
        "micro_think_rows": sum(1 for r in out_records if str(r.get("micro_think") or "").strip()),
        "top_null_ratio": round(null_leaves / total_leaves, 4) if total_leaves else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the Part-1 Multi-Schema 30-Domain dataset.")
    ap.add_argument("--real-inputs", nargs="+", required=True)
    ap.add_argument("--synth-inputs", nargs="+", required=True)
    ap.add_argument("--check-no-leak-against", nargs="+", default=None)
    ap.add_argument("--out-file", default="data/p1_multischema/p1_multischema_raw.jsonl")
    ap.add_argument("--max-real-inv", type=int, default=220)
    ap.add_argument("--max-real-mcocr", type=int, default=150)
    ap.add_argument("--max-synth-base", type=int, default=1650)
    ap.add_argument("--max-contrastive-pairs", type=int, default=500)
    ap.add_argument("--seed", type=int, default=2038)
    args = ap.parse_args()

    res = generate_p1_multischema_30d(
        real_inputs=args.real_inputs,
        synth_inputs=args.synth_inputs,
        out_file=args.out_file,
        check_no_leak_against=args.check_no_leak_against,
        max_real_inv=args.max_real_inv,
        max_real_mcocr=args.max_real_mcocr,
        max_synth_base=args.max_synth_base,
        max_contrastive_pairs=args.max_contrastive_pairs,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
