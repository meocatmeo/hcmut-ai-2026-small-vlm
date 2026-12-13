"""Extra topics for Part-1 pairs: Vietnamese label = English key, with `|` between equivalent English names."""

_RAW = """
cho_thue_xe ; HỢP ĐỒNG THUÊ XE, PHIẾU GIAO XE
money: Tiền thuê xe=car_rental_fee|rental_charge; Tiền thế chấp=security_deposit|collateral_amount; Phí vượt km=excess_mileage_fee; Phí tài xế=chauffeur_fee; Phí vệ sinh xe=cleaning_fee
code: Biển số xe=license_plate|plate_number; Số khung=chassis_number; Số máy=engine_number
date: Ngày nhận xe=pickup_date; Ngày trả xe=dropoff_date|vehicle_return_date; Hạn đăng kiểm=inspection_expiry
name: Chủ xe=vehicle_owner; Khách thuê xe=renter_name; Người giao xe=vehicle_deliverer
tiec_cuoi ; HỢP ĐỒNG ĐẶT TIỆC, PHIẾU ĐẶT BÀN
money: Giá mỗi bàn=price_per_table; Tiền nước uống=beverage_cost|drinks_cost; Phí trang trí=decoration_fee; Phí phục vụ=service_fee; Tiền đặt chỗ=booking_deposit
code: Mã đặt tiệc=event_booking_code; Mã sảnh=hall_code; Mã thực đơn=menu_code
date: Ngày tổ chức=event_date; Ngày chốt thực đơn=menu_confirmation_date; Ngày đặt tiệc=reservation_date
name: Cô dâu=bride_name; Chú rể=groom_name; Quản lý sảnh=hall_manager
cam_do ; GIẤY CẦM ĐỒ, BIÊN NHẬN CẦM CỐ
money: Giá trị định giá=appraised_value; Số tiền cầm=pawn_amount; Lãi theo ngày=daily_interest; Phí lưu kho=storage_fee; Tiền chuộc=redemption_amount
code: Số biên nhận cầm=pawn_ticket_number; Mã món đồ=item_code; Số giấy tờ xe=vehicle_paper_number
date: Ngày cầm=pawn_date; Ngày chuộc=redemption_date; Hạn chuộc=redemption_deadline
name: Người cầm đồ=pawner_name; Người định giá=appraiser_name; Người chứng kiến=onlooker_name
quyen_gop ; PHIẾU TIẾP NHẬN TÀI TRỢ, GIẤY XÁC NHẬN QUYÊN GÓP
money: Số tiền ủng hộ=donation_amount|contribution_amount; Mục tiêu gây quỹ=fundraising_goal; Đã phân bổ=allocated_amount; Quỹ còn lại=remaining_fund; Chi phí tổ chức=organizing_cost
code: Mã chiến dịch=campaign_code; Mã nhà tài trợ=donor_code; Số giấy xác nhận=confirmation_number
date: Ngày tiếp nhận tài trợ=donation_received_date; Ngày bắt đầu chiến dịch=campaign_start_date; Ngày kết thúc chiến dịch=campaign_end_date
name: Nhà tài trợ=donor_name|sponsor_name; Người tiếp nhận=recipient_officer; Trưởng ban vận động=campaign_chair
dau_thau ; THÔNG BÁO KẾT QUẢ ĐẤU THẦU, HỒ SƠ DỰ THẦU
money: Giá gói thầu=package_price; Giá dự thầu=bid_price|tender_price; Giá trúng thầu=winning_price|awarded_price; Bảo lãnh dự thầu=bid_security; Giá sàn=floor_price
code: Số thông báo mời thầu=tender_notice_number; Mã gói thầu=package_code; Số quyết định=decision_number
date: Ngày mở thầu=bid_opening_date; Ngày đóng thầu=bid_closing_date; Ngày công bố=announcement_date
name: Bên mời thầu=tendering_party; Nhà thầu trúng=winning_bidder; Tổ trưởng chuyên gia=expert_team_lead
nhap_khau ; TỜ KHAI HÀNG NHẬP, BẢNG TÍNH THUẾ NHẬP KHẨU
money: Trị giá tính thuế=taxable_value|customs_value; Thuế nhập khẩu=import_duty; Thuế tiêu thụ đặc biệt=excise_tax; Phí kiểm dịch=quarantine_fee; Phí lưu bãi=demurrage_fee
code: Mã HS=hs_code; Số vận tải đơn=bill_of_lading_number; Số container=container_number
date: Ngày đăng ký tờ khai=declaration_registration_date; Ngày cập cảng=arrival_date; Ngày thông quan=clearance_date
name: Người khai hải quan=customs_declarant; Người xuất khẩu=exporter_name; Người nhập khẩu=importer_name
dat_dai ; GIẤY CHUYỂN NHƯỢNG ĐẤT, HỒ SƠ ĐỊA CHÍNH
money: Giá chuyển nhượng=transfer_price; Thuế trước bạ=registration_tax|stamp_duty; Lệ phí địa chính=cadastral_fee; Tiền sử dụng đất=land_use_fee; Giá đất theo khung=official_land_price
code: Số thửa=parcel_number|plot_number; Tờ bản đồ số=map_sheet_number; Số sổ đỏ=land_certificate_number
date: Ngày cấp sổ=certificate_issue_date; Ngày chuyển nhượng=transfer_date; Ngày đo đạc=survey_date
name: Bên chuyển nhượng=transferor_name; Bên nhận chuyển nhượng=transferee_name; Công chứng viên=notary_name
ngan_sach ; DỰ TOÁN NGÂN SÁCH, BÁO CÁO CHI TIÊU
money: Ngân sách được cấp=granted_budget|approved_budget; Chi thực tế=actual_expense; Dự toán ban đầu=initial_estimate; Phần vượt dự toán=budget_overrun; Dự phòng=contingency_amount
code: Mã ngân sách=budget_code; Mã khoản mục=line_item_code; Số tờ trình=proposal_number
date: Ngày lập dự toán=estimate_date; Ngày phê duyệt ngân sách=budget_approval_date; Ngày khóa sổ=closing_date
name: Người lập dự toán=estimator_name; Trưởng phòng tài chính=finance_manager; Kiểm toán viên=auditor_name
the_tin_dung ; SAO KÊ THẺ, THÔNG BÁO THẺ TÍN DỤNG
money: Hạn mức thẻ=credit_limit; Hạn mức còn lại=available_credit; Thanh toán tối thiểu=minimum_payment; Dư nợ cuối kỳ=closing_balance|statement_balance; Phí thường niên=annual_fee
code: Số thẻ=card_number; Mã tham chiếu thẻ=card_reference_code; Mã chuẩn chi=authorization_code
date: Ngày sao kê=statement_date; Ngày hết hạn thẻ=card_expiry_date; Ngày quẹt thẻ=swipe_date
name: Chủ thẻ chính=primary_cardholder; Chủ thẻ phụ=supplementary_cardholder; Nhân viên hỗ trợ=support_agent
co_tuc ; THÔNG BÁO CHI TRẢ CỔ TỨC, XÁC NHẬN SỞ HỮU CỔ PHẦN
money: Mệnh giá=par_value|face_value; Cổ tức được nhận=dividend_amount; Thuế khấu trừ=withholding_tax; Giá thị trường=market_price; Vốn góp=contributed_capital
code: Mã cổ phiếu=stock_code|ticker_symbol; Mã cổ đông=shareholder_code; Số chứng nhận cổ phần=share_certificate_number
date: Ngày chốt danh sách=record_date; Ngày chi trả=payout_date; Ngày giao dịch không hưởng quyền=ex_dividend_date
name: Cổ đông=shareholder_name; Người đại diện pháp luật=legal_representative; Người công bố thông tin=disclosure_officer
tu_phap ; GIẤY TRIỆU TẬP, BIÊN BẢN HÒA GIẢI
money: Tiền bồi thường=compensation_amount; Án phí=court_fee; Giá trị tranh chấp=disputed_value; Tiền phạt hành chính=administrative_fine
code: Số vụ án=case_number; Số giấy triệu tập=summons_number; Số phòng xử=courtroom_number
date: Ngày xét xử=hearing_date; Ngày thụ lý=case_acceptance_date; Ngày kháng cáo=appeal_date
name: Nguyên đơn=plaintiff_name; Bị đơn=defendant_name; Thẩm phán=judge_name
thu_vien ; PHIẾU MƯỢN SÁCH, THẺ THƯ VIỆN
money: Giá bìa=cover_price; Tiền đặt cọc sách=book_deposit; Phí trễ sách=overdue_book_fee; Phí làm thẻ=card_issuance_fee
code: Số thẻ thư viện=library_card_number; Mã sách=book_code; Mã kệ=shelf_code
date: Ngày mượn=borrow_date|checkout_day; Hạn trả sách=book_due_date; Ngày trả thực tế=actual_return_date
name: Người mượn sách=reader_name; Tác giả=author_name; Thủ thư=librarian_name
xet_nghiem_mau ; PHIẾU NHẬN MẪU, PHIẾU HẸN TRẢ KẾT QUẢ
money: Phí xét nghiệm=test_fee|lab_fee; Phí lấy mẫu tại nhà=home_sampling_fee; Tiền đã thu=collected_amount; Tiền còn thiếu=amount_short
code: Mã mẫu=sample_code|specimen_id; Mã phiếu chỉ định=referral_code; Số thứ tự=queue_number
date: Ngày thu mẫu=sampling_date; Ngày trả kết quả=result_date; Ngày sinh=date_of_birth|birth_date
name: Người lấy mẫu=sample_collector; Bác sĩ yêu cầu=ordering_physician; Kỹ thuật viên=lab_technician
tiem_chung ; SỔ TIÊM CHỦNG, PHIẾU TIÊM VẮC XIN
money: Giá vắc xin=vaccine_price; Phí tiêm=injection_fee; Giá trọn gói=package_total_price; Tiền giữ chỗ=slot_holding_fee
code: Số lô vắc xin=vaccine_lot_number|batch_number; Mã người tiêm=vaccinee_code; Mã cơ sở=facility_code
date: Ngày tiêm=vaccination_date; Ngày tiêm nhắc=booster_date; Hạn dùng vắc xin=vaccine_expiry_date
name: Người được tiêm=vaccinee_name; Người giám hộ=legal_guardian; Điều dưỡng=nurse_name
nong_san ; PHIẾU THU MUA NÔNG SẢN, HỢP ĐỒNG BAO TIÊU
money: Giá thu mua=purchase_price; Tiền phân bón=fertilizer_cost; Tiền ứng giống=seed_advance; Trừ tạp chất=impurity_deduction; Tiền nông dân nhận=farmer_proceeds
code: Mã vùng trồng=growing_area_code; Mã lô hàng=shipment_lot_code; Số phiếu cân=weighing_slip_number
date: Ngày thu hoạch=harvest_date; Ngày xuống giống=planting_date; Ngày cân hàng=weighing_date
name: Nông dân=farmer_name; Thương lái=trader_name; Nhân viên cân=weigher_name
ky_tuc ; HỢP ĐỒNG NỘI TRÚ, PHIẾU ĐĂNG KÝ PHÒNG
money: Tiền phòng=room_charge; Tiền cọc phòng=room_deposit; Tiền internet=internet_fee; Tiền giặt ủi=laundry_fee; Phí hư hỏng=damage_fee
code: Số phòng=room_number; Số giường=bed_number; Mã thẻ ra vào=access_card_code
date: Ngày vào ở=move_in_date; Ngày trả phòng ở=move_out_date; Ngày kiểm tra phòng=room_inspection_date
name: Người ở=resident_name|occupant_name; Trưởng phòng ở=room_leader; Quản lý ký túc xá=dormitory_manager
quang_cao ; HỢP ĐỒNG QUẢNG CÁO, BÁO CÁO CHIẾN DỊCH
money: Chi phí thiết kế=design_cost; Chi phí phát sóng=broadcast_cost|airtime_cost; Hoa hồng đại lý=agency_commission; Ngân sách truyền thông=media_budget; Chi phí in ấn=printing_cost
code: Mã quảng cáo=ad_code; Số giấy phép=permit_number|licence_number; Mã kênh=channel_code
date: Ngày lên sóng=air_date; Ngày kết thúc phát=broadcast_end_date; Ngày nghiệm thu quảng cáo=ad_acceptance_date
name: Nhãn hàng=advertiser_name; Người mẫu=model_name_person; Giám đốc sáng tạo=creative_director
phan_mem ; HỢP ĐỒNG PHẦN MỀM, PHIẾU GIA HẠN DỊCH VỤ
money: Phí bản quyền=licence_fee|license_fee; Phí triển khai=deployment_fee|implementation_fee; Phí bảo trì=maintenance_fee; Phí nâng cấp=upgrade_fee; Phí đào tạo=training_fee
code: Mã kích hoạt=activation_code; Mã gói dịch vụ=subscription_plan_code; Mã yêu cầu hỗ trợ=support_request_code
date: Ngày kích hoạt=activation_date; Ngày gia hạn=renewal_date; Ngày hết hạn bản quyền=licence_expiry_date
name: Người dùng chính=primary_user; Quản trị hệ thống=system_administrator; Nhân viên triển khai=implementation_staff
the_thao ; PHIẾU ĐĂNG KÝ GIẢI ĐẤU, HỢP ĐỒNG HUẤN LUYỆN
money: Lệ phí thi đấu=entry_fee; Tiền thưởng=prize_money; Phí huấn luyện=coaching_fee; Phí sân bãi=venue_fee; Tiền trang phục=uniform_cost
code: Số áo đấu=jersey_number; Mã đội=team_code; Mã trận đấu=match_code
date: Ngày khai mạc=opening_date; Ngày bế mạc=closing_ceremony_date; Ngày thi đấu=match_date
name: Vận động viên=athlete_name; Huấn luyện viên=coach_name; Trọng tài=referee_name
ve_may_bay ; XÁC NHẬN ĐẶT VÉ, THẺ LÊN MÁY BAY
money: Giá vé cơ bản=base_fare; Phí sân bay=airport_fee; Phí hành lý=baggage_fee; Phí chọn chỗ=seat_selection_fee; Phí đổi vé=ticket_change_fee
code: Mã đặt chỗ=reservation_locator|booking_reference; Số vé điện tử=e_ticket_number; Cửa ra máy bay=boarding_gate
date: Ngày xuất vé=ticketing_date; Ngày bay đi=outbound_date; Ngày bay về=inbound_date
name: Hành khách chính=lead_passenger; Người đặt vé=booker_name; Người đi cùng=companion_name
bao_tri ; PHIẾU BẢO TRÌ THIẾT BỊ, LỆNH BẢO DƯỠNG
money: Chi phí vật tư=material_cost|parts_cost; Chi phí nhân công=labor_cost; Chi phí thuê ngoài=outsourcing_cost; Chi phí dự kiến=estimated_cost; Chi phí vận hành=operating_cost
code: Mã máy=machine_code; Số lệnh bảo trì=maintenance_order_number; Mã linh kiện=part_code
date: Ngày báo hỏng=failure_report_date; Ngày bảo trì gần nhất=last_maintenance_date; Ngày bảo trì kế tiếp=next_maintenance_date
name: Người báo hỏng=fault_reporter; Kỹ sư bảo trì=maintenance_engineer; Quản đốc=workshop_foreman
tuyen_dung ; PHIẾU ỨNG TUYỂN, THƯ MỜI NHẬN VIỆC
money: Lương mong muốn=expected_pay; Lương thử việc=probation_pay; Thu nhập hiện tại=current_income; Thưởng ký kết=signing_bonus
code: Mã ứng viên=candidate_code; Mã vị trí=position_code; Mã tin tuyển dụng=job_posting_code
date: Ngày phỏng vấn=interview_date; Ngày nhận việc=onboarding_date; Ngày nộp hồ sơ=application_date
name: Ứng viên=candidate_name|applicant_name; Người phỏng vấn=interviewer_name; Người giới thiệu=referrer_name
an_ninh ; BIÊN BẢN SỰ VIỆC, SỔ TRỰC BẢO VỆ
money: Thiệt hại ước tính=estimated_damage; Tiền đền bù=reparation_amount; Chi phí khắc phục=remediation_cost; Giá trị tài sản mất=lost_property_value
code: Mã sự việc=incident_code; Số chốt trực=guard_post_number; Mã camera=camera_code
date: Ngày xảy ra=occurrence_date; Ngày lập biên bản=report_date; Ngày xử lý xong=resolution_date
name: Người phát hiện=discoverer_name; Bảo vệ trực=guard_on_duty; Người liên quan=involved_person
"""


def load_extra_topics() -> dict[str, dict]:
    out: dict[str, dict] = {}
    cur: dict = {}
    for line in filter(None, (x.strip() for x in _RAW.splitlines())):
        head, _, rest = line.partition(":")
        if head in ("money", "code", "date", "name") and rest:
            cur[head] = rest.strip()
        else:
            name, titles = line.split(" ; ")
            cur = out.setdefault(name, {"titles": [t.strip() for t in titles.split(",")]})
    return out
