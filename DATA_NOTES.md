# ข้อมูลและขอบเขตการตีความ

ผู้ใช้ระบุแหล่งดาวน์โหลด: https://www.kaggle.com/datasets/kundanbedmutha/hotel-booking-reservation
ไฟล์ที่ใช้จริง: hotel_bookings_updated_2024.csv จำนวน 119,390 แถว 33 คอลัมน์ ตรวจตัวตนไฟล์ด้วย SHA256 ใน results/audit.json
การเปิดหน้า Kaggle ในรอบตรวจนี้ไม่คืน data dictionary ให้ตรวจสอบ จึงไม่ได้ยืนยัน license สกุลเงิน หรือวิธีดัดแปลงข้อมูลจากหน้าเว็บ
ปี arrival_date_year และปี reservation_status_date เป็น 2024 ทั้งหมด; hotel มี 30 ค่าในรูปประเภทโรงแรมและเมือง ไม่ใช้เมือง และไม่อนุมานว่าข้อมูลสะท้อนตลาดโรงแรมอินเดียจริงจากชื่อเมืองเพียงอย่างเดียว

## ความหมายที่ใช้ในโครงงาน
- is_canceled: target 0/1 ของการยกเลิก
- adr: target อัตราค่าห้องพักเฉลี่ยต่อวันตามค่าที่บันทึก รวมรายการที่ยกเลิก หน่วยเงินยังไม่ยืนยัน ไม่เท่ากับรายได้รวม/รายได้ที่ได้รับจริง
- hotel_type: ส่วนหน้าของ hotel ก่อน " - "
- lead_time: ระยะล่วงหน้าของการจอง; arrival_date_month/week_number/day_of_month: รายละเอียดวันเข้าพัก
- stays_in_weekend_nights/stays_in_week_nights: จำนวนคืน; adults/children/babies: จำนวนผู้เข้าพัก
- meal, country, market_segment, distribution_channel, reserved_room_type, deposit_type, customer_type: รหัสหมวดหมู่ตามไฟล์ ไม่สร้างความหมายรหัสใหม่เอง
- agent/company: รหัสหมวดหมู่ ไม่ใช่ปริมาณ; ค่าว่างไม่จำเป็นต้องหมายถึงไม่มีตัวแทนหรือบริษัท
- is_repeated_guest, previous_cancellations, previous_bookings_not_canceled: ข้อมูลประวัติก่อนการจองปัจจุบันตามสมมติฐานของโครงงาน
ความหมายข้างต้นเป็นนิยามใช้งานของโครงงาน ไม่ใช่ data dictionary ที่ผ่านการรับรองจากผู้เผยแพร่ ต้องยืนยันว่าค่า input มีอยู่ ณ เวลารับการจอง/ก่อนเสนอราคา โดยเฉพาะค่าที่อาจอัปเดตย้อนหลัง

## คุณภาพข้อมูลและการแบ่งชุด
ADR <0 หนึ่งรายการ ตัดเฉพาะ regression; ADR=0 จำนวน 1,959 รายการ; ADR=5,400 หนึ่งรายการอยู่ใน development; ผู้เข้าพักรวมศูนย์ 180 รายการ; คืนรวมศูนย์ 715 รายการ เก็บค่าพิเศษในคะแนนหลักอย่างเปิดเผย
ไม่มีแถวซ้ำทั้ง 33 คอลัมน์ แต่ไม่มี booking/customer ID จึงพิสูจน์ความเป็นอิสระของรายการไม่ได้
test ที่มี input เหมือน development: classification 384/23,878 และ regression 19,609/23,878 ความเหมือนของ feature ไม่ใช่หลักฐานยืนยันการจองซ้ำ โดย regression ใช้เพียง 16 features และไม่มีวันเข้าพัก
random split ประเมินการกระจายใกล้เคียงกัน ไม่ยืนยัน temporal/external generalization
โครงงานปัจจุบันเป็นต้นแบบเชิงการศึกษา ต้องทดสอบข้อมูลโรงแรมเป้าหมายและตรวจความหมายรหัสก่อนใช้จริง
