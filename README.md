# Hotel ML — Final submission
เริ่มจาก Hotel_ML_Final.ipynb และ Report.pdf

## Local
แตก ZIP ทั้งชุด ติดตั้ง `python -m pip install -r requirements.txt` แล้วเปิด Notebook ด้วย Jupyter/VS Code (ติดตั้งแอปแยก)

## Colab
เปิด Hotel_ML_Final.ipynb ผ่าน Upload notebook แล้ว Run All; เมื่อถูกถามให้เลือก ZIP ให้เลือกไฟล์ ZIP ของโปรเจค
ค่าเริ่มต้นอ่านผลที่บันทึกไว้และทำนายข้อมูลใหม่ ไม่มีการฝึกใหม่

## Train again
ตั้ง RUN_TRAINING=True หรือ `python train_experiments.py` ใช้เวลามากกว่าการอ่านผลและเขียนทับ results/ และ risk_results/ 
ตัวเลขใน Markdown/รายงานเป็น snapshot

## Demo
เปิด Terminal ในโฟลเดอร์โปรเจคนี้ แล้วพิมพ์คำสั่ง
`python predict.py --input new_bookings_example.csv --output booking_predictions.csv`

## Contents
โมเดลและผลอยู่ results/; ตารางความเสี่ยงอยู่ risk_results/; แหล่งข้อมูลและข้อจำกัดอยู่ DATA_NOTES.md
Notebook มี Output จากการรันโหมดอ่านผล/ทำนายบน local Python
