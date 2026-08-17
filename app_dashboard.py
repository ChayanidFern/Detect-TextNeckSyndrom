import torch
# Monkeypatch torch.load to force weights_only=False to bypass PyTorch 2.6+ restriction
original_load = torch.load
torch.load = lambda *args, **kwargs: original_load(*args, **{**kwargs, 'weights_only': False})

from ultralytics import YOLO
import cv2
import numpy as np
import os
import time
import csv

try:
    import winsound  # สำหรับสร้างเสียงเตือนบน Windows
except ImportError:
    winsound = None

# --- การตั้งค่าสำหรับการใช้งานจริง (Configurations) ---
MODEL_PATH = 'runs/pose/train/weights/best.pt'
CSV_LOG_PATH = 'posture_history.csv'

# เงื่อนไขระบบควบคุมอัลกอริทึม
CVA_THRESHOLD = 44.0       # ขีดจำกัดคอยื่นรุนแรง
ALERT_DURATION_LIMIT = 5.0  # นั่งผิดท่าติดต่อกันเกิน 5 วินาทีถึงส่งเสียงเตือน
ALPHA = 0.20                # ตัวคูณความเรียบเนียน (Smoothing factor ของอัลกอริทึม EMA)

def extract_best_keypoints(results):
    """ดึง Keypoints จากคนที่มี Confidence สูงสุดและมีพิกัดครบ 3 จุด"""
    if results.keypoints is None or len(results.keypoints.data) == 0:
        return None
    best_conf = -1.0
    best_kpts = None
    for i, kpt_data in enumerate(results.keypoints):
        conf = 1.0
        if results.boxes is not None and len(results.boxes) > i:
            conf = float(results.boxes[i].conf[0].cpu().numpy())
        if conf > best_conf:
            kpts_xy = kpt_data.xy[0].cpu().numpy()
            if len(kpts_xy) >= 3 and np.all(kpts_xy[:3] > 0):
                best_conf = conf
                best_kpts = kpts_xy[:3]
    return best_kpts

class PostureMonitor:
    def __init__(self, model_path, csv_path):
        if not os.path.exists(model_path):
            print(f"⚠️ ไม่พบโมเดลที่ '{model_path}' สลับไปใช้โมเดลเริ่มต้นชั่วคราว")
            model_path = 'yolov8n-pose.pt'
        self.model = YOLO(model_path)
        self.csv_path = csv_path
        
        # ตัวแปรจับเวลาแจ้งเตือน
        self.bad_posture_start_time = None
        self.is_alerting = False
        
        # ตัวแปรบันทึกค่าก่อนหน้าสำหรับ อัลกอริทึมที่ 1 (EMA Smoother)
        self.prev_cva = None
        self.prev_hta = None
        self.prev_health_score = 100.0  # คะแนนสุขภาพเริ่มต้นคือ 100 เต็ม
        
        # ตัวแปรประวัติสถิติเฟรม
        self.total_frames = 0
        self.normal_frames = 0
        self.mild_frames = 0
        self.severe_frames = 0
        
        # บันทึกเวลาเพื่อคุมความถี่ในการเซฟ CSV (ทุกๆ 2 วินาที)
        self.last_log_time = time.time()
        
        # สร้างไฟล์ CSV และเขียน Header
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(["Timestamp", "CVA_Raw", "CVA_Smoothed", "HTA_Raw", "HTA_Smoothed", "Health_Score", "CVA_Status", "HTA_Status", "Alert_Triggered"])

    def smooth_value(self, current, previous, alpha):
        """
        [อัลกอริทึมที่ 1] Exponential Moving Average (EMA)
        ช่วยขจัดสัญญาณรบกวน (Jitter) ทำให้ค่าองศาสมูทเรียบเนียน
        """
        if previous is None:
            return current
        return (alpha * current) + ((1 - alpha) * previous)

    def calculate_health_score(self, cva, hta):
        """
        [อัลกอริทึมที่ 2] Posture Health Score Classifier (0 - 100)
        หักคะแนนตามสัดส่วนความเอียงเพื่อบอกประสิทธิภาพโดยรวม
        """
        score = 100.0
        
        # หักคะแนน CVA (เกณฑ์คือ 50 องศาขึ้นไปถือเป็นหลังตรง)
        if cva < 50.0:
            cva_penalty = (50.0 - cva) * 3.0
            score -= cva_penalty
            
        # หักคะแนน HTA (เกณฑ์คือไม่ควรเอียงเกิน 5 องศา)
        if hta > 5.0:
            hta_penalty = (hta - 5.0) * 4.0
            score -= hta_penalty
            
        # จำกัดคะแนนไม่ให้เกิน 100 และไม่ต่ำกว่า 0
        score = max(0.0, min(100.0, score))
        return score

    def log_to_csv(self, cva_raw, cva_smooth, hta_raw, hta_smooth, health_score, cva_status, hta_status, alert_triggered):
        current_time = time.time()
        if current_time - self.last_log_time >= 2.0:
            timestamp = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(current_time))
            with open(self.csv_path, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    timestamp, 
                    f"{cva_raw:.1f}", f"{cva_smooth:.1f}", 
                    f"{hta_raw:.1f}", f"{hta_smooth:.1f}", 
                    f"{health_score:.1f}", cva_status, hta_status, int(alert_triggered)
                ])
            self.last_log_time = current_time

    def process_frame(self, img):
        self.total_frames += 1
        results = self.model(img, verbose=False)[0]
        
        cva_raw, hta_raw = None, None
        cva_smooth, hta_smooth = None, None
        health_score = 100.0
        cva_status, hta_status = "Unknown", "Unknown"
        alert_active = False

        keypoints = extract_best_keypoints(results)

        if keypoints is not None:
            canthus, tragus, c7 = keypoints[0], keypoints[1], keypoints[2]
            kpt_names = ["canthus", "tragus", "c7"]

            # วาดคีย์พอยท์บนภาพ
            for idx, (px, py) in enumerate([canthus, tragus, c7]):
                cv2.putText(img, kpt_names[idx], (int(px), int(py) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                cv2.circle(img, (int(px), int(py)), 6, (0, 0, 255), -1)

            # 1. คำนวณองศาดิบจากภาพ (Raw Angles)
            # dy เป็นบวกเมื่อหู (tragus) อยู่สูงกว่า c7 ในพิกัดภาพ
            dy_cva = c7[1] - tragus[1]
            dx_cva = abs(tragus[0] - c7[0])
            cva_raw = np.degrees(np.arctan2(dy_cva, dx_cva))

            dy_hta = abs(canthus[1] - tragus[1])
            dx_hta = abs(canthus[0] - tragus[0])
            hta_raw = np.degrees(np.arctan2(dy_hta, dx_hta))

            # 2. [รันอัลกอริทึมที่ 1] ฟิลเตอร์กรองความเนียนเรียบ (EMA Filter)
            cva_smooth = self.smooth_value(cva_raw, self.prev_cva, ALPHA)
            hta_smooth = self.smooth_value(hta_raw, self.prev_hta, ALPHA)
            
            # อัปเดตเก็บค่าประวัติสำหรับรันเฟรมถัดไป
            self.prev_cva = cva_smooth
            self.prev_hta = hta_smooth

            # 3. [รันอัลกอริทึมที่ 2] ประมวลผลคะแนนสุขภาพสรีระและทำ EMA ซ้ำเพื่อให้ตัวคะแนนขยับนิ่มนวลขึ้น
            raw_score = self.calculate_health_score(cva_smooth, hta_smooth)
            health_score = self.smooth_value(raw_score, self.prev_health_score, ALPHA)
            self.prev_health_score = health_score

            # วาดเส้นเชื่อมตามพิกัดคีย์พอยท์
            cv2.line(img, (int(c7[0]), int(c7[1])), (int(tragus[0]), int(tragus[1])), (255, 0, 0), 2)
            cv2.line(img, (int(tragus[0]), int(tragus[1])), (int(canthus[0]), int(canthus[1])), (0, 255, 255), 2)

            # สรุปสถานะคอคอยื่นโดยใช้ค่า Smoothed CVA
            if cva_smooth > 50:
                cva_status = "Normal"
                cva_color  = (0, 255, 0)
                self.normal_frames += 1
            elif cva_smooth >= CVA_THRESHOLD:
                cva_status = "Mild Forward Head"
                cva_color  = (0, 165, 255)
                self.mild_frames += 1
            else:
                cva_status = "Severe Forward Head"
                cva_color  = (0, 0, 255)
                self.severe_frames += 1
                
            if hta_smooth <= 5:
                hta_status = "Normal"
                hta_color  = (0, 255, 0)
            elif hta_smooth <= 10:
                hta_status = "Mild Tilt"
                hta_color  = (0, 165, 255)
            else:
                hta_status = "Severe Tilt"
                hta_color  = (0, 0, 255)

            # ระบบเตือนด้วยเสียง (winsound) ตามเวลาหน่วงสะสม
            if cva_smooth < CVA_THRESHOLD:
                if self.bad_posture_start_time is None:
                    self.bad_posture_start_time = time.time()
                else:
                    elapsed_time = time.time() - self.bad_posture_start_time
                    if elapsed_time >= ALERT_DURATION_LIMIT:
                        alert_active = True
                        if winsound is not None:
                            try:
                                winsound.Beep(1000, 200)
                            except Exception:
                                pass
                        cv2.putText(img, "⚠️ ALERT: PLEASE FIX POSTURE!", (50, 150),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            else:
                self.bad_posture_start_time = None

            # แสดงผลข้อมูลบนภาพวิดีโอ
            cv2.putText(img, f"CVA: {cva_smooth:.1f} deg ({cva_status})", (30, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, cva_color, 2)
            cv2.putText(img, f"HTA: {hta_smooth:.1f} deg ({hta_status})", (30, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, hta_color, 2)
            
            # วาดสีระบุคะแนนตามคุณภาพ (เขียว=ดี, ส้ม=เริ่มแย่, แดง=วิกฤต)
            score_color = (0, 255, 0) if health_score >= 80 else ((0, 165, 255) if health_score >= 50 else (0, 0, 255))
            cv2.putText(img, f"Posture Score: {health_score:.1f}/100", (30, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, score_color, 2)
            
            # บันทึกประวัติ
            self.log_to_csv(cva_raw, cva_smooth, hta_raw, hta_smooth, health_score, cva_status, hta_status, alert_active)
        else:
            cv2.putText(img, "No Person Detected", (30, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            self.bad_posture_start_time = None

        # แถบสรุปสถิติด้านล่างภาพ
        if self.total_frames > 0:
            normal_pct = (self.normal_frames / self.total_frames) * 100
            severe_pct = (self.severe_frames / self.total_frames) * 100
            stats_text = f"Stats -> Normal: {normal_pct:.1f}% | Severe: {severe_pct:.1f}%"
            cv2.rectangle(img, (0, img.shape[0] - 40), (img.shape[1], img.shape[0]), (50, 50, 50), -1)
            cv2.putText(img, stats_text, (15, img.shape[0] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # หากอยู่ในช่วงนับถอยหลัง ให้โชว์วิเตือน
        if self.bad_posture_start_time is not None and not alert_active:
            countdown = ALERT_DURATION_LIMIT - (time.time() - self.bad_posture_start_time)
            if countdown > 0:
                cv2.putText(img, f"Alert in: {countdown:.1f}s", (30, 160),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

        return img

def start_monitor():
    monitor = PostureMonitor(MODEL_PATH, CSV_LOG_PATH)
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Error: ไม่สามารถเข้าถึงกล้องเว็บแคมได้")
        return

    print(f"\n==========================================")
    print(f"🖥️  ระบบตรวจจับและประเมินสถิติสรีระขั้นสูง (EMA + Health Classifier)")
    print(f"==========================================")
    print(f"- บันทึกประวัติลงไฟล์: {CSV_LOG_PATH}")
    print(f"- อัลกอริทึมกรองสั่น (EMA Factor): {ALPHA}")
    print(f"- กดปุ่ม 'q' เพื่อเลิกใช้งาน")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("สัญญาณภาพขาดหาย")
            break

        processed_frame = monitor.process_frame(frame)
        cv2.imshow("Posture Wellness Monitor Dashboard", processed_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\n✅ ปิดระบบและเก็บบันทึกประวัติเรียบร้อยแล้ว")

if __name__ == "__main__":
    start_monitor()
