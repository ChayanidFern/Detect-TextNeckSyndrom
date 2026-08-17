import torch
# Monkeypatch torch.load to force weights_only=False to bypass PyTorch 2.6+ restriction
original_load = torch.load
torch.load = lambda *args, **kwargs: original_load(*args, **{**kwargs, 'weights_only': False})

import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
import pandas as pd
import time
import os
import csv
import threading
import queue
import tempfile

# ตั้งค่าหน้าเว็บ Streamlit
st.set_page_config(
    page_title="Posture Wellness AI Dashboard",
    page_icon="🧘",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- โครงสร้างคลาสดึงภาพกล้องแยกเทรด (Threaded Camera Reader) ---
class ThreadedCamera:
    def __init__(self, src):
        self.cap = cv2.VideoCapture(src)
        self.q = queue.Queue(maxsize=3)
        self.stopped = False
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            if not ret:
                self.stopped = True
                break
            if self.q.full():
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    pass
            self.q.put(frame)

    def read(self):
        try:
            return True, self.q.get(timeout=0.5)
        except queue.Empty:
            return False, None

    def isOpened(self):
        return self.cap.isOpened() and not self.stopped

    def release(self):
        self.stopped = True
        self.cap.release()

# --- อัลกอริทึมคำนวณและประมวลผลมุมสรีระ ---
def smooth_value(current, previous, alpha):
    """[อัลกอริทึมที่ 1] Exponential Moving Average (EMA) เพื่อกรองสัญญาณแกว่ง"""
    if previous is None:
        return current
    return (alpha * current) + ((1 - alpha) * previous)

def calculate_health_score(cva, hta):
    """[อัลกอริทึมที่ 2] คำนวณคะแนนสุขภาพสรีระเต็ม 100 คะแนน"""
    score = 100.0
    if cva < 50.0:
        score -= (50.0 - cva) * 3.0
    if hta > 5.0:
        score -= (hta - 5.0) * 4.0
    return max(0.0, min(100.0, score))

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

# --- ฟังก์ชันหลักของระบบควบคุมแดชบอร์ด ---
def main():
    st.title("🧘 Posture Wellness AI Dashboard")
    st.markdown("ระบบวิเคราะห์สรีระการทำงานป้องกันออฟฟิศซินโดรมและตรวจจับศีรษะยื่น (Forward Head Posture) เรียบลื่นแบบ Real-Time")

    # --- ส่วนเมนูด้านซ้าย (Sidebar) ---
    st.sidebar.header("🛠️ แหล่งสัญญาณภาพ")
    input_mode = st.sidebar.selectbox("เลือกประเภทการป้อนข้อมูล", ["กล้องวิดีโอสด (Live Camera)", "อัปโหลดรูปภาพ (Single Image)", "อัปโหลดวิดีโอ (Video File)"])
    
    video_source = 0
    uploaded_file = None
    
    if input_mode == "กล้องวิดีโอสด (Live Camera)":
        camera_option = st.sidebar.radio("เลือกกล้อง", ["Webcam คอมพิวเตอร์", "กล้องวงจรปิด Tapo C210 (RTSP)"])
        if camera_option == "กล้องวงจรปิด Tapo C210 (RTSP)":
            rtsp_ip = st.sidebar.text_input("IP Address กล้อง", placeholder="เช่น 192.168.1.100")
            rtsp_user = st.sidebar.text_input("Camera Username", placeholder="ระบุผู้ใช้")
            rtsp_pass = st.sidebar.text_input("Camera Password", type="password", placeholder="ระบุรหัสผ่าน")
            if rtsp_ip and rtsp_user and rtsp_pass:
                video_source = f"rtsp://{rtsp_user}:{rtsp_pass}@{rtsp_ip}:554/stream1"
            else:
                st.sidebar.warning("กรุณากรอกข้อมูล RTSP ให้ครบถ้วน")
        else:
            video_source = 0
    elif input_mode == "อัปโหลดรูปภาพ (Single Image)":
        uploaded_file = st.sidebar.file_uploader("เลือกไฟล์รูปภาพ (.jpg, .jpeg, .png)", type=["jpg", "jpeg", "png"])
    elif input_mode == "อัปโหลดวิดีโอ (Video File)":
        uploaded_file = st.sidebar.file_uploader("เลือกไฟล์วิดีโอ (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"])

    st.sidebar.subheader("📈 ขีดจำกัดอัลกอริทึม")
    cva_threshold = st.sidebar.slider("ขีดจำกัดมุมก้มคอ CVA (องศา)", 40.0, 50.0, 44.0, 0.5)
    alpha = st.sidebar.slider("ระดับฟิลเตอร์ความเรียบเนียน (EMA Alpha)", 0.05, 0.5, 0.20, 0.05)
    
    st.sidebar.subheader("💾 การเก็บบันทึกประวัติ (CSV)")
    csv_path = st.sidebar.text_input("ชื่อไฟล์ประวัติการนั่ง", "posture_history.csv")
    
    col_csv1, col_csv2 = st.sidebar.columns(2)
    with col_csv1:
        if st.button("🧹 ล้างประวัติ"):
            if os.path.exists(csv_path):
                os.remove(csv_path)
                st.success("ล้าง CSV แล้ว!")
    
    # ตรวจสอบและสร้างไฟล์ CSV
    if not os.path.exists(csv_path):
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["Timestamp", "CVA_Raw", "CVA_Smoothed", "HTA_Raw", "HTA_Smoothed", "Health_Score", "CVA_Status", "HTA_Status"])

    with col_csv2:
        if os.path.exists(csv_path):
            with open(csv_path, 'rb') as f:
                st.download_button("📥 โหลด CSV", f, file_name="posture_history.csv", mime="text/csv")

    # โหลดโมเดล
    model_path = 'runs/pose/train/weights/best.pt'
    if not os.path.exists(model_path):
        model_path = 'yolov8n-pose.pt'
    
    @st.cache_resource
    def load_yolo_model(path):
        return YOLO(path)
    
    model = load_yolo_model(model_path)

    # --- Layout หลัก ---
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("📷 สัญญาณตรวจวิเคราะห์สรีระ")
        frame_placeholder = st.empty()

    with col2:
        st.subheader("📊 สถิติสุขภาพการนั่ง (Real-Time Stats)")
        metric_score = st.empty()
        metric_cva = st.empty()
        metric_hta = st.empty()
        
        st.markdown("---")
        st.subheader("📈 เปอร์เซ็นต์สัดส่วนพฤติกรรมสะสม")
        stat_normal = st.empty()
        stat_mild = st.empty()
        stat_severe = st.empty()

    st.subheader("📋 ประวัติพฤติกรรมล่าสุด (CSV Logger Preview)")
    table_placeholder = st.empty()

    # 1. โหมดประมวลผลรูปภาพเดี่ยว
    if input_mode == "อัปโหลดรูปภาพ (Single Image)" and uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, 1)
        
        results = model(frame, verbose=False)[0]
        keypoints = extract_best_keypoints(results)
        
        if keypoints is not None:
            canthus, tragus, c7 = keypoints[0], keypoints[1], keypoints[2]
            
            # คำนวณมุมสรีระถูกต้อง
            dy_cva = c7[1] - tragus[1]
            dx_cva = abs(tragus[0] - c7[0])
            cva_raw = np.degrees(np.arctan2(dy_cva, dx_cva))

            dy_hta = abs(canthus[1] - tragus[1])
            dx_hta = abs(canthus[0] - tragus[0])
            hta_raw = np.degrees(np.arctan2(dy_hta, dx_hta))
            
            health_score = calculate_health_score(cva_raw, hta_raw)

            # สถานะ
            if cva_raw > 50:
                cva_status, cva_color = "Normal", (0, 255, 0)
            elif cva_raw >= cva_threshold:
                cva_status, cva_color = "Mild FHP", (0, 165, 255)
            else:
                cva_status, cva_color = "Severe FHP", (0, 0, 255)

            hta_status = "Normal" if hta_raw <= 5 else ("Mild Tilt" if hta_raw <= 10 else "Severe Tilt")

            # วาดบนภาพ
            cv2.line(frame, (int(c7[0]), int(c7[1])), (int(tragus[0]), int(tragus[1])), (255, 0, 0), 2)
            cv2.line(frame, (int(tragus[0]), int(tragus[1])), (int(canthus[0]), int(canthus[1])), (0, 255, 255), 2)
            for pt in [canthus, tragus, c7]:
                cv2.circle(frame, (int(pt[0]), int(pt[1])), 6, (0, 0, 255), -1)

            cv2.putText(frame, f"CVA: {cva_raw:.1f} deg", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, cva_color, 2)
            cv2.putText(frame, f"HTA: {hta_raw:.1f} deg", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, f"Score: {health_score:.1f}", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            metric_score.metric("คะแนนสุขภาพท่าทาง", f"{health_score:.1f} / 100")
            metric_cva.metric("มุมตรงสรีระคอ (CVA)", f"{cva_raw:.1f}°", delta=cva_status)
            metric_hta.metric("มุมศีรษะเอียง (HTA)", f"{hta_raw:.1f}°", delta=hta_status)
        else:
            cv2.putText(frame, "No Person Detected", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

    # 2. โหมดประมวลผลวิดีโอสด หรือ ไฟล์วิดีโอ
    elif input_mode in ["กล้องวิดีโอสด (Live Camera)", "อัปโหลดวิดีโอ (Video File)"]:
        run_btn = st.checkbox("▶️ เริ่มต้นการตรวจจับ", value=False)
        
        if run_btn:
            if input_mode == "อัปโหลดวิดีโอ (Video File)":
                if uploaded_file is None:
                    st.error("กรุณาอัปโหลดไฟล์วิดีโอก่อนกดเริ่มต้น")
                    return
                tfile = tempfile.NamedTemporaryFile(delete=False)
                tfile.write(uploaded_file.read())
                cap = cv2.VideoCapture(tfile.name)
            else:
                cap = ThreadedCamera(video_source)

            prev_cva, prev_hta, prev_score = None, None, 100.0
            total_frames, normal_frames, mild_frames, severe_frames = 0, 0, 0, 0
            last_log_time = time.time()

            while run_btn:
                if input_mode == "อัปโหลดวิดีโอ (Video File)":
                    ret, frame = cap.read()
                else:
                    ret, frame = cap.read()

                if not ret:
                    if input_mode == "อัปโหลดวิดีโอ (Video File)":
                        st.success("ประมวลผลวิดีโอเสร็จสิ้นแล้ว!")
                        break
                    time.sleep(0.03)
                    continue

                total_frames += 1
                h_img, w_img, _ = frame.shape
                
                results = model(frame, verbose=False)[0]
                keypoints = extract_best_keypoints(results)
                
                cva_raw, hta_raw = None, None
                cva_smooth, hta_smooth = None, None
                health_score = 100.0
                cva_status, hta_status = "Unknown", "Unknown"

                cv2.rectangle(frame, (0, h_img - 40), (w_img, h_img), (40, 40, 40), -1)

                if keypoints is not None:
                    canthus, tragus, c7 = keypoints[0], keypoints[1], keypoints[2]
                    
                    dy_cva = c7[1] - tragus[1]
                    dx_cva = abs(tragus[0] - c7[0])
                    cva_raw = np.degrees(np.arctan2(dy_cva, dx_cva))

                    dy_hta = abs(canthus[1] - tragus[1])
                    dx_hta = abs(canthus[0] - tragus[0])
                    hta_raw = np.degrees(np.arctan2(dy_hta, dx_hta))

                    cva_smooth = smooth_value(cva_raw, prev_cva, alpha)
                    hta_smooth = smooth_value(hta_raw, prev_hta, alpha)
                    prev_cva, prev_hta = cva_smooth, hta_smooth

                    raw_score = calculate_health_score(cva_smooth, hta_smooth)
                    health_score = smooth_value(raw_score, prev_score, alpha)
                    prev_score = health_score

                    cv2.line(frame, (int(c7[0]), int(c7[1])), (int(tragus[0]), int(tragus[1])), (255, 0, 0), 2)
                    cv2.line(frame, (int(tragus[0]), int(tragus[1])), (int(canthus[0]), int(canthus[1])), (0, 255, 255), 2)
                    for pt in [canthus, tragus, c7]:
                        cv2.circle(frame, (int(pt[0]), int(pt[1])), 6, (0, 0, 255), -1)

                    if cva_smooth > 50:
                        cva_status, cva_color = "Normal", (0, 255, 0)
                        normal_frames += 1
                    elif cva_smooth >= cva_threshold:
                        cva_status, cva_color = "Mild FHP", (0, 165, 255)
                        mild_frames += 1
                    else:
                        cva_status, cva_color = "Severe FHP", (0, 0, 255)
                        severe_frames += 1

                    hta_status = "Normal" if hta_smooth <= 5 else ("Mild Tilt" if hta_smooth <= 10 else "Severe Tilt")

                    cv2.putText(frame, f"CVA: {cva_smooth:.1f} deg", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, cva_color, 2)
                    cv2.putText(frame, f"HTA: {hta_smooth:.1f} deg", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                    cv2.putText(frame, f"Score: {health_score:.1f}", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

                    current_time = time.time()
                    if current_time - last_log_time >= 2.0:
                        timestamp = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(current_time))
                        with open(csv_path, 'a', newline='', encoding='utf-8') as f:
                            writer = csv.writer(f)
                            writer.writerow([timestamp, f"{cva_raw:.1f}", f"{cva_smooth:.1f}", f"{hta_raw:.1f}", f"{hta_smooth:.1f}", f"{health_score:.1f}", cva_status, hta_status])
                        last_log_time = current_time
                else:
                    cv2.putText(frame, "No Person Detected", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                if total_frames > 0:
                    pct_norm = (normal_frames / total_frames) * 100
                    pct_sev = (severe_frames / total_frames) * 100
                    cv2.putText(frame, f"Normal Posture: {pct_norm:.1f}%  |  Severe Slouch: {pct_sev:.1f}%", 
                                (15, h_img - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

                if cva_smooth is not None:
                    delta_score = health_score - 80.0
                    metric_score.metric("คะแนนสุขภาพท่าทาง (Posture Score)", f"{health_score:.1f} / 100", delta=f"{delta_score:.1f}")
                    metric_cva.metric("มุมตรงสรีระคอ (CVA Angle)", f"{cva_smooth:.1f}°", delta=cva_status)
                    metric_hta.metric("มุมศีรษะเอียง (HTA Angle)", f"{hta_smooth:.1f}°", delta=hta_status)
                    
                    pct_normal = normal_frames / total_frames
                    pct_mild = mild_frames / total_frames
                    pct_severe = severe_frames / total_frames
                    
                    stat_normal.progress(pct_normal, text=f"ท่าทางหลังตรงปกติ (Normal): {pct_normal*100:.1f}%")
                    stat_mild.progress(pct_mild, text=f"เริ่มยื่นเล็กน้อย (Mild): {pct_mild*100:.1f}%")
                    stat_severe.progress(pct_severe, text=f"คอยื่นผิดท่ารุนแรง (Severe): {pct_severe*100:.1f}%")

                if os.path.exists(csv_path):
                    try:
                        df = pd.read_csv(csv_path)
                        if not df.empty:
                            table_placeholder.dataframe(df.tail(8), use_container_width=True)
                    except Exception:
                        pass
                    
                time.sleep(0.01)
                
            cap.release()

if __name__ == '__main__':
    main()
