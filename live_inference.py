import torch
# Monkeypatch torch.load to force weights_only=False to bypass PyTorch 2.6+ restriction
original_load = torch.load
torch.load = lambda *args, **kwargs: original_load(*args, **{**kwargs, 'weights_only': False})

from ultralytics import YOLO
import cv2
import numpy as np
import os
import threading
import queue
import time

class ThreadedRTSPCamera:
    """
    คลาสสำหรับดึงสัญญาณภาพจากกล้องแบบ Multithreading (ใช้เทรดเบื้องหลัง)
    ช่วยแก้ไขปัญหาวิดีโอดีเลย์สะสม (RTSP/Webcam buffer lag) ได้อย่างมีประสิทธิภาพ
    """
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

            # หากคิวเต็ม ดึงเฟรมเก่าออกไปทิ้ง เพื่อให้มีที่ว่างสำหรับเฟรมล่าสุด
            if self.q.full():
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    pass
            self.q.put(frame)

    def read(self):
        try:
            frame = self.q.get(timeout=1.0)
            return True, frame
        except queue.Empty:
            return False, None

    def isOpened(self):
        return self.cap.isOpened() and not self.stopped

    def release(self):
        self.stopped = True
        self.cap.release()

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

def process_frame(img, model):
    """
    ฟังก์ชันสำหรับรับภาพ (Frame) แล้วทำการทำนายพิกัดคีย์พอยท์ 
    พร้อมคำนวณมุม CVA, HTA และวาดข้อมูลแสดงผลลัพธ์ลงบนภาพ
    """
    results = model(img, verbose=False)[0]
    keypoints = extract_best_keypoints(results)
    
    if keypoints is None:
        cv2.putText(img, "No Person Detected", (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return img
    
    canthus, tragus, c7 = keypoints[0], keypoints[1], keypoints[2]
    kpt_names = ["canthus", "tragus", "c7"]

    # ── วาด keypoint + ชื่อ ──
    for idx, (px, py) in enumerate([canthus, tragus, c7]):
        cv2.putText(img, kpt_names[idx], (int(px), int(py) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        cv2.circle(img, (int(px), int(py)), 6, (0, 0, 255), -1)

    # ── CVA (Craniovertebral Angle) ──
    dy_cva = c7[1] - tragus[1]
    dx_cva = abs(tragus[0] - c7[0])
    cva = np.degrees(np.arctan2(dy_cva, dx_cva))

    # ── HTA (Head Tilt Angle) ──
    dy_hta = abs(canthus[1] - tragus[1])
    dx_hta = abs(canthus[0] - tragus[0])
    hta = np.degrees(np.arctan2(dy_hta, dx_hta))

    # ── วาดเส้นเชื่อม ──
    cv2.line(img, (int(c7[0]), int(c7[1])), (int(tragus[0]), int(tragus[1])), (255, 0, 0), 2)       # c7→tragus (น้ำเงิน)
    cv2.line(img, (int(tragus[0]), int(tragus[1])), (int(canthus[0]), int(canthus[1])), (0, 255, 255), 2) # tragus→canthus (เหลือง)

    # ── วาดเส้นแนวนอน reference ──
    cv2.line(img, (int(c7[0]) - 60, int(c7[1])), (int(c7[0]) + 60, int(c7[1])), (200, 200, 200), 1)
    cv2.line(img, (int(tragus[0]) - 60, int(tragus[1])), (int(tragus[0]) + 60, int(tragus[1])), (200, 200, 200), 1)

    # ── Status CVA ──
    if cva > 50:
        cva_status = "Normal"
        cva_color  = (0, 255, 0)
    elif cva >= 44:
        cva_status = "Mild Forward Head"
        cva_color  = (0, 165, 255)
    else:
        cva_status = "Severe Forward Head"
        cva_color  = (0, 0, 255)

    # ── Status HTA ──
    if hta <= 5:
        hta_status = "Normal"
        hta_color  = (0, 255, 0)
    elif hta <= 10:
        hta_status = "Mild Tilt"
        hta_color  = (0, 165, 255)
    else:
        hta_status = "Severe Tilt"
        hta_color  = (0, 0, 255)

    # ── แสดงค่าบนภาพ ──
    cv2.putText(img, f"CVA: {cva:.1f} deg ({cva_status})", (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, cva_color, 2)
    cv2.putText(img, f"HTA: {hta:.1f} deg ({hta_status})", (30, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, hta_color, 2)

    return img

def run_image_inference(model, img_path, save_path=None):
    """รันผลการตรวจจับจากรูปภาพเดี่ยว และแสดงผล พร้อมบันทึกภาพผลลัพธ์ถ้าต้องการ"""
    if not os.path.exists(img_path):
        img_files = [f for f in os.listdir('./data/images') if os.path.isfile(os.path.join('./data/images', f)) and f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        if img_files:
            img_path = os.path.join('./data/images', img_files[0])
            print(f"ℹ️ สลับไปใช้รูปภาพทดสอบในชุดข้อมูล: {img_path}")

    img = cv2.imread(img_path)
    if img is None:
        print(f"Error: ไม่สามารถโหลดรูปภาพได้ที่ {img_path}")
        return
    
    processed_img = process_frame(img, model)
    
    if save_path:
        cv2.imwrite(save_path, processed_img)
        print(f"บันทึกรูปภาพผลลัพธ์สำเร็จที่: {save_path}")
        
    cv2.imshow('Image Inference', processed_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def run_webcam_inference(model):
    """รันการตรวจจับแบบ Real-Time จากกล้อง Webcam"""
    # 🔴 [แก้ไขจุดที่ 3] เรียกใช้ระบบดึงสัญญาณแบบ Threaded ป้องกันบัฟเฟอร์ภาพดีเลย์
    cap = ThreadedRTSPCamera(0)  
    if not cap.isOpened():
        print("Error: ไม่สามารถเปิดกล้อง Webcam ได้")
        return

    print("กำลังเริ่มกล้อง Webcam... (กดปุ่ม 'q' เพื่อออกจากโปรแกรม)")
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
            
        # ประมวลผลแต่ละเฟรม
        processed_frame = process_frame(frame, model)
        
        cv2.imshow('Live FHP & HTA Detection', processed_frame)
        
        # กด q เพื่อหยุดการทำงาน
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

def run_tapo_inference(model, ip_address, username, password, stream_type="stream1"):
    """
    รันการตรวจจับแบบ Real-Time จากกล้องวงจรปิด Tapo (เช่น C210) ผ่านโปรโตคอล RTSP
    """
    # stream1 = 1080p (ความละเอียดสูง), stream2 = 360p (ความละเอียดต่ำ/ประมวลผลไวขึ้น)
    rtsp_url = f"rtsp://{username}:{password}@{ip_address}:554/{stream_type}"
    
    print(f"\nกำลังเชื่อมต่อไปยังกล้อง Tapo C210 ที่: rtsp://{username}:******@{ip_address}:554/{stream_type}")
    
    # 🔴 [แก้ไขจุดที่ 3] เรียกใช้ ThreadedRTSPCamera แทน เพื่อให้ภาพจากกล้อง Tapo ลื่นไหลไม่กระตุกดีเลย์
    cap = ThreadedRTSPCamera(rtsp_url)
    
    if not cap.isOpened():
        print("\n❌ Error: ไม่สามารถเชื่อมต่อกับกล้อง Tapo ได้ กรุณาตรวจสอบ:")
        print("1. IP Address ของกล้องถูกต้องหรือไม่ (ดูในแอป Tapo -> Device Info)")
        print("2. สร้าง 'Camera Account' ในแอป Tapo แล้ว (Advanced Settings -> Camera Account)")
        print("3. พิมพ์ Username และ Password ตรงกันกับที่ตั้งค่าในแอป")
        print("4. คอมพิวเตอร์และกล้องเชื่อมต่ออยู่บน Router/Wi-Fi วงเดียวกัน")
        return

    print("✅ เชื่อมต่อกล้อง Tapo สำเร็จ! กำลังประมวลผลเฟรม... (กดปุ่ม 'q' เพื่อออกจากโปรแกรม)")
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
            
        processed_frame = process_frame(frame, model)
        
        cv2.imshow('Tapo C210 Live Detection', processed_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

def run_video_inference(model, video_path, save_path=None):
    """รันการตรวจจับจากไฟล์วิดีโอ และเซฟไฟล์วิดีโอผลลัพธ์"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: ไม่สามารถเปิดไฟล์วิดีโอได้ที่ {video_path}")
        return
        
    # ดึงคุณสมบัติของวิดีโอเดิมเพื่อนำมาใช้เซฟไฟล์ใหม่
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    out = None
    if save_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(save_path, fourcc, fps, (width, height))
        print(f"เริ่มการบันทึกวิดีโอไปที่: {save_path}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        processed_frame = process_frame(frame, model)
        
        if out:
            out.write(processed_frame)
            
        cv2.imshow('Video Inference', processed_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    if out:
        out.release()
    cv2.destroyAllWindows()
    print("เสร็จสิ้นการประมวลผลวิดีโอ")

if __name__ == '__main__':
    # กำหนด Path ของ Weights โมเดลที่ดีที่สุดหลังเทรนเสร็จ
    model_path = 'runs/pose/train/weights/best.pt'
    
    if not os.path.exists(model_path):
        print(f"⚠️ ไม่พบโมเดลที่ '{model_path}' กรุณาใช้โมเดลตั้งต้นชั่วคราว หรือเทรนโมเดลให้เสร็จก่อน")
        model_path = 'yolov8n-pose.pt'  # สลับไปใช้โมเดลตั้งต้นหากยังไม่มีผลการเทรน
        
    model = YOLO(model_path)
    
    # === 🚨 เลือกรูปแบบการใช้งานจริงที่ต้องการ (เอาเครื่องหมาย # ออกเพื่อเปิดใช้งาน) ===
    
    # รูปแบบที่ 1: ตรวจจับจากรูปภาพเดี่ยว และเซฟเก็บไว้
    image_input = './data/images/test.jpg'
    image_output = './output_result.jpg'
    run_image_inference(model, image_input, save_path=image_output)
    
    # รูปแบบที่ 2: เปิดกล้อง Webcam คอมพิวเตอร์เพื่อตรวจจับแบบ Real-Time
    # run_webcam_inference(model)
    
    # รูปแบบที่ 3: ดึงสัญญาณภาพจากกล้องวงจรปิด Tapo C210 (ผ่านโปรโตคอล RTSP)
    # tapo_ip = "192.168.1.XX"       # แทนที่ด้วย IP ของกล้องคุณ
    # tapo_user = "your_username"     # แทนที่ด้วย Username ที่ตั้งในแอป Tapo (Camera Account)
    # tapo_pass = "your_password"     # แทนที่ด้วย Password ที่ตั้งในแอป Tapo (Camera Account)
    # run_tapo_inference(model, tapo_ip, tapo_user, tapo_pass, stream_type="stream1")
    
    # รูปแบบที่ 4: ตรวจจับจากไฟล์วิดีโอ และเซฟวิดีโอผลลัพธ์
    # video_input = './test_video.mp4'
    # video_output = './output_video.mp4'
    # run_video_inference(model, video_input, save_path=video_output)
