import torch
# Monkeypatch torch.load to force weights_only=False to bypass PyTorch 2.6+ restriction
original_load = torch.load
torch.load = lambda *args, **kwargs: original_load(*args, **{**kwargs, 'weights_only': False})

from ultralytics import YOLO
import cv2
import numpy as np
import os

def extract_best_keypoints(results):
    """ดึง Keypoints จากคนที่มีค่า Confidence สูงสุดและมีพิกัดครบ 3 จุดหลัก"""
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

model_path = 'runs/pose/train/weights/best.pt'
if not os.path.exists(model_path):
    print(f"⚠️ ไม่พบไฟล์โมเดลที่ '{model_path}' สลับไปใช้โมเดลตั้งต้น yolov8n-pose.pt")
    model_path = 'yolov8n-pose.pt'

image_path = './data/images/test.jpg'
if not os.path.exists(image_path):
    img_files = [f for f in os.listdir('./data/images') if os.path.isfile(os.path.join('./data/images', f)) and f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if img_files:
        image_path = os.path.join('./data/images', img_files[0])
        print(f"ℹ️ สลับไปใช้รูปภาพทดสอบในชุดข้อมูล: {image_path}")
    else:
        print(f"⚠️ ไม่พบรูปภาพทดสอบใน ./data/images")
        exit()

img = cv2.imread(image_path)
model = YOLO(model_path)
results = model(image_path)[0]

keypoints = extract_best_keypoints(results)

if keypoints is None:
    cv2.putText(img, "No Person Detected", (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
else:
    canthus, tragus, c7 = keypoints[0], keypoints[1], keypoints[2]
    kpt_names = ["canthus", "tragus", "c7"]

    # ── วาด Keypoint + ชื่อ ──
    for idx, (px, py) in enumerate([canthus, tragus, c7]):
        cv2.putText(img, kpt_names[idx], (int(px), int(py) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        cv2.circle(img, (int(px), int(py)), 6, (0, 0, 255), -1)

    # ── CVA (Craniovertebral Angle) ──
    # dy เป็นบวกเมื่อหู (tragus) อยู่สูงกว่า c7 ในพิกัดภาพ
    dy_cva = c7[1] - tragus[1]
    dx_cva = abs(tragus[0] - c7[0])
    cva = np.degrees(np.arctan2(dy_cva, dx_cva))

    # ── HTA (Head Tilt Angle) ──
    dy_hta = abs(canthus[1] - tragus[1])
    dx_hta = abs(canthus[0] - tragus[0])
    hta = np.degrees(np.arctan2(dy_hta, dx_hta))

    # ── วาดเส้นเชื่อม ──
    cv2.line(img, (int(c7[0]), int(c7[1])), (int(tragus[0]), int(tragus[1])), (255, 0, 0), 2)
    cv2.line(img, (int(tragus[0]), int(tragus[1])), (int(canthus[0]), int(canthus[1])), (0, 255, 255), 2)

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

    cv2.putText(img, f"CVA: {cva:.1f} deg ({cva_status})", (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, cva_color, 2)
    cv2.putText(img, f"HTA: {hta:.1f} deg ({hta_status})", (30, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, hta_color, 2)

    print(f"CVA: {cva:.1f}° → {cva_status}")
    print(f"HTA: {hta:.1f}° → {hta_status}")

cv2.imshow('Result', img)
cv2.waitKey(0)
cv2.destroyAllWindows()