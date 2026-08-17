import os
import shutil
import random

# path
out_dir = './out'
img_dir = './data/images'
label_dir = './data/labels'

# สร้างโฟลเดอร์
for folder in ['train', 'val']:
    os.makedirs(os.path.join(img_dir, folder), exist_ok=True)
    os.makedirs(os.path.join(label_dir, folder), exist_ok=True)

# หาไฟล์รูปเฉพาะที่เป็นไฟล์ภาพในโฟลเดอร์หลัก (ไม่ดึงโฟลเดอร์ย่อย train/val)
images = [f for f in os.listdir(img_dir) 
          if os.path.isfile(os.path.join(img_dir, f)) and f.lower().endswith(('.jpg', '.jpeg', '.png'))]

if not images:
    print("⚠️ ไม่พบรูปภาพใหม่ใน ./data/images สำหรับแบ่ง Train/Val")
else:
    # สุ่มแบ่ง 80/20
    random.seed(42)
    random.shuffle(images)
    split = int(len(images) * 0.8)
    train_imgs = images[:split]
    val_imgs   = images[split:]

    # copy รูปและ label
    for img in train_imgs:
        name = os.path.splitext(img)[0]
        shutil.copy(os.path.join(img_dir, img), os.path.join(img_dir, 'train', img))
        txt_path = os.path.join(out_dir, name + '.txt')
        if os.path.exists(txt_path):
            shutil.copy(txt_path, os.path.join(label_dir, 'train', name + '.txt'))

    for img in val_imgs:
        name = os.path.splitext(img)[0]
        shutil.copy(os.path.join(img_dir, img), os.path.join(img_dir, 'val', img))
        txt_path = os.path.join(out_dir, name + '.txt')
        if os.path.exists(txt_path):
            shutil.copy(txt_path, os.path.join(label_dir, 'val', name + '.txt'))

    print(f'✅ แบ่งชุดข้อมูลเรียบร้อย -> Train: {len(train_imgs)} รูป | Val: {len(val_imgs)} รูป')