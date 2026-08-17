import os
import shutil

# path ที่รูปอยู่ตอนนี้ (โฟลเดอร์ที่ download มา)
src_dir = './raw_images'

# path ปลายทาง
dst_dir = './data/images'
os.makedirs(dst_dir, exist_ok=True)

# copy รูปทั้งหมด
count = 0
for file in os.listdir(src_dir):
    if file.endswith(('.jpg', '.jpeg', '.png')):
        shutil.copy(os.path.join(src_dir, file),
                    os.path.join(dst_dir, file))
        count += 1

print(f'copy รูปทั้งหมด {count} รูป ไปไว้ที่ {dst_dir}')