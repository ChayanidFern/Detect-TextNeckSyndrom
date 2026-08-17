import os
import subprocess
import sys

def run_script(script_name):
    print(f'\n{"="*40}')
    print(f'กำลังรัน {script_name}')
    print(f'{"="*40}')
    result = subprocess.run([sys.executable, script_name], 
                           capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(f'Error: {result.stderr}')
        sys.exit(1)
    print(f'{script_name} เสร็จแล้ว ✅')

if __name__ == '__main__':
    # ขั้นตอนที่ 1 — จัดรูปเข้าโฟลเดอร์
    run_script('imgs_to_dir.py')

    # ขั้นตอนที่ 2 — แปลง annotation
    run_script('CVAT_to_cocoKeypoints.py')

    # ขั้นตอนที่ 3 — แบ่ง train/val
    run_script('split_data_train_val.py')

    # ขั้นตอนที่ 4 — เทรนโมเดล
    run_script('train.py')

    print('\n✅ เสร็จทุกขั้นตอน พร้อม inference ได้เลย')