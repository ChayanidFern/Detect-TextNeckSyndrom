import os.path
from xml.dom import minidom

out_dir = './out'
if not os.path.exists(out_dir):
    os.makedirs(out_dir)

annotation_file = './annotations.xml'
if not os.path.exists(annotation_file):
    print(f"⚠️ ไม่พบไฟล์ {annotation_file} สำหรับทำการแปลงข้อมูล")
else:
    file = minidom.parse(annotation_file)
    images = file.getElementsByTagName('image')

    converted_count = 0
    for image in images:
        boxes = image.getElementsByTagName('box')
        elems = image.getElementsByTagName('points')

        # ป้องกันกรณีไม่มีโหนด box หรือ points ในภาพบางรูป
        if not boxes or not elems:
            continue

        width = int(image.getAttribute('width'))
        height = int(image.getAttribute('height'))
        name = image.getAttribute('name')
        
        bbox = boxes[0]
        xtl = float(bbox.getAttribute('xtl'))
        ytl = float(bbox.getAttribute('ytl'))
        xbr = float(bbox.getAttribute('xbr'))
        ybr = float(bbox.getAttribute('ybr'))
        w = xbr - xtl
        h = ybr - ytl

        name_without_ext = os.path.splitext(name)[0]
        label_path = os.path.join(out_dir, name_without_ext + '.txt')

        with open(label_path, 'w', encoding='utf-8') as label_file:
            for e in elems:
                label_file.write(f"0 {(xtl + (w / 2.0)) / width:.6f} {(ytl + (h / 2.0)) / height:.6f} {w / width:.6f} {h / height:.6f} ")

                points_str = e.getAttribute('points').split(';')
                points_list = []
                for p_str in points_str:
                    if ',' in p_str:
                        p1, p2 = p_str.split(',')
                        points_list.append((float(p1), float(p2)))

                for i, p in enumerate(points_list):
                    label_file.write(f"{p[0] / width:.6f} {p[1] / height:.6f} 2")
                    if i < len(points_list) - 1:
                        label_file.write(" ")
                    else:
                        label_file.write("\n")

        converted_count += 1

    print(f"✅ แปลงข้อมูล CVAT เป็น COCO Keypoints สำเร็จจำนวน {converted_count} ไฟล์ -> {out_dir}")

