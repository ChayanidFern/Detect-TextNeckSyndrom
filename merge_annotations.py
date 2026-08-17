from xml.dom import minidom
import re

def parse_xml(filepath):
    with open(filepath, 'r', encoding='utf-8-sig') as f:
        content = f.read()
    # ตัด XML declaration ออก
    content = re.sub(r'<\?xml[^?]*\?>', '', content).strip()
    return minidom.parseString(content)

file1 = parse_xml('./annotations_task001.xml')
file2 = parse_xml('./annotations_task002.xml')

images1 = file1.getElementsByTagName('image')
images2 = file2.getElementsByTagName('image')

output = parse_xml('./annotations_task001.xml')
root = output.getElementsByTagName('annotations')[0]

last_id = len(images1)
for i, image in enumerate(images2):
    image.setAttribute('id', str(last_id + i))
    root.appendChild(image.cloneNode(deep=True))

with open('./annotations.xml', 'w', encoding='utf-8') as f:
    f.write('<?xml version="1.0" encoding="utf-8"?>\n')
    root.writexml(f)

print(f'รวมสำเร็จ {len(images1) + len(images2)} รูป')