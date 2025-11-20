"""
TA: Deteksi Barang Elektronik dengan YOLO11n Pretrained (COCO)

Model:
- yolo11n.pt : pretrained di COCO (80 kelas, termasuk laptop, hp, keyboard, mouse, dll)

Di sini kita TIDAK training, hanya pakai model yang sudah dilatih
untuk mendeteksi barang elektronik di gambar.
"""

import cv2
from ultralytics import YOLO


def main():
    # 1. Load model YOLO yang sudah pre-trained COCO
    model = YOLO("yolo11n.pt")  # otomatis download kalau belum ada

    # 2. Pilih gambar yang mau diuji
    img_path = "data/ewaste/images/1.jpeg"  # ganti dengan gambar yang kamu punya

    # 3. Jalankan deteksi
    results = model(img_path, conf=0.4)  # conf bisa kamu naik-turunkan

    # 4. Filter hanya kelas elektronik (opsional)
    allowed_classes = {"laptop", "keyboard", "mouse", "cell phone", "tv", "remote"}  # bisa ditambah

    print("Deteksi yang termasuk barang elektronik:")
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        cls_name = model.names[cls_id]
        conf = float(box.conf[0])

        if cls_name in allowed_classes:
            print(f"- {cls_name} (conf={conf:.2f})")

    # 5. Tampilkan gambar dengan bounding box
    annotated = results[0].plot()
    cv2.imshow("Deteksi Barang Elektronik (Pretrained YOLO)", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
