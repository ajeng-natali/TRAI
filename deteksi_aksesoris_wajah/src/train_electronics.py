"""
Tugas Akhir: Deteksi Barang Elektronik (E-waste)

Dataset:
- e_waste_dataset by Kaustubh2402 (Kaggle)
  Source: https://www.kaggle.com/datasets/kaustubh2402/ewaste-dataset
"""

from ultralytics import YOLO


def main():
    # 1. Load model YOLO (pakai arsitektur kecil biar ringan di CPU)
    model = YOLO("yolo11n.pt")  # file ini akan otomatis di-download kalau belum ada

    # 2. Train model di dataset e-waste
    results = model.train(
        data="configs/ewaste.yaml",   # config dataset
        epochs=50,                    # boleh disesuaikan (mis. 30 kalau waktu mepet)
        imgsz=640,
        batch=16,
        patience=10,                  # early stopping kalau tidak membaik
        name="ewaste-electronics",    # nama eksperimen
        project="runs/train",         # folder output
    )

    print("Training selesai. Hasil tersimpan di:", results.save_dir)


if __name__ == "__main__":
    main()
