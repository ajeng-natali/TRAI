import cv2
from ultralytics import YOLO

def main():
    model = YOLO("yolov8n-oiv7.pt")

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    # >>> BESARKAN RESOLUSI WEBCAM
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("Webcam tidak bisa dibuka.")
        return

    window_name = "YOLOv8n OpenImages (tanpa filter kelas)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, conf=0.35, imgsz=640)
        annotated = results[0].plot()

        cv2.imshow(window_name, annotated)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
