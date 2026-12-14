from ultralytics import YOLO
import cv2

# موديل YOLO الأصلي
model1 = YOLO("yolov8s.pt")

#  موديل الحفر و الفلوس
model2 = YOLO("runs/detect/runs/detect/train_money_fixed/weights/best.pt")

print(model2.names)   # ← أضف السطر ده

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # كشف العربيات والأشخاص...
    results1 = model1(frame)

    # كشف الحفر
    results2 = model2(frame, conf=0.1)

    # رسم نتائج YOLO الأصلي
    frame = results1[0].plot()

    # رسم نتائج الحفر فوق نفس الصورة
    frame = results2[0].plot(img=frame)

    cv2.imshow("Road Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()