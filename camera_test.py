
import cv2

# Open laptop webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Camera not detected!")
    exit()

print("Camera started successfully!")
print("Press Q to close the camera.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Cannot read camera frame")
        break

    cv2.imshow("AI Lip Reading - Live Camera", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
