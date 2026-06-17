import cv2
import os

name = input("Enter your name: ")

folder = f"../dataset/{name}"

os.makedirs(
    folder,
    exist_ok=True
)

cam = cv2.VideoCapture(0)

face = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

count = 0

while True:

    success, frame = cam.read()

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    faces = face.detectMultiScale(
        gray,
        1.1,
        5
    )

    for x,y,w,h in faces:

        crop = frame[
            y:y+h,
            x:x+w
        ]

        count += 1

        filename = (
            f"{folder}/{count}.jpg"
        )

        cv2.imwrite(
            filename,
            crop
        )

        cv2.rectangle(
            frame,
            (x,y),
            (x+w,y+h),
            (0,255,0),
            2
        )

        cv2.putText(
            frame,
            f"Saved: {count}",
            (20,40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,255,0),
            2
        )

    cv2.imshow(
        "Register Face",
        frame
    )

    if count >= 30:
        break

    if cv2.waitKey(1)==27:
        break

cam.release()
cv2.destroyAllWindows()

print("Registration complete")