import cv2
import csv
from datetime import datetime
import os
import torch
from PIL import Image
from facenet_pytorch import InceptionResnetV1

print("Loading AI...")

model = InceptionResnetV1(
    pretrained="vggface2"
).eval()

known = {}
marked=set()

def mark(name):

    if (
        name=="Unknown"
        or
        name in marked
    ):
        return

    time=datetime.now().strftime(
        "%H:%M:%S"
    )

    with open(
        "../attendance/attendance.csv",
        "a",
        newline=""
    ) as file:

        writer=csv.writer(
            file
        )

        writer.writerow(
            [
                name,
                time
            ]
        )

    marked.add(
        name
    )

    print(
        f"{name} marked"
    )

dataset = "../dataset"

print("Creating database...")

for person in os.listdir(dataset):

    folder = os.path.join(
        dataset,
        person
    )

    vectors=[]

    for img in os.listdir(folder):

        path = os.path.join(
            folder,
            img
        )

        image = Image.open(
            path
        ).convert("RGB")

        image=image.resize(
            (160,160)
        )

        image=torch.tensor(
            list(
                image.getdata()
            )
        ).float()

        image=image.reshape(
            1,
            160,
            160,
            3
        )

        image=image.permute(
            0,
            3,
            1,
            2
        )

        image=image/255

        with torch.no_grad():

            emb=model(
                image
            )

        vectors.append(
            emb

        )

    known[
        person
    ]=torch.mean(
        torch.stack(
            vectors
        ),
        dim=0
    )

print("Database Ready")

cam = cv2.VideoCapture(0)

face = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

while True:

    ok,frame = cam.read()

    gray=cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    faces=face.detectMultiScale(
        gray,
        1.1,
        5
    )

    for x,y,w,h in faces:

        crop=frame[
            y:y+h,
            x:x+w
        ]

        img=Image.fromarray(
            crop
        ).resize(
            (160,160)
        )

        img=torch.tensor(
            list(
                img.getdata()
            )
        ).float()

        img=img.reshape(
            1,
            160,
            160,
            3
        )

        img=img.permute(
            0,
            3,
            1,
            2
        )

        img=img/255

        with torch.no_grad():

            emb=model(
                img
            )

        best="Unknown"

        score=999

        for person in known:

            dist=torch.norm(
                emb-
                known[
                    person
                ]
            )

            if dist<score:

                score=dist
                best=person

        if score>0.9:

            best="Unknown"

        cv2.rectangle(
            frame,
            (x,y),
            (x+w,y+h),
            (0,255,0),
            3
        )
        mark(best)
        cv2.putText(
            frame,
            f"{best}",
            (x,y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,255,0),
            2
        )

    cv2.imshow(
        "Recognition",
        frame
    )

    if cv2.waitKey(1)==27:
        break

cam.release()
cv2.destroyAllWindows()