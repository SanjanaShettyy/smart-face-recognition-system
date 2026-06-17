from facenet_pytorch import InceptionResnetV1
from PIL import Image
import os
import torch

print("Loading model...")

model = InceptionResnetV1(
    pretrained="vggface2"
).eval()

dataset = "../dataset"

embeddings = {}

for person in os.listdir(dataset):

    person_folder = os.path.join(
        dataset,
        person
    )

    vectors=[]

    print(
        f"\nProcessing {person}"
    )

    for img in os.listdir(
        person_folder
    ):

        path=os.path.join(
            person_folder,
            img
        )

        image=Image.open(
            path
        ).convert(
            "RGB"
        )

        image=image.resize(
            (
                160,
                160
            )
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

    embeddings[
        person
    ]=torch.mean(
        torch.stack(
            vectors
        ),
        dim=0
    )

print()

print(
    "Generated:"
)

for k,v in embeddings.items():

    print(
        k,
        v.shape
    )