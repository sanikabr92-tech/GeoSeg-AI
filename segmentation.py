from transformers import SegformerForSemanticSegmentation
from PIL import Image
import torch
import numpy as np


MODEL_NAME = "Pranilllllll/segformer-satellite-segementation"


# Classes from the actual model
CLASS_NAMES = {
    0: "Background",
    1: "Residential Area",
    2: "Road",
    3: "River",
    4: "Forest",
    5: "Unused Land",
    6: "Agricultural Area"
}


print("======================================")
print("SATELLITE AI SEGMENTATION")
print("======================================")

print("Loading AI model...")


# Load the model WITHOUT AutoImageProcessor
model = SegformerForSemanticSegmentation.from_pretrained(
    MODEL_NAME
)

model.eval()

print("AI model loaded successfully!")


def prepare_image(image_path):

    print("Preparing satellite image...")

    image = Image.open(image_path).convert("RGB")

    original_size = image.size

    # Model expects 512 x 512 input
    image = image.resize((512, 512))

    image_array = np.array(image).astype(np.float32) / 255.0

    # ImageNet normalization
    mean = np.array(
        [0.485, 0.456, 0.406],
        dtype=np.float32
    )

    std = np.array(
        [0.229, 0.224, 0.225],
        dtype=np.float32
    )

    image_array = (image_array - mean) / std

    # HWC -> CHW
    image_array = np.transpose(
        image_array,
        (2, 0, 1)
    )

    # Add batch dimension
    tensor = torch.tensor(
        image_array,
        dtype=torch.float32
    ).unsqueeze(0)

    return tensor, original_size


def segment_image(image_path):

    pixel_values, original_size = prepare_image(
        image_path
    )

    print("Running AI inference...")

    with torch.no_grad():

        outputs = model(
            pixel_values=pixel_values
        )

    logits = outputs.logits

    # Resize prediction back to original image size
    logits = torch.nn.functional.interpolate(
        logits,
        size=(original_size[1], original_size[0]),
        mode="bilinear",
        align_corners=False
    )

    mask = torch.argmax(
        logits,
        dim=1
    )[0]

    mask = mask.cpu().numpy().astype(np.uint8)

    return mask


def create_color_mask(mask):

    # Colors for visualization
    colors = {

        0: [0, 0, 0],          # Background
        1: [255, 0, 0],        # Residential Area
        2: [255, 255, 0],      # Road
        3: [0, 100, 255],      # River / Water
        4: [0, 200, 0],        # Forest / Vegetation
        5: [180, 120, 60],     # Unused Land
        6: [160, 100, 200]     # Agricultural Area
    }

    color_mask = np.zeros(
        (mask.shape[0], mask.shape[1], 3),
        dtype=np.uint8
    )

    for class_id, color in colors.items():

        color_mask[mask == class_id] = color

    return color_mask


if __name__ == "__main__":

    image_path = "test.jpg"

    mask = segment_image(image_path)

    print()
    print("======================================")
    print("SEGMENTATION COMPLETED!")
    print("======================================")

    print("Mask shape:", mask.shape)

    detected_classes = np.unique(mask)

    print()
    print("Detected classes:")

    for class_id in detected_classes:

        print(
            int(class_id),
            "->",
            CLASS_NAMES.get(
                int(class_id),
                "Unknown"
            )
        )

    # Create colour visualization
    color_mask = create_color_mask(mask)

    Image.fromarray(
        color_mask
    ).save("segmentation_result.png")

    # Save raw mask
    Image.fromarray(
        mask
    ).save("segmentation_mask.png")

    print()
    print("Files created:")
    print("1. segmentation_result.png")
    print("2. segmentation_mask.png")

    print()
    print("DONE!")