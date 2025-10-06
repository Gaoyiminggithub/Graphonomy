import cv2
import os
import argparse

def create_overlay(img_path, mask_path, output_path, output_name):
    """
    Combines an original image and its parsed mask into a blended overlay.
    Args:
        img_path (str): Full path to the original image.
        mask_path (str): Full path to the parsed mask image.
        output_path (str): Directory where the overlay will be saved.
        output_name (str): Filename for the final overlay result.
    """ 

    print("Starting overlay process...")
    print(f"Original: {img_path}")
    print(f"Mask: {mask_path}")

    # Load images
    original = cv2.imread(img_path)
    mask = cv2.imread(mask_path)

    # Validate
    if original is None or mask is None:
        raise FileNotFoundError(f"Could not load image or mask.\noriginal={img_path}\nmask={mask_path}")

    # Resize mask to match original
    mask = cv2.resize(mask, (original.shape[1], original.shape[0]))

    # Blend both (semi-transparent)
    overlay = cv2.addWeighted(original, 0.6, mask, 0.4, 0)

    # Create output directory if needed
    os.makedirs(output_path, exist_ok=True)

    # Save overlay
    output_file = os.path.join(output_path, output_name)
    cv2.imwrite(output_file, overlay)

    print(f"Overlay saved to: {output_file}")
    return output_file



parser = argparse.ArgumentParser(description="Overlay original image and its parsed mask")
parser.add_argument("--img_path", required=True, help="Path to the original image")
parser.add_argument("--mask_path", required=True, help="Path to the mask image")
parser.add_argument("--output_path", required=True, help="Directory for saving output")
parser.add_argument("--output_name", required=True, help="Filename for the saved overlay")

args = parser.parse_args()

create_overlay(
    img_path=args.img_path,
    mask_path=args.mask_path,
    output_path=args.output_path,
    output_name=args.output_name
)
