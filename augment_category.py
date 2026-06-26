# augment_category.py

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img # pyright: ignore[reportMissingImports]
import os
import glob
import shutil

# --- 1. CONFIGURE YOUR AUGMENTATION ---

# The folder containing the images you want to augment.
# This is a RELATIVE path from where your script is.
SOURCE_DIR = 'dataset-resized/trash'

# Where to save the new, generated images.
OUTPUT_DIR = 'dataset-resized/trash'

# How many NEW images to generate PER original image.
NUM_TO_GENERATE_PER_IMAGE = 5 

# A prefix to add to the new filenames
FILE_PREFIX = 'aug'


# --- 2. SCRIPT LOGIC (No need to change below this line) ---

def augment_images():
    # Find all image files (.jpg, .jpeg, .png) in the source directory
    source_images = glob.glob(os.path.join(SOURCE_DIR, '*.jpg'))
    source_images.extend(glob.glob(os.path.join(SOURCE_DIR, '*.jpeg')))
    source_images.extend(glob.glob(os.path.join(SOURCE_DIR, '*.png')))

    if not source_images:
        print(f"Error: Found 0 source images in the directory '{SOURCE_DIR}'.")
        print("Please check that the path is correct and contains .jpg, .jpeg, or .png files.")
        return

    print(f"Found {len(source_images)} images in '{SOURCE_DIR}'. Starting augmentation...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    datagen = ImageDataGenerator(
        rotation_range=25,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode='nearest'
    )

    total_generated = 0
    # Loop over each image found in the source directory
    for image_path in source_images:
        try:
            base_name = os.path.splitext(os.path.basename(image_path))[0]
            prefix_for_this_image = f'{FILE_PREFIX}_{base_name}_'

            img = load_img(image_path)
            x = img_to_array(img)
            x = x.reshape((1,) + x.shape) 

            i = 0
            for batch in datagen.flow(x, batch_size=1,
                                      save_to_dir=OUTPUT_DIR,
                                      save_prefix=prefix_for_this_image,
                                      save_format='jpg'):
                i += 1
                if i >= NUM_TO_GENERATE_PER_IMAGE:
                    break
            total_generated += i
            print(f" -> Generated {i} new images for {os.path.basename(image_path)}")

        except Exception as e:
            print(f"Could not process {image_path}. Error: {e}")

    print(f"\n✅ Augmentation complete. Total new images generated: {total_generated}")

if __name__ == '__main__':
    augment_images()