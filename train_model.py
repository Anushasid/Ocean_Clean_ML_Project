# # train_model.py

# import tensorflow as tf
# from tensorflow.keras.models import Model # pyright: ignore[reportMissingImports]
# from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout # pyright: ignore[reportMissingImports]
# from tensorflow.keras.applications import MobileNetV2 # pyright: ignore[reportMissingImports]
# from tensorflow.keras.preprocessing.image import ImageDataGenerator # pyright: ignore[reportMissingImports]
# import os

# # --- Configuration ---
# DATASET_PATH = 'dataset-resized'
# IMAGE_SIZE = (224, 224)
# BATCH_SIZE = 32
# EPOCHS = 10 # For a more accurate model, you can increase this to 20-30

# # --- 1. Prepare Dataset ---
# if not os.path.exists(DATASET_PATH):
#     print(f"Error: Dataset not found at '{DATASET_PATH}'")
#     print("Please download the TrashNet dataset from https://github.com/garythung/trashnet")
#     print("Unzip it and ensure the folder is named 'dataset-resized' in your project directory.")
# else:
#     # Use ImageDataGenerator for loading data and applying data augmentation
#     datagen = ImageDataGenerator(
#         rescale=1./255,
#         validation_split=0.2,  # Use 20% of data for validation
#         rotation_range=40,
#         width_shift_range=0.2,
#         height_shift_range=0.2,
#         shear_range=0.2,
#         zoom_range=0.2,
#         horizontal_flip=True,
#         fill_mode='nearest'
#     )

#     train_generator = datagen.flow_from_directory(
#         DATASET_PATH,
#         target_size=IMAGE_SIZE,
#         batch_size=BATCH_SIZE,
#         class_mode='categorical',
#         subset='training'
#     )

#     validation_generator = datagen.flow_from_directory(
#         DATASET_PATH,
#         target_size=IMAGE_SIZE,
#         batch_size=BATCH_SIZE,
#         class_mode='categorical',
#         subset='validation'
#     )

#     num_classes = train_generator.num_classes

#     # --- 2. Build Model with Transfer Learning ---
#     base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
#     base_model.trainable = False  # Freeze the pre-trained layers

#     # Add our custom classification head
#     x = base_model.output
#     x = GlobalAveragePooling2D()(x)
#     x = Dense(1024, activation='relu')(x)
#     x = Dropout(0.5)(x)
#     predictions = Dense(num_classes, activation='softmax')(x)

#     model = Model(inputs=base_model.input, outputs=predictions)

#     # --- 3. Compile and Train ---
#     model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
#                   loss='categorical_crossentropy',
#                   metrics=['accuracy'])

#     print("--- Starting Model Training ---")
#     model.fit(
#         train_generator,
#         epochs=EPOCHS,
#         validation_data=validation_generator
#     )

#     # --- 4. Save Model ---
#     model.save('waste_model.h5')
#     print("\n✅ Model training complete. Saved as waste_model.h5")
import tensorflow as tf
from tensorflow.keras.models import Model # pyright: ignore[reportMissingImports]
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout # pyright: ignore[reportMissingImports]
from tensorflow.keras.applications import MobileNetV2 # pyright: ignore[reportMissingImports]
from tensorflow.keras.preprocessing.image import ImageDataGenerator # pyright: ignore[reportMissingImports]
import os

# --- Configuration ---
DATASET_PATH = 'dataset-resized'
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15 # Increased epochs slightly for the more complex task

# --- 1. Prepare Dataset ---
if not os.path.exists(DATASET_PATH) or not any(os.scandir(DATASET_PATH)):
    print(f"Error: Dataset not found or empty at '{DATASET_PATH}'")
    print("Please ensure the folder contains subdirectories for each category (e.g., 'plastic', 'glass', 'clean').")
else:
    # Use ImageDataGenerator for loading data and applying data augmentation
    datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2,
        rotation_range=40,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    train_generator = datagen.flow_from_directory(
        DATASET_PATH,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        # IMPORTANT: class_mode is still 'categorical' for directory structure reading
        class_mode='categorical',
        subset='training'
    )

    validation_generator = datagen.flow_from_directory(
        DATASET_PATH,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation'
    )

    num_classes = train_generator.num_classes
    print(f"Found {train_generator.samples} training images belonging to {num_classes} classes.")
    print(f"Class indices are: {train_generator.class_indices}")


    # --- 2. Build Model for Multi-Label Detection ---
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False  # Freeze the pre-trained layers

    # Add our custom classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(1024, activation='relu')(x)
    x = Dropout(0.5)(x)

    # KEY CHANGE: Use 'sigmoid' activation for multi-label prediction
    # Sigmoid outputs an independent probability (0 to 1) for each class.
    # Softmax would force the sum of probabilities to 1, which is for single-class classification.
    predictions = Dense(num_classes, activation='sigmoid')(x)

    model = Model(inputs=base_model.input, outputs=predictions)

    # --- 3. Compile and Train ---
    # KEY CHANGE: Use 'binary_crossentropy' for the loss function.
    # This is the standard for multi-label or independent binary classification problems.
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
                  loss='binary_crossentropy',
                  metrics=['accuracy']) # Accuracy is still a useful metric here

    print("--- Starting Model Training for Multi-Label Detection ---")
    model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=validation_generator
    )

    # --- 4. Save Model ---
    model.save('waste_model.h5')
    print("\n✅ Model training complete. Saved as waste_model.h5")