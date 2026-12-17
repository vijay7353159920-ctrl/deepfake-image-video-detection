import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

print("🚀 Starting the Heavy-Duty Deepfake AI Training Sequence...")

# 1. Configuration
TRAIN_DIR = 'dataset/Train'
VAL_DIR = 'dataset/Validation'
IMAGE_SIZE = (128, 128) 
BATCH_SIZE = 32         
EPOCHS = 3 # Lowered to 3 so your computer doesn't take 24 hours!

# Verify folders exist
if not os.path.exists(TRAIN_DIR) or not os.path.exists(VAL_DIR):
    print("❌ ERROR: Cannot find the 'Train' or 'Validation' folders.")
    print("Make sure your dataset folder is structured correctly!")
    exit()

print("📁 Loading 1.7GB of images... This might take a moment...")

# 2. Data Preparation
# We use two separate generators now since the folders are already split
train_datagen = ImageDataGenerator(rescale=1./255)
val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary' 
)

validation_generator = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

# 3. Building the Brain
print("🧠 Constructing the Neural Network Architecture...")
model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)),
    tf.keras.layers.MaxPooling2D(2, 2),
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2, 2),
    tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2, 2),
    
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(512, activation='relu'),
    tf.keras.layers.Dropout(0.5), 
    tf.keras.layers.Dense(1, activation='sigmoid') 
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# 4. The Training Loop
print(f"📚 Training started. The AI is reading the textbooks...")
history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=EPOCHS
)

# 5. Graduation
os.makedirs('models', exist_ok=True)
model.save('models/model.h5')
print("✅ TRAINING COMPLETE! The new 'model.h5' has been saved.")