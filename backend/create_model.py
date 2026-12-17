import tensorflow as tf
import os

os.makedirs('models', exist_ok=True)
print("Building a perfectly compatible AI Brain...")

# Build a lightweight neural network (Input size: 128x128 pixels)
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(128, 128, 3)),
    tf.keras.layers.Conv2D(16, (3,3), activation='relu'),
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(1, activation='sigmoid') # Output: 0 to 1
])

model.compile(optimizer='adam', loss='binary_crossentropy')
model.save('models/model.h5')

print("✅ SUCCESS! Check your 'models' folder for the new model.h5")
