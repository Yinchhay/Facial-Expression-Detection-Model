import tensorflow as tf
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator

train_dir = r'D:\python_self_learning\key_facial_feature\data\split_data\train'
val_dir = r'D:\python_self_learning\key_facial_feature\data\split_data\val'
test_dir = r'D:\python_self_learning\key_facial_feature\data\split_data\test'

IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32

EPOCHS = 30

emotions = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

NUM_CLASSES = len(emotions)

train_datagen = ImageDataGenerator(
    rescale= 1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    zoom_range=0.2,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True,
    classes=emotions
)

val_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False,
    classes=emotions
)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False,
    classes=emotions
)

# 1. Load the base model (pre-trained on ImageNet)
# include_top=False means we chop off the last layer (which classifies 1000 objects)
# input_shape needs to match your resized images (e.g., 224x224, 3 channels)
base_model = tf.keras.applications.MobileNetV2(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
                                               include_top=False,
                                               weights='imagenet'
                                               )

# 2. Freeze the base model (so we don't ruin the pre-trained patterns)
base_model.trainable = True

for layer in base_model.layers[:-30]:
    layer.trainable = False

model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    
    tf.keras.layers.Dense(512, activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.4),
    
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.3),
    
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.2),
    
    tf.keras.layers.Dense(7, activation='softmax')
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy']
              )

model.summary()

early_stopping_callback = tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True
            ) 

checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
    filepath='model_checkpoint.keras',
    monitor='val_loss',
    save_best_only=True,
    mode='min',
    verbose=1
)

callbacks = [early_stopping_callback, checkpoint_callback]

history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS,
    callbacks=callbacks,
)

test_loss, test_accuracy = model.evaluate(test_generator)
print(f"\nTest Accuracy: {test_accuracy*100:.2f}%")
print(f"Test Loss: {test_loss:.4f}")

# Visualize Training History
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss'] 

plt.figure(figsize=(12, 4))

# Accuracy plot
plt.subplot(1, 2, 1)
plt.plot(acc, label='Training Accuracy')
plt.plot(val_acc, label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Training and Validation Accuracy')
plt.grid(True)

# Loss plot
plt.subplot(1, 2, 2)
plt.plot(loss, label='Training Loss')
plt.plot(val_loss, label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('Training and Validation Loss')
plt.grid(True)

plt.tight_layout()
plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
plt.show()


print("\nTraining history plot saved as 'training_history.png'")

# Save the Model
model.save('emotion_recognition_model.keras')
print("\nModel saved as 'emotion_recognition_model.keras'")


#  Prediction Example
print("\n" + "="*60)
print("PREDICTION EXAMPLE")
print("="*60)

# Get a batch of test images
test_images, test_labels = next(test_generator)

# Make predictions
predictions = model.predict(test_images)

# Display first 5 predictions
for i in range(min(5, len(test_images))):
    predicted_class = np.argmax(predictions[i])
    actual_class = np.argmax(test_labels[i])
    confidence = predictions[i][predicted_class] * 100
    
    print(f"\nImage {i+1}:")
    print(f"  Predicted: {emotions[predicted_class]} (confidence: {confidence:.2f}%)")
    print(f"  Actual: {emotions[actual_class]}")


# 9. Visualize Predictions
plt.figure(figsize=(15, 8))
for i in range(min(8, len(test_images))):
    plt.subplot(2, 4, i+1)
    plt.imshow(test_images[i])
    
    predicted_class = np.argmax(predictions[i])
    actual_class = np.argmax(test_labels[i])
    confidence = predictions[i][predicted_class] * 100
    
    color = 'green' if predicted_class == actual_class else 'red'
    plt.title(f"Pred: {emotions[predicted_class]}\nActual: {emotions[actual_class]}\n({confidence:.1f}%)", 
              color=color, fontsize=9)
    plt.axis('off')

plt.tight_layout()
plt.savefig('predictions_sample.png', dpi=300, bbox_inches='tight')
plt.show()

print("\nPrediction samples saved as 'predictions_sample.png'")
print("\n" + "="*60)
print("TRAINING COMPLETE!")
print("="*60)