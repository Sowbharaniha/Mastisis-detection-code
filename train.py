import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle
import os

def train_csv_mlp():
    print("--- Training Tabular Filter (Model 1) ---")
    df = pd.read_csv("clinical_mastitis_cows_version1.csv")
    
    # The 14 features requested
    feature_cols = ['Months after giving birth', 'Previous_Mastits_status', 
                    'IUFL', 'EUFL', 'IUFR', 'EUFR', 'IURL', 'EURL', 'IURR', 'EURR', 
                    'Temperature', 'Hardness', 'Pain', 'Milk_visibility']
    
    X = df[feature_cols].values
    y = df['class1'].values
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    with open("scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
        
    # Deep MLP with Dropout
    model = Sequential([
        Dense(64, activation='relu', input_shape=(len(feature_cols),)),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(1, activation='sigmoid') # Sigmoid for BCE probability
    ])
    
    model.compile(optimizer=Adam(learning_rate=0.001), 
                  loss='binary_crossentropy', 
                  metrics=['accuracy'])
                  
    model.fit(X_train_scaled, y_train, epochs=30, batch_size=32, validation_data=(X_test_scaled, y_test), verbose=1)
    
    model.save("csv_model.h5")
    print("✅ Model 1 saved to csv_model.h5\n")

def train_vision_cnn():
    print("--- Training Vision Verification (Model 2) ---")
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    
    if not os.path.exists('image data/train'):
        print("Directory 'image data/train' not found.")
        return
        
    datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2, 
                                 rotation_range=25, zoom_range=0.2, horizontal_flip=True, brightness_range=[0.8, 1.2])
    
    train_gen = datagen.flow_from_directory('image data/train', target_size=(224, 224), batch_size=16, 
                                            class_mode='binary', subset='training', classes=['not mastitis', 'mastitis'])
    val_gen = datagen.flow_from_directory('image data/train', target_size=(224, 224), batch_size=16, 
                                          class_mode='binary', subset='validation', classes=['not mastitis', 'mastitis'])
                                          
    # Transfer Learning Strategy
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False  # Freezing base layers to retain ImageNet filters
    
    model = Sequential([
        base_model,
        GlobalAveragePooling2D(),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer=Adam(learning_rate=0.001), 
                  loss='binary_crossentropy', 
                  metrics=['accuracy'])
    
    if train_gen.samples > 0:
        model.fit(train_gen, validation_data=val_gen, epochs=15, verbose=1)
        model.save("vision_model.h5")
        print("✅ Model 2 saved to vision_model.h5")
    else:
        print("⚠️ No images found in data folder classrooms. CNN skipped.")

if __name__ == "__main__":
    train_csv_mlp()
    train_vision_cnn()
