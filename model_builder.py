import tensorflow as tf
from tensorflow.keras.layers import LSTM, Dense, TimeDistributed, GlobalAveragePooling2D, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.applications import MobileNetV2

def get_attention_model():
    """Defines the CNN-LSTM Hybrid Architecture"""
    model = Sequential([
        Input(shape=(10, 224, 224, 3)),
        TimeDistributed(MobileNetV2(weights='imagenet', include_top=False)),
        TimeDistributed(GlobalAveragePooling2D()),
        LSTM(64, activation='tanh'),
        Dense(3, activation='softmax') 
    ], name="EduVision_Engine")
    
    return model