import numpy as np  #step 5
import tensorflow as tf
from tensorflow.keras.layers import Input, Dense, Dropout, Flatten, Conv2D, MaxPooling2D, LSTM, Embedding, GlobalAveragePooling2D, concatenate
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load preprocessed data
X_train_img = np.load("X_train_img.npy")
X_test_img = np.load("X_test_img.npy")
X_train_text = np.load("X_train_text.npy", allow_pickle=True)
X_test_text = np.load("X_test_text.npy", allow_pickle=True)

# Tokenize text data
max_words = 5000
max_len = 100

tokenizer = Tokenizer(num_words=max_words)
tokenizer.fit_on_texts(X_train_text)

X_train_seq = pad_sequences(tokenizer.texts_to_sequences(X_train_text), maxlen=max_len)
X_test_seq = pad_sequences(tokenizer.texts_to_sequences(X_test_text), maxlen=max_len)

# Example labels (replace with real medical condition labels)
# For now, we’ll make dummy labels for testing
y_train = np.random.randint(0, 2, size=(len(X_train_img), 1))
y_test = np.random.randint(0, 2, size=(len(X_test_img), 1))

# Image branch (CNN)
image_input = Input(shape=(224, 224, 1))
x = Conv2D(32, (3, 3), activation='relu')(image_input)
x = MaxPooling2D((2, 2))(x)
x = Conv2D(64, (3, 3), activation='relu')(x)
x = MaxPooling2D((2, 2))(x)
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.3)(x)

# Text branch (Embedding + LSTM)
text_input = Input(shape=(max_len,))
y = Embedding(input_dim=max_words, output_dim=64, input_length=max_len)(text_input)
y = LSTM(64)(y)
y = Dense(128, activation='relu')(y)
y = Dropout(0.3)(y)

# Combine branches
combined = concatenate([x, y])
z = Dense(64, activation='relu')(combined)
output = Dense(1, activation='sigmoid')(z)

# Build model
model = Model(inputs=[image_input, text_input], outputs=output)
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Summary
model.summary()

# Train
history = model.fit(
    [X_train_img, X_train_seq], y_train,
    validation_data=([X_test_img, X_test_seq], y_test),
    epochs=5,
    batch_size=16
)
