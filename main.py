import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

# Training (disabled: load the previously trained model below)
# mnist = tf.keras.datasets.mnist
# (x_train, y_train), (x_test, y_test) = mnist.load_data()

# x_train = x_train.astype("float32") / 255.0
# x_test = x_test.astype("float32") / 255.0

# model = tf.keras.models.Sequential([
#     tf.keras.layers.Input(shape=(28, 28, 1)),
#     tf.keras.layers.Rescaling(1.0),
#     tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
#     tf.keras.layers.MaxPooling2D((2, 2)),
#     tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
#     tf.keras.layers.MaxPooling2D((2, 2)),
#     tf.keras.layers.Flatten(),
#     tf.keras.layers.Dense(128, activation="relu"),
#     tf.keras.layers.Dropout(0.25),
#     tf.keras.layers.Dense(10, activation="softmax"),
# ])

# model.compile(
#     optimizer="adam",
#     loss="sparse_categorical_crossentropy",
#     metrics=["accuracy"],
# )

# model.fit(
#     x_train[..., np.newaxis],
#     y_train,
#     epochs=5,
#     batch_size=128,
#     validation_split=0.1,
# )

# loss, accuracy = model.evaluate(x_test[..., np.newaxis], y_test, verbose=0)
# print(f"MNIST test accuracy: {accuracy:.2%}")

# model.save("handwritten.keras")

model = tf.keras.models.load_model("handwritten.keras")


def preprocess_digit(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not read image: {path}")

    # Smooth slightly, then threshold to remove scanner or drawing noise.
    img = cv2.GaussianBlur(img, (5, 5), 0)
    _, binary = cv2.threshold(
        img,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )

    # Determine polarity from the border: MNIST has a dark background
    # and a light digit.
    border = np.concatenate(
        (binary[0, :], binary[-1, :], binary[:, 0], binary[:, -1])
    )
    if np.mean(border) > 127:
        binary = cv2.bitwise_not(binary)

    points = cv2.findNonZero(binary)
    if points is None:
        raise ValueError("Image contains no visible digit")

    x, y, width, height = cv2.boundingRect(points)
    digit = binary[y:y + height, x:x + width]

    # Resize the digit to fit in the 20-pixel core used by MNIST.
    scale = 20.0 / max(digit.shape)
    new_width = max(1, round(digit.shape[1] * scale))
    new_height = max(1, round(digit.shape[0] * scale))
    digit = cv2.resize(
        digit,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA,
    )

    # Center the digit on a 28x28 dark canvas.
    canvas = np.zeros((28, 28), dtype=np.uint8)
    x_offset = (28 - new_width) // 2
    y_offset = (28 - new_height) // 2
    canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width,
    ] = digit

    return canvas.astype("float32") / 255.0


image_number = 1
while os.path.isfile(f"numbers/num{image_number}.png"):
    try:
        img = preprocess_digit(f"numbers/num{image_number}.png")
        model_input = img[np.newaxis, ..., np.newaxis]

        probabilities = model.predict(model_input, verbose=0)[0]
        predicted_digit = int(np.argmax(probabilities))
        confidence = float(np.max(probabilities))
        runner_up = int(np.argsort(probabilities)[-2])

        print(
            f"Image {image_number}: {predicted_digit} "
            f"(confidence: {confidence:.2%}, "
            f"runner-up: {runner_up} at {probabilities[runner_up]:.2%})"
        )

        plt.imshow(img, cmap="binary")
        plt.title(f"Prediction: {predicted_digit} ({confidence:.2%})")
        plt.axis("off")
        plt.show()

    except Exception as error:
        print(f"Error processing image {image_number}: {error}")
    finally:
        image_number += 1

