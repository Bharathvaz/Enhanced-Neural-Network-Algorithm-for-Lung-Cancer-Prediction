"""The two networks from the paper: a pretrained base that stays frozen, and new classifier layers on top."""
from keras import Input, Sequential
from keras.applications import VGG16, MobileNetV2
from keras.layers import Dense, Dropout, Flatten, Rescaling
from keras.optimizers import Adam, RMSprop

from .data import CLASSES, SIZE

NAMES = {"vgg16": "VGG16", "mobilenetv2": "MobileNetV2"}
EPOCHS = {"vgg16": 3, "mobilenetv2": 15}          # as in the 2024 notebook


def build(name, weights="imagenet", original=False):
    """Build and compile one model. With original=True it gets raw pixels and the 2024 loss settings."""
    shape = (SIZE, SIZE, 3)
    base = {"vgg16": VGG16, "mobilenetv2": MobileNetV2}[name](weights=weights, include_top=False, input_shape=shape)
    base.trainable = False
    model = Sequential([Input(shape)], name=name)
    if not original:                              # scale pixels the way each base was trained
        model.add(Rescaling(1.0, offset=[-103.939, -116.779, -123.68]) if name == "vgg16" else Rescaling(1 / 127.5, offset=-1))
    model.add(base)
    if name == "vgg16":
        model.add(Dense(128, activation="relu"))
        model.add(Dropout(0.2))
    model.add(Flatten())
    model.add(Dense(128, activation="relu"))
    model.add(Dropout(0.2))
    model.add(Dense(len(CLASSES), activation="softmax"))
    loss = "binary_crossentropy" if original and name == "vgg16" else "categorical_crossentropy"
    model.compile(optimizer=RMSprop() if name == "vgg16" else Adam(0.001), loss=loss, metrics=["accuracy"])
    return model
