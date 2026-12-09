"""Global constants that are not expected to change between experiments."""

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
RGB_CHANNELS = 3

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
SPLIT_NAMES = ("train", "val", "test")

ONNX_INPUT_NAME = "images"
ONNX_OUTPUT_NAME = "probabilities"
TRITON_INPUT_DATATYPE = "FP32"
CONFIG_NAME = "config"
