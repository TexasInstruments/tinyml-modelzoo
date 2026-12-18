TEMP_FRAME_SIZE = 20
POWER_FRAME_SIZE = 20
POWER_DELAY_OFFSET = 5
META_FRAME_SIZE = 3
FEATURE_SIZE = TEMP_FRAME_SIZE + POWER_FRAME_SIZE + META_FRAME_SIZE

DEFAULT_A1 = 0.9424
DEFAULT_B1 = 0.0536

FILES_SUBDIR = "files"
ANNOTATIONS_SUBDIR = "annotations"
ANNOTATION_PREFIX = "instances"

RAW_DATA_COLUMNS = ["T_case", "T_ntc", "Power_loss"]
RAW_META_COLUMNS = ["ambient", "coolant_temp", "coolant_flow", "sample_int"]

# Fixed stratified split keyed by class index (file rank by ambient, coolant, flow)
SPLIT_BY_CLASS = {
    0: "val",
    1: "val",
    2: "train",
    3: "test",
    4: "test",
    5: "train",
    6: "train",
    7: "train",
    8: "train",
    9: "val",
    10: "val",
    11: "test",
    12: "val",
    13: "test",
    14: "test",
    15: "train",
    16: "train",
    17: "test",
    18: "train",
    19: "train",
    20: "train",
    21: "val",
    22: "train",
    23: "train",
    24: "train",
    25: "train",
    26: "val",
    27: "val",
    28: "test",
    29: "train",
    30: "train",
    31: "test",
    32: "test",
    33: "train",
    34: "val",
    35: "test",
    36: "train",
    37: "val",
    38: "val",
    39: "train",
    40: "train",
    41: "val",
    42: "val",
    43: "train",
    44: "val",
    45: "val",
    46: "train",
    47: "val",
    48: "train",
    49: "train",
    50: "train",
    51: "train",
    52: "train",
    53: "val",
    54: "test",
    55: "train",
    56: "train",
    57: "train",
    58: "train",
    59: "train",
    60: "train",
    61: "val",
    62: "val",
    63: "train",
    64: "train",
    65: "train",
    66: "train",
    67: "test",
    68: "test",
    69: "val",
    70: "val",
    71: "train",
    72: "val",
    73: "test",
    74: "test",
}
