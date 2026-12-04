"""每个虚拟通道只沿已有的跨电极方向调节频率增益。"""

from functools import partial

from models.mtsnet import prepare_inputs
from models.mtsnet_spatial import build_spatial
from models.ssvepformer_spatial import FrequencySpatialFilter


def build_model(shapes, num_classes, settings):
    return build_spatial(shapes, num_classes, settings, partial(FrequencySpatialFilter, gain_only=True))
