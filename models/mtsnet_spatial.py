"""MTSNet 频域入口的频率相关电极组合。"""

from models.mtsnet import MTSNet, prepare_inputs
from models.ssvepformer_spatial import FrequencySpatialFilter


def build_spatial(shapes, num_classes, settings, filter_layer):
    model = MTSNet(shapes, num_classes, settings)
    features = shapes[1][-1]
    if settings["input_type"] != "complex" or features % 2:
        raise ValueError("空间滤波需要按实部、虚部拼接的复频谱")
    embedding = model.spectral[0]
    embedding[0] = filter_layer(embedding[0], features // 2, settings["spatial_anchors"])
    return model


def build_model(shapes, num_classes, settings):
    # 旧清单以 mtsnet_spatial 加 spatial_variant 标识变体。
    variant = settings.get("spatial_variant", "full")
    if variant == "full":
        return build_spatial(shapes, num_classes, settings, FrequencySpatialFilter)
    if variant == "gain":
        from models.mtsnet_gain import build_model as build_gain
        return build_gain(shapes, num_classes, settings)
    if variant == "rank2":
        from models.mtsnet_rank2 import build_model as build_rank2
        return build_rank2(shapes, num_classes, settings)
    raise ValueError(f"未知空间滤波设置 {variant}")
