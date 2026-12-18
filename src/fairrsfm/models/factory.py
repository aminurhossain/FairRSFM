"""Frozen segmentation model construction with explicit pretrained checkpoints."""
from pathlib import Path

import torch
from torch import nn

MODEL_BAND_INDICES = {
    "terrafm": list(range(12)), "dofa": list(range(12)),
    "satmae": [1, 2, 3, 4, 5, 6, 7, 8, 10, 11],
    "prithvi": [1, 2, 3, 8, 10, 11],
}
MMEARTH_BANDS = {
    "prithvi": ["B2", "B3", "B4", "B8A", "B11", "B12"],
    "satmae": ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"],
    "dofa": ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8A", "B8", "B9", "B11", "B12"],
    "terrafm": ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"],
}
DOFA_WAVELENGTHS = [0.443, 0.490, 0.560, 0.665, 0.705, 0.740, 0.783, 0.842, 0.865, 0.945, 1.610, 2.190]
MMEARTH_DOFA_WAVELENGTHS = [0.443, 0.490, 0.560, 0.665, 0.705, 0.740, 0.783, 0.865, 0.842, 0.945, 1.610, 2.190]


def _validate_prithvi_pretrained_encoder(encoder, checkpoint_path):
    """Reject incomplete encoder weights before freezing TerraTorch's model.

    TerraTorch permits missing keys and can replace an incompatible patch stem
    with random weights. Inspect the original tensors after its normal model
    construction, without reloading parameters or consuming random numbers.
    Memory mapping avoids another full checkpoint allocation for zip archives.
    """
    try:
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError as error:
        if "mmap can only be used" not in str(error):
            raise
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    # TerraTorch accepts a raw state dictionary or a *state_dict container.
    container = next((key for key in state if key.endswith("state_dict")), None)
    if container is not None:
        state = state[container]
    state = {key.replace("_timm_module.", "").removeprefix("encoder."): value
             for key, value in state.items()}
    # Match TerraTorch's supported common encoder prefix, e.g. model.encoder.
    stem = next((key for key in state if key.endswith("patch_embed.proj.weight")), None)
    if stem is not None:
        prefix = stem[:-len("patch_embed.proj.weight")]
        if prefix:
            state = {key.removeprefix(prefix): value for key, value in state.items()}
    expected = encoder.state_dict()
    # Fixed sine/cosine positions are regenerated for one frame by TerraTorch;
    # the official MAE checkpoint contains positions for four frames.
    required = {key for key in expected if key != "pos_embed"}
    missing = sorted(required - state.keys())
    incompatible = sorted(key for key in required & state.keys()
                          if not isinstance(state[key], torch.Tensor)
                          or state[key].shape != expected[key].shape)
    if missing or incompatible:
        raise ValueError(f"Prithvi checkpoint lacks compatible encoder tensors: "
                         f"missing={missing}, incompatible={incompatible}")


class PrithviSegmentationModel(nn.Module):
    """Preserve the canonical 300M encoder, necks and UPerNet decoder."""
    def __init__(self, num_classes, checkpoint_path, image_size=224):
        super().__init__()
        # Resolve PROJ from the installed pyproj package before TerraTorch
        # imports TorchGeo datasets and constructs their default CRS.
        import os
        import pyproj.datadir
        proj_data = pyproj.datadir.get_data_dir()
        os.environ["PROJ_DATA"] = proj_data
        os.environ["PROJ_LIB"] = proj_data
        from terratorch.models import EncoderDecoderFactory
        self.model = EncoderDecoderFactory().build_model(
            task="segmentation", backbone="prithvi_eo_v2_300_tl",
            backbone_pretrained=True, backbone_ckpt_path=str(checkpoint_path),
            backbone_bands=["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"],
            backbone_num_frames=1, backbone_img_size=image_size,
            decoder="UperNetDecoder", decoder_channels=256, head_dropout=0.1,
            num_classes=num_classes, rescale=True,
            necks=[{"name": "SelectIndices", "indices": [5, 11, 17, 23]},
                   {"name": "ReshapeTokensToImage"},
                   {"name": "LearnedInterpolateToPyramidal"}],
        )
        _validate_prithvi_pretrained_encoder(self.model.encoder, checkpoint_path)
        self.model.encoder.requires_grad_(False)
        self.model.encoder.eval()

    def forward(self, images):
        self.model.encoder.eval()
        result = self.model(images)
        return result.output if hasattr(result, "output") else result


def build_segmentation_model(model_name, num_classes, checkpoint_path, dataset="cloudsen12",
                             image_size=224, wavelengths=None, sensor="s2_l2a"):
    """Build a frozen pretrained encoder and the existing model-specific decoder.

    A readable local checkpoint is mandatory. No model download or random frozen
    backbone is substituted when pretrained weights are unavailable.
    """
    name = model_name.lower()
    if name not in MODEL_BAND_INDICES:
        raise ValueError(f"Unsupported model: {model_name}")
    if checkpoint_path is None or not Path(checkpoint_path).is_file():
        raise FileNotFoundError(f"Supply an existing pretrained checkpoint for {name}: {checkpoint_path}")
    checkpoint_path = str(checkpoint_path)
    if name == "prithvi":
        return PrithviSegmentationModel(num_classes, checkpoint_path, image_size)
    if name == "satmae":
        from .satmae_wrapper import SatMAEUperNetSegmentationClassifier
        return SatMAEUperNetSegmentationClassifier(num_classes=num_classes,
            checkpoint_path=checkpoint_path, freeze_backbone=True, fpn_dim=512, img_size=image_size)
    if name == "dofa":
        if image_size != 224:
            raise ValueError("The preserved DOFA architecture requires image_size=224")
        from .dofa_wrapper import DOFAUperNetSegmentationClassifier
        waves = wavelengths or (MMEARTH_DOFA_WAVELENGTHS if dataset == "mmearth" else DOFA_WAVELENGTHS)
        return DOFAUperNetSegmentationClassifier(num_classes=num_classes,
            checkpoint_path=checkpoint_path, wavelengths=waves, freeze_backbone=True, fpn_dim=512)
    from .terrafm_wrapper import TerraFMUPerNetSegmentationClassifier
    return TerraFMUPerNetSegmentationClassifier(num_classes=num_classes,
        checkpoint_path=checkpoint_path, freeze_backbone=True, fpn_dim=256, sensor=sensor)
