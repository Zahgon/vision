import math
from collections.abc import Iterable
from functools import partial
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models.optical_flow.raft as raft
from torch import Tensor
from torchvision.models._api import register_model, Weights, WeightsEnum
from torchvision.models._utils import handle_legacy_interface
from torchvision.models.optical_flow._utils import grid_sample, make_coords_grid, upsample_flow
from torchvision.ops import Conv2dNormActivation
from torchvision.prototype.transforms._presets import StereoMatching

all = (
    "CREStereo",
    "CREStereo_Base_Weights",
    "crestereo_base",
)


class ConvexMaskPredictor(nn.Module):
    def __init__(
        self,
        *,
        in_channels: int,
        hidden_size: int,
        upsample_factor: int,
        multiplier: float = 0.25,
    ) -> None:

        super().__init__()
        self.mask_head = nn.Sequential(
            Conv2dNormActivation(in_channels, hidden_size, norm_layer=None, kernel_size=3),
            # https://arxiv.org/pdf/2003.12039.pdf (Annex section B) for the
            # following convolution output size
            nn.Conv2d(hidden_size, upsample_factor**2 * 9, 1, padding=0),
        )

        self.multiplier = multiplier



def get_correlation(
    left_feature: Tensor,
    right_feature: Tensor,
    window_size: tuple[int, int] = (3, 3),
    dilate: tuple[int, int] = (1, 1),
) -> Tensor:
    """Function that computes a correlation product between the left and right features.

    The correlation is computed in a sliding window fashion, namely the left features are fixed
    and for each ``(i, j)`` location we compute the correlation with a sliding window anchored in
    ``(i, j)`` from the right feature map. The sliding window selects pixels obtained in the range of the sliding
    window; i.e ``(i - window_size // 2, i + window_size // 2)`` respectively ``(j - window_size // 2, j + window_size // 2)``.
    """
    pass




class IterativeCorrelationLayer(nn.Module):
    def __init__(
        self,
        groups: int = 4,
        search_window_1d: tuple[int, int] = (1, 9),
        search_dilate_1d: tuple[int, int] = (1, 1),
        search_window_2d: tuple[int, int] = (3, 3),
        search_dilate_2d: tuple[int, int] = (1, 1),
    ) -> None:

        super().__init__()
        _check_window_specs(
            search_window_1d=search_window_1d,
            search_dilate_1d=search_dilate_1d,
            search_window_2d=search_window_2d,
            search_dilate_2d=search_dilate_2d,
        )
        self.search_pixels = np.prod(search_window_1d)
        self.groups = groups

        # two selection tables for dealing with the small_patch argument in the forward function
        self.patch_sizes = {
            "2d": [search_window_2d for _ in range(self.groups)],
            "1d": [search_window_1d for _ in range(self.groups)],
        }

        self.dilate_sizes = {
            "2d": [search_dilate_2d for _ in range(self.groups)],
            "1d": [search_dilate_1d for _ in range(self.groups)],
        }

    def forward(self, left_feature: Tensor, right_feature: Tensor, flow: Tensor, window_type: str = "1d") -> Tensor:
        """Function that computes 1 pass of non-offsetted Group-Wise correlation"""
        pass


class AttentionOffsetCorrelationLayer(nn.Module):
    def __init__(
        self,
        groups: int = 4,
        attention_module: Optional[nn.Module] = None,
        search_window_1d: tuple[int, int] = (1, 9),
        search_dilate_1d: tuple[int, int] = (1, 1),
        search_window_2d: tuple[int, int] = (3, 3),
        search_dilate_2d: tuple[int, int] = (1, 1),
    ) -> None:
        super().__init__()
        _check_window_specs(
            search_window_1d=search_window_1d,
            search_dilate_1d=search_dilate_1d,
            search_window_2d=search_window_2d,
            search_dilate_2d=search_dilate_2d,
        )
        # convert to python scalar
        self.search_pixels = int(np.prod(search_window_1d))
        self.groups = groups

        # two selection tables for dealing with the small_patch argument in the forward function
        self.patch_sizes = {
            "2d": [search_window_2d for _ in range(self.groups)],
            "1d": [search_window_1d for _ in range(self.groups)],
        }

        self.dilate_sizes = {
            "2d": [search_dilate_2d for _ in range(self.groups)],
            "1d": [search_dilate_1d for _ in range(self.groups)],
        }

        self.attention_module = attention_module

    def forward(
        self,
        left_feature: Tensor,
        right_feature: Tensor,
        flow: Tensor,
        extra_offset: Tensor,
        window_type: str = "1d",
    ) -> Tensor:
        """Function that computes 1 pass of offsetted Group-Wise correlation

        If the class was provided with an attention layer, the left and right feature maps
        will be passed through a transformer first
        """
        pass


class AdaptiveGroupCorrelationLayer(nn.Module):
    """
    Container for computing various correlation types between a left and right feature map.
    This module does not contain any optimisable parameters, it's solely a collection of ops.
    We wrap in a nn.Module for torch.jit.script compatibility

    Adaptive Group Correlation operations from: https://openaccess.thecvf.com/content/CVPR2022/papers/Li_Practical_Stereo_Matching_via_Cascaded_Recurrent_Network_With_Adaptive_Correlation_CVPR_2022_paper.pdf

    Canonical reference implementation: https://github.com/megvii-research/CREStereo/blob/master/nets/corr.py
    """

    def __init__(
        self,
        iterative_correlation_layer: IterativeCorrelationLayer,
        attention_offset_correlation_layer: AttentionOffsetCorrelationLayer,
    ) -> None:
        super().__init__()

        self.iterative_correlation_layer = iterative_correlation_layer
        self.attention_offset_correlation_layer = attention_offset_correlation_layer



def elu_feature_map(x: Tensor) -> Tensor:
    """Elu feature map operation from: https://arxiv.org/pdf/2006.16236.pdf"""
    pass


class LinearAttention(nn.Module):
    """
    Linear attention operation from: https://arxiv.org/pdf/2006.16236.pdf
    Canonical implementation reference: https://github.com/idiap/fast-transformers/blob/master/fast_transformers/attention/linear_attention.py
    LoFTR implementation reference: https://github.com/zju3dv/LoFTR/blob/2122156015b61fbb650e28b58a958e4d632b1058/src/loftr/loftr_module/linear_attention.py
    """

    def __init__(self, eps: float = 1e-6, feature_map_fn: Callable[[Tensor], Tensor] = elu_feature_map) -> None:
        super().__init__()
        self.eps = eps
        self.feature_map_fn = feature_map_fn

    def forward(
        self,
        queries: Tensor,
        keys: Tensor,
        values: Tensor,
        q_mask: Optional[Tensor] = None,
        kv_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Args:
            queries (torch.Tensor): [N, S1, H, D]
            keys (torch.Tensor): [N, S2, H, D]
            values (torch.Tensor): [N, S2, H, D]
            q_mask (torch.Tensor): [N, S1] (optional)
            kv_mask (torch.Tensor): [N, S2] (optional)
        Returns:
            queried_values (torch.Tensor): [N, S1, H, D]
        """
        pass


class SoftmaxAttention(nn.Module):
    """
    A simple softmax attention  operation
    LoFTR implementation reference: https://github.com/zju3dv/LoFTR/blob/2122156015b61fbb650e28b58a958e4d632b1058/src/loftr/loftr_module/linear_attention.py
    """

    def __init__(self, dropout: float = 0.0) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()

    def forward(
        self,
        queries: Tensor,
        keys: Tensor,
        values: Tensor,
        q_mask: Optional[Tensor] = None,
        kv_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Computes classical softmax full-attention between all queries and keys.

        Args:
            queries (torch.Tensor): [N, S1, H, D]
            keys (torch.Tensor): [N, S2, H, D]
            values (torch.Tensor): [N, S2, H, D]
            q_mask (torch.Tensor): [N, S1] (optional)
            kv_mask (torch.Tensor): [N, S2] (optional)
        Returns:
            queried_values: [N, S1, H, D]
        """
        pass


class PositionalEncodingSine(nn.Module):
    """
    Sinusoidal positional encodings

    Using the scaling term from https://github.com/megvii-research/CREStereo/blob/master/nets/attention/position_encoding.py
    Reference implementation from https://github.com/facebookresearch/detr/blob/8a144f83a287f4d3fece4acdf073f387c5af387d/models/position_encoding.py#L28-L48
    """

    def __init__(self, dim_model: int, max_size: int = 256) -> None:
        super().__init__()
        self.dim_model = dim_model
        self.max_size = max_size
        # pre-registered for memory efficiency during forward pass
        pe = self._make_pe_of_size(self.max_size)
        self.register_buffer("pe", pe)


    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: [B, C, H, W]

        Returns:
            x: [B, C, H, W]
        """
        pass


class LocalFeatureEncoderLayer(nn.Module):
    """
    LoFTR transformer module from: https://arxiv.org/pdf/2104.00680.pdf
    Canonical implementations at: https://github.com/zju3dv/LoFTR/blob/master/src/loftr/loftr_module/transformer.py
    """

    def __init__(
        self,
        *,
        dim_model: int,
        num_heads: int,
        attention_module: Callable[..., nn.Module] = LinearAttention,
    ) -> None:
        super().__init__()

        self.attention_op = attention_module()

        if not isinstance(self.attention_op, (LinearAttention, SoftmaxAttention)):
            raise ValueError(
                f"attention_module must be an instance of LinearAttention or SoftmaxAttention. Got {type(self.attention_op)}"
            )

        self.dim_head = dim_model // num_heads
        self.num_heads = num_heads

        # multi-head attention
        self.query_proj = nn.Linear(dim_model, dim_model, bias=False)
        self.key_proj = nn.Linear(dim_model, dim_model, bias=False)
        self.value_proj = nn.Linear(dim_model, dim_model, bias=False)
        self.merge = nn.Linear(dim_model, dim_model, bias=False)

        # feed forward network
        self.ffn = nn.Sequential(
            nn.Linear(dim_model * 2, dim_model * 2, bias=False),
            nn.ReLU(),
            nn.Linear(dim_model * 2, dim_model, bias=False),
        )

        # norm layers
        self.attention_norm = nn.LayerNorm(dim_model)
        self.ffn_norm = nn.LayerNorm(dim_model)

    def forward(
        self, x: Tensor, source: Tensor, x_mask: Optional[Tensor] = None, source_mask: Optional[Tensor] = None
    ) -> Tensor:
        """
        Args:
            x (torch.Tensor): [B, S1, D]
            source (torch.Tensor): [B, S2, D]
            x_mask (torch.Tensor): [B, S1] (optional)
            source_mask (torch.Tensor): [B, S2] (optional)
        """
        pass


class LocalFeatureTransformer(nn.Module):
    """
    LoFTR transformer module from: https://arxiv.org/pdf/2104.00680.pdf
    Canonical implementations at: https://github.com/zju3dv/LoFTR/blob/master/src/loftr/loftr_module/transformer.py
    """

    def __init__(
        self,
        *,
        dim_model: int,
        num_heads: int,
        attention_directions: list[str],
        attention_module: Callable[..., nn.Module] = LinearAttention,
    ) -> None:
        super().__init__()

        self.attention_module = attention_module
        self.attention_directions = attention_directions
        for direction in attention_directions:
            if direction not in ["self", "cross"]:
                raise ValueError(
                    f"Attention direction {direction} unsupported. LocalFeatureTransformer accepts only ``attention_type`` in ``[self, cross]``."
                )

        self.layers = nn.ModuleList(
            [
                LocalFeatureEncoderLayer(dim_model=dim_model, num_heads=num_heads, attention_module=attention_module)
                for _ in attention_directions
            ]
        )

    def forward(
        self,
        left_features: Tensor,
        right_features: Tensor,
        left_mask: Optional[Tensor] = None,
        right_mask: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        """
        Args:
            left_features (torch.Tensor): [N, S1, D]
            right_features (torch.Tensor): [N, S2, D]
            left_mask (torch.Tensor): [N, S1] (optional)
            right_mask (torch.Tensor): [N, S2] (optional)
        Returns:
            left_features (torch.Tensor): [N, S1, D]
            right_features (torch.Tensor): [N, S2, D]
        """
        pass


class PyramidDownsample(nn.Module):
    """
    A simple wrapper that return and Avg Pool feature pyramid based on the provided scales.
    Implicitly returns the input as well.
    """

    def __init__(self, factors: Iterable[int]) -> None:
        super().__init__()
        self.factors = factors



class CREStereo(nn.Module):
    """
    Implements CREStereo from the `"Practical Stereo Matching via Cascaded Recurrent Network
    With Adaptive Correlation" <https://openaccess.thecvf.com/content/CVPR2022/papers/Li_Practical_Stereo_Matching_via_Cascaded_Recurrent_Network_With_Adaptive_Correlation_CVPR_2022_paper.pdf>`_ paper.
    Args:
        feature_encoder (raft.FeatureEncoder): Raft-like Feature Encoder module extract low-level features from inputs.
        update_block (raft.UpdateBlock): Raft-like Update Block which recursively refines a flow-map.
        flow_head (raft.FlowHead): Raft-like Flow Head which predics a flow-map from some inputs.
        self_attn_block (LocalFeatureTransformer): A Local Feature Transformer that performs self attention on the two feature maps.
        cross_attn_block (LocalFeatureTransformer): A Local Feature Transformer that performs cross attention between the two feature maps
            used in the Adaptive Group Correlation module.
        feature_downsample_rates (List[int]): The downsample rates used to build a feature pyramid from the outputs of the `feature_encoder`. Default: [2, 4]
        correlation_groups (int): In how many groups should the features be split when computer per-pixel correlation. Defaults 4.
        search_window_1d (Tuple[int, int]): The alternate search window size in the x and y directions for the 1D case. Defaults to (1, 9).
        search_dilate_1d (Tuple[int, int]): The dilation used in the `search_window_1d` when selecting pixels. Similar to `nn.Conv2d` dilate. Defaults to (1, 1).
        search_window_2d (Tuple[int, int]): The alternate search window size in the x and y directions for the 2D case. Defaults to (3, 3).
        search_dilate_2d (Tuple[int, int]): The dilation used in the `search_window_2d` when selecting pixels. Similar to `nn.Conv2d` dilate. Defaults to (1, 1).
    """

    def __init__(
        self,
        *,
        feature_encoder: raft.FeatureEncoder,
        update_block: raft.UpdateBlock,
        flow_head: raft.FlowHead,
        self_attn_block: LocalFeatureTransformer,
        cross_attn_block: LocalFeatureTransformer,
        feature_downsample_rates: tuple[int, ...] = (2, 4),
        correlation_groups: int = 4,
        search_window_1d: tuple[int, int] = (1, 9),
        search_dilate_1d: tuple[int, int] = (1, 1),
        search_window_2d: tuple[int, int] = (3, 3),
        search_dilate_2d: tuple[int, int] = (1, 1),
    ) -> None:
        super().__init__()
        self.output_channels = 2

        self.feature_encoder = feature_encoder
        self.update_block = update_block
        self.flow_head = flow_head
        self.self_attn_block = self_attn_block

        # average pooling for the feature encoder outputs
        self.downsampling_pyramid = PyramidDownsample(feature_downsample_rates)
        self.downsampling_factors: list[int] = [feature_encoder.downsample_factor]
        base_downsample_factor: int = self.downsampling_factors[0]
        for rate in feature_downsample_rates:
            self.downsampling_factors.append(base_downsample_factor * rate)

        # output resolution tracking
        self.resolutions: list[str] = [f"1 / {factor}" for factor in self.downsampling_factors]
        self.search_pixels = int(np.prod(search_window_1d))

        # flow convex upsampling mask predictor
        self.mask_predictor = ConvexMaskPredictor(
            in_channels=feature_encoder.output_dim // 2,
            hidden_size=feature_encoder.output_dim,
            upsample_factor=feature_encoder.downsample_factor,
            multiplier=0.25,
        )

        # offsets modules for offsetted feature selection
        self.offset_convs = nn.ModuleDict()
        self.correlation_layers = nn.ModuleDict()

        offset_conv_layer = partial(
            Conv2dNormActivation,
            in_channels=feature_encoder.output_dim,
            out_channels=self.search_pixels * 2,
            norm_layer=None,
            activation_layer=None,
        )

        # populate the dicts in top to bottom order
        # useful for iterating through torch.jit.script module given the network forward pass
        #
        # Ignore the largest resolution. We handle that separately due to torch.jit.script
        # not being able to access to runtime generated keys in ModuleDicts.
        # This way, we can keep a generic way of processing all pyramid levels but except
        # the final one
        iterative_correlation_layer = partial(
            IterativeCorrelationLayer,
            groups=correlation_groups,
            search_window_1d=search_window_1d,
            search_dilate_1d=search_dilate_1d,
            search_window_2d=search_window_2d,
            search_dilate_2d=search_dilate_2d,
        )

        attention_offset_correlation_layer = partial(
            AttentionOffsetCorrelationLayer,
            groups=correlation_groups,
            search_window_1d=search_window_1d,
            search_dilate_1d=search_dilate_1d,
            search_window_2d=search_window_2d,
            search_dilate_2d=search_dilate_2d,
        )

        for idx, resolution in enumerate(reversed(self.resolutions[1:])):
            # the largest resolution does use offset convolutions for sampling grid coords
            offset_conv = None if idx == len(self.resolutions) - 1 else offset_conv_layer()
            if offset_conv:
                self.offset_convs[resolution] = offset_conv
                # only the lowest resolution uses the cross attention module when computing correlation scores
                attention_module = cross_attn_block if idx == 0 else None
                self.correlation_layers[resolution] = AdaptiveGroupCorrelationLayer(
                    iterative_correlation_layer=iterative_correlation_layer(),
                    attention_offset_correlation_layer=attention_offset_correlation_layer(
                        attention_module=attention_module
                    ),
                )

        # correlation layer for the largest resolution
        self.max_res_correlation_layer = AdaptiveGroupCorrelationLayer(
            iterative_correlation_layer=iterative_correlation_layer(),
            attention_offset_correlation_layer=attention_offset_correlation_layer(),
        )

        # simple 2D Postional Encodings
        self.positional_encodings = PositionalEncodingSine(feature_encoder.output_dim)






_COMMON_META = {
    "resize_size": (384, 512),
}


class CREStereo_Base_Weights(WeightsEnum):
    """The metrics reported here are as follows.

    ``mae`` is the "mean-average-error" and indicates how far (in pixels) the
    predicted disparity is from its true value (equivalent to ``epe``). This is averaged over all pixels
    of all images. ``1px``, ``3px``, ``5px`` and indicate the percentage of pixels that have a lower
    error than that of the ground truth. ``relepe`` is the "relative-end-point-error" and is the
    average ``epe`` divided by the average ground truth disparity. ``fl-all`` corresponds to the average of pixels whose epe
    is either <3px, or whom's ``relepe`` is lower than 0.05 (therefore higher is better).

    """

    MEGVII_V1 = Weights(
        # Weights ported from https://github.com/megvii-research/CREStereo
        url="https://download.pytorch.org/models/crestereo-756c8b0f.pth",
        transforms=StereoMatching,
        meta={
            **_COMMON_META,
            "num_params": 5432948,
            "recipe": "https://github.com/megvii-research/CREStereo",
            "_metrics": {
                "Middlebury2014-train": {
                    # metrics for 10 refinement iterations and 1 cascade
                    "mae": 0.792,
                    "rmse": 2.765,
                    "1px": 0.905,
                    "3px": 0.958,
                    "5px": 0.97,
                    "relepe": 0.114,
                    "fl-all": 90.429,
                    "_detailed": {
                        # 1 is the number of cascades
                        1: {
                            # 2 is number of refininement iterations
                            2: {
                                "mae": 1.704,
                                "rmse": 3.738,
                                "1px": 0.738,
                                "3px": 0.896,
                                "5px": 0.933,
                                "relepe": 0.157,
                                "fl-all": 76.464,
                            },
                            5: {
                                "mae": 0.956,
                                "rmse": 2.963,
                                "1px": 0.88,
                                "3px": 0.948,
                                "5px": 0.965,
                                "relepe": 0.124,
                                "fl-all": 88.186,
                            },
                            10: {
                                "mae": 0.792,
                                "rmse": 2.765,
                                "1px": 0.905,
                                "3px": 0.958,
                                "5px": 0.97,
                                "relepe": 0.114,
                                "fl-all": 90.429,
                            },
                            20: {
                                "mae": 0.749,
                                "rmse": 2.706,
                                "1px": 0.907,
                                "3px": 0.961,
                                "5px": 0.972,
                                "relepe": 0.113,
                                "fl-all": 90.807,
                            },
                        },
                        2: {
                            2: {
                                "mae": 1.702,
                                "rmse": 3.784,
                                "1px": 0.784,
                                "3px": 0.894,
                                "5px": 0.924,
                                "relepe": 0.172,
                                "fl-all": 80.313,
                            },
                            5: {
                                "mae": 0.932,
                                "rmse": 2.907,
                                "1px": 0.877,
                                "3px": 0.944,
                                "5px": 0.963,
                                "relepe": 0.125,
                                "fl-all": 87.979,
                            },
                            10: {
                                "mae": 0.773,
                                "rmse": 2.768,
                                "1px": 0.901,
                                "3px": 0.958,
                                "5px": 0.972,
                                "relepe": 0.117,
                                "fl-all": 90.43,
                            },
                            20: {
                                "mae": 0.854,
                                "rmse": 2.971,
                                "1px": 0.9,
                                "3px": 0.957,
                                "5px": 0.97,
                                "relepe": 0.122,
                                "fl-all": 90.269,
                            },
                        },
                    },
                }
            },
            "_docs": """These weights were ported from the original paper. They
            are trained on a dataset mixture of the author's choice.""",
        },
    )

    CRESTEREO_ETH_MBL_V1 = Weights(
        # Weights ported from https://github.com/megvii-research/CREStereo
        url="https://download.pytorch.org/models/crestereo-8f0e0e9a.pth",
        transforms=StereoMatching,
        meta={
            **_COMMON_META,
            "num_params": 5432948,
            "recipe": "https://github.com/pytorch/vision/tree/main/references/depth/stereo",
            "_metrics": {
                "Middlebury2014-train": {
                    # metrics for 10 refinement iterations and 1 cascade
                    "mae": 1.416,
                    "rmse": 3.53,
                    "1px": 0.777,
                    "3px": 0.896,
                    "5px": 0.933,
                    "relepe": 0.148,
                    "fl-all": 78.388,
                    "_detailed": {
                        # 1 is the number of cascades
                        1: {
                            # 2 is the number of refinement iterations
                            2: {
                                "mae": 2.363,
                                "rmse": 4.352,
                                "1px": 0.611,
                                "3px": 0.828,
                                "5px": 0.891,
                                "relepe": 0.176,
                                "fl-all": 64.511,
                            },
                            5: {
                                "mae": 1.618,
                                "rmse": 3.71,
                                "1px": 0.761,
                                "3px": 0.879,
                                "5px": 0.918,
                                "relepe": 0.154,
                                "fl-all": 77.128,
                            },
                            10: {
                                "mae": 1.416,
                                "rmse": 3.53,
                                "1px": 0.777,
                                "3px": 0.896,
                                "5px": 0.933,
                                "relepe": 0.148,
                                "fl-all": 78.388,
                            },
                            20: {
                                "mae": 1.448,
                                "rmse": 3.583,
                                "1px": 0.771,
                                "3px": 0.893,
                                "5px": 0.931,
                                "relepe": 0.145,
                                "fl-all": 77.7,
                            },
                        },
                        2: {
                            2: {
                                "mae": 1.972,
                                "rmse": 4.125,
                                "1px": 0.73,
                                "3px": 0.865,
                                "5px": 0.908,
                                "relepe": 0.169,
                                "fl-all": 74.396,
                            },
                            5: {
                                "mae": 1.403,
                                "rmse": 3.448,
                                "1px": 0.793,
                                "3px": 0.905,
                                "5px": 0.937,
                                "relepe": 0.151,
                                "fl-all": 80.186,
                            },
                            10: {
                                "mae": 1.312,
                                "rmse": 3.368,
                                "1px": 0.799,
                                "3px": 0.912,
                                "5px": 0.943,
                                "relepe": 0.148,
                                "fl-all": 80.379,
                            },
                            20: {
                                "mae": 1.376,
                                "rmse": 3.542,
                                "1px": 0.796,
                                "3px": 0.91,
                                "5px": 0.942,
                                "relepe": 0.149,
                                "fl-all": 80.054,
                            },
                        },
                    },
                }
            },
            "_docs": """These weights were trained from scratch on
            :class:`~torchvision.datasets._stereo_matching.CREStereo` +
            :class:`~torchvision.datasets._stereo_matching.Middlebury2014Stereo` +
            :class:`~torchvision.datasets._stereo_matching.ETH3DStereo`.""",
        },
    )

    CRESTEREO_FINETUNE_MULTI_V1 = Weights(
        # Weights ported from https://github.com/megvii-research/CREStereo
        url="https://download.pytorch.org/models/crestereo-697c38f4.pth	",
        transforms=StereoMatching,
        meta={
            **_COMMON_META,
            "num_params": 5432948,
            "recipe": "https://github.com/pytorch/vision/tree/main/references/depth/stereo",
            "_metrics": {
                "Middlebury2014-train": {
                    # metrics for 10 refinement iterations and 1 cascade
                    "mae": 1.038,
                    "rmse": 3.108,
                    "1px": 0.852,
                    "3px": 0.942,
                    "5px": 0.963,
                    "relepe": 0.129,
                    "fl-all": 85.522,
                    "_detailed": {
                        # 1 is the number of cascades
                        1: {
                            # 2 is number of refininement iterations
                            2: {
                                "mae": 1.85,
                                "rmse": 3.797,
                                "1px": 0.673,
                                "3px": 0.862,
                                "5px": 0.917,
                                "relepe": 0.171,
                                "fl-all": 69.736,
                            },
                            5: {
                                "mae": 1.111,
                                "rmse": 3.166,
                                "1px": 0.838,
                                "3px": 0.93,
                                "5px": 0.957,
                                "relepe": 0.134,
                                "fl-all": 84.596,
                            },
                            10: {
                                "mae": 1.02,
                                "rmse": 3.073,
                                "1px": 0.854,
                                "3px": 0.938,
                                "5px": 0.96,
                                "relepe": 0.129,
                                "fl-all": 86.042,
                            },
                            20: {
                                "mae": 0.993,
                                "rmse": 3.059,
                                "1px": 0.855,
                                "3px": 0.942,
                                "5px": 0.967,
                                "relepe": 0.126,
                                "fl-all": 85.784,
                            },
                        },
                        2: {
                            2: {
                                "mae": 1.667,
                                "rmse": 3.867,
                                "1px": 0.78,
                                "3px": 0.891,
                                "5px": 0.922,
                                "relepe": 0.165,
                                "fl-all": 78.89,
                            },
                            5: {
                                "mae": 1.158,
                                "rmse": 3.278,
                                "1px": 0.843,
                                "3px": 0.926,
                                "5px": 0.955,
                                "relepe": 0.135,
                                "fl-all": 84.556,
                            },
                            10: {
                                "mae": 1.046,
                                "rmse": 3.13,
                                "1px": 0.85,
                                "3px": 0.934,
                                "5px": 0.96,
                                "relepe": 0.13,
                                "fl-all": 85.464,
                            },
                            20: {
                                "mae": 1.021,
                                "rmse": 3.102,
                                "1px": 0.85,
                                "3px": 0.935,
                                "5px": 0.963,
                                "relepe": 0.129,
                                "fl-all": 85.417,
                            },
                        },
                    },
                },
            },
            "_docs": """These weights were finetuned on a mixture of
            :class:`~torchvision.datasets._stereo_matching.CREStereo` +
            :class:`~torchvision.datasets._stereo_matching.Middlebury2014Stereo` +
            :class:`~torchvision.datasets._stereo_matching.ETH3DStereo` +
            :class:`~torchvision.datasets._stereo_matching.InStereo2k` +
            :class:`~torchvision.datasets._stereo_matching.CarlaStereo` +
            :class:`~torchvision.datasets._stereo_matching.SintelStereo` +
            :class:`~torchvision.datasets._stereo_matching.FallingThingsStereo` +
            .""",
        },
    )

    DEFAULT = MEGVII_V1


@register_model()
@handle_legacy_interface(weights=("pretrained", CREStereo_Base_Weights.MEGVII_V1))
def crestereo_base(*, weights: Optional[CREStereo_Base_Weights] = None, progress=True, **kwargs) -> CREStereo:
    """CREStereo model from
    `Practical Stereo Matching via Cascaded Recurrent Network
    With Adaptive Correlation <https://openaccess.thecvf.com/content/CVPR2022/papers/Li_Practical_Stereo_Matching_via_Cascaded_Recurrent_Network_With_Adaptive_Correlation_CVPR_2022_paper.pdf>`_.

    Please see the example below for a tutorial on how to use this model.

    Args:
        weights(:class:`~torchvision.prototype.models.depth.stereo.CREStereo_Base_Weights`, optional): The
            pretrained weights to use. See
            :class:`~torchvision.prototype.models.depth.stereo.CREStereo_Base_Weights`
            below for more details, and possible values. By default, no
            pre-trained weights are used.
        progress (bool): If True, displays a progress bar of the download to stderr. Default is True.
        **kwargs: parameters passed to the ``torchvision.prototype.models.depth.stereo.raft_stereo.RaftStereo``
            base class. Please refer to the `source code
            <https://github.com/pytorch/vision/blob/main/torchvision/models/optical_flow/crestereo.py>`_
            for more details about this class.

    .. autoclass:: torchvision.prototype.models.depth.stereo.CREStereo_Base_Weights
        :members:
    """
    pass
