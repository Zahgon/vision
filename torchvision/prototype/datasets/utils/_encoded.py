from __future__ import annotations

import os
import sys
from typing import Any, BinaryIO, TypeVar

import PIL.Image
import torch
from torchvision.prototype.utils._internal import fromfile, ReadOnlyTensorBuffer

from torchvision.tv_tensors._tv_tensor import TVTensor

D = TypeVar("D", bound="EncodedData")


class EncodedData(TVTensor):
    @classmethod
    def _wrap(cls: type[D], tensor: torch.Tensor) -> D:
        return tensor.as_subclass(cls)

    def __new__(
        cls,
        data: Any,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | int | None = None,
        requires_grad: bool = False,
    ) -> EncodedData:
        tensor = cls._to_tensor(data, dtype=dtype, device=device, requires_grad=requires_grad)
        # TODO: warn / bail out if we encounter a tensor with shape other than (N,) or with dtype other than uint8?
        return cls._wrap(tensor)





class EncodedImage(EncodedData):
    # TODO: Use @functools.cached_property if we can depend on Python 3.8
