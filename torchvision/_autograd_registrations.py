import torch
import torch.library

# Ensure that torch.ops.torchvision is visible
import torchvision.extension  # noqa: F401


# =====================================================================
# Autograd registrations
# =====================================================================


# --- roi_align ---




# --- roi_pool ---




# --- ps_roi_align ---




# --- ps_roi_pool ---




# --- deform_conv2d ---




# --- Backward op autograd (double-backward blockers) ---
def _no_double_backward(op_name):
    def backward(ctx, *grads):
        raise RuntimeError(f"double backwards on {op_name} not supported")

    return backward


# =====================================================================
# Autocast registrations
# =====================================================================

_all_autocast_keys = (
    torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCPU)
    | torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)
    | torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastXPU)  # type: ignore[attr-defined]
)


def _autocast_cast(tensor):
    """Cast to float32 matching at::autocast::cached_cast(at::kFloat, ...) behavior.

    Skips non-floating-point tensors and float64 tensors.
    """
    pass














# =====================================================================
# Perform registrations
# =====================================================================

if torchvision.extension._has_ops():
    # --- Autograd: forward ops ---
    torch.library.register_autograd(
        "torchvision::roi_align", _roi_align_backward, setup_context=_roi_align_setup_context
    )
    torch.library.register_autograd("torchvision::roi_pool", _roi_pool_backward, setup_context=_roi_pool_setup_context)
    torch.library.register_autograd(
        "torchvision::ps_roi_align", _ps_roi_align_backward, setup_context=_ps_roi_align_setup_context
    )
    torch.library.register_autograd(
        "torchvision::ps_roi_pool", _ps_roi_pool_backward, setup_context=_ps_roi_pool_setup_context
    )
    torch.library.register_autograd(
        "torchvision::deform_conv2d", _deform_conv2d_backward, setup_context=_deform_conv2d_setup_context
    )

    # --- Autograd: backward ops (block double backward) ---
    torch.library.register_autograd("torchvision::_roi_align_backward", _no_double_backward("roi_align"))
    torch.library.register_autograd("torchvision::_roi_pool_backward", _no_double_backward("roi_pool"))
    torch.library.register_autograd("torchvision::_ps_roi_align_backward", _no_double_backward("ps_roi_align"))
    torch.library.register_autograd("torchvision::_ps_roi_pool_backward", _no_double_backward("ps_roi_pool"))
    torch.library.register_autograd("torchvision::_deform_conv2d_backward", _no_double_backward("deform_conv2d"))

    # --- Autocast ---
    _autocast_lib = torch.library.Library("torchvision", "IMPL")

    # nms and roi_align: registered for all autocast device types
    for _key in ("AutocastCUDA", "AutocastCPU", "AutocastXPU"):
        _autocast_lib.impl("nms", _autocast_nms, _key)
        _autocast_lib.impl("roi_align", _autocast_roi_align, _key)

    # Other ops: CUDA autocast only
    _autocast_lib.impl("roi_pool", _autocast_roi_pool, "AutocastCUDA")
    _autocast_lib.impl("ps_roi_align", _autocast_ps_roi_align, "AutocastCUDA")
    _autocast_lib.impl("ps_roi_pool", _autocast_ps_roi_pool, "AutocastCUDA")
    _autocast_lib.impl("deform_conv2d", _autocast_deform_conv2d, "AutocastCUDA")
