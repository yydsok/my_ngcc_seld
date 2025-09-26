"""
Simple implementation of get_pad function for SAME padding in PyTorch
Compatible with both Conv1d and F.pad usage
"""
import math

def get_pad(size=None, kernel_size=None, stride=1, dilation=1, padding_type='SAME'):
    """
    Calculate padding needed for SAME padding in PyTorch.

    Args:
        size: Input size (optional, not used in calculation but kept for compatibility)
        kernel_size: Size of the kernel (int or tuple)
        stride: Stride of the convolution (int or tuple)
        dilation: Dilation of the convolution (int or tuple)
        padding_type: Type of padding ('SAME' or 'VALID')

    Returns:
        For 1D case: tuple (left, right) for F.pad
        For other cases: appropriate padding values
    """
    if padding_type == 'VALID':
        return (0, 0)

    # Handle single values and tuples
    if isinstance(kernel_size, int):
        kernel_size = (kernel_size,)
    if isinstance(stride, int):
        stride = (stride,)
    if isinstance(dilation, int):
        dilation = (dilation,)

    # Calculate padding for each dimension
    padding = []
    for k, s, d in zip(kernel_size, stride, dilation):
        # Effective kernel size with dilation
        effective_kernel_size = (k - 1) * d + 1
        # Calculate total padding for SAME padding
        pad_total = max(0, effective_kernel_size - s)
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        padding.append((pad_left, pad_right))

    # For 1D case, F.pad expects (left, right)
    if len(padding) == 1:
        return padding[0]  # Returns tuple (left, right)

    # For 2D case, F.pad expects (left, right, top, bottom)
    if len(padding) == 2:
        return padding[1] + padding[0]  # (width_padding, height_padding)

    # For higher dimensions
    return tuple(sum(padding[::-1], ()))