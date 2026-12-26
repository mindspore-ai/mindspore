"""Sequence utilities for recurrent neural networks."""

from typing import Iterable, List, Union

import msadapter
from msadapter import Tensor
from msadapter.configs import HAS_OP_PLUGIN

import mindspore


class PackedSequence:
    pass


def my_pad_sequence(sequences: List[msadapter.Tensor], batch_first: bool = True,
                    padding_value: float = 0.0, padding_side: str = "right") -> msadapter.Tensor:
    """
    Pad variable-length tensors without leaving the MindSpore/LibTorch path.

    Args:
        sequences (List[msadapter.Tensor]): List of sequences (Tensors) to pad.
        batch_first (bool): If True, output shape will be (batch_size, max_len, *dims).
                            If False, output shape will be (max_len, batch_size, *dims).
        padding_value (float): The value used for padding.
        padding_side (str): Either 'left' or 'right', specifying where padding is applied.

    Returns:
        msadapter.Tensor: A tensor with padded sequences.
    """
    if padding_side not in ("left", "right"):
        raise RuntimeError("padding_side must be 'left' or 'right'")
    if not sequences:
        raise RuntimeError("pad_sequence: received an empty list of sequences")

    max_len = max(seq.shape[0] for seq in sequences)
    trailing_shape = sequences[0].shape[1:]
    padded = []
    for seq in sequences:
        if seq.shape[1:] != trailing_shape or seq.dtype != sequences[0].dtype:
            raise RuntimeError("pad_sequence: trailing dimensions and dtype must match")
        missing = max_len - seq.shape[0]
        left, right = (missing, 0) if padding_side == "left" else (0, missing)
        padding = (0, 0) * (seq.ndim - 1) + (left, right)
        padded.append(mindspore.ops.pad(seq, padding, value=padding_value))
    return mindspore.ops.stack(padded, axis=0 if batch_first else 1)

def pad_sequence(
    sequences: Union[Tensor, List[Tensor]],
    batch_first: bool = False,
    padding_value: float = 0.0,
    padding_side: str = "right",
) -> Tensor:
    r"""Pad a list of variable length Tensors with ``padding_value``

    ``pad_sequence`` stacks a list of Tensors along a new dimension,
    and pads them to equal length. For example, if the input is a list of
    sequences with size ``L x *`` and ``batch_first`` is False, the output is
    of size ``T x B x *``.

    `B` is batch size. It is equal to the number of elements in ``sequences``.
    `T` is length of the longest sequence.
    `L` is length of the sequence.
    `*` is any number of trailing dimensions, including none.

    Example:
        >>> from msadapter.nn.utils.rnn import pad_sequence
        >>> a = msadapter.ones(25, 300)
        >>> b = msadapter.ones(22, 300)
        >>> c = msadapter.ones(15, 300)
        >>> pad_sequence([a, b, c]).size()
        msadapter.Size([25, 3, 300])

    Note:
        This function returns a Tensor of size ``T x B x *`` or ``B x T x *``
        where `T` is the length of the longest sequence. This function assumes
        trailing dimensions and type of all the Tensors in sequences are same.

    Args:
        sequences (list[Tensor]): list of variable length sequences.
        batch_first (bool, optional): output will be in ``B x T x *`` if True, or in
            ``T x B x *`` otherwise. Default: False.
        padding_value (float, optional): value for padded elements. Default: 0.

    Returns:
        Tensor of size ``T x B x *`` if :attr:`batch_first` is ``False``.
        Tensor of size ``B x T x *`` otherwise
    """

    if not (msadapter.jit.is_tracing() or msadapter.jit.is_scripting()):
        # JIT doesn't support `Iterable`
        if not isinstance(sequences, Iterable):
            msg = ('pad_sequence: Expected iterable for input sequences, but got arg of type: '
                   f'{type(sequences)}')
            raise RuntimeError(msg)

        # In JIT context this leads to,
        # RuntimeError: cannot statically infer the expected size of a list in this context
        sequences = tuple(sequences)
    else:
        # For JIT, we only support Union[Tensor, Tuple[Tensor]]
        if isinstance(sequences, msadapter.Tensor):
            sequences = sequences.unbind(0)

    if (HAS_OP_PLUGIN and sequences and hasattr(getattr(mindspore, 'mint', None), 'pad_sequence') and
            all(seq.device.type == 'cpu' for seq in sequences)):
        return mindspore.mint.pad_sequence(
            tuple(sequences), batch_first=batch_first, padding_value=float(padding_value),
            padding_side=padding_side)

    # Compatibility path for versions without mint.pad_sequence.
    return my_pad_sequence(sequences, batch_first, padding_value, padding_side)
