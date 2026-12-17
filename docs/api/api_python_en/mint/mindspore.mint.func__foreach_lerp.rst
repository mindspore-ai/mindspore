mindspore.mint._foreach_lerp
============================

.. py:function:: mindspore.mint._foreach_lerp(input, tensors1, weight) -> tuple[Tensor]

    Apply linear interpolation element-wise to each pair of tensors in the two tensor lists.

    For the :math:`i`-th element in the lists, the result is computed as:

    .. math::
        out_i = input_i + weight * (tensors1_i - input_i)

    .. warning::
        This is an experimental API that is subject to change or deletion.

    Args:
        - **input** (tuple[Tensor]) - The tensor list holding the starting points.
        - **tensors1** (tuple[Tensor]) - The tensor list holding the ending points. It must have
          the same length as `input`. Each element must have the same dtype as the corresponding
          element of `input`, and only float16, float32 or bfloat16 is supported.
        - **weight** (Union[float, tuple[Tensor]]) - The interpolation weight. When it is a scalar,
          it applies to every element. When it is a tensor list, it must have the same length as
          `input`, and each element must have the same dtype as the corresponding element of `input`.

    Returns:
        tuple[Tensor], the interpolated tensors with the same length as `input`.

    Raises:
        - **TypeError** - If `input` or `tensors1` is not a tuple or list of tensors.
        - **ValueError** - If `input`, `tensors1` and `weight` have different lengths.
        - **TypeError** - If the element dtypes are inconsistent or are not float16, float32 or bfloat16.

.. seealso::
    :func:`mindspore.mint._foreach_lerp_` is the in-place version.
