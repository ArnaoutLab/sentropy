"""Miscellaneous helper module for the set package.

Functions
---------
power_mean
    Calculates weighted power means.
"""

from numpy import errstate, inf as _np_inf

from sentropy.exceptions import InvalidArgumentError
from sentropy.backend import get_backend


def __validate_power_mean_args(weights, items) -> None:
    """Validates arguments for power_mean."""
    shape = getattr(weights, "shape", None)
    if shape is None:
        raise InvalidArgumentError("'weights' must have a shape attribute")
    if len(shape) > 2:
        raise InvalidArgumentError(
            f"'weights' shape must have 1 or 2 dimensions, but 'weights' had shape {shape}."
        )
    if weights.shape != items.shape:
        raise InvalidArgumentError(
            f"Shape of 'weights' ({weights.shape}) must be the same as"
            f" shape of 'items' ({items.shape})."
        )


def _mask_all_zero_columns(result, weight_is_nonzero, backend):
    """Return `result` with NaN wherever every weight in a column was zero.

    A weighted mean over an empty set of elements is undefined, so it is
    returned as NaN instead of raising. Non-empty columns are untouched.
    Handles the 1-D (single-column) case, where the reduction yields a
    scalar.
    """
    empty = backend.all(~weight_is_nonzero, axis=0)
    if not backend.any(empty):
        return result
    result = backend.asarray(result)
    if result.ndim == 0:
        # 1-D input whose only column was entirely zero-weighted.
        return backend.asarray(float("nan"))
    result[empty] = float("nan")
    return result


def power_mean(
    order: float,
    weights,
    items,
    backend=None,
):
    """
    Calculates weighted power means.
 
    Weights that are exactly zero are ignored; all other weights
    contribute, however small they are. Columns (or a 1-D input) in
    which *every* weight is zero yield NaN, since a weighted mean over
    an empty set of elements is undefined. To prevent overflow, this function
    first factors out the largest/smallest item (depending on whether the
    order is positive or negative), compute the power mean, the uses 
    homogeneuity of the power mean to multiply the largest/smallest element back.
 
    `backend` is required in practice: pass a backend object or its
    name ("numpy" or "torch"). No backend is inferred from the inputs.
    """

    # Choose backend
    if type(backend) == str:
        backend = get_backend(backend)

    __validate_power_mean_args(weights, items)
    weight_is_nonzero = backend.abs(weights) != 0

    # Analytical limits
    if order < -100:
        result = backend.amin(items, axis=0, where=weight_is_nonzero, initial=_np_inf)
    elif order > 100:
        result = backend.amax(items, axis=0, where=weight_is_nonzero, initial=-_np_inf)
    elif backend.isclose(order, 0, 1e-9):
        # order ~= 0: weighted product
        result = backend.prod(
            backend.power(items, weights, where=weight_is_nonzero),
            axis=0,
            where=weight_is_nonzero,
        )
    else:
        # Factor out the dominant item so that no power exceeds 1.
        pick = backend.amax if order > 0 else backend.amin
        start = -_np_inf if order > 0 else _np_inf
        scale = backend.asarray(
            pick(items, axis=0, where=weight_is_nonzero, initial=start)
        )
        scale[~((scale > 0) & (scale < _np_inf))] = 1.0
        items = items / scale

        result = backend.zeros(shape=items.shape)
        backend.power(items, order, where=weight_is_nonzero, out=result)
        backend.multiply(result, weights, where=weight_is_nonzero, out=result)
        items_sum = backend.sum(result, axis=0, where=weight_is_nonzero)
        with errstate(divide="ignore"):
            result = scale * backend.power(items_sum, 1.0 / order)

    return _mask_all_zero_columns(result, weight_is_nonzero, backend)