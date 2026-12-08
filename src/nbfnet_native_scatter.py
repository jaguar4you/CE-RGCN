from __future__ import annotations

from typing import Optional

import torch


def _normalize_dim(
    dim: int,
    ndim: int,
) -> int:
    if dim < 0:
        dim += ndim

    if dim < 0 or dim >= ndim:
        raise IndexError(
            f"Invalid dim={dim} "
            f"for ndim={ndim}"
        )

    return dim


def _broadcast_index(
    index: torch.Tensor,
    src: torch.Tensor,
    dim: int,
) -> torch.Tensor:
    dim = _normalize_dim(
        dim,
        src.dim(),
    )

    if index.dtype != torch.long:
        raise TypeError(
            "scatter index must be "
            "torch.long"
        )

    if index.dim() == 1:
        shape = [1] * src.dim()
        shape[dim] = index.numel()

        index = index.view(
            shape
        )

    while index.dim() < src.dim():
        index = index.unsqueeze(
            -1
        )

    try:
        return index.expand_as(
            src
        )

    except RuntimeError as exc:
        raise RuntimeError(
            "Index cannot be broadcast "
            f"to src shape. "
            f"index={tuple(index.shape)}, "
            f"src={tuple(src.shape)}, "
            f"dim={dim}"
        ) from exc


def _resolve_dim_size(
    index: torch.Tensor,
    dim_size: Optional[int],
) -> int:
    if dim_size is not None:
        return int(
            dim_size
        )

    if index.numel() == 0:
        return 0

    return int(
        index.max().item()
    ) + 1


def scatter_add(
    src: torch.Tensor,
    index: torch.Tensor,
    dim: int = -1,
    out: Optional[torch.Tensor] = None,
    dim_size: Optional[int] = None,
) -> torch.Tensor:
    dim = _normalize_dim(
        dim,
        src.dim(),
    )

    expanded_index = (
        _broadcast_index(
            index,
            src,
            dim,
        )
    )

    if out is None:
        size = list(
            src.shape
        )

        size[dim] = (
            _resolve_dim_size(
                index,
                dim_size,
            )
        )

        out = torch.zeros(
            size,
            dtype=src.dtype,
            device=src.device,
        )

    return out.scatter_add(
        dim,
        expanded_index,
        src,
    )


def _scatter_mean(
    src: torch.Tensor,
    index: torch.Tensor,
    dim: int,
    out: Optional[torch.Tensor],
    dim_size: Optional[int],
) -> torch.Tensor:
    result = scatter_add(
        src,
        index,
        dim=dim,
        out=out,
        dim_size=dim_size,
    )

    ones = torch.ones_like(
        src
    )

    count = scatter_add(
        ones,
        index,
        dim=dim,
        out=None,
        dim_size=result.size(dim),
    )

    count = count.clamp_min(
        1
    )

    if result.is_floating_point():
        return result / count

    return torch.div(
        result,
        count,
        rounding_mode="floor",
    )


def _extreme_value(
    src: torch.Tensor,
    reduce: str,
):
    if src.is_floating_point():
        info = torch.finfo(
            src.dtype
        )
    else:
        info = torch.iinfo(
            src.dtype
        )

    if reduce == "amax":
        return info.min

    if reduce == "amin":
        return info.max

    raise ValueError(
        reduce
    )


def _scatter_extreme(
    src: torch.Tensor,
    index: torch.Tensor,
    dim: int,
    out: Optional[torch.Tensor],
    dim_size: Optional[int],
    reduce: str,
) -> torch.Tensor:
    dim = _normalize_dim(
        dim,
        src.dim(),
    )

    expanded_index = (
        _broadcast_index(
            index,
            src,
            dim,
        )
    )

    if out is None:
        size = list(
            src.shape
        )

        size[dim] = (
            _resolve_dim_size(
                index,
                dim_size,
            )
        )

        out = torch.full(
            size,
            _extreme_value(
                src,
                reduce,
            ),
            dtype=src.dtype,
            device=src.device,
        )
    else:
        out = out.clone()

    return out.scatter_reduce(
        dim,
        expanded_index,
        src,
        reduce=reduce,
        include_self=True,
    )


def scatter(
    src: torch.Tensor,
    index: torch.Tensor,
    dim: int = -1,
    out: Optional[torch.Tensor] = None,
    dim_size: Optional[int] = None,
    reduce: str = "sum",
) -> torch.Tensor:
    reduce = reduce.lower()

    if reduce in {
        "sum",
        "add",
    }:
        return scatter_add(
            src,
            index,
            dim=dim,
            out=out,
            dim_size=dim_size,
        )

    if reduce == "mean":
        return _scatter_mean(
            src,
            index,
            dim=dim,
            out=out,
            dim_size=dim_size,
        )

    if reduce == "max":
        return _scatter_extreme(
            src,
            index,
            dim=dim,
            out=out,
            dim_size=dim_size,
            reduce="amax",
        )

    if reduce == "min":
        return _scatter_extreme(
            src,
            index,
            dim=dim,
            out=out,
            dim_size=dim_size,
            reduce="amin",
        )

    raise ValueError(
        f"Unsupported reduction: "
        f"{reduce}"
    )