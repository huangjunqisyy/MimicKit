import torch


def _format_finite_stats(x):
    flat_x = x.detach().reshape(-1)
    finite_mask = torch.isfinite(flat_x)
    finite_x = flat_x[finite_mask]

    if finite_x.numel() == 0:
        return "no finite values"

    min_val = finite_x.min().item()
    max_val = finite_x.max().item()
    mean_abs = finite_x.abs().mean().item()
    return "min={:.6g}, max={:.6g}, mean_abs={:.6g}".format(min_val, max_val, mean_abs)


def nonfinite_row_indices(x):
    x = x.detach()

    if (x.ndim == 0):
        bad_mask = ~torch.isfinite(x.reshape(1))
        return bad_mask.nonzero(as_tuple=False).flatten()

    flat_x = x.reshape(x.shape[0], -1)
    bad_mask = ~torch.isfinite(flat_x).all(dim=1)
    return bad_mask.nonzero(as_tuple=False).flatten()


def format_row_stats(x, row_indices, max_rows=4):
    if (row_indices.numel() == 0):
        return "rows=[]"

    x = x.detach()
    if (x.ndim == 0):
        flat_x = x.reshape(1, 1)
    else:
        flat_x = x.reshape(x.shape[0], -1)

    show_rows = row_indices[:max_rows]
    row_max_abs = []
    row_mean_abs = []

    for row_id in show_rows.tolist():
        row = flat_x[row_id]
        finite_row = row[torch.isfinite(row)]

        if (finite_row.numel() == 0):
            row_max_abs.append("nan")
            row_mean_abs.append("nan")
        else:
            row_max_abs.append("{:.6g}".format(finite_row.abs().max().item()))
            row_mean_abs.append("{:.6g}".format(finite_row.abs().mean().item()))

    return "rows={}, row_max_abs={}, row_mean_abs={}".format(
        show_rows.tolist(), row_max_abs, row_mean_abs
    )


def assert_finite_tensor(name, x):
    if torch.isfinite(x).all():
        return

    nan_count = torch.isnan(x).sum().item()
    inf_count = torch.isinf(x).sum().item()
    shape = tuple(x.shape)
    stats = _format_finite_stats(x)

    raise ValueError(
        "{} contains non-finite values: shape={}, nan={}, inf={}, {}".format(
            name, shape, nan_count, inf_count, stats
        )
    )
