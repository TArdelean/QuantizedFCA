import torch
from numba import cuda

from fast_avgpool import functional_fast_avg_pool
from op_utils import (
    blur,
    scale_features,
)


@cuda.jit
def bin_difference_cuda(a, b, d):
    # a: x, y, c, bins
    # b: c, bins
    # d: x, y, d, bins
    # assert a.shape == d.shape
    h, w, c, bins = a.shape
    c, bins = b.shape
    x, y, z = cuda.grid(3)  # type: ignore
    if x < a.shape[0] and y < a.shape[1] and z < a.shape[2]:
        a_idx = 0
        b_idx = 0
        a_left = a[x, y, z, a_idx]
        b_left = b[z, b_idx]
        max_steps = a.shape[3] - 1
        for i in range(max_steps * 2 + 1):
            # d[x, y, z, a_idx] = i
            delta_idx = abs(a_idx - b_idx)
            delta_resolved = min(a_left, b_left)
            d[x, y, z, a_idx] += delta_resolved * delta_idx
            a_left -= delta_resolved
            b_left -= delta_resolved
            a_idx_move = a_left < b_left
            a_idx = min(a_idx + a_idx_move, max_steps)
            b_idx = min(b_idx + 1 - a_idx_move, max_steps)
            a_left += a[x, y, z, a_idx] * a_idx_move
            b_left += b[z, b_idx] * (1 - a_idx_move)

@torch.compile
def fast_generate_bins(features, bin_nr, tile_length) -> tuple[torch.Tensor, torch.Tensor]:
    b, c, h, w = features.shape
    scaled = scale_features(features)
    indices = torch.floor(scaled * bin_nr).clip(0, bin_nr-1).type(torch.int64)
    one_hot = torch.nn.functional.one_hot(indices, num_classes=bin_nr)
    hist = one_hot.permute(0, 1, 4, 2, 3).flatten(start_dim=1, end_dim=2).type(torch.float32)

    aggregated_hist = functional_fast_avg_pool(hist, tile_length, pad_mode='reflect')
    aggregated_hist = aggregated_hist.view(c, bin_nr, h, w)
    # C x bins x H x W
    return aggregated_hist, indices


def associate_error_with_pixel(
    binned_error_patches: torch.Tensor,
    indices: torch.Tensor,
    tile_length: int,
    sigma_s: float | str = 1.0,
    sigma_p: float | str = "avg",
    k_s=5,
) -> torch.Tensor:
    # H, W, C, B -> bins, c, h, w
    binned_error_patches = binned_error_patches.permute(3, 2, 0, 1)

    if type(sigma_p) is float and sigma_p > 0.0:
        binned_error_patches = blur(binned_error_patches, tile_length, sigma=sigma_p)
    elif sigma_p == "avg":
        binned_error_patches = functional_fast_avg_pool(binned_error_patches, tile_length, pad_mode='constant')
    elif sigma_p == "off":
        pass
    else:
        print(f"Unkown sigma_p {sigma_p}")

    result = (
        torch.gather(binned_error_patches, dim=0, index=indices)
        / binned_error_patches.shape[0]
    )
    # error has local spatial association
    if type(sigma_s) is float:
        result = blur(
            result,
            kernel_size=k_s,
            sigma=sigma_s,
        )
    return result  # result shape: b, c, h, w
