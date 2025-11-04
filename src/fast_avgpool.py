import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


def time_fun(f, *args, cuda_sync=True, warmup=0, **kwargs):
    for i in range(warmup):
        f(*args, **kwargs)
    if cuda_sync:
        torch.cuda.synchronize()
    # start = time.time()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    result = f(*args, **kwargs)
    end.record()
    if cuda_sync:
        torch.cuda.synchronize()
    # end = time.time()
    elapsed = start.elapsed_time(end)
    # elapsed = (end - start) * 1000
    return elapsed, result

def allocate_random(*sizes, device='cuda:0'):
    x = torch.randn(*sizes, device=device)
    return x

def average_via_conv(tensor, k=5):
    padding = [k // 2, k // 2, k // 2, k // 2]
    tensor = F.pad(tensor, padding, mode="reflect")
    kernel = torch.ones((1, 1, k, k), dtype=tensor.dtype, device=tensor.device) / (k * k)
    kernel = kernel.repeat(tensor.shape[1], 1, 1, 1)
    return F.conv2d(tensor, kernel, groups=tensor.shape[1])

def average_via_gauss(tensor, k=5):
    return torchvision.transforms.functional.gaussian_blur(tensor, (k, k), [100.0, 100.0])

def average_via_ap(tensor, k=5):
    padding = [k // 2, k // 2, k // 2, k // 2]
    tensor = F.pad(tensor, padding, mode="reflect")
    return F.avg_pool2d(tensor, (k, k), padding=0, stride=(1, 1))

def average_via_cum(tensor, k=5):
    padding = [k // 2, k // 2, k // 2, k // 2]
    tensor = F.pad(tensor, padding, mode="reflect")
    w_sum = torch.cumsum(tensor, dim=-1)
    w_pool = torch.cat([w_sum[:, :, :, k-1:k], w_sum[:, :, :, k:] - w_sum[:, :, :, :-k]], dim=-1)

    h_sum = torch.cumsum(w_pool, dim=-2)
    h_pool = torch.cat([h_sum[:, :, k-1:k, :], h_sum[:, :, k:, :] - h_sum[:, :, :-k, :]], dim=-2)

    return h_pool / (k * k)

class OurAvgModule(nn.Module):
    def __init__(self, k, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.k = k

    def forward(self, tensor):
        return functional_fast_avg_pool(tensor, k=self.k, pad_mode="reflect")

@torch.compile
def functional_fast_avg_pool(tensor, k, pad_mode="constant"):
    padding = [k // 2, k // 2, k // 2, k // 2]
    if pad_mode == "constant":
        tensor = F.pad(tensor, padding, mode="constant", value=0)
    else:
        tensor = F.pad(tensor, padding, mode="reflect")
    tensor = F.pad(tensor, [1, 0, 1, 0], mode="constant", value=0)
    w_sum = torch.cumsum(tensor, dim=-1)
    w_pool = w_sum[:, :, :, k:] - w_sum[:, :, :, :-k]

    h_sum = torch.cumsum(w_pool, dim=-2)
    h_pool = h_sum[:, :, k:, :] - h_sum[:, :, :-k, :]
    return h_pool / (k * k)


def main():
    torch.manual_seed(0)
    torch.cuda.manual_seed(0)
    warmup = 5
    k = 9
    ours = OurAvgModule(k)
    ours(allocate_random(1, 512 * 16, 128, 128))

    t, tensor = time_fun(allocate_random, 1, 512 * 16, 128, 128, warmup=warmup)

    print("Allocation", t, "ms")
    t, avg_conv = time_fun(average_via_conv, tensor, k=k, warmup=warmup)
    print("Average Convolution", t, "ms")

    t, avg_gauss = time_fun(average_via_gauss, tensor, k=k, warmup=warmup)
    print("Average Gauss", t, "ms")
    print("delta", torch.mean(torch.abs(avg_conv - avg_gauss)))

    t, avg_ap = time_fun(average_via_ap, tensor, k=k, warmup=warmup)
    print("Average AvgPool2D", t, "ms")
    print("delta", torch.mean(torch.abs(avg_conv - avg_ap)))

    t, avg_ours = time_fun(ours, tensor, warmup=warmup)
    print("Average Ours", t, "ms")
    print("delta", torch.mean(torch.abs(avg_conv - avg_ours)))


if __name__ == '__main__':
    main()
