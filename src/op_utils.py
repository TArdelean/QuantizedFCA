import torch
import torch.nn.functional as F
import torchvision.transforms._functional_tensor
import torchvision.transforms.functional
import torchvision
import cv2
import numpy as np


def scale_features(tensor) -> torch.Tensor:
    # tensor shape B x C x H x W
    tf = tensor.flatten(start_dim=2)
    mini = tf.min(dim=-1).values[..., None, None]
    maxi = tf.max(dim=-1).values[..., None, None]
    div = maxi - mini + 1e-8
    return (tensor - mini) / div


# noinspection PyProtectedMember,PyUnresolvedReferences
def get_gaussian_kernel(device, tile_size, s: float):
    return torchvision.transforms._functional_tensor._get_gaussian_kernel2d(
        tile_size, [s, s], torch.float32, device
    )


def blur(image, kernel_size=7, sigma=None) -> torch.Tensor:
    if sigma is None:
        sigma = kernel_size / 4
    shape = image.shape
    im_b = image[(None,) * (4 - len(shape))]
    # noinspection PyUnresolvedReferences
    return torchvision.transforms.functional.gaussian_blur(
        im_b,
        kernel_size,  # type: ignore
        sigma=[sigma, sigma],
    ).view(shape)


def load_image_tensor(path, image_size, device=None) -> torch.Tensor:
    return image_capture_to_tensor(cv2.imread(str(path)), image_size, device)


def image_capture_to_tensor(image, image_size, device=None) -> torch.Tensor:
    if image_size == "original":
        image_size = image.shape[:2]
    else:
        image_size = tuple(image_size)
    input_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return F.interpolate(
        image_to_tensor(input_image, device=device), size=image_size, mode="bilinear"
    )


def image_to_tensor(image, device) -> torch.Tensor:
    image = torch.tensor(image, device=device, dtype=torch.float32)
    image = image.permute(2, 0, 1)[None] / 255
    return image


def tensor_to_image(image: torch.Tensor):
    out = image.detach().cpu()
    out = out.squeeze(0).permute(1, 2, 0) * 255
    return out.numpy().astype(np.uint8)


def reflect_pad(image, patch_size=7):
    p = patch_size // 2
    return torch.nn.functional.pad(image, (p, p, p, p), mode="reflect")


def normalize(np_im: np.ndarray, n_max=0.0) -> np.ndarray:
    return (np_im - np_im.min()) / (max(n_max, np.float32(np_im.max())) - np_im.min())


def overlay(image, mask, color, alpha, resize=None):
    """Combines image and its segmentation mask into a single image.
    https://www.kaggle.com/code/purplejester/showing-samples-with-segmentation-mask-overlay

    Params:
        image: Training image. np.ndarray,
        mask: Segmentation mask. np.ndarray,
        color: Color for segmentation mask rendering.  tuple[int, int, int] = (255, 0, 0)
        alpha: Segmentation mask's transparency. float = 0.5,
        resize: If provided, both image and its mask are resized before blending them together.
        tuple[int, int] = (1024, 1024))

    Returns:
        image_combined: The combined image. np.ndarray

    """
    color = color[::-1]
    colored_mask = np.expand_dims(mask, 0).repeat(3, axis=0)
    colored_mask = np.moveaxis(colored_mask, 0, -1)
    masked = np.ma.MaskedArray(image, mask=colored_mask, fill_value=color)
    image_overlay = masked.filled()

    if resize is not None:
        image = cv2.resize(image.transpose(1, 2, 0), resize)
        image_overlay = cv2.resize(image_overlay.transpose(1, 2, 0), resize)

    image_combined = cv2.addWeighted(image, 1 - alpha, image_overlay, alpha, 0)

    return image_combined


# Implementation from https://github.com/gngdb/pytorch-pca/tree/main
# Copyright (c) 2023 Gavia Gray, MIT License
class PCA(torch.nn.Module):
    def __init__(self, n_components):
        super().__init__()
        self.n_components = n_components

    @staticmethod
    def _svd_flip(u, v, u_based_decision=True):
        """
        Adjusts the signs of the singular vectors from the SVD decomposition for
        deterministic output.

        This method ensures that the output remains consistent across different
        runs.

        Args:
            u (torch.Tensor): Left singular vectors tensor.
            v (torch.Tensor): Right singular vectors tensor.
            u_based_decision (bool, optional): If True, uses the left singular
              vectors to determine the sign flipping. Defaults to True.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Adjusted left and right singular
              vectors tensors.
        """
        if u_based_decision:
            max_abs_cols = torch.argmax(torch.abs(u), dim=0)
            signs = torch.sign(u[max_abs_cols, range(u.shape[1])])
        else:
            max_abs_rows = torch.argmax(torch.abs(v), dim=1)
            signs = torch.sign(v[range(v.shape[0]), max_abs_rows])
        u *= signs
        v *= signs[:, None]
        return u, v

    @torch.no_grad()
    def fit(self, X):
        n, d = X.size()
        if self.n_components is not None:
            d = min(self.n_components, d)
        self.register_buffer("mean_", X.mean(0, keepdim=True))
        Z = X - self.mean_  # center
        U, S, Vh = torch.linalg.svd(Z, full_matrices=False)
        Vt = Vh
        U, Vt = self._svd_flip(U, Vt)
        self.register_buffer("components_", Vt[:d])
        return self

    def forward(self, X):
        return self.transform(X)

    def transform(self, X):
        assert hasattr(self, "components_"), "PCA must be fit before use."
        return torch.matmul(X - self.mean_, self.components_.t())

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)

    def inverse_transform(self, Y):
        assert hasattr(self, "components_"), "PCA must be fit before use."
        return torch.matmul(Y, self.components_) + self.mean_
