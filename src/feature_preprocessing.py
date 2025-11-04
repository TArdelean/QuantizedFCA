import torch
from op_utils import PCA


class FeatureEnhancer:
    # Dimension reduction and reconstruction using PCA
    def __init__(self, n_components=100):
        self.n_components = n_components

    @torch.no_grad()
    def __call__(self, features: torch.Tensor) -> torch.Tensor:
        # F - InvPCA(PCA(F))
        batch, channel, h, w = features.shape
        assert batch == 1
        feat_lin = features.view((channel, -1)).T
        pca = PCA(self.n_components).to(features.device).fit(feat_lin)
        t = pca.transform(feat_lin)
        A = pca.inverse_transform(t).T
        A = A.view((batch, channel, h, w))
        diff = features - A.to(features.device)

        return diff
