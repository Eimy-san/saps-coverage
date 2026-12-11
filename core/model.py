import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambd, None


def grad_reverse(x, lambd=1.0):
    return GradReverse.apply(x, lambd)


class CellNet(nn.Module):
    def __init__(
        self, n_classes, n_domains, backbone="resnet18", feat_dim=512, dropout=0.1
    ):
        super().__init__()
        if backbone == "resnet50":
            weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V1
            net = torchvision.models.resnet50(weights=weights)
            feat_dim = 2048
        else:
            weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
            net = torchvision.models.resnet18(weights=weights)
        self.feat_dim = feat_dim
        net.fc = nn.Identity()
        self.backbone = net
        self.dropout = nn.Dropout(dropout)
        self.cls_head = nn.Linear(feat_dim, n_classes)
        self.adv_head = nn.Sequential(
            nn.Linear(feat_dim, 256), nn.ReLU(), nn.Linear(256, n_domains)
        )
        self.style_head = nn.Sequential(
            nn.Linear(feat_dim, 256), nn.ReLU(), nn.Linear(256, n_domains)
        )

    def forward(self, x, adv_lambda=0.0, return_style=False):
        z = self.backbone(x)
        z = self.dropout(z)
        logits = self.cls_head(z)
        adv = self.adv_head(grad_reverse(z, adv_lambda))
        style = self.style_head(z)
        out = {"logits": logits, "adv": adv, "z": z}
        if return_style:
            out["style"] = style
        return out


class PrototypeBank(nn.Module):
    def __init__(self, n_classes, dim, momentum=0.9):
        super().__init__()
        self.register_buffer("protos", torch.randn(n_classes, dim) * 0.01)
        self.n_classes = n_classes
        self.momentum = momentum
        self.init = False

    @torch.no_grad()
    def update_from_features(self, feats, labels):
        for c in range(self.n_classes):
            m = labels == c
            if m.sum() == 0:
                continue
            p = feats[m].mean(0)
            if not self.init:
                self.protos[c] = p
            else:
                self.protos[c] = (
                    self.momentum * self.protos[c] + (1 - self.momentum) * p
                )
        self.init = True

    @staticmethod
    def proto_alignment_loss(protos_per_domain):
        """protos_per_domain: dict domain_id -> (n_classes, dim) tensor.
        Pulls same-class prototypes together, pushes different-class apart (InfoNCE-like)."""
        doms = list(protos_per_domain.keys())
        if len(doms) < 2:
            return torch.tensor(0.0)
        loss = 0.0
        n = 0
        for i in range(len(doms)):
            for j in range(i + 1, len(doms)):
                Pi = F.normalize(protos_per_domain[doms[i]], dim=1)
                Pj = F.normalize(protos_per_domain[doms[j]], dim=1)
                sim = Pi @ Pj.T
                n_cls = sim.shape[0]
                target = torch.arange(n_cls, device=sim.device)
                loss = loss + F.cross_entropy(sim / 0.1, target)
                n += 1
        return loss / max(n, 1)
