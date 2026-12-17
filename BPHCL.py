# -*- coding: utf-8 -*-
"""Bidirectional Perturbation Hypergraph Contrastive Learning (BPHCL)
for node influence estimation.

This standalone implementation contains feature extraction, bidirectional
incidence perturbation, the shared hypergraph encoder, node- and hyperedge-level
contrastive objectives, and two-stage training and inference.
"""

import argparse
import random
from pathlib import Path
from typing import Optional, Callable

import numpy as np
import scipy.sparse as sps
from scipy.stats import kendalltau
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from sklearn.utils.extmath import randomized_svd

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from torch import Tensor
from torch.nn import Parameter
from torch_scatter import scatter_add
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.dense.linear import Linear
from torch_geometric.nn.inits import zeros


# ==============================================================================
# 1. Global and local feature extraction
# ==============================================================================

def generate_feature(inc_matrix, dimension=32):
    """Generate [N, dimension + 3] node features from an original or perturbed hypergraph.

    Global: row-wise L1 normalization, negative-sampling weights, logarithmic transformation, and randomized truncated SVD.
    Local: node degree, hyperdegree, and higher-order degree (including diagonal terms in the original definition).
    """
    matrix = np.asarray(inc_matrix)
    n, m = matrix.shape
    if dimension < 1 or min(n, m) < 1:
        raise ValueError("The embedding dimension must be positive and the incidence matrix must be nonempty.")

    c1 = preprocessing.normalize(matrix, norm="l1")
    weights = np.asarray(c1.sum(axis=0)) ** 0.75
    if weights.sum() > 0:
        weights = weights / weights.sum()
    neg = matrix.astype(np.float32) * weights.astype(np.float32)[None, :]
    c1[c1 <= 0] = 1
    neg[neg <= 0] = 1
    f = np.log(c1) - np.log(neg)

    k = min(dimension, n, m)
    u, sigma, _ = randomized_svd(
        sps.csc_matrix(f), n_components=k, n_iter=5, random_state=42
    )
    global_feat = preprocessing.normalize(u * np.sqrt(sigma), norm="l2")
    if k < dimension:
        global_feat = np.pad(global_feat, ((0, 0), (0, dimension - k)))

    h = sps.csr_matrix(matrix, dtype=np.float64)
    co = (h @ h.T).tocsr()
    node_degree = np.asarray((co > 0).sum(axis=1)).ravel()
    node_degree -= (co.diagonal() > 0).astype(node_degree.dtype)
    hyperdegree = np.asarray(h.sum(axis=1)).ravel()
    total = np.asarray(co.sum(axis=1)).ravel()
    higher_degree = np.divide(
        total, hyperdegree, out=np.zeros(n, dtype=float), where=hyperdegree != 0
    )
    local_feat = np.column_stack([node_degree, hyperdegree, higher_degree])
    return torch.as_tensor(np.concatenate((global_feat, local_feat), axis=1),
                           dtype=torch.float32)

def hyperedge_index_generate(inc_matrix):
    """Convert an N-by-M incidence matrix to node-hyperedge indices of shape [2, I]."""
    rows, cols = np.nonzero(inc_matrix)
    return torch.as_tensor(np.stack((rows, cols)), dtype=torch.long)

# ==============================================================================
# 2. Bidirectional incidence perturbation
# ==============================================================================

def bidirectional_perturbation(inc_matrix, ratio=0.1):
    """Return two complementary views by deleting existing incidences and adding missing incidences.

    Both perturbation budgets are floor(ratio * the original number of nonzero entries).
    Both views preserve node and hyperedge identifiers; isolated nodes are allowed.
    The number of added incidences is capped by the number of missing incidences.
    """
    if not 0 <= ratio <= 1:
        raise ValueError("ratio must be in [0, 1].")
    b = np.asarray(inc_matrix)
    nonzero = np.transpose(np.nonzero(b))
    zeros = np.transpose(np.where(b == 0))
    budget = int(ratio * len(nonzero))
    deleted = b.copy()
    added = b.copy()
    if budget:
        indices = np.random.choice(len(nonzero), budget, replace=False)
        row, col = nonzero[indices].T
        deleted[row, col] = 0
    count = min(budget, len(zeros))
    if count:
        indices = np.random.choice(len(zeros), count, replace=False)
        row, col = zeros[indices].T
        added[row, col] = 1
    return deleted, added

# ==============================================================================
# 3. Hypergraph encoder, contrastive learning, and influence estimator
# ==============================================================================

class ProposedConv(MessagePassing):

    def __init__(self, in_dim: int, hid_dim: int, out_dim: int, dropout: float = 0.0,
                 act: Callable = nn.PReLU(), bias: bool = True,
                 row_norm: bool = True, **kwargs):
        kwargs.setdefault('aggr', 'add')
        super().__init__(node_dim=0, **kwargs)

        self.in_dim = in_dim
        self.hid_dim = hid_dim
        self.out_dim = out_dim
        self.dropout = dropout
        # self.act = nn.PReLU(num_parameters=1,init=0.25)
        self.act = act
        self.row_norm = row_norm

        self.lin_n2e = Linear(in_dim, hid_dim, bias=False, weight_initializer='glorot')
        self.lin_e2n = Linear(hid_dim, out_dim, bias=False, weight_initializer='glorot')
        # self.lin_n2e = nn.Linear(in_dim, hid_dim)
        # self.lin_e2n = nn.Linear(hid_dim, out_dim)

        if bias:
            self.bias_n2e = Parameter(torch.Tensor(hid_dim))
            # self.bias_n2e = Parameter(torch.empty(hid_dim))
            init.zeros_(self.bias_n2e)
            self.bias_e2n = Parameter(torch.Tensor(out_dim))
            # self.bias_e2n = Parameter(torch.empty(out_dim))
            init.zeros_(self.bias_e2n)

        else:
            self.register_parameter('bias_n2e', None)
            self.register_parameter('bias_e2n', None)

        self.reset_parameters()

    def reset_parameters(self):
        self.lin_n2e.reset_parameters()
        self.lin_e2n.reset_parameters()
        zeros(self.bias_n2e)
        zeros(self.bias_e2n)

    def forward(self, x: Tensor, hyperedge_index: Tensor,
                num_nodes: Optional[int] = None, num_edges: Optional[int] = None):

        if num_nodes is None:
            num_nodes = x.shape[0]
        if num_edges is None and hyperedge_index.numel() > 0:
            num_edges = int(hyperedge_index[1].max()) + 1

        hyperedge_weight = x.new_ones(num_edges)

        node_idx, edge_idx = hyperedge_index
        Dn = scatter_add(hyperedge_weight[hyperedge_index[1]],
                            hyperedge_index[0], dim=0, dim_size=num_nodes)
        De = scatter_add(x.new_ones(hyperedge_index.shape[1]),
                            hyperedge_index[1], dim=0, dim_size=num_edges)

        if self.row_norm:
            Dn_inv = 1.0 / Dn
            Dn_inv[Dn_inv == float('inf')] = 0
            De_inv = 1.0 / De
            De_inv[De_inv == float('inf')] = 0

            norm_n2e = De_inv[edge_idx]
            norm_e2n = Dn_inv[node_idx]

        else:
            Dn_inv_sqrt = Dn.pow(-0.5)
            Dn_inv_sqrt[Dn_inv_sqrt == float('inf')] = 0
            De_inv_sqrt = De.pow(-0.5)
            De_inv_sqrt[De_inv_sqrt == float('inf')] = 0

            norm = De_inv_sqrt[edge_idx] * Dn_inv_sqrt[node_idx]
            norm_n2e = norm
            norm_e2n = norm
        x = self.lin_n2e(x)

        e = self.propagate(hyperedge_index, x=x, norm=norm_n2e,
                               size=(num_nodes, num_edges))  # Node to edge
        if self.bias_n2e is not None:
            e = e + self.bias_n2e

        e = self.act(e)
        e = F.dropout(e, p=self.dropout, training=self.training)

        x = self.lin_e2n(e)
        n = self.propagate(hyperedge_index.flip([0]), x=x, norm=norm_e2n,
                               size=(num_edges, num_nodes))  # Edge to node

        if self.bias_e2n is not None:
            n = n + self.bias_e2n

        return n, e

    def message(self, x_j: Tensor, norm: Tensor):
        return norm.view(-1, 1) * x_j

class HyperEncoder(nn.Module):
    def __init__(self, in_dim, edge_dim, node_dim, num_layers=2, act=nn.ReLU()):#
        super(HyperEncoder, self).__init__()
        self.in_dim = in_dim
        self.edge_dim = edge_dim
        self.node_dim = node_dim
        self.num_layers = num_layers
        self.act = act
        self.bn1 = nn.BatchNorm1d(self.node_dim)
        self.bn2 = nn.BatchNorm1d(self.edge_dim)

        self.convs = nn.ModuleList()
        if num_layers == 1:
            self.convs.append(ProposedConv(self.in_dim, self.edge_dim, self.node_dim, act=act))
        else:
            self.convs.append(ProposedConv(self.in_dim, self.edge_dim, self.node_dim,act=act))
            for _ in range(self.num_layers - 2):
                self.convs.append(ProposedConv(self.node_dim, self.edge_dim, self.node_dim,  act=act))
            self.convs.append(ProposedConv(self.node_dim, self.edge_dim, self.node_dim,  act=act))
        self.reset_parameters()

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()

    def forward(self, x: Tensor, hyperedge_index: Tensor, num_nodes: int, num_edges: int):
        for i in range(self.num_layers):
            x, e = self.convs[i](x, hyperedge_index, num_nodes, num_edges)
            # x = self.bn1(x)
            x = self.act(x)
            # x=F.dropout(x)
            # e = self.bn2(e)
            # e = self.act(e)

        return x, e

class BPHCL(nn.Module):
    def __init__(self, encoder: HyperEncoder, proj_dim: int):
        super(BPHCL, self).__init__()
        self.encoder = encoder

        self.node_dim = self.encoder.node_dim
        self.edge_dim = self.encoder.edge_dim

        self.fc1_n = nn.Linear(self.node_dim, proj_dim)
        self.fc2_n = nn.Linear(proj_dim, self.node_dim)
        self.fc1_e = nn.Linear(self.edge_dim, proj_dim)
        self.fc2_e = nn.Linear(proj_dim, self.edge_dim)

        self.bn1 = nn.BatchNorm1d(self.node_dim)
        self.bn2 = nn.BatchNorm1d(self.edge_dim)

        self.fc1 = nn.Linear(self.node_dim, proj_dim)
        self.fc2 = nn.Linear(proj_dim, 1)

        self.disc = nn.Bilinear(self.node_dim, self.edge_dim, 1)
        self.reset_parameters()

    def reset_parameters(self):
        self.encoder.reset_parameters()
        self.fc1_n.reset_parameters()
        self.fc2_n.reset_parameters()
        self.fc1_e.reset_parameters()
        self.fc2_e.reset_parameters()

        self.fc1.reset_parameters()
        self.fc2.reset_parameters()

        self.disc.reset_parameters()

    def forward(self, x: Tensor, hyperedge_index: Tensor,
                num_nodes: Optional[int] = None, num_edges: Optional[int] = None):
        if num_nodes is None:
            num_nodes = x.shape[0]
        if num_edges is None:
            num_edges = int(hyperedge_index[1].max()) + 1 if hyperedge_index.numel() else 0

        node_idx = torch.arange(0, num_nodes, device=hyperedge_index.device)
        edge_idx = torch.arange(num_edges, num_edges + num_nodes, device=hyperedge_index.device)
        self_loop = torch.stack([node_idx, edge_idx])
        self_loop_hyperedge_index = torch.cat([hyperedge_index, self_loop], 1)
        n, e = self.encoder(x, self_loop_hyperedge_index, num_nodes, num_edges + num_nodes)
        return n, e[:num_edges]

    def f(self, x, tau):
        return torch.exp(x / tau)

    def node_projection(self, z: Tensor):
        x = F.elu(self.fc2_n(F.elu(self.fc1_n(z))))
        x = self.bn1(x)
        return x

    def edge_projection(self, z: Tensor):
        e=F.elu(self.fc2_e(F.elu(self.fc1_e(z))))
        e=self.bn2(e)
        return e

    def node_pre(self, z: Tensor):
        return F.softplus(self.fc2(F.elu(self.fc1(z))))

    def cosine_similarity(self, z1: Tensor, z2: Tensor):
        z1 = F.normalize(z1)
        z2 = F.normalize(z2)
        return torch.mm(z1, z2.t())

    def disc_similarity(self, z1: Tensor, z2: Tensor):
        return torch.sigmoid(self.disc(z1, z2)).squeeze()

    def __semi_loss(self, h1: Tensor, h2: Tensor, tau: float, num_negs: Optional[int]):
        if num_negs is None:
            between_sim = self.f(self.cosine_similarity(h1, h2), tau)
            return -torch.log(between_sim.diag() / between_sim.sum(1))
        else:
            pos_sim = self.f(F.cosine_similarity(h1, h2), tau)
            negs = []
            for _ in range(num_negs):
                negs.append(h2[torch.randperm(h2.size(0), device=h2.device)])
            negs = torch.stack(negs, dim=-1)
            neg_sim = self.f(F.cosine_similarity(h1.unsqueeze(-1).tile(num_negs), negs), tau)
            return -torch.log(pos_sim / (pos_sim + neg_sim.sum(1)))

    def __semi_loss_batch(self, h1: Tensor, h2: Tensor, tau: float, batch_size: int):
        device = h1.device
        num_samples = h1.size(0)
        num_batches = (num_samples - 1) // batch_size + 1
        indices = torch.arange(0, num_samples, device=device)
        losses = []

        for i in range(num_batches):
            mask = indices[i * batch_size: (i + 1) * batch_size]
            between_sim = self.f(self.cosine_similarity(h1[mask], h2), tau)

            loss = -torch.log(between_sim[:, i * batch_size: (i + 1) * batch_size].diag() / between_sim.sum(1))
            losses.append(loss)
        return torch.cat(losses)

    def __loss(self, z1: Tensor, z2: Tensor, tau: float, batch_size: Optional[int],
               num_negs: Optional[int], mean: bool):
        if batch_size is None or num_negs is not None:
            l1 = self.__semi_loss(z1, z2, tau, num_negs)
            l2 = self.__semi_loss(z2, z1, tau, num_negs)
        else:
            l1 = self.__semi_loss_batch(z1, z2, tau, batch_size)
            l2 = self.__semi_loss_batch(z2, z1, tau, batch_size)

        loss = (l1 + l2) * 0.5
        loss = loss.mean() if mean else loss.sum()
        return loss

    def node_level_loss(self, n1: Tensor, n2: Tensor, node_tau: float,
                       batch_size: Optional[int] = None, num_negs: Optional[int] = None,
                       mean: bool = True):
        loss = self.__loss(n1, n2, node_tau, batch_size, num_negs, mean)
        return loss

    def group_level_loss(self, e1: Tensor, e2: Tensor, edge_tau: float,
                       batch_size: Optional[int] = None, num_negs: Optional[int] = None,
                       mean: bool = True):
        loss = self.__loss(e1, e2, edge_tau, batch_size, num_negs, mean)
        return loss

class estimation(nn.Module):
    def __init__(self, in_channels,hid_dim, out_channels):
        super(estimation, self).__init__()
        self.fc1 = nn.Linear(in_channels, hid_dim)
        self.fc2 = nn.Linear(hid_dim, out_channels)

    def forward(self, x):
        x=  F.elu(self.fc1(x))
        est= F.softplus(self.fc2(x))

        return est

# ==============================================================================
# 4. Two-stage training and inference
# ==============================================================================

def fix_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def msle(pred, target):
    return nn.functional.mse_loss(torch.log1p(pred.reshape(-1)),
                                  torch.log1p(target.reshape(-1)))

def fit(inc_matrix, labels, train_nodes, *, dimension=32, hidden=128,
        project=64, predictor_hidden=64, layers=1, lr=0.01,
        weight_decay=1e-5, epochs=300, predictor_epochs=300,
        perturb_ratio=0.1, refresh_every=5, tau=0.5,
        node_weight=0.1, edge_weight=0.2, supervised_weight=1.0,
        device=None, seed=42, verbose=True):
    """Train BPHCL on a fixed hypergraph without using test-node labels.

    Returns: (model, predictor).
    """
    fix_seed(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    b = np.asarray(inc_matrix)
    if b.ndim != 2 or min(b.shape) < 2 or not np.isin(b, [0, 1]).all():
        raise ValueError("The incidence matrix must be binary with at least two nodes and two hyperedges.")
    if refresh_every < 1 or min(epochs, predictor_epochs, layers) < 1:
        raise ValueError("Epoch counts, view refresh interval, and encoder depth must be positive.")
    if tau <= 0 or min(node_weight, edge_weight, supervised_weight) < 0:
        raise ValueError("Temperature must be positive and loss weights must be nonnegative.")
    n, m = b.shape
    y = torch.as_tensor(labels, dtype=torch.float32, device=device).reshape(-1)
    if y.numel() != n or not torch.isfinite(y).all() or (y < 0).any():
        raise ValueError("Labels must correspond to nodes and contain finite, nonnegative values.")
    train_idx = torch.as_tensor(train_nodes, dtype=torch.long, device=device).view(-1)
    if train_idx.numel() == 0 or (train_idx < 0).any() or (train_idx >= n).any():
        raise ValueError("train_nodes must contain valid training node indices.")

    x = generate_feature(b, dimension).to(device)
    index = hyperedge_index_generate(b).to(device)
    encoder = HyperEncoder(x.shape[1], hidden, hidden, layers, nn.ELU())
    model = BPHCL(encoder, project).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Stage 1: jointly optimize the shared encoder, both projection heads, and the auxiliary supervised head.
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        # Add and remove incidences in the original B and regenerate features for both views.
        if epoch % refresh_every == 0:
            g1, g2 = bidirectional_perturbation(b, perturb_ratio)
            gf1 = generate_feature(g1, dimension).to(device)
            gf2 = generate_feature(g2, dimension).to(device)
            idx1 = hyperedge_index_generate(g1).to(device)
            idx2 = hyperedge_index_generate(g2).to(device)

        n1, e1 = model(gf1, idx1, n, m)
        n2, e2 = model(gf2, idx2, n, m)
        loss_n = model.node_level_loss(model.node_projection(n1),
                                       model.node_projection(n2), tau)
        loss_e = model.group_level_loss(model.edge_projection(e1),
                                        model.edge_projection(e2), tau)

        # Optimize the auxiliary supervised head on the original hypergraph using MSLE.
        p, _ = model(x, index, n, m)
        pre = model.node_pre(model.node_projection(p)).view(-1)
        loss_p = msle(pre[train_idx], y[train_idx])
        loss = node_weight * loss_n + edge_weight * loss_e + supervised_weight * loss_p
        loss.backward()
        optimizer.step()
        if verbose and (epoch == 0 or (epoch + 1) % 50 == 0 or epoch + 1 == epochs):
            print(f"Encoder {epoch+1}/{epochs}: loss={loss.item():.6f}")

    # Stage 2: freeze the encoder, concatenate X and the original-view projection X', and train the final estimator separately.
    model.eval()
    with torch.no_grad():
        p, _ = model(x, index, n, m)
        nf = torch.cat((x, model.node_projection(p)), dim=1).detach()
    predictor = estimation(nf.shape[1], predictor_hidden, 1).to(device)
    optimizer2 = torch.optim.AdamW(predictor.parameters(), lr=lr, weight_decay=weight_decay)
    for epoch in range(predictor_epochs):
        predictor.train()
        optimizer2.zero_grad(set_to_none=True)
        pre = predictor(nf).view(-1)
        loss = msle(pre[train_idx], y[train_idx])
        loss.backward()
        optimizer2.step()
        if verbose and (epoch == 0 or (epoch + 1) % 50 == 0 or epoch + 1 == predictor_epochs):
            print(f"Estimator {epoch+1}/{predictor_epochs}: MSLE={loss.item():.6f}")

    return model.eval(), predictor.eval()

@torch.no_grad()
def predict(model, predictor, inc_matrix, dimension=32):
    """Perform inference on the original hypergraph and return predicted influence for all nodes as a one-dimensional NumPy array."""
    device = next(model.parameters()).device
    model.eval()
    predictor.eval()
    n, m = inc_matrix.shape
    x = generate_feature(inc_matrix, dimension).to(device)
    index = hyperedge_index_generate(inc_matrix).to(device)
    p, _ = model(x, index, n, m)
    nf = torch.cat((x, model.node_projection(p)), dim=1)
    return predictor(nf).view(-1).cpu().numpy()

def main():
    parser = argparse.ArgumentParser(description="BPHCL training and evaluation on a single dataset")
    parser.add_argument("--incidence", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--dimension", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--predictor-epochs", type=int, default=300)
    parser.add_argument("--perturb-ratio", type=float, default=0.1)
    parser.add_argument("--refresh-every", type=int, default=5)
    parser.add_argument("--node-weight", type=float, default=0.1)
    parser.add_argument("--edge-weight", type=float, default=0.2)
    parser.add_argument("--supervised-weight", type=float, default=1.0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None,
                        help="Optional: save model parameters, predictions, and node splits to a .pth file.")
    args = parser.parse_args()
    b = np.load(args.incidence, allow_pickle=False)
    y = np.load(args.labels, allow_pickle=False).reshape(-1)

    train, test = train_test_split(np.arange(len(b)), test_size=0.3, random_state=args.seed)
    train, val = train_test_split(train, test_size=0.1, random_state=args.seed)
    model, predictor = fit(
        b, y, train, dimension=args.dimension, epochs=args.epochs,
        predictor_epochs=args.predictor_epochs, perturb_ratio=args.perturb_ratio,
        refresh_every=args.refresh_every, node_weight=args.node_weight,
        edge_weight=args.edge_weight, supervised_weight=args.supervised_weight,
        device=args.device, seed=args.seed,
    )
    scores = predict(model, predictor, b, args.dimension)
    loss = float(np.mean((np.log1p(scores[test]) - np.log1p(y[test])) ** 2))
    kendall = float(kendalltau(scores[test], y[test]).statistic)
    print(f"Kendall tau={kendall:.6f} | MSLE={loss:.6f}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "predictor": predictor.state_dict(),
                    "scores": torch.from_numpy(scores), "train_nodes": torch.as_tensor(train),
                    "val_nodes": torch.as_tensor(val), "test_nodes": torch.as_tensor(test),
                    "dimension": args.dimension}, args.output)

if __name__ == "__main__":
    main()
