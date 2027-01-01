"""AASIST backend with the graph layers used in the published runs."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class GraphAttentionLayer(nn.Module):
    """Graph attention layer adapted from Codecfake-main/W2VAASIST."""

    def __init__(self, in_dim: int, out_dim: int, temperature: float) -> None:
        super().__init__()
        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_weight = nn.Parameter(torch.empty(out_dim, 1))
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.input_drop = nn.Dropout(p=0.2)
        self.activation = nn.SELU(inplace=True)
        self.temperature = temperature
        nn.init.xavier_normal_(self.att_weight)

    def forward(self, inputs: Tensor) -> Tensor:
        inputs = self.input_drop(inputs)
        pairwise = inputs.unsqueeze(2) * inputs.unsqueeze(1)
        att_map = torch.tanh(self.att_proj(pairwise))
        att_map = torch.matmul(att_map, self.att_weight) / self.temperature
        att_map = F.softmax(att_map, dim=-2)
        projected = self.proj_with_att(
            torch.matmul(att_map.squeeze(-1), inputs)
        ) + self.proj_without_att(inputs)
        batch_size, node_count, feature_dim = projected.shape
        normalized = self.bn(projected.reshape(-1, feature_dim)).reshape(
            batch_size, node_count, feature_dim
        )
        return self.activation(normalized)


class HeterogeneousGraphAttentionLayer(nn.Module):
    """Heterogeneous graph attention layer adapted from Codecfake-main."""

    def __init__(self, in_dim: int, out_dim: int, temperature: float) -> None:
        super().__init__()
        self.proj_type1 = nn.Linear(in_dim, in_dim)
        self.proj_type2 = nn.Linear(in_dim, in_dim)
        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_proj_master = nn.Linear(in_dim, out_dim)
        self.att_weight11 = nn.Parameter(torch.empty(out_dim, 1))
        self.att_weight22 = nn.Parameter(torch.empty(out_dim, 1))
        self.att_weight12 = nn.Parameter(torch.empty(out_dim, 1))
        self.att_weight_master = nn.Parameter(torch.empty(out_dim, 1))
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)
        self.proj_with_att_master = nn.Linear(in_dim, out_dim)
        self.proj_without_att_master = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.input_drop = nn.Dropout(p=0.2)
        self.activation = nn.SELU(inplace=True)
        self.temperature = temperature
        for parameter in (
            self.att_weight11,
            self.att_weight22,
            self.att_weight12,
            self.att_weight_master,
        ):
            nn.init.xavier_normal_(parameter)

    def forward(
        self, type1: Tensor, type2: Tensor, master: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        num_type1 = type1.size(1)
        type1 = self.proj_type1(type1)
        type2 = self.proj_type2(type2)
        merged = torch.cat([type1, type2], dim=1)
        if master is None:
            master = merged.mean(dim=1, keepdim=True)
        merged = self.input_drop(merged)

        pairwise = merged.unsqueeze(2) * merged.unsqueeze(1)
        att_logits = torch.tanh(self.att_proj(pairwise))
        att_board = torch.zeros_like(att_logits[..., :1])
        att_board[:, :num_type1, :num_type1, :] = torch.matmul(
            att_logits[:, :num_type1, :num_type1, :], self.att_weight11
        )
        att_board[:, num_type1:, num_type1:, :] = torch.matmul(
            att_logits[:, num_type1:, num_type1:, :], self.att_weight22
        )
        att_board[:, :num_type1, num_type1:, :] = torch.matmul(
            att_logits[:, :num_type1, num_type1:, :], self.att_weight12
        )
        att_board[:, num_type1:, :num_type1, :] = torch.matmul(
            att_logits[:, num_type1:, :num_type1, :], self.att_weight12
        )
        att_board = F.softmax(att_board / self.temperature, dim=-2)

        master_att = torch.tanh(self.att_proj_master(merged * master))
        master_att = F.softmax(
            torch.matmul(master_att, self.att_weight_master) / self.temperature, dim=-2
        )
        updated_master = self.proj_with_att_master(
            torch.matmul(master_att.squeeze(-1).unsqueeze(1), merged)
        )
        updated_master = updated_master + self.proj_without_att_master(master)

        projected = self.proj_with_att(
            torch.matmul(att_board.squeeze(-1), merged)
        ) + self.proj_without_att(merged)
        batch_size, node_count, feature_dim = projected.shape
        projected = self.bn(projected.reshape(-1, feature_dim)).reshape(
            batch_size, node_count, feature_dim
        )
        projected = self.activation(projected)
        return projected[:, :num_type1, :], projected[:, num_type1:, :], updated_master


class GraphPool(nn.Module):
    """Attention-based graph pooling."""

    def __init__(self, keep_ratio: float, in_dim: int, dropout: float) -> None:
        super().__init__()
        self.keep_ratio = keep_ratio
        self.sigmoid = nn.Sigmoid()
        self.proj = nn.Linear(in_dim, 1)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

    def forward(self, inputs: Tensor) -> Tensor:
        scores = self.sigmoid(self.proj(self.dropout(inputs)))
        keep_nodes = max(int(inputs.size(1) * self.keep_ratio), 1)
        _, indices = torch.topk(scores, keep_nodes, dim=1)
        indices = indices.expand(-1, -1, inputs.size(-1))
        return torch.gather(inputs * scores, dim=1, index=indices)


class ResidualBlock(nn.Module):
    """Residual block used by the AASIST head."""

    def __init__(self, in_channels: int, out_channels: int, first: bool = False) -> None:
        super().__init__()
        self.first = first
        self.bn1 = nn.BatchNorm2d(num_features=in_channels) if not first else None
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=(2, 3), padding=(1, 1), stride=1
        )
        self.bn2 = nn.BatchNorm2d(num_features=out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=(2, 3), padding=(0, 1), stride=1
        )
        self.downsample = None
        if in_channels != out_channels:
            self.downsample = nn.Conv2d(
                in_channels, out_channels, padding=(0, 1), kernel_size=(1, 3), stride=1
            )
        self.activation = nn.SELU(inplace=True)

    def forward(self, inputs: Tensor) -> Tensor:
        identity = inputs if self.downsample is None else self.downsample(inputs)
        outputs = inputs
        if self.bn1 is not None:
            outputs = self.activation(self.bn1(outputs))
        outputs = self.conv1(outputs)
        outputs = self.activation(self.bn2(outputs))
        outputs = self.conv2(outputs)
        return outputs + identity


class W2VAASISTBackend(nn.Module):
    """Sequence-level W2VAASIST backend that consumes XLS-R frame sequences."""

    def __init__(self, input_dim: int = 1024, output_dim: int = 1) -> None:
        super().__init__()
        self.output_dim = int(output_dim)
        self.input_proj = nn.Linear(int(input_dim), 128)
        self.first_bn = nn.BatchNorm2d(num_features=1)
        self.post_encoder_bn = nn.BatchNorm2d(num_features=64)
        self.dropout = nn.Dropout(p=0.5)
        self.dropout_path = nn.Dropout(p=0.2)
        self.activation = nn.SELU(inplace=True)
        self.encoder_blocks = nn.Sequential(
            ResidualBlock(1, 32, first=True),
            ResidualBlock(32, 32),
            ResidualBlock(32, 64),
            ResidualBlock(64, 64),
            ResidualBlock(64, 64),
            ResidualBlock(64, 64),
        )
        self.attention = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=(1, 1)),
            nn.SELU(inplace=True),
            nn.BatchNorm2d(128),
            nn.Conv2d(128, 64, kernel_size=(1, 1)),
        )
        self.positional_spectral = nn.Parameter(torch.randn(1, 42, 64))
        self.master1 = nn.Parameter(torch.randn(1, 1, 64))
        self.master2 = nn.Parameter(torch.randn(1, 1, 64))
        self.gat_s = GraphAttentionLayer(in_dim=64, out_dim=64, temperature=2.0)
        self.gat_t = GraphAttentionLayer(in_dim=64, out_dim=64, temperature=2.0)
        self.htrg_11 = HeterogeneousGraphAttentionLayer(in_dim=64, out_dim=32, temperature=100.0)
        self.htrg_12 = HeterogeneousGraphAttentionLayer(in_dim=32, out_dim=32, temperature=100.0)
        self.htrg_21 = HeterogeneousGraphAttentionLayer(in_dim=64, out_dim=32, temperature=100.0)
        self.htrg_22 = HeterogeneousGraphAttentionLayer(in_dim=32, out_dim=32, temperature=100.0)
        self.pool_s = GraphPool(keep_ratio=0.5, in_dim=64, dropout=0.3)
        self.pool_t = GraphPool(keep_ratio=0.5, in_dim=64, dropout=0.3)
        self.pool_hs1 = GraphPool(keep_ratio=0.5, in_dim=32, dropout=0.3)
        self.pool_ht1 = GraphPool(keep_ratio=0.5, in_dim=32, dropout=0.3)
        self.pool_hs2 = GraphPool(keep_ratio=0.5, in_dim=32, dropout=0.3)
        self.pool_ht2 = GraphPool(keep_ratio=0.5, in_dim=32, dropout=0.3)
        self.output_layer = nn.Linear(5 * 32, self.output_dim)

    def forward(self, sequence: Tensor) -> Tensor:
        projected = self.input_proj(sequence)
        x = projected.transpose(1, 2).unsqueeze(1)
        x = self.activation(self.first_bn(F.max_pool2d(x, kernel_size=(3, 3))))
        x = self.activation(self.post_encoder_bn(self.encoder_blocks(x)))

        attention = self.attention(x)
        spectral_attention = F.softmax(attention, dim=-1)
        spectral_context = torch.sum(x * spectral_attention, dim=-1).transpose(1, 2)
        spectral_nodes = (
            spectral_context + self.positional_spectral[:, : spectral_context.shape[1], :]
        )

        temporal_attention = F.softmax(attention, dim=-2)
        temporal_context = torch.sum(x * temporal_attention, dim=-2).transpose(1, 2)

        spectral_graph = self.pool_s(self.gat_s(spectral_nodes))
        temporal_graph = self.pool_t(self.gat_t(temporal_context))

        master1 = self.master1.expand(sequence.shape[0], -1, -1)
        master2 = self.master2.expand(sequence.shape[0], -1, -1)
        out_t1, out_s1, master1 = self.htrg_11(temporal_graph, spectral_graph, master=master1)
        out_s1 = self.pool_hs1(out_s1)
        out_t1 = self.pool_ht1(out_t1)
        aug_t1, aug_s1, aug_master1 = self.htrg_12(out_t1, out_s1, master=master1)
        out_t1, out_s1, master1 = out_t1 + aug_t1, out_s1 + aug_s1, master1 + aug_master1

        out_t2, out_s2, master2 = self.htrg_21(temporal_graph, spectral_graph, master=master2)
        out_s2 = self.pool_hs2(out_s2)
        out_t2 = self.pool_ht2(out_t2)
        aug_t2, aug_s2, aug_master2 = self.htrg_22(out_t2, out_s2, master=master2)
        out_t2, out_s2, master2 = out_t2 + aug_t2, out_s2 + aug_s2, master2 + aug_master2

        out_t = torch.max(self.dropout_path(out_t1), self.dropout_path(out_t2))
        out_s = torch.max(self.dropout_path(out_s1), self.dropout_path(out_s2))
        master = torch.max(self.dropout_path(master1), self.dropout_path(master2))
        readout = torch.cat(
            [
                torch.max(torch.abs(out_t), dim=1).values,
                out_t.mean(dim=1),
                torch.max(torch.abs(out_s), dim=1).values,
                out_s.mean(dim=1),
                master.squeeze(1),
            ],
            dim=1,
        )
        logits = self.output_layer(self.dropout(readout))
        return logits.reshape(-1) if self.output_dim == 1 else logits
