"""Gated Transformer-XL (GTrXL) that processes one slot at a time and keeps a memory of the previous slots.

Adapted from the module of the code release of "Ensuring Threshold AoI for UAV-Assisted Mobile Crowdsensing by
Multi-Agent Deep Reinforcement Learning with Transformer" (https://github.com/BIT-MCS/DRL-UCS-AoI-Threshold).
"""
import torch
from torch import nn


class PositionalEmbedding(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("frequencies", 1 / (10000 ** (torch.arange(0.0, width, 2.0) / width)), persistent=False)

    def forward(self, positions):
        angles = torch.einsum("i,j->ij", positions, self.frequencies)
        return torch.cat([angles.sin(), angles.cos()], dim=-1)[:, None, :]


class Gate(nn.Module):
    """GRU-type gate between the input x and the output y of a sublayer."""

    def __init__(self, width, bias):
        super().__init__()
        self.reset_y, self.reset_x = nn.Linear(width, width), nn.Linear(width, width)
        self.update_y, self.update_x = nn.Linear(width, width), nn.Linear(width, width)
        self.state_y, self.state_x = nn.Linear(width, width), nn.Linear(width, width)
        self.bias = bias

    def forward(self, x, y):
        r = torch.sigmoid(self.reset_y(y) + self.reset_x(x))
        z = torch.sigmoid(self.update_y(y) + self.update_x(x) - self.bias)
        h = torch.tanh(self.state_y(y) + self.state_x(r * x))
        return (1 - z) * x + z * h


class RelativeAttention(nn.Module):
    """Multi-head attention of the current slot over the memory and itself with relative positions."""

    def __init__(self, width, num_heads, head_width, dropout):
        super().__init__()
        self.num_heads, self.head_width = num_heads, head_width
        self.key_value = nn.Linear(width, 2 * num_heads * head_width, bias=False)
        self.query = nn.Linear(width, num_heads * head_width, bias=False)
        self.position = nn.Linear(width, num_heads * head_width, bias=False)
        self.output = nn.Linear(num_heads * head_width, width, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.scale = 1 / head_width ** 0.5

    def forward(self, x, positions, memory, u, v):
        batch, length = x.shape[1], memory.shape[0] + 1
        heads = (self.num_heads, self.head_width)
        key, value = self.key_value(torch.cat([memory, x], dim=0)).chunk(2, dim=-1)
        query = self.query(x).view(1, batch, *heads)
        content = torch.einsum("ibhd,jbhd->ijbh", query + u, key.view(length, batch, *heads))
        position = torch.einsum("ibhd,jhd->ijbh", query + v, self.position(positions).view(length, *heads))
        attention = torch.softmax((content + position) * self.scale, dim=1)
        attended = torch.einsum("ijbh,jbhd->ibhd", attention, value.view(length, batch, *heads))
        return self.dropout(self.output(attended.reshape(1, batch, -1)))


class Layer(nn.Module):
    def __init__(self, width, num_heads, head_width, hidden_width, dropout, gate_bias):
        super().__init__()
        self.attention_gate = Gate(width, gate_bias)
        self.feedforward_gate = Gate(width, gate_bias)
        self.attention = RelativeAttention(width, num_heads, head_width, dropout)
        self.feedforward = nn.Sequential(nn.Linear(width, hidden_width), nn.ReLU(), nn.Dropout(dropout),
                                         nn.Linear(hidden_width, width), nn.Dropout(dropout))

    def forward(self, x, positions, memory, u, v):
        x = self.attention_gate(x, self.attention(x, positions, memory, u, v))
        return self.feedforward_gate(x, self.feedforward(x))


class GatedTransformerXL(nn.Module):
    def __init__(self, width, num_layers, memory_length, num_heads=3, head_width=32, hidden_width=64, dropout=0.1,
                 gate_bias=2.0):
        super().__init__()
        self.width, self.memory_length = width, memory_length
        self.embedding = PositionalEmbedding(width)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList(Layer(width, num_heads, head_width, hidden_width, dropout, gate_bias)
                                    for _ in range(num_layers))
        self.u = nn.Parameter(torch.zeros(num_heads, head_width))
        self.v = nn.Parameter(torch.zeros(num_heads, head_width))

    def initial_memory(self, batch):
        """Memory of shape (layers + 1, L, batch, width)."""
        return torch.zeros(len(self.layers) + 1, self.memory_length, batch, self.width)

    def forward(self, x, memory):
        """Process the features x (batch, width) of one slot, return the output and the updated memory."""
        x = x.unsqueeze(0)
        distances = torch.arange(self.memory_length, -1, -1.0)
        positions = self.dropout(self.embedding(distances))
        hidden = [x]
        for layer, past in zip(self.layers, memory):
            hidden.append(layer(hidden[-1], positions, past, self.u, self.v))
        with torch.no_grad():
            memory = torch.cat([memory[:, 1:], torch.stack(hidden)], dim=1)
        return hidden[-1].squeeze(0), memory
