"""Two-tower model: sigmoid(scale * user . item + bias [+ match scores]) predicts engagement."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from features import HISTORY_LENGTH


def mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 128), nn.ReLU(), nn.Dropout(0.1),
                         nn.Linear(128, outputs))


class RecentAttention(nn.Module):
    """A few queries, shaped by the profile, read over the recent events.

    Cost grows linearly with history length: there is no event-to-event attention.
    """

    def __init__(self, user_dim, item_dim, width=32, queries=4):
        super().__init__()
        self.event = nn.Linear(3 * item_dim + 1, width)
        self.position = nn.Parameter(torch.zeros(HISTORY_LENGTH, width))
        self.empty = nn.Parameter(torch.zeros(1, 1, width))  # so new users have something to read
        self.queries = nn.Parameter(torch.randn(queries, width) * 0.1)
        self.from_profile = nn.Linear(user_dim, width)
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.output_dim = queries * width

    def forward(self, user, events, mask):
        """events: (batch, length, 3 * item_dim + 1), newest first. mask: True where real."""
        n = len(user)
        tokens = self.event(events) + self.position
        tokens = torch.cat([self.empty.expand(n, -1, -1), tokens], 1)
        padding = torch.cat([mask.new_zeros(n, 1), ~mask], 1)
        queries = self.queries + self.from_profile(user)[:, None]
        read, _ = self.attention(queries, tokens, tokens, key_padding_mask=padding,
                                 need_weights=False)
        return read.flatten(1)


class TwoTower(nn.Module):
    def __init__(self, user_dim, item_dim, creators, dim=32, attention=False, matches=0):
        super().__init__()
        # Weights on the TF-IDF match scores, added to the two-tower logit.
        self.match = nn.Linear(matches, 1, bias=False) if matches else None
        if matches:
            nn.init.zeros_(self.match.weight)
        self.recent = RecentAttention(user_dim, item_dim) if attention else None
        # Index 0 is reserved for creators not seen in training.
        self.creator = nn.Embedding(creators + 1, 8)
        self.user_tower = mlp(user_dim + (self.recent.output_dim if attention else 0), dim)
        self.item_tower = mlp(item_dim + 8, dim)
        self.log_scale = nn.Parameter(torch.tensor(math.log(5.0)))
        self.bias = nn.Parameter(torch.tensor(0.0))

    def embed_user(self, user, events=None, mask=None):
        if self.recent is not None:
            user = torch.cat([user, self.recent(user, events, mask)], -1)
        return F.normalize(self.user_tower(user), dim=-1)

    def embed_item(self, item, creator):
        return F.normalize(self.item_tower(torch.cat([item, self.creator(creator)], -1)), dim=-1)

    def forward(self, user, item, creator, events=None, mask=None, match=None):
        dot = (self.embed_user(user, events, mask) * self.embed_item(item, creator)).sum(-1)
        logit = self.log_scale.exp() * dot + self.bias
        if self.match is not None:
            logit = logit + self.match(match).squeeze(-1)
        return logit
