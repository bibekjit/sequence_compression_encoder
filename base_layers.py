import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from rotary_embedding_torch import RotaryEmbedding
from multimolecule.modules.embeddings import ALiBi


class FactorizeEmbeddingLayer(nn.Module):
    def __init__(self, vocab_size, d_model, maxlen, no_pe=False, use_segment_emb=True):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.maxlen = maxlen
        self.no_pe = no_pe
        self.use_segment_emb = use_segment_emb

        self.emb = nn.Embedding(self.vocab_size, self.d_model // 2)
        self.fact_layer = nn.Linear(self.d_model // 2, self.d_model)

        if not no_pe:
            self.pos_encoding = nn.Parameter(self._positional_encoding(), requires_grad=False)

        if use_segment_emb:
            self.segment_emb = nn.Embedding(2, d_model)

    def _positional_encoding(self):
        pos = np.zeros((self.maxlen, self.d_model), dtype=np.float32)
        for p in range(self.maxlen):
            for i in range(self.d_model):
                exponent = 2 * (i // 2) / self.d_model
                angle = p / (10000 ** exponent)
                if i % 2 == 0:
                    pos[p, i] = np.sin(angle)
                else:
                    pos[p, i] = np.cos(angle)
        return torch.tensor(pos, dtype=torch.float32)

    def forward(self, x):
        mask = x == 0

        if self.use_segment_emb:
            segment_ids = (x == 2).cumsum(dim=1)
            segment_ids = segment_ids.clamp(max=1)

        x = self.fact_layer(self.emb(x))

        if not self.no_pe:
            x = x + self.pos_encoding[:x.shape[1], :].unsqueeze(0)

        if self.use_segment_emb:
            x = x + self.segment_emb(segment_ids)

        return x, mask


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, look_ahead_mask=False, use_rope=False, use_alibi=False):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.attn_scores = None
        self.d_head = self.d_model // self.n_heads
        self.look_ahead_mask = look_ahead_mask
        self.use_rope = use_rope
        self.use_alibi = use_alibi

        self.q = nn.Linear(self.d_model, self.d_model, False)
        self.k = nn.Linear(self.d_model, self.d_model, False)
        self.v = nn.Linear(self.d_model, self.d_model, False)

        self.attn_drop = nn.Dropout(0.1)
        self.lin = nn.Linear(d_model, d_model)
        self.lin_drop = nn.Dropout(0.1)

        if use_rope:
            self.rotary_emb = RotaryEmbedding(dim=self.d_head)
        if use_alibi:
            self.alibi = ALiBi(num_heads=n_heads)

    def _split_heads(self, x):
        x = torch.reshape(x, shape=(x.shape[0], x.shape[1], self.n_heads, self.d_head))
        return torch.permute(x, (0, 2, 1, 3))

    def _create_local_mask(self, seq_len, k):
        positions = torch.arange(seq_len)
        distances = torch.abs(positions[:, None] - positions[None, :])
        mask = (distances > k).float() * -1e7
        return mask

    def forward(self, x, mask=None, kernel=None):
        q, k, v = x
        maxlen = q.shape[1]
        b = q.shape[0]

        q = self.q(q)
        k = self.k(k)
        v = self.v(v)

        q = self._split_heads(q)
        k = self._split_heads(k)
        v = self._split_heads(v)

        if self.use_rope:
            q = self.rotary_emb.rotate_queries_or_keys(q)
            k = self.rotary_emb.rotate_queries_or_keys(k)

        k_trans = torch.permute(k, (0, 1, 3, 2))
        attn = torch.matmul(q, k_trans) / (self.d_head ** 0.5)

        if self.use_alibi:
            bias = self.alibi.build_alibi_tensor(size=maxlen, device=attn.device, dtype=attn.dtype)
            attn = attn + bias

        if mask is not None:
            mask = mask[:, torch.newaxis, torch.newaxis, :]
            attn = torch.where(mask, -1e8, attn)

            if kernel is not None:
                seq_len = mask.shape[-1]
                local_mask = self._create_local_mask(seq_len, kernel).to(attn.device)
                attn = attn + local_mask

        if self.look_ahead_mask:
            look_ahead_mask = torch.triu(
                torch.ones(maxlen, maxlen, device=attn.device),
                diagonal=1
            ).bool()
            attn = attn.masked_fill(look_ahead_mask, -1e8)

        attn = torch.softmax(attn, -1)
        self.attn_scores = attn
        attn = self.attn_drop(attn)

        x = torch.matmul(attn, v)
        x = x.permute(0, 2, 1, 3)
        x = torch.reshape(x, (b, maxlen, self.d_model))
        x = self.lin(x)

        return self.lin_drop(x)


class FeedForward(nn.Module):
    def __init__(self, d_model, ff_units):
        super().__init__()
        self.d_model = d_model
        self.ff_units = ff_units

        self.ff1 = nn.Linear(d_model, ff_units)
        self.ff2 = nn.Linear(ff_units, d_model)
        self.drop = nn.Dropout(0.1)

    def forward(self, x):
        x = self.ff1(x)
        x = F.gelu(x)
        x = self.ff2(x)
        x = self.drop(x)
        return x


class CABLE(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0

        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.cable_layer = nn.Linear(config.n_embd, config.n_head)
        self.cable_layer_scale = nn.Linear(config.n_embd, config.n_head)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1

        self.n_head = config.n_head
        self.n_embd = config.n_embd

    def forward(self, x, attention_mask=None, return_attentions=False):
        B, T, C = x.size()

        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)

        head_size = C // self.n_head
        k = k.view(B, T, self.n_head, head_size).transpose(1, 2)
        q = q.view(B, T, self.n_head, head_size).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_size).transpose(1, 2)

        Sums = torch.cumsum(-F.relu(self.cable_layer(x)), dim=1).permute(0, 2, 1)

        if attention_mask is not None:
            cable_bias_old = -1.0 * torch.abs(Sums.unsqueeze(3) - Sums.unsqueeze(2))
            bias_weights = F.softplus(self.cable_layer_scale(x)).permute(0, 2, 1)
            cable_bias = bias_weights.unsqueeze(-1) * cable_bias_old
            attention_mask = (1.0 - attention_mask.unsqueeze(1).unsqueeze(2)) * -10000.0
            scores_masked = cable_bias + attention_mask
        else:
            cable_bias_old = Sums.unsqueeze(3) - Sums.unsqueeze(2)
            bias_weights = F.softplus(self.cable_layer_scale(x)).permute(0, 2, 1)
            cable_bias = bias_weights.unsqueeze(-1) * cable_bias_old
            causal_mask = torch.triu(torch.full((T, T), float("-inf"), device=x.device), diagonal=1)
            scores_masked = cable_bias + causal_mask

        q_flat = q.reshape(B * self.n_head, T, head_size)
        k_flat = k.reshape(B * self.n_head, T, head_size).transpose(-2, -1)
        bias_flat = scores_masked.reshape(B * self.n_head, T, T)
        scale = 1.0 / math.sqrt(head_size)
        att = torch.baddbmm(bias_flat, q_flat * scale, k_flat)
        att = att.reshape(B, self.n_head, T, T)

        att = F.softmax(att, dim=-1)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.c_proj(y)
        return y


class MaskedAvgPool(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, mask=None):
        if mask is not None:
            mask = mask[:, :, torch.newaxis]
            attn = torch.where(mask, -1e8, 1.0)
            attn = torch.softmax(attn, dim=1)
            x = x * attn
            return x.sum(1)
        else:
            return x.mean(dim=1)


class CustCompression(nn.Module):
    def __init__(
        self,
        d_model,
        kernel_size=3,
        stride=1,
        use_pos_weights=True,
        use_win_out=True,
        pos_weights_zero_init=False,
    ):
        super().__init__()

        self.use_pos_weights = use_pos_weights
        self.use_win_out = use_win_out
        self.kernel_size = kernel_size
        self.stride = stride

        self.mask_pooling = nn.MaxPool1d(kernel_size=kernel_size, stride=stride)

        if use_pos_weights:
            self.weight = nn.Parameter(torch.empty(kernel_size, d_model))
            if pos_weights_zero_init:
                nn.init.zeros_(self.weight)
            else:
                nn.init.xavier_uniform_(self.weight)

        self.ngram_probs = None

        self.attn_v = nn.Linear(d_model, 1, bias=False)
        self.attn_w = nn.Linear(d_model, d_model)

        if use_win_out:
            self.attn_out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, mask=None, get_ngram_probs=False):
        x_w = self.attn_w(x)

        if self.use_pos_weights:
            pos_w = self.attn_w(self.weight)

        if self.use_win_out:
            x_out = self.attn_out(x)
            if self.use_pos_weights:
                pos_out = self.attn_out(self.weight)

        if mask is not None:
            win_mask = mask.unfold(dimension=1, size=self.kernel_size, step=self.stride)
            mask_ = self.mask_pooling((~mask).float())
            mask_ = mask_ == 0
        else:
            mask_ = None

        windows_w = x_w.unfold(
            dimension=1,
            size=self.kernel_size,
            step=self.stride,
        ).permute(0, 1, 3, 2)

        if self.use_win_out:
            win_out = x_out.unfold(
                dimension=1,
                size=self.kernel_size,
                step=self.stride,
            ).permute(0, 1, 3, 2)

        if self.use_pos_weights:
            windows_w = windows_w + pos_w[None, None, :, :]
        if self.use_pos_weights and self.use_win_out:
            win_out = win_out + pos_out[None, None, :, :]

        z = F.gelu(windows_w)
        weights = self.attn_v(z)

        if mask is not None:
            weights = weights + (win_mask[:, :, :, None] * -1e7)

        weights = torch.softmax(weights, dim=2)

        if get_ngram_probs:
            self.ngram_probs = weights

        if not self.use_win_out:
            win_out = 0.0

        z = (weights + win_out) * z

        if mask is not None:
            z = z * (~win_mask[:, :, :, None])

        out = z.sum(dim=2)
        return out, mask_


class Conv1dCompression(nn.Module):
    def __init__(self, d_model, kernel_size=3, stride=1):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.mask_pooling = nn.MaxPool1d(kernel_size=kernel_size, stride=stride)
        self.conv = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=kernel_size,
            stride=stride,
        )

    def forward(self, x, mask=None):
        if mask is not None:
            x = x * (~mask[:, :, None])
            mask_ = self.mask_pooling((~mask).float())
            mask_ = mask_ == 0
        else:
            mask_ = None

        out = self.conv(x.transpose(1, 2)).transpose(1, 2)

        if mask is not None:
            out = out * (~mask_[:, :, None])

        return out, mask_


class AvgPool1dCompression(nn.Module):
    def __init__(self, kernel_size=3, stride=1):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.mask_pooling = nn.MaxPool1d(kernel_size=kernel_size, stride=stride)
        self.pool = nn.AvgPool1d(kernel_size=kernel_size, stride=stride)

    def forward(self, x, mask=None):
        if mask is not None:
            valid = (~mask).float()
            x = x * valid[:, :, None]

            mask_ = self.mask_pooling(valid)
            mask_ = mask_ == 0

            out = self.pool(x.transpose(1, 2)).transpose(1, 2)
            valid_frac = self.pool(valid).clamp(min=1e-7)
            out = (out / valid_frac[:, :, None]) * (~mask_[:, :, None])
        else:
            mask_ = None
            out = self.pool(x.transpose(1, 2)).transpose(1, 2)

        return out, mask_
