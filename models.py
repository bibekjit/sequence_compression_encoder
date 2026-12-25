from torch import nn
from encoder_decoder import EncoderLayer
from base_layers import (
    FactorizeEmbeddingLayer,
    MaskedAvgPool,
    CustCompression,
    Conv1dCompression,
    AvgPool1dCompression,
)


class PosEmbEncoder(nn.Module):
    def __init__(self, d_model, vocab_size, maxlen, n_heads, ff_units, n_layers, n_classes=1):
        super().__init__()
        self.n_layers = n_layers
        self.maxlen = maxlen
        self.d_model = d_model
        self.emb = FactorizeEmbeddingLayer(vocab_size, d_model, maxlen)
        self.encoder_layers = nn.ModuleList([EncoderLayer(d_model, n_heads, ff_units) for _ in range(n_layers)])
        self.pooling = MaskedAvgPool()
        self.out = nn.Linear(d_model, n_classes)

    def forward(self, i):
        x, mask = self.emb(i)
        for encoder in self.encoder_layers:
            x = encoder(x, mask=mask)
        x = self.pooling(x, mask=mask)
        x = self.out(x)
        return x


class NoPEEncoder(nn.Module):
    def __init__(self, d_model, vocab_size, maxlen, n_heads, ff_units, n_layers, n_classes=1):
        super().__init__()
        self.n_layers = n_layers
        self.maxlen = maxlen
        self.d_model = d_model
        self.emb = FactorizeEmbeddingLayer(vocab_size, d_model, maxlen, no_pe=True)
        self.encoder_layers = nn.ModuleList([EncoderLayer(d_model, n_heads, ff_units) for _ in range(n_layers)])
        self.pooling = MaskedAvgPool()
        self.out = nn.Linear(d_model, n_classes)

    def forward(self, i):
        x, mask = self.emb(i)
        for encoder in self.encoder_layers:
            x = encoder(x, mask=mask)
        x = self.pooling(x, mask=mask)
        x = self.out(x)
        return x


class ALiBiEncoder(nn.Module):
    def __init__(self, d_model, vocab_size, maxlen, n_heads, ff_units, n_layers, n_classes=1):
        super().__init__()
        self.n_layers = n_layers
        self.maxlen = maxlen
        self.d_model = d_model
        self.emb = FactorizeEmbeddingLayer(vocab_size, d_model, maxlen, no_pe=True)
        self.encoder_layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, ff_units, use_alibi=True) for _ in range(n_layers)]
        )
        self.pooling = MaskedAvgPool()
        self.out = nn.Linear(d_model, n_classes)

    def forward(self, i):
        x, mask = self.emb(i)
        for encoder in self.encoder_layers:
            x = encoder(x, mask=mask)
        x = self.pooling(x, mask=mask)
        x = self.out(x)
        return x


class CABLEEncoder(nn.Module):
    def __init__(self, d_model, vocab_size, maxlen, n_heads, ff_units, n_layers, n_classes=1):
        super().__init__()
        self.n_layers = n_layers
        self.maxlen = maxlen
        self.d_model = d_model
        self.emb = FactorizeEmbeddingLayer(vocab_size, d_model, maxlen, no_pe=True)
        self.encoder_layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, ff_units, use_cable=True) for _ in range(n_layers)]
        )
        self.pooling = MaskedAvgPool()
        self.out = nn.Linear(d_model, n_classes)

    def forward(self, i):
        x, mask = self.emb(i)
        for encoder in self.encoder_layers:
            x = encoder(x, mask=mask)
        x = self.pooling(x, mask=mask)
        x = self.out(x)
        return x


class RoPEEncoder(nn.Module):
    def __init__(self, d_model, vocab_size, maxlen, n_heads, ff_units, n_layers, n_classes=1):
        super().__init__()
        self.n_layers = n_layers
        self.maxlen = maxlen
        self.d_model = d_model
        self.emb = FactorizeEmbeddingLayer(vocab_size, d_model, maxlen, no_pe=True)
        self.encoder_layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, ff_units, use_rope=True) for _ in range(n_layers)]
        )
        self.pooling = MaskedAvgPool()
        self.out = nn.Linear(d_model, n_classes)

    def forward(self, i):
        x, mask = self.emb(i)
        for encoder in self.encoder_layers:
            x = encoder(x, mask=mask)
        x = self.pooling(x, mask=mask)
        x = self.out(x)
        return x


class CompressionEncoder(nn.Module):
    def __init__(
        self,
        d_model,
        vocab_size,
        maxlen,
        n_heads,
        ff_units,
        n_layers,
        n_classes=1,
        kernel_size=4,
        stride=2,
        get_ngram_probs=False,
        use_pos=True,
        use_win_out=True,
        pos_weights_zero_init=False,
    ):
        super().__init__()
        self.n_layers = n_layers
        self.get_ngram_probs = get_ngram_probs
        self.emb = FactorizeEmbeddingLayer(vocab_size, d_model, maxlen, no_pe=True)
        self.compression = CustCompression(
            d_model,
            kernel_size=kernel_size,
            stride=stride,
            pos_weights_zero_init=pos_weights_zero_init,
            use_pos_weights=use_pos,
            use_win_out=use_win_out,
        )
        self.encoder_layers = nn.ModuleList([EncoderLayer(d_model, n_heads, ff_units) for _ in range(n_layers)])
        self.pooling = MaskedAvgPool()
        self.out = nn.Linear(d_model, n_classes)

    def forward(self, i):
        emb, mask = self.emb(i)
        x, mask_ = self.compression(emb, mask=mask, get_ngram_probs=self.get_ngram_probs)
        for encoder in self.encoder_layers:
            x = encoder(x, mask=mask_)
        x = self.pooling(x, mask=mask_)
        x = self.out(x)
        return x


class Conv1DEncoder(nn.Module):
    def __init__(self, d_model, vocab_size, maxlen, n_heads, ff_units, n_layers, n_classes=1, kernel_size=4, stride=2):
        super().__init__()
        self.n_layers = n_layers
        self.emb = FactorizeEmbeddingLayer(vocab_size, d_model, maxlen, no_pe=True)
        self.compression = Conv1dCompression(d_model, kernel_size=kernel_size, stride=stride)
        self.encoder_layers = nn.ModuleList([EncoderLayer(d_model, n_heads, ff_units) for _ in range(n_layers)])
        self.pooling = MaskedAvgPool()
        self.out = nn.Linear(d_model, n_classes)

    def forward(self, i):
        emb, mask = self.emb(i)
        x, mask_ = self.compression(emb, mask=mask)
        for encoder in self.encoder_layers:
            x = encoder(x, mask=mask_)
        x = self.pooling(x, mask=mask_)
        x = self.out(x)
        return x


class Avg1DEncoder(nn.Module):
    def __init__(self, d_model, vocab_size, maxlen, n_heads, ff_units, n_layers, n_classes=1, kernel_size=4, stride=2):
        super().__init__()
        self.n_layers = n_layers
        self.emb = FactorizeEmbeddingLayer(vocab_size, d_model, maxlen, no_pe=True)
        self.compression = AvgPool1dCompression(kernel_size=kernel_size, stride=stride)
        self.encoder_layers = nn.ModuleList([EncoderLayer(d_model, n_heads, ff_units) for _ in range(n_layers)])
        self.pooling = MaskedAvgPool()
        self.out = nn.Linear(d_model, n_classes)

    def forward(self, i):
        emb, mask = self.emb(i)
        x, mask_ = self.compression(emb, mask=mask)
        for encoder in self.encoder_layers:
            x = encoder(x, mask=mask_)
        x = self.pooling(x, mask=mask_)
        x = self.out(x)
        return x
