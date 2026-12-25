from base_layers import FeedForward, MultiHeadAttention, CABLE
from torch import nn
from types import SimpleNamespace


class EncoderLayer(nn.Module):

    def __init__(self,d_model,n_heads,ff_units,use_rope=False,
                 use_alibi=False,use_cable=False,local_kernel=None):

        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.ff_units = ff_units
        self.use_rope = use_rope
        self.use_cable = use_cable
        self.local_kernel = local_kernel

        if use_cable:
            config = SimpleNamespace(n_embd=d_model, n_head=n_heads)
            self.attn_layer = CABLE(config)
        else:
            self.attn_layer = MultiHeadAttention(d_model,n_heads,use_rope=use_rope,use_alibi=use_alibi)

        self.ff_layer = FeedForward(d_model,ff_units)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self,inputs,mask=None):
        x = inputs
        if not self.use_cable:
            attn = self.attn_layer([x,x,x],mask=mask,kernel=self.local_kernel)
        else:
            if mask is not None:
                mask = ~mask * 1
            attn = self.attn_layer(x, attention_mask=mask)

        x = self.norm1(attn + x)
        ff = self.ff_layer(x)
        x = self.norm2(ff + x)
        return x


