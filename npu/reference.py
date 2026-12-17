"""Reference PyTorch prefix-LM forward (small512, d=512/L=6/H=8)."""
import torch
import torch.nn.functional as F


def encode_prefix_xattn(net, tc, x, P, kv):
    B, L, d = x.shape
    layers = net.blocks.layers
    nh = layers[0].self_attn.num_heads
    hd = d // nh
    bf16 = x.dtype in (torch.bfloat16, torch.float16)
    for i, layer in enumerate(layers):
        n = layer.norm1(x)
        qkv = F.linear(n, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
        q, k, v = qkv.chunk(3, -1)
        q = q.view(B, L, nh, hd).transpose(1, 2)
        k = k.view(B, L, nh, hd).transpose(1, 2)
        v = v.view(B, L, nh, hd).transpose(1, 2)
        if P <= 0:
            y = F.scaled_dot_product_attention(q, k, v)
        elif P >= L:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            y_pre = F.scaled_dot_product_attention(q[:, :, :P], k[:, :, :P],
                                                   v[:, :, :P], is_causal=True)
            y_q = F.scaled_dot_product_attention(q[:, :, P:], k, v)
            y = torch.cat([y_pre, y_q], dim=2)
        x = x + layer.self_attn.out_proj(y.transpose(1, 2).reshape(B, L, d))
        x = tc.xa[i](x, kv)
        h = layer.linear2(layer.activation(layer.linear1(layer.norm2(x))))
        x = x + h
    return x
