# 03 — Arquitetura e eficiência estrutural (sem piorar inferência)

> Regra do usuário: pode mudar arquitetura para melhorar, **mas não pode piorar inferência**. NCM deve permanecer parallel prefix-LM (nunca AR), bf16, com ckpt/inferência compatíveis. **Nenhuma mudança de arquitetura foi aplicada** nesta rodada; só pesquisa/avaliação.

## Onde estão os FLOPs (base fast3 = 48,891 TFLOP/sample fwd+bwd)

| Componente | TFLOP/sample | Share |
|---|---:|---:|
| FFN GEMMs (4d + GELU) | 20,87 | **42,7%** |
| Self-attn QKᵀ + AV core | 12,34 | **25,2%** |
| Self-attn QKV + O GEMMs | 10,44 | 21,3% |
| Cross-attn Q/O GEMMs (`tc_nl=27`) | 5,22 | **10,7%** |
| Cross-attn core (16 keys) | 0,054 | 0,11% |
| Cross-attn K/V projections | 0,012 | 0,02% |
| Head | 0,013 | 0,03% |

- Scale64 = **94,0% dos pares de self-attention** (23,31M de 24,80M), ~23,6% dos FLOPs totais. Prefixo = 3,7%; s32 = 5,9%.
- `TextCond` é ~**256M de 1,03B params (25%)**, mas o core cross-attn é só 0,11% dos FLOPs; o custo é projeção Q/O + atenção memory-bound 6826×16 (~25–38 ms/step A100, ~50–60 ms/step RTX).

## Otimizações estruturais exatas / baixo risco

1. **Empilhar as 27 projeções K/V de texto** num GEMM só (em vez de 27 GEMMs minúsculos por forward), split outputs. Exato; economiza 26 launches fwd/bwd; **~1–4 ms/step** apenas.
2. **Fold `TextCond.proj` nas projeções K/V por camada** (inferência): `W_eff = Wkv @ Wproj`, `b_eff = Wkv @ (bproj+pos) + bkv`; sem nonlinearidade entre proj e Wkv. Exato em reais; arredondamento bf16 levemente diferente; reduz trabalho KV ~3×; impacto treino ~0,02%, benefício é inferência.
3. **Pré-computar `UP_IDX`** para substituir `repeat_interleave` duplo; usar slice direto de `net.pos.weight[1:LSUM+1]` e evitar gathers redundantes de `lev`. Exato; **~1–3 ms/step** + pequeno ganho inferência; empacotar num patch só com paridade.
4. **Fold LN affine nas linears seguintes** (norm1→QKV, xa.norm→Wq, norm2→linear1, ln final→head inferência). Exato algebricamente; muda parametrização/weight decay e arredondamento; compilado já funde LN (~17,5 ms/step A100 ≈1,5%); baixa prioridade; fold final ln→head é seguro para inferência.
5. Já esgotado no `fastpath.py`: prefixo 1×, K/V 1×, layout descendente, split/cat autograd. **Não há forma exata restante** de evitar a atenção densa s64 4096×5462 sem mudar a função; split prefixo/KV próprio, compartilhar escalas, máscara block-sparse
 etc. são não-exatos.

## Candidatos de arquitetura (requerem retreino)

### A. GQA-8 no self-attention — melhor candidato treino + inferência
Trocar 16 K/V heads por 8 (ou 4), manter 16 query heads, `hd=96`. O core QK/AV continua com 16 queries; só reduz projeções K/V e params.

| Variante | K/V heads | Saving treino | Params salvos | Tempo esperado | KV cache inferência |
|---|---:|---:|---:|---:|---:|
| **GQA-8** | 8 | **−5,3%** (−2,61 TF) | −64M (1,03B→966M) | ~−4 a −5% | **2× menor** |
| GQA-4 | 4 | −8,0% (−3,91 TF) | −96M (→934M) | ~−6 a −8% | 4× menor |

- Também reduz ativação QKV (~1,1 GB a bs2 no GQA-8) e memória de optimizer; beneficia headroom 48GB.
- Inferência: K/V projection mais rápida e KV cache menor; atenção core igual → **inferência estritamente melhor**; qualidade é o gate.
- Requer retreino; `in_proj_weight` muda de shape e schema de state dict; implementar repetição K/V na inferência; versionar checkpoint. GQA-8 (2 query heads/KV) é o mais seguro; GQA-4 mais agressivo.

### B. Cross-attention (superprovisionada em FLOPs/params; qualidade crítica)
- **Low-rank Q/O** rank `r=512` ou `384`: economiza **3,6% / 5,3%** total FLOPs treino; −42M/−64M params; inferência Q/O mais rápida; não elimina leitura/escrita memory-bound do tensor Q; SVD-init + fine-tune; risco moderado.
- **`tc_nl` 27→14** (XAttn a cada 2 camadas): −5,2% FLOPs, −123M params; mais simples; pode enfraquecer condicionamento textual; exige A/B pequeno.
- **FiLM/AdaLN/gated global** substituindo softmax cross-attn: elimina 5,22 TF Q/O + kernel memory-bound 25–65 ms; TextCond cai de 256M para dezenas de milhões; **~8–12% step saving** e inferência mais rápida/menor; porém risco de qualidade em composição/attribute binding; **não usar sem retreino comparativo**.

### C. Rejeitados / não seguros
- KV cache causal cross-scale para inferência (~1,42× geração) quebra modelagem bidirecional within-scale e `code_match=1.0`; exige outro objetivo/retreino.
- Block-local/sparse/hierárquica, merge de escalas, dropar pares prefixo/query: não-exatos; alvo s64 (94% atenção); risco de coerência global.
- Compartilhar projeções text K/V entre camadas, podar camadas, tying TX: economiza params/memória, não FLOPs/step relevante; risco.
- FP8/sparse/quantized training: risco numérico/qualidade separado; fora do escopo.

## Experimentos recomendados (baratos, ordenados)
1. **CPU parity (0 GPU h)**: patch com `UP_IDX` + pos slice + stacked text K/V; loss/grad parity <1e-4 fp32; inferência folded-KV logit parity.
2. **Um A/B curto GPU** para o bundle exato (itens 1–3): full trainer loss/grad parity + 20–30 steps timing; esperado 2–6 ms/step (<0,4%) + encoding mais rápido; manter só se parity limpa.
3. **GQA-8**: probe 533M ou 1B curto (2–5k steps) vs baseline; CE por escala + evals text-conditioned/CLIP; se neutro/melhor, promover; depois GQA-4.
4. **Cross-attn ablation** low-rank r=512 ou tc_nl 27→14 em escala menor, gated em text-following; FiLM só se mostrar overprovisioning.

## Conclusão
**GQA-8 é a única mudança de arquitetura que plausivelmente melhora treino E inferência (KV cache 2× menor, projeções mais rápidas) com risco de qualidade baixo-moderado.** Otimizações exatas restantes valem só poucos ms/step. Grande ganho de cross-attn é real no papel, mas exige retreino/ablation e não deve ser aplicado à produção atual.
