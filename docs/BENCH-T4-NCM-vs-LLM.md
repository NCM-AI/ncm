# Benchmark na Tesla T4 — NCM de chat vs LLM 4B

Ambiente: Google Colab, **Tesla T4 15,6 GB**, Python 3.13.18, `torch 2.14.1+cu130`.
Método: mesmo conjunto de 7 prompts, geração greedy (temp 0 / 0.3), medição de
wall-clock após warmup. Data: 14/11/2026.

## Tabela final

| Modelo | Params | Qualidade | Tempo/resposta | tok/s **útil** (sustentado) | 1a palavra | Streaming | VRAM |
|---|---|---|---|---|---|---|---|
| **NCM "neko"** (padrão, fp32) | 725M | brinquedo | 3,61 s (janela 128) | ~15–35 | — (tudo no fim) | ❌ | 4,1 GB |
| **NCM "neko"** (fp16, otimizado) | 725M | brinquedo | **0,65 s** (janela 128) | ~15–18 | ~650 ms | ❌ | 5,5 GB |
| **NCM danielharkin** (fp32) | 149M | quebrado | 0,49 s (janela 48) | ~15 | ~490 ms | ❌ | 5,5 GB |
| **Qwen3-4B** 4-bit (transformers+bnb) | 4B | **excelente** | 5,3 s / 34 tok | **~9** | 427 ms | ✅ | 7,2 GB |
| **Qwen3-4B Q4_K_M** (llama.cpp) | 4B | **excelente** | 0,75 s / 28 tok | **~35** | **206 ms** | ✅ | ~4 GB |

> "tok/s de janela" do NCM é enganoso: ele **sempre** produz o bloco fixo
> (128 códigos no neko) mesmo que a resposta tenha só 8 palavras. A coluna
> "útil" estima o ritmo do texto que realmente aparece.

## Amostras reais

**NCM neko (725M)** — conversa fiada ok, fatos/matemática falham:
- "hi! how are you?" → *"i'm doing well, thank you? how are you?"*
- "who are you?" → *"i am neko, your friendly catboy living in my computer."*
- "capital of france?" → *"france is paris. it is paris."*
- "what is 2+2?" → *"meow." / "5."*
- "tell me a joke" → *"why did you make a joke?"*

**NCM danielharkin (149M)** — praticamente aleatório:
- "favorite food?" → *"Food food is a meat chicken with 193,000 visitors per day."*
- "capital of france?" → *"The capital of france is Last"*

**Qwen3-4B (llama.cpp)** — correto e coerente:
- "capital of france?" → *"The capital of France is Paris."*
- "2+2?" → *"2 + 2 equals 4."*
- "tell me a joke" → *"...Why did the coffee file a police report? Because it got mugged!"*

## Conclusões

1. **Não existe NCM de chat sério.** Só 2 da comunidade: um brinquedo de persona
   (725M) e um fine-tune quebrado (149M). Nenhum é assistente.
2. **Na T4 o NCM não é mais rápido** de forma útil: o 725M gasta 0,65 s para um
   blob de 128 códigos, mas entrega ~8–10 palavras. O ritmo útil é **~15 tok/s**,
   **abaixo** dos **~35 tok/s** do Qwen3-4B.
3. **O "21–31×" não aparece.** Era contra modelos de *difusão*, numa H100, com
   sequências longas — não contra um LLM normal numa T4.
4. **O LLM normal ganha em tudo** para chat: qualidade, streaming (1a palavra em
   ~200 ms), ritmo e maturidade. O NCM **não faz streaming** — só mostra a
   resposta inteira no fim.
5. O runtime do LLM importa muito: `transformers+bitsandbytes` deu 9 tok/s;
   `llama.cpp Q4` deu 35 tok/s (mesmo modelo). Sempre comparar no mesmo runtime.

## Investigação: por que só ~15 tok/s num modelo de 725M?

Duas causas **medidas**, não especulação.

### 1. O código liberado é ~13× mais lento que o do paper

GitHub issue #9 do `HazyResearch/ncm` (bench XSum, H100):

| Variante | XSum (s) |
|---|---|
| Código liberado (fp32, sem cache) | 44,71 |
| + KV cache (PR #5) | 10,04 |
| + KV cache + CUDA graphs | 8,85 |
| + KV cache + bf16 + CUDA graphs | **3,45** (≈ o do paper) |

Os autores confirmaram: o paper usou um **código interno** com *KV cache + bf16
autocast + CUDA graphs*, que **não foi liberado**. Também disseram que trocam as
interpolações do VQ-VAE por matmuls e removem o `sort` de top-k/top-p.

### 2. Mesmo otimizado, batch = 1 deixa a T4 ociosa

Medido aqui (725M, fp16, KV cache ligado), mesmo prompt, variando o batch:

| batch | ms por sequência | tok/s por sequência |
|---|---|---|
| 1 | 670 | 191 |
| 2 | 383 | 334 |
| 4 | 195 | 657 |
| 8 | 147 | 870 |
| 16 | **127** | **1009** |

A mesma resposta custa **670 ms para 1 usuário** e **127 ms/seq para 16** → **5,3×**.
O NCM faz **12 forwards pequenos e sequenciais**; com 1 usuário a GPU fica quase
toda parada. É por isso que o paper mede em **batch 16 numa H100** — ele ganha em
**vazão**, não em latência de um usuário só.

## #2 implementado: KV cache (com correção de bug)

- O `assert` do código bloqueia `query_level0 + use_kv_cache` — e os **dois** chats
  têm `query_level0=True`.
- **Bug real encontrado:** o caminho cacheado **ignorava a máscara de padding do
  prefixo** (`_pbias`), gerando saída errada (só 75% dos códigos batiam).
- Corrigido (prefixo + nível recebem `_pbias`): a saída agora é **idêntica**
  (`frac = 1.0`).
- Ganho medido: **1,4× em batch 1**, até **2,3× em batch 8–16**.
- Converter os pesos para fp16 de verdade (sem `autocast` recastando) deu saída
  99,8% igual, mas **não** acelerou — o gargalo não era conversão de pesos.

**Conclusão da investigação:** o número baixo **não é a arquitetura**; é
`código não otimizado` + `batch 1 subutilizando a GPU`. O NCM é rápido em vazão
(muitas sequências), não em latência de um único chat.

## Limite real da placa (medido) e CUDA graphs

Matmul puro na T4, no formato do modelo (1280×3840):

| M (= batch × tokens) | fp16 | fp32 |
|---|---|---|
| 256 (1 usuário) | **14,2 TFLOPS** | 2,7 |
| 1024 | 18,7 | 3,8 |
| 4096 (batch alto) | **26,1** | 4,2 |

- Pico teórico fp16 da T4 = 65 TFLOPS → na prática **14–26**; *shape pequeno derruba a
  eficiência dos tensor cores*.
- fp16 é **5–6× mais rápido** que fp32 no mesmo matmul.

**CUDA graphs: não ajudou.** Forward de 1 nível (T=256): eager **43,3 ms** → com grafo
**41,6 ms** (~4%). Ou seja, **overhead de lançamento NÃO é o gargalo** — diferente do que
eu supus.

**Onde o tempo vai** (geração end-to-end, 725M):
- geração (12 níveis): **616 ms = 98%**
- decode do VQ-VAE: **9,5 ms = 2%** (irrelevante)
- eficiência da geração: **5,1 TFLOPS** (vs 14 alcançáveis no shape) → ~2,7× de folga,
  que exige fp16 real + atenção fundida + remover o `sort` do top-p + KV cache.

**Conclusão:** em batch 1, a T4 é simplesmente fraca (14 TFLOPS ≈ 22% do pico teórico).
A folga real de otimização é **~2,7×**, não 10×. O ganho grande vem de **batch** (5,3×).

## Ressalvas

- NCM tem uma vantagem *estrutural* real em **sequências longas paralelas**
  (tradução/resumo em bloco), não em chat curto.
- "50+ t/s para 4B na T4" é otimista: no llama.cpp Q4 medimos ~35 t/s
  (Q4_K_S/contexto curto pode chegar perto de 50).
- Benchmarks são de um único par (modelo, placa); não são números oficiais.
