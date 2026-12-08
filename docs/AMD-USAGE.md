# AMD MI300X — Guia de uso (treino NCM / xattn alinhado)

> Pod **efêmero** (notebooks.amd.com, ~1 h de vida). Nada é durável no pod:
> checkpoints vão para o HF, código vem do GitHub/local. Sem segredos neste arquivo
> (use variáveis de ambiente / placeholders).

Placeholders usados abaixo:

| Nome | O que é |
|---|---|
| `<AMD_COOKIES>` | arquivo Netscape de cookies, ex. `C:\Users\<user>\Downloads\notebooks.amd.com_cookies.txt` |
| `<HF_TOKEN>` | token HF operacional (dataset/repo de checkpoints) |
| `<GH_TOKEN>` | token GitHub com escopo `repo` (repo privado `NCM-AI/ncm-ops`) |
| `<BASE>` / `<TOK>` / `<KERNEL>` | saída do `amd_launch.py` (URL do pod, token Jupyter, id do kernel) |
| `<LOCAL_NCM>` | clone local do repo `ncm` (ex. `C:\Users\<user>\Downloads\openclaude\ncm`) |

---

## 0. Pré-requisitos (Windows local)

```powershell
pip install requests websocket-client huggingface_hub numpy
```

Clone/atualize o repo local e garanta `cloud/jupyter_exec.py` (driver WS do Jupyter).

## 1. Cookies da AMD (`amd_session` com ponto inicial)

O portal autentica por **um único cookie**: `amd_session` em `.notebooks.amd.com`.
Exporte do browser em formato Netscape para `<AMD_COOKIES>`. Formato exato (o
domínio começa com ponto e o **valor** também começa com ponto — não remova):

```
# Netscape HTTP Cookie File
.notebooks.amd.com	TRUE	/	TRUE	1893456000	amd_session	.eJyrViotTi2Kz0x...
```

- `TRUE` na 2ª coluna = cookie de domínio (`.notebooks.amd.com`) — necessário.
- Expiração `1893456000` (2030) é aceita; sessões curtas expiram antes.
- `amd_session` expirado ⇒ `/get_url` ainda responde 200, mas `POST /launch` devolve
  **401 authentication required**. Nesse caso reexporte o cookie (login em
  `https://notebooks.amd.com/ai-academy`).
- Alternativa: `cloud/accounts.py --glob "<pasta>\*cookies*.txt"` lista validade e
  testa `/get_url` de cada arquivo.

Copie para o caminho padrão usado pelos scripts:

```powershell
copy "<AMD_COOKIES>" "<LOCAL_NCM>\cloud\_amd_cookies.txt"
```

## 2. Subir um pod (launch)

```powershell
cd <LOCAL_NCM>
python cloud\amd_launch.py --cookies cloud\_amd_cookies.txt --json --timeout 900
```

Saída (exemplo, valores são placeholders):

```json
{"get_url_status": 200, "launch": {"status": 200, "...": "Pod is launching"},
 "BASE": "https://notebooks.amd.com/jupyter-user-XXXXXXXX-XXXXXXXX",
 "TOKEN": "<TOK>"}
```

- O pod leva ~1–3 min para ficar `ready`. **A sessão morre sozinha em ~1 h** depois do
  launch (o kernel, `/marimo` e `/workspace` desaparecem): salve checkpoints no HF e
  considere a sessão descartável.
- `--get-only` reaproveita um pod já existente (não cria outro).
- Se o pod anterior morreu, `get_url` devolve `pod_name: null` e o script faz
  `POST /launch` (`workshop_type=chatbot_vllm`, `entry_point=ai_academy`).

## 3. Descobrir BASE/TOKEN/KERNEL e gravar `cloud/amd_state.json`

```powershell
# 1) espera /api/status == 200, lista/cria kernel python3
python - <<'PY'
import json, time, requests
BASE, TOK = "<BASE>", "<TOK>"
for _ in range(80):
    try:
        if requests.get(BASE + "/api/status", params={"token": TOK}, timeout=20).status_code == 200:
            break
    except Exception:
        pass
    time.sleep(10)
ks = requests.get(BASE + "/api/kernels", params={"token": TOK}, timeout=30).json()
kid = ks[0]["id"] if ks else requests.post(
    BASE + "/api/kernels", params={"token": TOK}, json={"name": "python3"}, timeout=60).json()["id"]
json.dump({"BASE": BASE, "TOKEN": TOK, "KERNEL": kid}, open("cloud/amd_state.json", "w"))
print(kid)
PY
```

`cloud/_pexec.py <snippet.py>` roda um arquivo Python no kernel (BASE/TOKEN/KERNEL
lidos de `cloud/amd_state.json`). `cloud/newk.py` recria o kernel se ele morrer.

## 4. Upload do código para o pod

Atalho (faz tudo: launch se preciso, kernel, upload, cache, treino):

```powershell
python cloud\_bootstrap_amd.py --bs 32 --compile default
```

Manual:

```powershell
python cloud\_push.py exp/exp22_train_xattn_aligned_fast.py exp/exp6_text_xattn.py ^
  exp/exp23_eval_xattn.py _opt/infer_opt.py _opt/par_train_fast.py ^
  _opt/scale_par.py _opt/opt_utils.py
```

`cloud/_push.py` manda os arquivos em base64 pelo kernel e recria a árvore em
`/workspace/ncm`. Depois o treino roda com `subprocess.Popen(['bash','-lc', ...])`
(setsid nohup) — o kernel pode ser fechado sem matar o treino.

## 5. Dados + checkpoint (HF) e `/marimo`

O pod novo **não tem** `/marimo` nem cache do HF. O trainer baixa sozinho os 246
shards de `jyrrj/ncm-codes-land-text/aligned` (125.198 imagens) e o checkpoint
`ckpt/hirespar_512_xattn_aligned_40k.pt` de `jyrrj/ncm-codes-land-pure`, mas
`/marimo` precisa existir:

```bash
mkdir -p /marimo
export HF_TOKEN=<HF_TOKEN>
cd /workspace/ncm
```

Opcional (recomendado): cache local dos shards para restart rápido
(`cache/codes.npy` uint8 125198×5461 + `cache/toks.npy` fp16 125198×16×512):

```bash
HF_TOKEN=<HF_TOKEN> python -u cloud/_mk_cache.py    # ~4–5 min, ~5 GB
```

## 6. Rodar o treino otimizado

> Config medida neste pod: **bs32 + `torch.compile(default)` + AdamW fused + env ROCm**
> = **16.8–17.0 samples/s** (baseline bs8 eager = 12.3 samples/s; **1.38×**).
> `reduce-overhead` (cudagraphs) mediu 17.0 vs 16.85 — mesmo dentro do erro; use
> `default` para não gastar os ~11 GB de folga de VRAM com pools de cudagraph.
> Ver `docs/AMD-BENCH.md` (tabela completa + por que 5× não fecha: power cap 750 W).

```bash
cd /workspace/ncm
HF_TOKEN=<HF_TOKEN> setsid nohup python -u exp/exp22_train_xattn_aligned_fast.py \
  --steps 40000 --bs 32 --lr 5e-5 \
  --compile default --fused --matmul-high \
  --resume-hf ckpt/hirespar_512_xattn_aligned_40k.pt \
  --out hirespar_512_xattn_aligned_40k.pt > xattn_amd40_fast.log 2>&1 &
```

Env ROCm já vem setado pelo próprio script (`setdefault`, antes do `import torch`):

```
PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
MIOPEN_FIND_MODE=FAST
TORCH_BLAS_PREFER_HIPBLASLT=1
HIP_FORCE_DEV_KERNARG=1
```

Checagem:

```bash
tail -f /workspace/ncm/xattn_amd40_fast.log     # linhas "step N ce X.XXXX <step/s> samp/s"
rocm-smi --showuse                              # GPU% / potência
```

## 7. Benchmark (medição honesta no pod)

```bash
HF_TOKEN=<HF_TOKEN> python -u exp/bench_xattn_fast.py \
  --configs base,bs16,bs32,bs32+fused,bs32+fused+comp,bs32+fused+cudag --iters 5
# perfil de kernels (1 step) para achar gargalo:
HF_TOKEN=<HF_TOKEN> python -u exp/bench_xattn_fast.py --profile
```

`--configs` aceita sufixos `+fused`, `+comp` (torch.compile default),
`+cudag` (reduce-overhead/cudagraphs). Métricas: `step_s` (mediana),
`samples_s`, `ce` (batch fixo, seed 1234 — paridade com o baseline).

## 8. Retomar do HF / checkpoint

- Último checkpoint sempre em `jyrrj/ncm-codes-land-pure:ckpt/<out>.pt`
  (upload a cada `--save-every`, default 1000 passos).
- `--resume-hf ckpt/<arquivo>.pt` baixa e retoma (`step` do dict).
- `--resume-local <arquivo>` para checkpoint já no pod (`/marimo/...`).
- `--warm ckpt/hirespar_512_landpure.pt` é o base (só TX; sem textcond).

## 9. Puxar logs/resultados e encerrar

```powershell
python cloud\_pexec.py <snippet_com_tail.py>     # tail do log pelo kernel
```

Quando terminar: o pod morre sozinho (~1 h) — **não deixe nada só no pod**.
O `rocm-smi` durante o treino ótimo mostra ~100% de uso e **~750 W (power cap)**;
se aparecer `45% / 430 W`, o batch está pequeno demais (latência, não throughput).

**Armadilha de VRAM**: o próprio kernel do Jupyter segura ~20 GB depois de rodar
benchmarks. Com bs32 + compile o pod fica no limite (194 GB) e o treino morre com
`OutOfMemoryError` no `torch.compile`. Antes de lançar, **recrie o kernel** (ou rode
`torch.cuda.empty_cache()` nele) — `cloud/_freshk.py` apaga os kernels e cria um novo.

**FP8 não vale a pena aqui** (medido): `torch._scaled_mm` só funciona com
`float8_e4m3fnuz`, acelera 1.5–1.8× só os GEMMs (~20% do step) e o caminho de treino
pronto (torchao tensorwise) ficou **0.54×** (mais lento). Atenção FP8 não existe para
gfx942. Detalhes em `docs/AMD-BENCH.md` (anexo FP8).


---

## Números medidos neste pod (MI300X 205 GB, gfx942, torch 2.11 ROCm 7.2)

Ver `docs/AMD-BENCH.md` para a tabela completa (baseline vs cada mudança vs
combinado) e `docs/AMD-USAGE.md` §6 para o comando vencedor.
