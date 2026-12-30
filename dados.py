"""Leitura dos CSVs e criação das janelas. Aqui mora o cuidado com o tempo."""

import csv
import hashlib
import json
from datetime import date, timedelta
from itertools import islice

import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from configuracao import (
    DADOS, CACHE, RESULTADOS, COLUNAS_USO, PLANOS, SEGMENTOS, JANELA,
    HORIZONTE, PASSO, FIM_TREINO, INICIO_VALIDACAO, FIM_VALIDACAO, INICIO_TESTE, criar_pastas,
)


def resumo_da_janela(historico, cadastro, idades, contas, corte):
    """O modelo simples recebe retratos e médias dos mesmos 90 dias que a GRU vê."""
    janela = historico[contas, corte - JANELA + 1:corte + 1].float()
    ultimo = janela[:, -1]
    medias = [janela[:, -dias:, :9].mean(dim=1) for dias in (7, 30, 90)]
    tendencia = medias[0] - janela[:, -14:-7, :9].mean(dim=1)
    dias_ativos = (janela[:, -30:, 0] > 0).float().mean(dim=1, keepdim=True)
    tempo_cliente = torch.log1p(idades[contas].float() + corte).unsqueeze(1)
    return torch.cat([ultimo, *medias, tendencia, dias_ativos, cadastro[contas], tempo_cliente], dim=1)


def nomes_resumo():
    nomes = [f"ultimo_{coluna}" for coluna in COLUNAS_USO]
    for dias in (7, 30, 90):
        nomes += [f"media_{dias}d_{coluna}" for coluna in COLUNAS_USO[:9]]
    nomes += [f"tendencia_7d_{coluna}" for coluna in COLUNAS_USO[:9]]
    return nomes + ["fracao_dias_ativos_30d", *[f"plano_{p}" for p in PLANOS],
                    *[f"segmento_{s}" for s in SEGMENTOS], "licencas", "mensalidade", "tempo_cliente_dias"]


def preparar():
    criar_pastas()
    manifesto = json.loads((DADOS / "manifesto.json").read_text(encoding="utf-8"))
    assinatura = hashlib.sha256(json.dumps(manifesto, sort_keys=True).encode()).hexdigest()
    caminho_cache = CACHE / "tensores.pt"
    if caminho_cache.exists():
        cache = torch.load(caminho_cache, weights_only=True, map_location="cpu")
        if cache["assinatura"] == assinatura:
            # Confere também os CSVs: uma edição manual não pode deixar o cache desatualizado.
            if all(hashlib.file_digest((DADOS / nome).open("rb"), "sha256").hexdigest() == info["sha256"]
                   for nome, info in manifesto["arquivos"].items()):
                print("CSVs conferidos; reutilizando os tensores temporários.", flush=True)
                return cache
        del cache

    for nome, info in manifesto["arquivos"].items():
        with (DADOS / nome).open("rb") as arquivo:
            if hashlib.file_digest(arquivo, "sha256").hexdigest() != info["sha256"]:
                raise ValueError(f"{nome} mudou desde a geração. Confira a origem antes de treinar.")

    n, dias = manifesto["clientes"], manifesto["dias"]
    inicio = date.fromisoformat(manifesto["inicio"])
    with (DADOS / "clientes.csv").open(encoding="utf-8", newline="") as arquivo:
        clientes = list(csv.DictReader(arquivo))
    if len(clientes) != n or len({c["cliente_id"] for c in clientes}) != n:
        raise ValueError("O cadastro precisa ter exatamente uma linha por cliente.")
    indice = {c["cliente_id"]: i for i, c in enumerate(clientes)}
    idades = torch.tensor([(inicio - date.fromisoformat(c["data_cadastro"])).days for c in clientes])
    mensalidades = torch.tensor([float(c["mensalidade"]) for c in clientes])
    cadastro = torch.cat([
        F.one_hot(torch.tensor([PLANOS.index(c["plano"]) for c in clientes]), len(PLANOS)),
        F.one_hot(torch.tensor([SEGMENTOS.index(c["segmento"]) for c in clientes]), len(SEGMENTOS)),
        torch.log1p(torch.tensor([[float(c["licencas"]), float(c["mensalidade"])] for c in clientes])),
    ], dim=1).float()
    cancelamentos = torch.full((n,), dias + HORIZONTE + 1, dtype=torch.long)
    with (DADOS / "assinaturas.csv").open(encoding="utf-8", newline="") as arquivo:
        for linha in csv.DictReader(arquivo):
            if linha["evento"] == "encerramento_sem_renovacao":
                cancelamentos[indice[linha["cliente_id"]]] = (date.fromisoformat(linha["data"]) - inicio).days

    # 1. A FONTE É CSV. O .pt É SÓ UM CACHE LOCAL PARA NÃO RELER MILHÕES DE LINHAS.
    historico = torch.zeros((n, dias, len(COLUNAS_USO)), dtype=torch.float32)
    datas = {(inicio + timedelta(days=d)).isoformat(): d for d in range(dias)}
    contagem = 0
    with (DADOS / "uso_diario.csv").open(encoding="utf-8", newline="", buffering=4 * 1024 * 1024) as arquivo:
        leitor = csv.reader(arquivo)
        cabecalho = next(leitor)
        if cabecalho != ["cliente_id", "data", *COLUNAS_USO]:
            raise ValueError("O cabeçalho de uso_diario.csv é diferente do dicionário de dados.")
        while linhas := list(islice(leitor, 100_000)):
            contas = torch.tensor([indice[l[0]] for l in linhas])
            dias_lidos = torch.tensor([datas[l[1]] for l in linhas])
            valores = torch.tensor([[float(v) for v in l[2:]] for l in linhas])
            if not torch.isfinite(valores).all() or (valores < 0).any():
                raise ValueError("Foram encontrados números ausentes, negativos ou inválidos no uso.")
            historico[contas, dias_lidos] = torch.log1p(valores)
            contagem += len(linhas)
            if contagem % 2_000_000 == 0:
                print(f"Lidas {contagem:,} linhas do CSV.", flush=True)
    if contagem != manifesto["linhas_uso"]:
        raise ValueError("A quantidade de linhas do uso não corresponde ao manifesto.")

    # 2. O RÓTULO USA SÓ O FUTURO; AS ENTRADAS USAM SÓ O PASSADO
    exemplos, resumos, grupos = [], [], []
    datas_divisao = {"treino": [], "validacao": [], "teste": []}
    for corte in range(JANELA - 1, dias - HORIZONTE, PASSO):
        if corte + HORIZONTE <= FIM_TREINO:
            grupo = "treino"
        elif corte >= INICIO_VALIDACAO and corte + HORIZONTE <= FIM_VALIDACAO:
            grupo = "validacao"
        elif corte >= INICIO_TESTE:
            grupo = "teste"
        else:
            continue  # Esse intervalo separa os períodos e evita rótulos atravessando a fronteira.
        contas = torch.where(cancelamentos > corte)[0]
        rotulos = ((cancelamentos[contas] > corte) & (cancelamentos[contas] <= corte + HORIZONTE)).long()
        exemplos.append(torch.stack([contas, torch.full_like(contas, corte), rotulos], dim=1))
        # Fazemos em pedaços para não materializar milhões de sequências de uma vez.
        resumos.append(torch.cat([resumo_da_janela(historico, cadastro, idades, lote, corte)
                                  for lote in contas.split(4096)]))
        grupos += [grupo] * len(contas)
        datas_divisao[grupo].append((inicio + timedelta(days=corte)).isoformat())
    exemplos, resumos = torch.cat(exemplos), torch.cat(resumos)
    divisao = {g: torch.tensor([i for i, nome in enumerate(grupos) if nome == g])
               for g in datas_divisao}

    # 3. A NORMALIZAÇÃO APRENDE APENAS COM O TREINO
    treino = divisao["treino"]
    media_resumo = resumos[treino].mean(dim=0)
    desvio_resumo = resumos[treino].std(dim=0).clamp_min(0.05)
    fim_observado = int(exemplos[treino, 1].max())
    soma, quadrados = torch.zeros(len(COLUNAS_USO)), torch.zeros(len(COLUNAS_USO))
    total = 0
    for contas in torch.arange(n).split(4096):
        passado = historico[contas, :fim_observado + 1].float()
        valido = torch.arange(fim_observado + 1)[None, :] <= cancelamentos[contas, None]
        valores = passado[valido]
        soma += valores.sum(dim=0)
        quadrados += valores.square().sum(dim=0)
        total += len(valores)
    media_serie = soma / total
    desvio_serie = (quadrados / total - media_serie.square()).clamp_min(0.0025).sqrt()
    cache = {
        "assinatura": assinatura, "historico": historico, "cadastro": cadastro,
        "idades": idades, "mensalidades": mensalidades, "cancelamentos": cancelamentos,
        "exemplos": exemplos, "resumos": (resumos - media_resumo) / desvio_resumo,
        "divisao": divisao, "media_resumo": media_resumo, "desvio_resumo": desvio_resumo,
        "media_serie": media_serie, "desvio_serie": desvio_serie,
        "inicio": inicio.isoformat(), "dias": dias, "clientes": n, "nomes_resumo": nomes_resumo(),
    }
    torch.save(cache, caminho_cache)
    with (DADOS / "amostras.csv").open("w", encoding="utf-8", newline="") as arquivo:
        escritor = csv.writer(arquivo)
        escritor.writerow(["cliente_id", "data_referencia", "data_fim_rotulo", "divisao", "churn_30d", "dias_desde_ultimo_uso", "nunca_usou"])
        recencias = torch.expm1(historico[exemplos[:, 0], exemplos[:, 1], 9:11]).round().int().tolist()
        for (conta, corte, y), grupo, (recencia, nunca) in zip(exemplos.tolist(), grupos, recencias):
            escritor.writerow([f"C{conta + 1:06d}", (inicio + timedelta(days=corte)).isoformat(),
                               (inicio + timedelta(days=corte + HORIZONTE)).isoformat(), grupo, y, recencia, nunca])
    estatisticas = {g: {"amostras": len(ids), "churn": float(exemplos[ids, 2].float().mean()),
                        "datas_referencia": datas_divisao[g]} for g, ids in divisao.items()}
    (RESULTADOS / "divisao_temporal.json").write_text(json.dumps(estatisticas, indent=2), encoding="utf-8")
    print(json.dumps(estatisticas, indent=2), flush=True)
    return cache


class JanelasChurn(Dataset):
    def __init__(self, base, indices):
        self.historico = base["historico"]
        self.exemplos = base["exemplos"][indices]
        self.resumos = base["resumos"][indices]
        self.media = base["media_serie"]
        self.desvio = base["desvio_serie"]
        self.dias = torch.arange(JANELA, device=self.historico.device)

    def __len__(self):
        return len(self.exemplos)

    def __getitems__(self, indices):
        # O DataLoader chama esta versão por lote. O próprio PyTorch busca as janelas.
        indices = torch.as_tensor(indices, device=self.exemplos.device)
        contas, cortes, y = self.exemplos[indices].unbind(dim=1)
        dias = cortes[:, None] - JANELA + 1 + self.dias
        sequencias = self.historico[contas[:, None], dias].float()
        return (sequencias - self.media) / self.desvio, self.resumos[indices], y.float()

    def __getitem__(self, indice):
        return tuple(v[0] for v in self.__getitems__([indice]))


def manter_lote(lote):
    return lote
