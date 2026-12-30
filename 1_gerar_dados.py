"""Um ano de um SaaS fictício: contas, uso diário e encerramentos de assinatura."""

import argparse
import csv
import hashlib
import json
from datetime import date, timedelta

import torch

from configuracao import CLIENTES, DIAS, DADOS, PLANOS, SEGMENTOS, COLUNAS_USO, criar_pastas


def gerar(clientes=CLIENTES, dias=DIAS, semente=42):
    criar_pastas()
    manifesto = DADOS / "manifesto.json"
    if manifesto.exists():
        anterior = json.loads(manifesto.read_text(encoding="utf-8"))
        mesmos_parametros = (anterior["clientes"], anterior["dias"], anterior["semente"]) == (clientes, dias, semente)
        if mesmos_parametros and all((DADOS / nome).exists() for nome in anterior["arquivos"]):
            print("Os CSVs desse experimento já existem. Vou reutilizá-los.", flush=True)
            return
        raise SystemExit("Já existe outra base em dados/. Use uma cópia do projeto para outro tamanho ou semente.")

    torch.manual_seed(semente)
    torch.set_num_threads(8)
    inicio = date(2025, 1, 1)
    datas = [(inicio + timedelta(days=d)).isoformat() for d in range(dias)]

    # 1. CADA EMPRESA TEM SEU TAMANHO E SEU JEITO DE USAR O PRODUTO
    plano = torch.randint(0, 3, (clientes,))
    segmento = torch.randint(0, 4, (clientes,))
    licencas = torch.randint(3, 81, (clientes,)).float()
    mensalidade = licencas * torch.tensor([19., 39., 69.])[plano]
    idade_inicial = torch.randint(1, 721, (clientes,))
    uso_semanal = torch.rand(clientes) < 0.22

    # Essas variáveis são o "bastidor" da simulação. Elas NÃO vão para os CSVs.
    # O modelo terá que aprender pelos sinais observáveis, como aconteceria num SaaS.
    afinidade = torch.rand(clientes)
    engajamento = 0.35 + 0.6 * torch.rand(clientes)
    insatisfacao = torch.zeros(clientes)
    tickets_pendentes = torch.zeros(clientes)
    ultimo_uso = -idade_inicial.clone()
    nunca_usou = torch.ones(clientes, dtype=torch.bool)
    dia_cancelamento = torch.full((clientes,), -1, dtype=torch.long)
    em_assinatura = torch.ones(clientes, dtype=torch.bool)
    vencimento = torch.randint(0, 30, (clientes,))

    # Contagens inteiras ocupam menos RAM. A conversão para float fica no preparo.
    historico = torch.zeros((clientes, dias, len(COLUNAS_USO)), dtype=torch.int32)
    for dia in range(dias):
        choque = (torch.rand(clientes) < 0.009).float()
        recuperacao = (torch.rand(clientes) < 0.035).float()
        insatisfacao = (0.97 * insatisfacao + 0.35 * choque - 0.12 * recuperacao).clamp(0, 1)
        engajamento = (engajamento + 0.012 * (afinidade - engajamento)
                       - 0.035 * insatisfacao + 0.025 * torch.randn(clientes)).clamp(0.02, 1)

        # Nem toda empresa precisa entrar todos os dias. Existem fins de semana e uso semanal.
        fim_de_semana = (inicio + timedelta(days=dia)).weekday() >= 5
        ritmo = torch.where(uso_semanal, 0.28, 0.90)
        prob_uso = ritmo * (0.25 + 0.75 * engajamento) * (0.45 if fim_de_semana else 1.)
        entrou = (torch.rand(clientes) < prob_uso) & em_assinatura
        usuarios = (1 + torch.poisson(licencas * engajamento * 0.3)).minimum(licencas) * entrou
        sessoes = usuarios + torch.poisson(usuarios * 0.7)
        acoes = torch.poisson(sessoes * (0.4 + 2.4 * engajamento))
        minutos = torch.poisson(sessoes * (2 + 5 * engajamento))
        recursos = torch.poisson(engajamento * 5).clamp(max=12) * entrou
        integracoes = torch.floor((plano + 1) * engajamento * 2) * em_assinatura
        abertos = torch.poisson((0.015 + 0.09 * insatisfacao) * em_assinatura)
        resolvidos = torch.binomial(tickets_pendentes + abertos, torch.full((clientes,), 0.25))
        tickets_pendentes = (tickets_pendentes + abertos - resolvidos).clamp_min(0)
        renovacao_hoje = ((dia % 30) == vencimento) & em_assinatura
        falhou = (torch.rand(clientes) < (0.025 + 0.10 * insatisfacao)) & renovacao_hoje

        ultimo_uso = torch.where(entrou, dia, ultimo_uso)
        nunca_usou &= ~entrou
        dias_sem_uso = dia - ultimo_uso
        historico[:, dia] = torch.stack([
            usuarios, sessoes, acoes, minutos, recursos, integracoes, abertos,
            resolvidos, falhou, dias_sem_uso, nunca_usou,
        ], dim=1).to(torch.int32)

        # 2. O CHURN ACONTECE NO FUTURO, NÃO É UMA COLUNA COPIADA DO USO ATUAL
        # Há relação com engajamento, cobrança e suporte, mas também existe incerteza.
        # Ajustamos a recência ao ritmo semanal para não tratar toda ausência como abandono.
        recencia_ajustada = dias_sem_uso.float() / torch.where(uso_semanal, 7., 2.)
        logit = (-4.1 + 2.8 * (0.5 - engajamento) + 1.7 * insatisfacao
                 + 0.12 * recencia_ajustada.clamp(max=15)
                 + 0.22 * tickets_pendentes.clamp(max=5) + 1.1 * falhou.float()
                 + 0.35 * (afinidade < 0.25).float())
        cancelou = (torch.rand(clientes) < torch.sigmoid(logit)) & renovacao_hoje
        dia_cancelamento[cancelou] = dia
        em_assinatura &= ~cancelou
        if (dia + 1) % 60 == 0:
            print(f"Simulados {dia + 1}/{dias} dias para {clientes:,} contas.", flush=True)

    # 3. AS BASES DO PROJETO SÃO CSV, COM CABEÇALHO E UTF-8
    with (DADOS / "clientes.csv").open("w", newline="", encoding="utf-8") as arquivo:
        escritor = csv.writer(arquivo)
        escritor.writerow(["cliente_id", "plano", "segmento", "licencas", "mensalidade", "data_cadastro"])
        for i in range(clientes):
            escritor.writerow([f"C{i + 1:06d}", PLANOS[plano[i]], SEGMENTOS[segmento[i]],
                               int(licencas[i]), f"{mensalidade[i]:.2f}",
                               (inicio - timedelta(days=int(idade_inicial[i]))).isoformat()])

    with (DADOS / "assinaturas.csv").open("w", newline="", encoding="utf-8") as arquivo:
        escritor = csv.writer(arquivo)
        escritor.writerow(["cliente_id", "data", "evento"])
        for i in range(clientes):
            identificador = f"C{i + 1:06d}"
            escritor.writerow([identificador, (inicio - timedelta(days=int(idade_inicial[i]))).isoformat(), "inicio"])
            if dia_cancelamento[i] >= 0:
                escritor.writerow([identificador, datas[int(dia_cancelamento[i])], "encerramento_sem_renovacao"])

    linhas_uso = 0
    with (DADOS / "uso_diario.csv").open("w", newline="", encoding="utf-8", buffering=4 * 1024 * 1024) as arquivo:
        escritor = csv.writer(arquivo)
        escritor.writerow(["cliente_id", "data", *COLUNAS_USO])
        for i in range(clientes):
            # Após o encerramento não inventamos mais dias de uso da empresa.
            limite = int(dia_cancelamento[i]) + 1 if dia_cancelamento[i] >= 0 else dias
            valores = historico[i, :limite].tolist()
            escritor.writerows((f"C{i + 1:06d}", datas[d], *linha) for d, linha in enumerate(valores))
            linhas_uso += limite
            if (i + 1) % 10_000 == 0:
                print(f"CSV: {i + 1:,}/{clientes:,} contas; {linhas_uso:,} linhas de uso.", flush=True)

    arquivos = {}
    for nome in ("clientes.csv", "uso_diario.csv", "assinaturas.csv"):
        caminho = DADOS / nome
        resumo = hashlib.file_digest(caminho.open("rb"), "sha256").hexdigest()
        arquivos[nome] = {"bytes": caminho.stat().st_size, "sha256": resumo}
    manifesto.write_text(json.dumps({
        "origem": "Dados integralmente sintéticos. Não representam clientes reais.",
        "clientes": clientes, "dias": dias, "semente": semente, "inicio": inicio.isoformat(),
        "linhas_uso": linhas_uso, "contas_encerradas": int((dia_cancelamento >= 0).sum()),
        "arquivos": arquivos, "versao_gerador": 1,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Base pronta: {clientes:,} clientes distintos e {linhas_uso:,} registros diários.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clientes", type=int, default=CLIENTES)
    parser.add_argument("--dias", type=int, default=DIAS)
    parser.add_argument("--semente", type=int, default=42)
    args = parser.parse_args()
    if args.clientes < 100 or args.dias < 365:
        parser.error("Use pelo menos 100 clientes e 365 dias para preservar os períodos do experimento.")
    gerar(args.clientes, args.dias, args.semente)
