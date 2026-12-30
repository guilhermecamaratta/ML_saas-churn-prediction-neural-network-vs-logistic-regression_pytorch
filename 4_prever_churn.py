"""Pontue as contas ainda ativas na última data da base e gere o painel local."""

import argparse
import csv
import json
import time
from datetime import date, timedelta

import torch

from avaliacao import calibrar
from configuracao import MODELOS, RESULTADOS, JANELA, NOMES_MODELOS
from dados import preparar, resumo_da_janela
from modelos import criar_modelo
from relatorio import gerar_painel


@torch.inference_mode()
def executar(dispositivo="cuda", lote=4096):
    comeco = time.perf_counter()
    torch.set_num_threads(8)
    base = preparar()
    medidas = json.loads((RESULTADOS / "metricas.json").read_text(encoding="utf-8"))
    escolhido = medidas["modelo_escolhido"]
    corte = base["dias"] - 1
    contas = torch.where(base["cancelamentos"] > corte)[0]
    probabilidades = {}
    limiares = {}
    for nome in ("logistica", "gru"):
        salvo = torch.load(MODELOS / f"{nome}.pt", weights_only=True, map_location="cpu")
        if salvo["preparo"]["assinatura"] != base["assinatura"]:
            raise ValueError("O modelo foi treinado com outra base. Treine novamente antes de prever.")
        modelo = criar_modelo(nome, **salvo["configuracao"]).to(dispositivo).eval()
        modelo.load_state_dict(salvo["estado"])
        saidas = []
        for ids in contas.split(lote):
            sequencia = (base["historico"][ids, corte - JANELA + 1:corte + 1] - base["media_serie"]) / base["desvio_serie"]
            resumo = resumo_da_janela(base["historico"], base["cadastro"], base["idades"], ids, corte)
            resumo = (resumo - base["media_resumo"]) / base["desvio_resumo"]
            logits = modelo(sequencia.to(dispositivo), resumo.to(dispositivo))
            saidas.append(calibrar(logits, salvo["calibracao"]).cpu())
        probabilidades[nome] = torch.cat(saidas)
        limiares[nome] = salvo["limiar"]
        del modelo

    referencia = date.fromisoformat(base["inicio"]) + timedelta(days=corte)
    linhas = []
    for posicao, conta in enumerate(contas.tolist()):
        ultimo = torch.expm1(base["historico"][conta, corte])
        dias_sem_uso = int(round(float(ultimo[9])))
        nunca = bool(ultimo[10] > 0.5)
        acoes = torch.expm1(base["historico"][conta, -30:, 2])
        usuarios = base["historico"][conta, -30:, 0]
        ativos = int((usuarios > 0).sum())
        sinais = []
        if nunca:
            sinais.append("nenhum uso observado")
        elif dias_sem_uso >= 14:
            sinais.append("14 dias ou mais sem uso")
        if acoes[-7:].sum() < 0.5 * acoes[-14:-7].sum():
            sinais.append("acoes da ultima semana cairam mais de 50%")
        risco = float(probabilidades[escolhido][posicao])
        linhas.append({
            "cliente_id": f"C{conta + 1:06d}", "data_referencia": referencia.isoformat(),
            "data_ultimo_uso": "" if nunca else (referencia - timedelta(days=dias_sem_uso)).isoformat(),
            "dias_desde_ultimo_uso": "" if nunca else dias_sem_uso, "nunca_usou": int(nunca),
            "dias_ativos_30d": ativos, "mensalidade": round(float(base["mensalidades"][conta]), 2),
            "risco_regressao_logistica": round(float(probabilidades["logistica"][posicao]), 6),
            "risco_rede_neural_gru": round(float(probabilidades["gru"][posicao]), 6),
            "identificador_modelo_escolhido": escolhido,
            "modelo_escolhido": NOMES_MODELOS[escolhido], "risco_churn_30d": round(risco, 6),
            "acima_limiar_validacao": int(risco >= limiares[escolhido]),
            "sinais_observados": "; ".join(sinais) or "sem alerta descritivo simples",
        })
    linhas.sort(key=lambda r: r["risco_churn_30d"], reverse=True)
    with (RESULTADOS / "previsoes_atuais.csv").open("w", encoding="utf-8", newline="") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=list(linhas[0]))
        escritor.writeheader()
        escritor.writerows(linhas)
    gerar_painel(medidas, linhas)
    (RESULTADOS / "tempo_previsao.json").write_text(json.dumps({
        "contas_pontuadas": len(linhas), "segundos": time.perf_counter() - comeco,
        "modelos_avaliados": list(NOMES_MODELOS.values()), "modelo_final": NOMES_MODELOS[escolhido],
        "escopo": "Leitura do cache, conferência dos CSVs, inferência dos dois modelos e geração do painel.",
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(linhas):,} contas pontuadas em {referencia}. CSV e dashboard prontos.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispositivo", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--lote", type=int, default=4096)
    args = parser.parse_args()
    executar(args.dispositivo, args.lote)
