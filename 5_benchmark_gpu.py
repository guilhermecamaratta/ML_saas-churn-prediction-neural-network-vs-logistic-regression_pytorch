"""Meça forward e backward da GRU com janelas reais da base, na CPU e na NVIDIA."""

import argparse
import json
import time

import torch
from torch import nn

from configuracao import CACHE, RESULTADOS, NOMES_MODELOS, DESCRICAO_GRU
from dados import JanelasChurn
from modelos import criar_modelo
from monitoramento import MonitorGPU


def medir(base, dispositivo, lote, passos, neuronios, camadas):
    torch.manual_seed(42)
    conjunto = JanelasChurn(base, base["divisao"]["treino"][:lote])
    x, resumo, y = [v.to(dispositivo) for v in conjunto.__getitems__(list(range(len(conjunto))))]
    modelo = criar_modelo("gru", resumo.shape[1], x.shape[2], neuronios, camadas).to(dispositivo)
    otimizador = torch.optim.AdamW(modelo.parameters(), lr=0.001)
    criterio = nn.BCEWithLogitsLoss()

    def passo():
        otimizador.zero_grad(set_to_none=True)
        erro = criterio(modelo(x, resumo), y)
        erro.backward()
        otimizador.step()

    for _ in range(3):
        passo()
    if dispositivo == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    inicio = time.perf_counter()
    with MonitorGPU(RESULTADOS / f"benchmark_{dispositivo}.csv", NOMES_MODELOS["gru"]) as monitor:
        for _ in range(passos):
            passo()
        if dispositivo == "cuda":
            torch.cuda.synchronize()
        segundos = time.perf_counter() - inicio
    return {"dispositivo": dispositivo, "lote": len(y), "passos": passos, "segundos": segundos,
            "exemplos_por_segundo": len(y) * passos / segundos,
            "pico_memoria_mib": torch.cuda.max_memory_allocated() / 1024**2 if dispositivo == "cuda" else None,
            "monitoramento": monitor.resumo()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lote", type=int, default=4096)
    parser.add_argument("--passos", type=int, default=30)
    parser.add_argument("--neuronios", type=int, default=128)
    parser.add_argument("--camadas", type=int, default=2)
    parser.add_argument("--somente-gpu", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("high")
    if not torch.cuda.is_available():
        raise SystemExit("A NVIDIA não está disponível neste ambiente Python.")
    base = torch.load(CACHE / "tensores.pt", weights_only=True, map_location="cpu")
    resultados = {}
    for dispositivo in (["cuda"] if args.somente_gpu else ["cpu", "cuda"]):
        resultados[dispositivo] = medir(base, dispositivo, args.lote, args.passos, args.neuronios, args.camadas)
        print(json.dumps(resultados[dispositivo], indent=2), flush=True)
    if "cpu" in resultados:
        resultados["aceleracao_gpu"] = resultados["cpu"]["segundos"] / resultados["cuda"]["segundos"]
    resultados["escopo"] = "Somente treinamento do lote residente; exclui leitura dos CSVs, geração e avaliação."
    resultados["nome_modelo"] = NOMES_MODELOS["gru"]
    resultados["descricao_modelo"] = DESCRICAO_GRU
    resultados["precisao"] = "Tensores float32; precisão high em matmul, permitindo TF32 na NVIDIA."
    (RESULTADOS / "benchmark.json").write_text(json.dumps(resultados, indent=2), encoding="utf-8")
