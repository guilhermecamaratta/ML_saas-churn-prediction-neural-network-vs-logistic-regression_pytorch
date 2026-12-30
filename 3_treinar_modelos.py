"""Treine a referência simples e a GRU; escolha pelo resultado na validação."""

import argparse
import csv
import json
import platform
import time

import torch
from torch import nn
from torch.utils.data import DataLoader

from avaliacao import metricas, ajustar_calibracao, calibrar, escolher_limiar, top_por_data
from configuracao import CACHE, MODELOS, RESULTADOS, COLUNAS_USO, NOMES_MODELOS, DESCRICAO_GRU, criar_pastas
from dados import JanelasChurn, manter_lote
from modelos import criar_modelo, descrever_modelo
from monitoramento import MonitorGPU


def carregar_lotes(base, grupo, tamanho, embaralhar=False):
    conjunto = JanelasChurn(base, base["divisao"][grupo])
    return DataLoader(conjunto, batch_size=tamanho, shuffle=embaralhar, num_workers=0,
                      collate_fn=manter_lote, generator=torch.Generator().manual_seed(42))


@torch.inference_mode()
def prever(modelo, lotes, dispositivo):
    modelo.eval()
    previsoes, rotulos = [], []
    for sequencia, resumo, y in lotes:
        logits = modelo(sequencia.to(dispositivo), resumo.to(dispositivo))
        previsoes.append(logits.float().cpu())
        rotulos.append(y.cpu())
    return torch.cat(previsoes), torch.cat(rotulos)


def treinar(args):
    # 1. PREPARAR O AMBIENTE E CARREGAR OS DADOS JÁ SEPARADOS PELO TEMPO
    criar_pastas()
    torch.set_num_threads(8)
    torch.manual_seed(42)
    dispositivo = torch.device(args.dispositivo)
    if dispositivo.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("Este ambiente não tem PyTorch CUDA. Execute preparar_ambiente.ps1 e use o .venv.")
    if dispositivo.type == "cuda":
        torch.cuda.manual_seed_all(42)
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    base = torch.load(CACHE / "tensores.pt", weights_only=True, map_location="cpu")
    configuracao_modelo = {"entradas": base["resumos"].shape[1],
                          "variaveis_diarias": len(COLUNAS_USO),
                          "neuronios": args.neuronios, "camadas": args.camadas}
    metadados = {k: base[k] for k in ("assinatura", "media_resumo", "desvio_resumo",
                                     "media_serie", "desvio_serie", "nomes_resumo")}
    # O histórico cabe na VRAM desta máquina. Isso reduz a espera por cópias a cada lote.
    # Em outra máquina, --dados-na-cpu mantém as bases na RAM e só envia os lotes.
    residencia = "RAM"
    if dispositivo.type == "cuda" and not args.dados_na_cpu:
        necessarios = sum(base[k].numel() * base[k].element_size() for k in
                          ("historico", "exemplos", "resumos", "media_serie", "desvio_serie"))
        livre, _ = torch.cuda.mem_get_info()
        if necessarios < livre * 0.55:
            for chave in ("historico", "exemplos", "resumos", "media_serie", "desvio_serie"):
                base[chave] = base[chave].to(dispositivo)
            base["divisao"] = {k: v.to(dispositivo) for k, v in base["divisao"].items()}
            residencia = "VRAM"
    print(f"Treinamento em {dispositivo}; histórico na {residencia}; lote {args.lote}.", flush=True)
    treino = carregar_lotes(base, "treino", args.lote, True)
    validacao = carregar_lotes(base, "validacao", args.lote)
    teste = carregar_lotes(base, "teste", args.lote)
    y_treino = base["exemplos"][base["divisao"]["treino"], 2].float()
    peso = ((1 - y_treino).sum() / y_treino.sum().clamp_min(1)).to(dispositivo)
    if y_treino.sum() == 0 or y_treino.sum() == len(y_treino):
        raise ValueError("O treino precisa conter exemplos das duas classes.")
    # Há muito mais renovações que cancelamentos. Um peso maior para os positivos
    # evita que o treino ache confortável responder "ninguém vai cancelar".
    # Isso altera a escala dos escores; por isso calibramos depois na validação.
    criterio = nn.BCEWithLogitsLoss(pos_weight=peso)
    curvas, resultados = [], {}

    for nome in ("logistica", "gru"):
        # 2. CADA CANDIDATO COMEÇA DO ZERO E TEM SEU PRÓPRIO OTIMIZADOR
        torch.manual_seed(42)
        modelo = criar_modelo(nome, **configuracao_modelo).to(dispositivo)
        arquitetura = descrever_modelo(modelo)
        print(f"\n{NOMES_MODELOS[nome]}: {arquitetura['parametros_treinaveis']:,} parâmetros treináveis", flush=True)
        if nome == "gru":
            print(DESCRICAO_GRU, flush=True)
        for parte in arquitetura["partes"]:
            print(f"  {parte['parte']}: {parte['unidades']} unidades; {parte['parametros']:,} parâmetros", flush=True)
        otimizador = torch.optim.AdamW(modelo.parameters(), lr=0.003 if nome == "logistica" else 0.001,
                                      weight_decay=0.01)
        # Autocast pode reduzir memória e acelerar parte das operações na NVIDIA.
        # Mantemos um switch para medir se a precisão mista ajuda neste hardware.
        usar_amp = dispositivo.type == "cuda" and args.amp
        scaler = torch.amp.GradScaler("cuda", enabled=usar_amp)
        epocas = args.epocas_logistica if nome == "logistica" else args.epocas_gru
        melhor_ap, sem_melhora, melhor_estado = -1., 0, None
        inicio = time.perf_counter()
        caminho_gpu = RESULTADOS / f"gpu_{nome}.csv"
        if dispositivo.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        with MonitorGPU(caminho_gpu, NOMES_MODELOS[nome]) as monitor:
            for epoca in range(1, epocas + 1):
                modelo.train()
                if dispositivo.type == "cuda":
                    torch.cuda.synchronize()
                comeco = time.perf_counter()
                soma_erro = torch.zeros((), device=dispositivo)
                for numero_lote, (sequencia, resumo, y) in enumerate(treino, start=1):
                    sequencia, resumo, y = (v.to(dispositivo) for v in (sequencia, resumo, y))
                    # Limpar antes de cada lote: PyTorch acumula gradientes por padrão.
                    otimizador.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=dispositivo.type, dtype=torch.float16, enabled=usar_amp):
                        # Forward: produzir um escore para cada conta do lote.
                        logits = modelo(sequencia, resumo)
                        # Comparar os escores com a resposta real: 0 = renovou, 1 = churn.
                        erro = criterio(logits, y)
                    # Backward: o autograd calcula como cada peso influenciou o erro.
                    scaler.scale(erro).backward()
                    scaler.unscale_(otimizador)
                    # Impede que um gradiente muito grande desestabilize o treino da GRU.
                    nn.utils.clip_grad_norm_(modelo.parameters(), 1.)
                    # O otimizador usa esses gradientes para atualizar os pesos.
                    scaler.step(otimizador)
                    scaler.update()
                    soma_erro += erro.detach() * len(y)
                    if nome == "gru" and numero_lote % max(len(treino) // 4, 1) == 0:
                        print(f"  {NOMES_MODELOS[nome]} · época {epoca}: lote {numero_lote}/{len(treino)}", flush=True)
                if dispositivo.type == "cuda":
                    torch.cuda.synchronize()
                segundos = time.perf_counter() - comeco
                # 3. A VALIDAÇÃO NÃO AJUSTA OS PESOS: ELA CONFERE SE O APRENDIZADO AJUDOU
                logits_val, y_val = prever(modelo, validacao, dispositivo)
                medidas = metricas(y_val, torch.sigmoid(logits_val))
                curva = {"modelo": nome, "nome_modelo": NOMES_MODELOS[nome], "epoca": epoca, "erro_treino": float(soma_erro) / len(treino.dataset),
                         "ap_validacao": medidas["pr_auc_ap"], "segundos_treino": segundos,
                         "exemplos_por_segundo": len(treino.dataset) / segundos}
                curvas.append(curva)
                print(f"{NOMES_MODELOS[nome]} | época {epoca:02d}/{epocas} | erro {curva['erro_treino']:.4f} | "
                      f"AP validação {medidas['pr_auc_ap']:.4f} | {segundos:.1f}s", flush=True)
                if medidas["pr_auc_ap"] > melhor_ap + 0.0001:
                    melhor_ap, sem_melhora = medidas["pr_auc_ap"], 0
                    melhor_estado = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
                else:
                    sem_melhora += 1
                if sem_melhora >= 3:
                    print("A validação parou de melhorar. Guardando a melhor época.", flush=True)
                    break

        # 4. RESTAURAR A MELHOR ÉPOCA, CALIBRAR E SÓ ENTÃO ABRIR O TESTE
        modelo.load_state_dict(melhor_estado)
        logits_val, y_val = prever(modelo, validacao, dispositivo)
        ajuste = ajustar_calibracao(logits_val, y_val)
        prob_val = calibrar(logits_val, ajuste)
        limiar = escolher_limiar(y_val, prob_val)
        logits_teste, y_teste = prever(modelo, teste, dispositivo)
        prob_teste = calibrar(logits_teste, ajuste)
        indices_teste = base["exemplos"][base["divisao"]["teste"]].cpu()
        resultado = {
            "nome_completo": NOMES_MODELOS[nome],
            "descricao": DESCRICAO_GRU if nome == "gru" else "Regressão Logística: classificador linear binário com transformação sigmoid.",
            "validacao": metricas(y_val, prob_val, limiar),
            "teste": metricas(y_teste, prob_teste, limiar),
            "teste_sem_calibracao": metricas(y_teste, torch.sigmoid(logits_teste), limiar=0.5),
            "priorizacao_por_data": top_por_data(y_teste, prob_teste, indices_teste[:, 1]),
            "segundos_totais": time.perf_counter() - inicio,
            "parametros": sum(p.numel() for p in modelo.parameters()),
            "arquitetura": arquitetura,
            "memoria_pico_mib": torch.cuda.max_memory_allocated() / 1024**2 if dispositivo.type == "cuda" else None,
            "gpu": monitor.resumo(), "epocas_executadas": epoca, "calibracao": ajuste,
        }
        resultados[nome] = resultado
        torch.save({"modelo": nome, "nome_completo": NOMES_MODELOS[nome], "estado": melhor_estado, "configuracao": configuracao_modelo,
                    "calibracao": ajuste, "limiar": limiar, "preparo": metadados}, MODELOS / f"{nome}.pt")
        with (RESULTADOS / f"previsoes_teste_{nome}.csv").open("w", encoding="utf-8", newline="") as arquivo:
            escritor = csv.writer(arquivo)
            escritor.writerow(["modelo", "cliente_id", "dia_referencia", "churn_30d_real", "risco_previsto"])
            escritor.writerows((NOMES_MODELOS[nome], f"C{conta + 1:06d}", corte, alvo, f"{p:.6f}")
                               for (conta, corte, alvo), p in zip(indices_teste.tolist(), prob_teste.tolist()))
        del modelo, otimizador
        if dispositivo.type == "cuda":
            torch.cuda.empty_cache()

    # 5. GUARDAR O RESULTADO REAL, MESMO QUE A REDE MAIS COMPLEXA NÃO VENÇA
    escolhido = max(resultados, key=lambda n: resultados[n]["validacao"]["pr_auc_ap"])
    relatorio = {
        "dados_sinteticos": True, "clientes": base["clientes"], "dias": base["dias"],
        "criterio_escolha": "Maior average precision na validação; o teste não escolhe o modelo.",
        "modelo_escolhido": escolhido, "modelos": resultados,
        "nome_modelo_escolhido": NOMES_MODELOS[escolhido], "definicao_gru": DESCRICAO_GRU,
        "ambiente": {"python": platform.python_version(), "pytorch": torch.__version__,
                     "cuda": torch.version.cuda, "dispositivo": str(dispositivo),
                     "gpu": torch.cuda.get_device_name() if dispositivo.type == "cuda" else None,
                     "historico_em": residencia, "lote": args.lote, "precisao_mista": args.amp,
                     "cudnn_habilitado": torch.backends.cudnn.enabled},
    }
    (RESULTADOS / "metricas.json").write_text(json.dumps(relatorio, ensure_ascii=False, indent=2), encoding="utf-8")
    with (RESULTADOS / "historico_treinamento.csv").open("w", encoding="utf-8", newline="") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=list(curvas[0]))
        escritor.writeheader()
        escritor.writerows(curvas)
    print(f"Modelo escolhido pela validação: {NOMES_MODELOS[escolhido]}. Métricas salvas em resultados/.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispositivo", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--lote", type=int, default=4096)
    parser.add_argument("--neuronios", type=int, default=128)
    parser.add_argument("--camadas", type=int, default=2)
    parser.add_argument("--epocas-logistica", type=int, default=12)
    parser.add_argument("--epocas-gru", type=int, default=6)
    parser.add_argument("--dados-na-cpu", action="store_true")
    parser.add_argument("--amp", action="store_true")
    treinar(parser.parse_args())
