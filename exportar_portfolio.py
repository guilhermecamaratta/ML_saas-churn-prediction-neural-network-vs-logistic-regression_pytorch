"""Exporte uma amostra pequena e o resumo medido para acompanhar o repositório."""

import csv
import json
import shutil
from datetime import date, timedelta
from itertools import islice

from configuracao import DADOS, RESULTADOS, PASTA, NOMES_MODELOS, DESCRICAO_GRU


def exportar():
    destino = PASTA / "exemplos"
    destino.mkdir(exist_ok=True)
    selecionados = {f"C{i:06d}" for i in range(1, 21)}
    for nome in ("clientes.csv", "uso_diario.csv", "assinaturas.csv"):
        with (DADOS / nome).open(encoding="utf-8", newline="") as origem:
            leitor = csv.reader(origem)
            with (destino / nome).open("w", encoding="utf-8", newline="") as saida:
                escritor = csv.writer(saida)
                escritor.writerow(next(leitor))
                for linha in leitor:
                    if linha[0] in selecionados:
                        escritor.writerow(linha)
                    elif nome == "uso_diario.csv":
                        # O gerador ordena o uso por conta. Não precisamos ler 35 milhões de linhas.
                        break
    (destino / "README.md").write_text(
        "# Small synthetic sample\n\n"
        "These CSVs contain the first 20 synthetic accounts from the full experiment. "
        "They demonstrate the input schemas and are not the training dataset. "
        "Run the generator to reproduce all 120,000 accounts.\n",
        encoding="utf-8",
    )
    if not (RESULTADOS / "metricas.json").exists():
        return
    medidas = json.loads((RESULTADOS / "metricas.json").read_text(encoding="utf-8"))
    manifesto = json.loads((DADOS / "manifesto.json").read_text(encoding="utf-8"))
    linhas = [
        "# Measured experiment\n", "All observations below come from the local execution, not target scores.\n",
        "Models: **Regressão Logística (Logistic Regression)** and **Rede Neural Artificial (GRU)**. "
        "GRU stands for Gated Recurrent Unit, a recurrent artificial neural network architecture.\n",
        f"- Distinct synthetic accounts: **{manifesto['clientes']:,}**.",
        f"- Observed account-days in CSV: **{manifesto['linhas_uso']:,}**.",
        f"- Selected using validation AP: **{NOMES_MODELOS[medidas['modelo_escolhido']]}**.",
        f"- GPU: {medidas['ambiente']['gpu']}.",
        f"- PyTorch: {medidas['ambiente']['pytorch']}; CUDA: {medidas['ambiente']['cuda']}.",
        f"- cuDNN enabled: {medidas['ambiente']['cudnn_habilitado']}.\n",
        "| Model | Validation AP | Test AP | Test ROC AUC | Test Brier | Total seconds |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for nome, resultado in medidas["modelos"].items():
        t, v = resultado["teste"], resultado["validacao"]
        linhas.append(f"| {NOMES_MODELOS[nome]} | {v['pr_auc_ap']:.4f} | {t['pr_auc_ap']:.4f} | {t['roc_auc']:.4f} | "
                      f"{t['brier']:.4f} | {resultado['segundos_totais']:.1f} |")
    gpu = medidas["modelos"]["gru"]["gpu"]
    linhas += ["", f"Rede Neural Artificial (GRU) — GPU telemetry: peak {gpu['utilizacao_max_pct']}%; sampled mean {gpu['utilizacao_media_pct']:.1f}%.",
               "", "The peak is not a claim of sustained utilization or theoretical peak performance. "
               "Metrics reflect the simulator and do not establish real-world SaaS performance or retention uplift."]
    if (RESULTADOS / "benchmark.json").exists():
        benchmark = json.loads((RESULTADOS / "benchmark.json").read_text(encoding="utf-8"))
        linhas += ["", "## Same-batch CPU/GPU benchmark", "",
                   f"Measured GPU speedup: {benchmark['aceleracao_gpu']:.1f}×." if "aceleracao_gpu" in benchmark else "CPU not compared.",
                   "Excludes CSV parsing, simulation and evaluation; includes forward/backward and optimizer steps."]
        shutil.copyfile(RESULTADOS / "benchmark.json", destino / "benchmark.json")
    (PASTA / "EXPERIMENTO.md").write_text("\n".join(linhas) + "\n", encoding="utf-8")
    # Um resumo em português usa os números desta execução, para ajudar na leitura.
    escolhido = medidas["modelo_escolhido"]
    modelo = medidas["modelos"][escolhido]
    t = modelo["teste"]
    divisao = json.loads((RESULTADOS / "divisao_temporal.json").read_text(encoding="utf-8"))
    explicacao = [
        "# Entendendo os resultados desta execução", "",
        "Comparamos **Regressão Logística** e **Rede Neural Artificial (GRU)**. " + DESCRICAO_GRU, "",
        f"A base contém **{manifesto['clientes']:,} contas sintéticas distintas** e "
        f"**{manifesto['linhas_uso']:,} registros diários**. São contas empresariais, não usuários individuais.", "",
        "## Quantos exemplos foram usados?", "",
        "Uma amostra corresponde a uma conta numa data de referência, observando 90 dias para prever os 30 seguintes.", "",
        "| Período | Amostras | Churn observado |", "|---|---:|---:|",
    ]
    for grupo, estatistica in divisao.items():
        explicacao.append(f"| {grupo} | {estatistica['amostras']:,} | {estatistica['churn']:.2%} |")
    explicacao += ["", "## Qual modelo foi escolhido?", "",
                   f"O escolhido foi **{NOMES_MODELOS[escolhido]}**, pela maior average precision na validação. "
                   "O teste não foi usado para escolher o vencedor.", "",
                   f"No teste, **{t['taxa_churn']:.2%}** das observações tiveram churn. "
                   f"Um risco constante para todos teria AP igual a essa taxa. O modelo escolhido alcançou "
                   f"**AP de {t['pr_auc_ap']:.4f}**. AP mede priorização; esse número não é porcentagem de acerto.", "",
                   f"Um risco de 10% pode parecer baixo, mas é cerca de {0.1 / t['taxa_churn']:.1f} vezes "
                   "a taxa média de churn desse teste. Ainda assim, a maioria das contas com esse risco "
                   "não cancelaria no horizonte. O alerta serve para priorizar investigação, não para afirmar certeza.", "",
                   f"Seu **recall foi {t['recall']:.2%}** no limiar {t['limiar']:.3f}: entre os cancelamentos reais, "
                   "essa foi a fração identificada pelo alerta. "
                   f"A **precisão foi {t['precisao']:.2%}**: entre os alertas, essa fração realmente cancelou.", "",
                   f"A acurácia foi {t['acuracia']:.2%}, mas responder sempre 'não cancela' já daria "
                   f"{1 - t['taxa_churn']:.2%}. Por isso ela não decide o modelo neste problema.", "",
                   f"O Brier do modelo calibrado foi {t['brier']:.5f}; antes da calibração foi "
                   f"{modelo['teste_sem_calibracao']['brier']:.5f}. Menor Brier significa menor erro médio "
                   "das probabilidades neste conjunto, não prova calibração perfeita.", "",
                   "## Se o time pudesse investigar só 100 contas por data", "",
                   "| Dia de referência no cenário | Cancelamentos encontrados no top 100 | Precisão | Lift |",
                   "|---|---:|---:|---:|"]
    diferenca_ap = medidas["modelos"]["gru"]["teste"]["pr_auc_ap"] - medidas["modelos"]["logistica"]["teste"]["pr_auc_ap"]
    custo_relativo = medidas["modelos"]["gru"]["segundos_totais"] / medidas["modelos"]["logistica"]["segundos_totais"]
    for priorizacao in modelo["priorizacao_por_data"]:
        referencia = date.fromisoformat(manifesto["inicio"]) + timedelta(days=priorizacao["dia_referencia"])
        explicacao.append(f"| {referencia} | {priorizacao['cancelamentos_encontrados']} | "
                          f"{priorizacao['precisao_top100']:.1%} | {priorizacao['lift_top100']:.2f}× |")
    explicacao += ["", "Isso mede a capacidade de encontrar contas que cancelariam. Não mede quantas seriam "
                   "convencidas a ficar. Uma campanha de retenção precisaria de um experimento controlado.", "",
                   "## A complexidade compensou?", "",
                   f"A diferença de AP no teste (Rede Neural Artificial GRU menos Regressão Logística) foi {diferenca_ap:+.5f}. "
                   f"O tempo de treino e avaliação da Rede Neural Artificial (GRU) foi {custo_relativo:.1f} vezes o da Regressão Logística. "
                   "Um ganho pequeno exige comparar custo e benefício. Não calculamos um intervalo de confiança "
                   "nem demonstramos que essa diferença é estatisticamente significativa. "
                   "O projeto também tem um objetivo de aprendizado de redes temporais e uso da GPU.", "",
                   "## Tamanho da rede e uso da placa", "",
                   f"A Rede Neural Artificial (GRU) treinada possui **{medidas['modelos']['gru']['parametros']:,} parâmetros**. "
                   "A configuração padrão tem duas camadas GRU de 128 unidades, uma camada densa de 128 neurônios e uma saída. "
                   "O guia ENTENDA_O_PROJETO.md detalha a conta.", "",
                   f"Na Rede Neural Artificial (GRU), o pico amostrado de utilização foi {gpu['utilizacao_max_pct']}% "
                   f"e a média amostrada foi {gpu['utilizacao_media_pct']}%. A média inclui pausas entre etapas. "
                   "Pico de utilização não equivale a desempenho teórico máximo.", "",
                   "Todos esses números pertencem ao cenário sintético. O projeto ainda não foi validado numa base real de SaaS."]
    (PASTA / "RESULTADOS_EXPLICADOS.md").write_text("\n".join(explicacao) + "\n", encoding="utf-8")
    shutil.copyfile(RESULTADOS / "metricas.json", destino / "metricas.json")
    shutil.copyfile(RESULTADOS / "historico_treinamento.csv", destino / "historico_treinamento.csv")
    shutil.copyfile(RESULTADOS / "curva_validacao.svg", destino / "curva_validacao.svg")
    with (RESULTADOS / "previsoes_atuais.csv").open(encoding="utf-8", newline="") as origem:
        leitor = csv.reader(origem)
        with (destino / "previsoes_atuais.csv").open("w", encoding="utf-8", newline="") as saida:
            escritor = csv.writer(saida)
            escritor.writerow(next(leitor))
            escritor.writerows(islice(leitor, 300))
    painel = (RESULTADOS / "dashboard.html").read_text(encoding="utf-8")
    painel = painel.replace("O CSV contém todas as contas ativas.",
                           "Nesta amostra pública, o CSV contém apenas as 300 contas exibidas.")
    (destino / "dashboard.html").write_text(painel, encoding="utf-8")


if __name__ == "__main__":
    exportar()
