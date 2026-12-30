"""Um HTML que abre sozinho, sem servidor e sem bibliotecas externas."""

import csv
import html
import json

from matplotlib.figure import Figure

from configuracao import RESULTADOS, NOMES_MODELOS, DESCRICAO_GRU


def grafico_curvas(curvas):
    # Matplotlib produz uma figura independente, que também pode ir para o README.
    figura = Figure(figsize=(10, 3.2), facecolor="#151f2e", layout="constrained")
    eixo = figura.subplots()
    eixo.set_facecolor("#151f2e")
    for nome, cor in (("logistica", "#78b8ff"), ("gru", "#6de0bd")):
        valores = [c for c in curvas if c["modelo"] == nome]
        eixo.plot([int(c["epoca"]) for c in valores], [float(c["ap_validacao"]) for c in valores],
                  color=cor, marker="o", linewidth=2, label=NOMES_MODELOS[nome])
    eixo.set_xlabel("Época", color="#a4b3c7")
    eixo.set_ylabel("Average precision (AP)", color="#a4b3c7")
    eixo.set_title("GRU = Gated Recurrent Unit · Rede Neural Artificial recorrente\n"
                   "Validação · eixo vertical ajustado para mostrar a evolução", color="#e6edf7", fontsize=10)
    eixo.tick_params(colors="#a4b3c7")
    eixo.grid(alpha=0.15)
    for borda in eixo.spines.values():
        borda.set_color("#526174")
    eixo.legend(facecolor="#151f2e", labelcolor="#e6edf7", edgecolor="#526174")
    figura.savefig(RESULTADOS / "curva_validacao.svg")
    return '<img style="width:100%" src="curva_validacao.svg" alt="Average precision de validação por época, com eixo vertical ajustado">'


def gerar_painel(medidas, previsoes):
    with (RESULTADOS / "historico_treinamento.csv").open(encoding="utf-8", newline="") as arquivo:
        curvas = list(csv.DictReader(arquivo))
    manifesto = json.loads((RESULTADOS.parent / "dados" / "manifesto.json").read_text(encoding="utf-8"))
    tabela = []
    for nome, resultado in medidas["modelos"].items():
        teste = resultado["teste"]
        segundos = resultado["segundos_totais"]
        duracao = f"{segundos:.1f} s" if segundos < 60 else f"{segundos / 60:.1f} min"
        tabela.append(f"<tr><td>{NOMES_MODELOS[nome]}</td><td>{teste['pr_auc_ap']:.4f}</td>"
                      f"<td>{teste['roc_auc']:.4f}</td><td>{teste['brier']:.4f}</td>"
                      f"<td>{teste['recall']:.1%}</td><td>{duracao}</td></tr>")
    conteudo = '''<!doctype html><html lang="pt-BR"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SaaS Churn Lab · Resultados do experimento</title>
<style>
:root{color-scheme:dark;font-family:Segoe UI,Arial,sans-serif;background:#101722;color:#e6edf7}
body{max-width:1120px;margin:0 auto;padding:42px 24px}small,.muted{color:#a4b3c7}
h1{font-size:38px;letter-spacing:-1.3px;margin:12px 0}h2{font-size:21px;margin-top:32px}
p{line-height:1.65;max-width:930px}.tag{color:#6de0bd;letter-spacing:2px;font-size:12px;font-weight:700}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:28px 0}
.card{background:#192332;border:1px solid #2a384b;border-radius:12px;padding:20px}.card strong{display:block;font-size:26px;margin-top:9px}
table{width:100%;border-collapse:collapse;background:#151f2e}th,td{text-align:left;padding:12px;border-bottom:1px solid #2a384b;font-size:14px}th{color:#a4b3c7}
.scroll{overflow-x:auto}input{background:#192332;color:#fff;padding:12px;border:1px solid #526174;border-radius:7px;margin:8px 8px 12px 0}
svg{width:100%;background:#151f2e;border-radius:10px}svg text{fill:#a4b3c7;font-size:12px}
.note{border-left:3px solid #6de0bd;padding:8px 18px;background:#192332}a{color:#78b8ff}
@media(max-width:700px){.cards{grid-template-columns:repeat(2,1fr)}h1{font-size:30px}}
</style><div class="tag">PYTORCH · DADOS SINTÉTICOS · CLASSIFICAÇÃO TEMPORAL</div>
<h1>Quem pode cancelar nos próximos 30 dias?</h1>
<p class="muted">Um experimento de retenção de SaaS B2B: histórico de uso, recência da última atividade e comparação entre <strong>Regressão Logística</strong> e <strong>Rede Neural Artificial (GRU)</strong>.</p>
<p class="muted">__DEFINICAO_GRU__</p>
<div class="cards">__CARDS__</div>
<p class="note"><strong>Base inteiramente simulada.</strong> As métricas medem aprendizado no simulador. Não demonstram desempenho em clientes reais nem redução de churn causada por uma campanha.</p>
<h2>Comparação no período de teste</h2><p class="muted">A seleção do modelo, a calibração e o limiar usam a validação. O teste é posterior. AP é average precision; Brier mede erro das probabilidades (menor é melhor).</p>
<div class="scroll"><table><thead><tr><th>Modelo</th><th>AP / PR</th><th>ROC AUC</th><th>Brier</th><th>Recall</th><th>Treino + avaliação</th></tr></thead><tbody>__TABELA__</tbody></table></div>
<h2>Aprendizado na validação</h2><p><span style="color:#78b8ff">● Regressão Logística</span> &nbsp; <span style="color:#6de0bd">● Rede Neural Artificial (GRU)</span></p>__CURVA__
<h2>Contas para investigar</h2><p class="muted">Última data da base: __DATA__. A tabela mostra as 300 maiores previsões. O CSV contém todas as contas ativas. Sinais observados são descrições do uso, não explicações causais do modelo.</p>
<label>Buscar conta <input id="busca" placeholder="Ex.: C000123"></label>
<label>Risco mínimo (%) <input id="risco" type="number" min="0" max="100" value="0"></label>
<div class="scroll"><table><thead><tr><th>Conta</th><th>Risco</th><th>Dias sem uso</th><th>Último uso</th><th>Mensalidade</th><th>Sinais observados</th></tr></thead><tbody id="contas"></tbody></table></div>
<p><a href="previsoes_atuais.csv">Baixar previsões em CSV</a> · <a href="metricas.json">Métricas completas</a> · <a href="historico_treinamento.csv">Histórico de treinamento</a></p>
<h2>NVIDIA no experimento</h2><p>__GPU__</p><p class="muted">A utilização foi amostrada pelo driver uma vez por segundo. O pico não significa utilização constante nem percentual do desempenho teórico. Os CSVs gpu_logistica.csv e gpu_gru.csv preservam as medições.</p>
<script>
const dados=__DADOS__;
function render(){const busca=document.getElementById('busca').value.toLowerCase();const min=Number(document.getElementById('risco').value)/100;
const corpo=document.getElementById('contas');corpo.replaceChildren();for(const r of dados){if(!r.cliente_id.toLowerCase().includes(busca)||r.risco_churn_30d<min)continue;
const tr=document.createElement('tr');for(const valor of [r.cliente_id,(100*r.risco_churn_30d).toFixed(1)+'%',r.nunca_usou?'Nunca usou':r.dias_desde_ultimo_uso,r.data_ultimo_uso||'—','R$ '+r.mensalidade.toFixed(2),r.sinais_observados]){const td=document.createElement('td');td.textContent=valor;tr.appendChild(td);}corpo.appendChild(tr);}}
document.getElementById('busca').addEventListener('input',render);document.getElementById('risco').addEventListener('input',render);render();
</script></html>'''
    cards = [("Contas distintas", f"{medidas['clientes']:,}".replace(",", ".")),
             ("Registros de uso", f"{manifesto['linhas_uso']:,}".replace(",", ".")),
             ("Contas ativas pontuadas", f"{len(previsoes):,}".replace(",", ".")),
             ("Escolhido na validação", NOMES_MODELOS[medidas["modelo_escolhido"]])]
    gpu = medidas["modelos"]["gru"]["gpu"]
    texto_gpu = (f"{medidas['ambiente']['gpu']} · Pico medido: {gpu['utilizacao_max_pct']}% · "
                 f"Média amostrada: {gpu['utilizacao_media_pct']:.1f}% · "
                 f"Temperatura máxima: {gpu['temperatura_max_c']} °C") if gpu["amostras"] and gpu["utilizacao_media_pct"] is not None else "Monitoramento da GPU indisponível neste ambiente."
    substituicoes = {
        "__CARDS__": "".join(f'<div class="card"><small>{a}</small><strong>{b}</strong></div>' for a, b in cards),
        "__TABELA__": "".join(tabela), "__CURVA__": grafico_curvas(curvas),
        "__DATA__": previsoes[0]["data_referencia"], "__GPU__": html.escape(texto_gpu),
        "__DEFINICAO_GRU__": html.escape(DESCRICAO_GRU),
        "__DADOS__": json.dumps(previsoes[:300], ensure_ascii=False).replace("<", "\\u003c"),
    }
    for chave, valor in substituicoes.items():
        conteudo = conteudo.replace(chave, valor)
    (RESULTADOS / "dashboard.html").write_text(conteudo, encoding="utf-8")
