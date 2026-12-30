"""Crie um GIF didático da Rede Neural Artificial GRU usando ativações reais.

O PyTorch calcula os estados da rede; Matplotlib desenha e Pillow grava o GIF.
A animação mostra uma previsão (forward), e não uma sessão de treinamento.
"""

import argparse
import csv
import json
import math
import time
from datetime import date, timedelta
from itertools import islice

import torch
from torch.nn import functional as F
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image

from avaliacao import calibrar
from configuracao import PASTA, DADOS, CACHE, MODELOS, RESULTADOS, JANELA, NOMES_MODELOS, DESCRICAO_GRU
from dados import resumo_da_janela
from modelos import criar_modelo, descrever_modelo


@torch.inference_mode()
def observar_rede():
    """Acompanhe uma conta do exemplo público dentro do modelo já treinado."""
    with (DADOS / "clientes.csv").open(encoding="utf-8", newline="") as arquivo:
        ids_exemplo = {r["cliente_id"] for r in islice(csv.DictReader(arquivo), 20)}
    with (RESULTADOS / "previsoes_atuais.csv").open(encoding="utf-8", newline="") as arquivo:
        candidatos = [r for r in csv.DictReader(arquivo) if r["cliente_id"] in ids_exemplo]
    escolhido = max(candidatos, key=lambda r: float(r["risco_rede_neural_gru"]))
    conta = int(escolhido["cliente_id"][1:]) - 1

    # mmap lê só as páginas necessárias do cache, em vez de copiar 2 GB para animar uma conta.
    base = torch.load(CACHE / "tensores.pt", weights_only=True, map_location="cpu", mmap=True)
    salvo = torch.load(MODELOS / "gru.pt", weights_only=True, map_location="cpu")
    if salvo["configuracao"]["camadas"] != 2:
        raise ValueError("Este layout ilustra a arquitetura de duas camadas GRU. Adapte o desenho se mudar essa arquitetura.")
    modelo = criar_modelo("gru", **salvo["configuracao"]).eval()
    modelo.load_state_dict(salvo["estado"])
    corte = base["dias"] - 1
    ids = torch.tensor([conta])
    bruto_log = base["historico"][conta, corte - JANELA + 1:corte + 1].clone()
    sequencia = ((bruto_log - base["media_serie"]) / base["desvio_serie"]).unsqueeze(0)
    resumo = resumo_da_janela(base["historico"], base["cadastro"], base["idades"], ids, corte)
    resumo = (resumo - base["media_resumo"]) / base["desvio_resumo"]

    # 1. A GRU REAL PROCESSA UM DIA POR VEZ, REUTILIZANDO OS MESMOS PESOS
    memoria = torch.zeros(modelo.memoria.num_layers, 1, modelo.memoria.hidden_size)
    estados, portas = [], []
    for dia in range(JANELA):
        entrada = sequencia[:, dia:dia + 1]
        # As portas abaixo são as da primeira camada, calculadas com seus pesos reais.
        # A ordem dos três blocos no nn.GRU é: reset, atualização, candidato.
        entrada_linear = F.linear(entrada[:, 0], modelo.memoria.weight_ih_l0, modelo.memoria.bias_ih_l0)
        memoria_linear = F.linear(memoria[0], modelo.memoria.weight_hh_l0, modelo.memoria.bias_hh_l0)
        r_entrada, z_entrada, _ = entrada_linear.chunk(3, dim=1)
        r_memoria, z_memoria, _ = memoria_linear.chunk(3, dim=1)
        reset = torch.sigmoid(r_entrada + r_memoria).mean()
        atualizacao = torch.sigmoid(z_entrada + z_memoria).mean()
        portas.append(torch.stack([reset, atualizacao]))
        _, memoria = modelo.memoria(entrada, memoria)
        estados.append(memoria[:, 0].clone())

    # Confere que observar passo a passo produz o mesmo estado que o forward completo.
    _, memoria_completa = modelo.memoria(sequencia)
    torch.testing.assert_close(memoria, memoria_completa, atol=1e-5, rtol=1e-5)
    contexto = torch.cat([memoria[-1], resumo], dim=1)
    ativacao_densa = modelo.saida[1](modelo.saida[0](contexto))[0]
    logit = modelo.saida(contexto)
    risco = float(calibrar(logit, salvo["calibracao"])[0])
    if abs(risco - float(escolhido["risco_rede_neural_gru"])) > 0.0001:
        raise ValueError("A previsão da animação difere do CSV. Confira modelo, base e normalização.")
    inicio = date.fromisoformat(base["inicio"]) + timedelta(days=corte - JANELA + 1)
    return {
        "cliente_id": escolhido["cliente_id"], "referencia": escolhido["data_referencia"],
        "inicio_janela": inicio.isoformat(), "risco": risco, "logit": float(logit[0]),
        "estados": torch.stack(estados).clone(), "portas": torch.stack(portas).clone(),
        "uso": torch.expm1(bruto_log).round().long(), "densa": ativacao_densa.clone(),
        "arquitetura": descrever_modelo(modelo), "configuracao": salvo["configuracao"],
    }


def desenhar(observacao, quadros=192, fps=12):
    """Os deslocamentos e partículas são uma metáfora visual do fluxo de dados."""
    assets = PASTA / "assets"
    assets.mkdir(exist_ok=True)
    fundo, painel, borda = "#0c1320", "#121e30", "#283b54"
    branco, cinza = "#edf4ff", "#9aadc6"
    verde, azul, roxo, laranja = "#62e5bb", "#78baff", "#a995ff", "#ffc582"
    figura = Figure(figsize=(14.4, 8.1), dpi=100, facecolor=fundo)
    FigureCanvasAgg(figura)
    eixo = figura.add_axes([0, 0, 1, 1], xlim=(0, 1440), ylim=(810, 0))
    eixo.axis("off")

    def texto(x, y, conteudo, tamanho=11, cor=branco, **opcoes):
        return eixo.text(x, y, conteudo, fontsize=tamanho, color=cor,
                         fontfamily="DejaVu Sans", va="center", **opcoes)

    def caixa(x, y, largura, altura, cor=painel, contorno=borda, raio=18, alpha=1):
        patch = FancyBboxPatch((x, y), largura, altura, boxstyle=f"round,pad=0,rounding_size={raio}",
                               facecolor=cor, edgecolor=contorno, linewidth=1, alpha=alpha)
        eixo.add_patch(patch)
        return patch

    # 2. UM MAPA DA ARQUITETURA: ENTRADAS, DUAS GRUs, CAMADA DENSA E SAÍDA
    for x in range(40, 1440, 40):
        eixo.plot([x, x], [160, 780], color=borda, lw=0.35, alpha=0.14)
    texto(40, 32, "SAAS CHURN LAB  /  COMO A REDE FAZ UMA PREVISÃO", 9, verde, fontweight="bold")
    texto(40, 79, NOMES_MODELOS["gru"], 29, fontweight="bold")
    texto(40, 121, "Gated Recurrent Unit · Unidade Recorrente com Portas · Rede Neural Artificial recorrente", 11, cinza)
    caixa(1125, 38, 275, 96, contorno="#31594f")
    total = observacao["arquitetura"]["parametros_treinaveis"]
    texto(1262, 72, f"{total:,}".replace(",", "."), 25, verde, ha="center", fontweight="bold")
    texto(1262, 108, "parâmetros treináveis", 10, cinza, ha="center")
    status = texto(40, 179, "", 12, branco, fontweight="bold")
    data_atual = texto(1400, 179, "", 10, cinza, ha="right")

    posicoes = [40, 305, 580, 855, 1130]
    larguras = [224, 230, 230, 230, 270]
    for x, largura in zip(posicoes, larguras):
        caixa(x, 220, largura, 310)
    texto(60, 252, "Dados conhecidos", 14, fontweight="bold")
    texto(60, 285, observacao["cliente_id"] + " · conta sintética", 9, cinza)
    texto(60, 306, "11 variáveis por dia", 8, cinza)
    valores_uso = [texto(60, 328 + i * 36, "", 11) for i in range(4)]
    texto(60, 478, "Uso · adoção · suporte", 9, cinza)
    texto(60, 500, "Cobrança · recência", 9, cinza)

    mapa_memoria = LinearSegmentedColormap.from_list("memoria", [roxo, "#22334a", verde])
    mapa_densa = LinearSegmentedColormap.from_list("densa", ["#22334a", laranja])
    neuronios = observacao["configuracao"]["neuronios"]
    grades = []
    for indice, x in enumerate((305, 580, 855)):
        qtd = neuronios if indice < 2 else len(observacao["densa"])
        cols = 16
        linhas = math.ceil(qtd / cols)
        xs = [x + 32 + 11 * (i % cols) for i in range(qtd)]
        ys = [340 + 105 * (i // cols) / max(linhas - 1, 1) for i in range(qtd)]
        grade = eixo.scatter(xs, ys, c=[0.] * qtd, s=27 if qtd <= 128 else 12,
                             cmap=mapa_memoria if indice < 2 else mapa_densa,
                             vmin=-1 if indice < 2 else 0,
                             vmax=1 if indice < 2 else max(float(observacao["densa"].max()), 0.01),
                             linewidths=0)
        grades.append(grade)
        texto(x + 20, 252, f"GRU · camada {indice + 1}" if indice < 2 else "Camada densa", 14, fontweight="bold")
        texto(x + 20, 284, "Estado de memória h" if indice < 2 else "Memória + 58 indicadores", 9, cinza)
        texto(x + 20, 308, "Cores: valores reais" if indice < 2 else "Ativação ReLU", 9, verde if indice < 2 else laranja)
        parte = observacao["arquitetura"]["partes"][indice]
        texto(x + 20, 480, f"{parte['unidades']} " + ("unidades recorrentes" if indice < 2 else "neurônios"), 10, branco)
        texto(x + 20, 505, f"{parte['parametros']:,} parâmetros".replace(",", "."), 9, cinza)
    texto(1150, 252, "Risco de churn", 15, fontweight="bold")
    texto(1150, 284, "nos próximos 30 dias", 10, cinza)
    risco_texto = texto(1265, 363, "—", 39, verde, ha="center", fontweight="bold")
    texto(1265, 420, "Escore → calibração → risco", 9, cinza, ha="center")
    texto(1150, 480, "1 neurônio de saída", 10)
    texto(1150, 505, "129 parâmetros", 9, cinza)

    # As curvas representam a memória voltando ao próximo passo, não camadas extras.
    for x in (305, 580):
        seta = FancyArrowPatch((x + 190, 218), (x + 40, 218),
                               connectionstyle="arc3,rad=0.24", arrowstyle="-|>",
                               mutation_scale=12, color=roxo, linewidth=1.6, alpha=0.8)
        eixo.add_patch(seta)
    particulas = []
    for inicio, fim in ((264, 305), (535, 580), (810, 855), (1085, 1130)):
        eixo.add_patch(FancyArrowPatch((inicio + 3, 370), (fim - 3, 370), arrowstyle="-|>",
                                      mutation_scale=13, color=borda, linewidth=2))
        brilho = eixo.scatter([inicio + 5], [370], s=180, color=verde, alpha=0.1, linewidths=0)
        ponto = eixo.scatter([inicio + 5], [370], s=24, color=verde, linewidths=0)
        particulas.append((inicio, fim, brilho, ponto))

    eixo.plot([150, 150, 970, 970], [530, 560, 560, 530], color=azul, lw=1.3, ls=(0, (4, 4)))
    texto(560, 582, "58 indicadores: perfil da conta + médias e tendências do uso", 10, azul, ha="center")
    texto(1265, 568, "Uma previsão, sem certeza de cancelamento", 8, cinza, ha="center")

    # 3. LINHA DO TEMPO: CADA PASSO É UM DIA, E OS PESOS SÃO COMPARTILHADOS
    texto(40, 627, "90 DIAS OBSERVADOS", 9, verde, fontweight="bold")
    texto(1400, 627, "Os mesmos pesos são reutilizados em cada dia", 9, cinza, ha="right")
    eixo.plot([40, 1400], [659, 659], color=borda, lw=3)
    linha_tempo, = eixo.plot([40, 40], [659, 659], color=verde, lw=3)
    cursor = eixo.scatter([40], [659], s=60, color=branco, zorder=5)
    for dia in (0, 29, 59, 89):
        x = 40 + 1360 * dia / 89
        texto(x, 684, f"Dia {dia + 1}", 9, cinza, ha="center" if dia not in (0, 89) else ("left" if dia == 0 else "right"))

    caixa(40, 715, 1360, 59, contorno=borda, raio=12)
    texto(57, 736, "PORTAS DA GRU", 8, roxo, fontweight="bold")
    texto(57, 758, "Média da 1ª camada", 8, cinza)
    barras = []
    for x, titulo, cor in ((310, "Reset r · contexto anterior", roxo), (810, "Atualização z · memória preservada", verde)):
        texto(x, 735, titulo, 9, cor)
        caixa(x, 752, 230, 7, cor="#24354b", contorno="#24354b", raio=3)
        barra = caixa(x, 752, 1, 7, cor=cor, contorno=cor, raio=3)
        valor = texto(x + 244, 754, "", 9, cinza)
        barras.append((barra, valor))
    texto(40, 796, "Ativações reais de uma conta sintética. Partículas ilustram o fluxo. Exibimos o forward, sem backpropagation.", 8, cinza)
    texto(1400, 796, "Regressão Logística: referência comparada à parte", 8, cinza, ha="right")
    data_inicio = date.fromisoformat(observacao["inicio_janela"])

    def atualizar(quadro):
        fracao = quadro / (quadros - 1)
        dia = int(max(0., min(1., (fracao - 0.12) / 0.62)) * (JANELA - 1))
        final = max(0., min(1., (fracao - 0.76) / 0.12))
        estado = observacao["estados"][dia] if fracao >= 0.12 else torch.zeros_like(observacao["estados"][0])
        for camada in range(2):
            grades[camada].set_array(estado[camada].numpy())
        grades[2].set_array(observacao["densa"].numpy())
        grades[2].set_alpha(0.12 + 0.88 * final)
        uso = observacao["uso"][dia]
        for legenda, indice, artista in zip(("Usuários ativos", "Sessões", "Ações principais", "Dias sem uso"), (0, 1, 2, 9), valores_uso):
            artista.set_text(f"{legenda}: {int(uso[indice])}")
        status.set_text("1 / Observar o uso e o contexto" if fracao < 0.12 else
                        "2 / Atualizar a memória, um dia por vez" if fracao < 0.76 else
                        "3 / Combinar memória e indicadores para calcular o risco")
        data_atual.set_text(f"{data_inicio + timedelta(days=dia)}  ·  dia {dia + 1:02d}/90")
        for indice, (inicio, fim, brilho, ponto) in enumerate(particulas):
            progresso = (quadro / 11 + indice * 0.23) % 1
            x = inicio + 5 + (fim - inicio - 10) * progresso
            brilho.set_offsets([[x, 370]])
            ponto.set_offsets([[x, 370]])
            ativo = fracao >= 0.12 and (indice < 2 or final > 0)
            brilho.set_alpha(0.13 if ativo else 0)
            ponto.set_alpha(0.95 if ativo else 0)
        risco_texto.set_text(f"{observacao['risco'] * 100:.1f}%" if final > 0 else "—")
        risco_texto.set_alpha(0.25 + 0.75 * final if final > 0 else 0.4)
        posicao = 40 + 1360 * dia / 89
        linha_tempo.set_data([40, posicao], [659, 659])
        cursor.set_offsets([[posicao, 659]])
        for (barra, valor), abertura in zip(barras, observacao["portas"][dia]):
            barra.set_width(230 * float(abertura))
            valor.set_text(f"{float(abertura):.0%}")
        return []

    animacao = FuncAnimation(figura, atualizar, frames=quadros, interval=1000 / fps, blit=False)
    destino = assets / "rede-neural-gru.gif"
    temporario = assets / "rede-neural-gru.gerando.gif"
    print(f"Renderizando {quadros} quadros da Rede Neural Artificial (GRU)...", flush=True)
    animacao.save(temporario, writer=PillowWriter(fps=fps), dpi=100,
                  progress_callback=lambda quadro, total: print(f"GIF: {quadro + 1}/{total} quadros", flush=True)
                  if (quadro + 1) % 48 == 0 else None)
    temporario.replace(destino)
    atualizar(quadros - 1)
    figura.savefig(assets / "rede-neural-gru.png", dpi=100, facecolor=fundo)
    # GIF usa intervalos de 10 ms e pode juntar quadros idênticos. Registramos
    # a duração e a quantidade realmente gravadas, além dos valores solicitados.
    with Image.open(destino) as gif:
        quadros_gif = gif.n_frames
        duracao_ms = 0
        for quadro in range(quadros_gif):
            gif.seek(quadro)
            duracao_ms += gif.info.get("duration", 0)
    metadata = {k: observacao[k] for k in ("cliente_id", "referencia", "inicio_janela", "risco", "logit", "arquitetura")}
    metadata.update(nome_modelo=NOMES_MODELOS["gru"], descricao=DESCRICAO_GRU,
                    quadros_renderizados=quadros, quadros_gif=quadros_gif, fps_solicitado=fps,
                    duracao_segundos=duracao_ms / 1000, dimensoes=[1440, 810],
                    ativacoes="Estados reais calculados pelo nn.GRU treinado em modo eval; sem dropout.",
                    escopo="Forward de uma conta. Partículas e deslocamentos são recursos didáticos, não valores de pesos.",
                    previsao_conferida_com_csv=True)
    (assets / "rede-neural-gru.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"GIF pronto: {destino.stat().st_size / 1024**2:.2f} MiB", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quadros", type=int, default=192)
    parser.add_argument("--fps", type=int, default=12)
    args = parser.parse_args()
    torch.set_num_threads(4)
    inicio = time.perf_counter()
    desenhar(observar_rede(), args.quadros, args.fps)
    print(f"Tempo de geração da animação: {time.perf_counter() - inicio:.1f}s", flush=True)
