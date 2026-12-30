"""Crie um GIF didático da Rede Neural Artificial GRU usando ativações reais.

O PyTorch calcula os estados da rede. O Pillow desenha os neurônios e grava o GIF.
A animação mostra uma previsão (forward), e não uma sessão de treinamento.
"""

import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path
import time
from datetime import date, timedelta
from itertools import islice

import torch
from matplotlib import get_data_path
from PIL import Image, ImageColor, ImageDraw, ImageFont, ImageSequence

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
    estados = []
    for dia in range(JANELA):
        entrada = sequencia[:, dia:dia + 1]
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
        "estados": torch.stack(estados).clone(),
        "uso": torch.expm1(bruto_log).round().long(), "densa": ativacao_densa.clone(),
        "arquitetura": descrever_modelo(modelo), "configuracao": salvo["configuracao"],
    }


# A rede tem centenas de unidades. Desenhamos uma amostra fixa para que o leitor
# consiga seguir uma conexão de uma ponta à outra, inclusive durante o movimento.
CORES = ("#62CAFF", "#65E5CA", "#B6A1FF", "#FFC67A", "#FF93AA")
FUNDO = "#0B1222"
CLARO = "#F2F6FF"
TEXTO = "#B5C5DB"
X = (219, 471, 723, 975, 1245)
LARGURA, ALTURA = 1440, 830
ENTRADAS = ((0, "Usuários ativos"), (1, "Sessões"), (2, "Ações principais"),
            (6, "Chamados abertos"), (9, "Dias sem uso"))


def misturar(inicio, fim, fracao):
    a, b = ImageColor.getrgb(inicio), ImageColor.getrgb(fim)
    return tuple(round(x + (y - x) * fracao) for x, y in zip(a, b))


@lru_cache(maxsize=None)
def fonte(tamanho, estilo="normal"):
    # As fontes do Matplotlib acompanham o projeto em Windows, macOS e Linux.
    arquivos = {"normal": "DejaVuSans.ttf", "forte": "DejaVuSans-Bold.ttf",
                "mono": "DejaVuSansMono.ttf"}
    caminho = Path(get_data_path()) / "fonts" / "ttf" / arquivos[estilo]
    return ImageFont.truetype(str(caminho), tamanho)


def escrever(d, x, y, frase, tamanho=20, cor=CLARO, estilo="normal", ancora="lm"):
    d.text((x, y), frase, fill=cor, font=fonte(tamanho, estilo), anchor=ancora)


def circulo(d, x, y, raio, **opcoes):
    d.ellipse((x - raio, y - raio, x + raio, y + raio), **opcoes)


def posicoes(qtd, x, passo):
    return [(x, int(374 + (i - (qtd - 1) / 2) * passo)) for i in range(qtd)]


def fundo_da_rede(obs, colunas):
    imagem = Image.new("RGB", (LARGURA, ALTURA), FUNDO)
    d = ImageDraw.Draw(imagem)
    for y in range(ALTURA):
        d.line((0, y, LARGURA, y), fill=misturar("#101D32", "#080E1C", y / ALTURA))
    escrever(d, 50, 32, "SAAS CHURN LAB   /   PYTORCH", 16, CORES[0], "mono")
    escrever(d, 48, 87, NOMES_MODELOS["gru"], 43, estilo="forte")
    escrever(d, 51, 132, "Gated Recurrent Unit  ·  Unidade Recorrente com Portas", 21, TEXTO)
    total = obs["arquitetura"]["parametros_treinaveis"]
    escrever(d, 1388, 73, f"{total:,}".replace(",", "."), 32, CLARO, "mono", "rm")
    escrever(d, 1388, 116, "parâmetros treináveis", 18, TEXTO, ancora="rm")
    d.line((50, 156, 1390, 156), fill="#304059")
    # Uma única malha contínua deixa visível que cada unidade recebe várias entradas.
    for x in range(65, 1390, 26):
        for y in range(245, 545, 26):
            d.point((x, y), fill="#33415B")
    for i, (nome, detalhe) in enumerate(zip(
        ("Entrada", "GRU 1", "GRU 2", "Camada densa", "Saída"),
        ("11 sinais por dia", *[f"{p['unidades']} unidades" for p in obs["arquitetura"]["partes"][:2]],
         f"{len(obs['densa'])} neurônios", "1 neurônio"))):
        escrever(d, X[i], 187, nome, 26, CORES[i], "forte", "mm")
        escrever(d, X[i], 216, detalhe, 18, TEXTO, ancora="mm")
    # Desenhar os fios em resolução dupla suaviza as diagonais.
    fios = Image.new("RGBA", (LARGURA * 2, ALTURA * 2))
    f = ImageDraw.Draw(fios)
    for i, (origem, destino) in enumerate(zip(colunas, colunas[1:])):
        for j, (x, y) in enumerate(origem):
            for k, (u, v) in enumerate(destino):
                cor = misturar(CORES[i], CORES[i + 1], 0.6)
                f.line((2*x, 2*y, 2*u, 2*v), fill=(*cor, 166 if (j + k) % 3 == 0 else 90), width=2)
    # As setas voltam à própria camada: a memória de hoje segue para amanhã.
    for i in (1, 2):
        x, y = colunas[i][0]
        f.arc((2*(x-36), 2*(y-27), 2*(x+1), 2*(y+4)), 50, 331,
              fill=CORES[i], width=3)
        f.polygon([(2*(x-1), 2*(y-10)), (2*(x-10), 2*(y-14)),
                   (2*(x-4), 2*(y-19))], fill=CORES[i])
    imagem = Image.alpha_composite(imagem.convert("RGBA"), fios.resize(imagem.size, Image.Resampling.LANCZOS)).convert("RGB")
    d = ImageDraw.Draw(imagem)
    # Entrada paralela da camada densa, independente dos neurônios recorrentes.
    y_densa = colunas[3][-1][1]
    d.line((808, 548, X[3], 548, X[3], y_densa + 18), fill=CORES[3], width=2)
    d.polygon([(X[3], y_densa + 12), (X[3]-5, y_densa + 22), (X[3]+5, y_densa + 22)], fill=CORES[3])
    escrever(d, 793, 548, "+ 58 indicadores da conta", 19, CORES[3], ancora="rm")
    d.rounded_rectangle((42, 583, 1398, 783), radius=20, fill="#142235", outline="#364961", width=1)
    escrever(d, 51, 807, "Uma amostra das unidades  ·  Brilho indica intensidade  ·  Pulsos ilustram o fluxo", 17, TEXTO)
    escrever(d, 1390, 807, obs["cliente_id"] + "  /  CONTA SINTÉTICA", 16, TEXTO, "mono", "rm")
    return imagem


def desenhar(obs, quadros=300, fps=10):
    """Conte uma previsão em cinco cenas. Cada cena tem tempo para leitura."""
    if quadros < 5 or not 1 <= fps <= 100:
        raise ValueError("Use pelo menos cinco quadros e um FPS de 1 a 100.")
    assets = PASTA / "assets"
    assets.mkdir(exist_ok=True)
    estados, densa = obs["estados"], obs["densa"]
    quantidades = [5, min(7, estados.size(-1)), min(7, estados.size(-1)), min(5, len(densa)), 1]
    colunas = [posicoes(n, x, passo) for n, x, passo in zip(quantidades, X, (54, 39, 39, 54, 0))]
    indices = [torch.linspace(0, total-1, steps=n).round().long()
               for total, n in zip((estados.size(-1), estados.size(-1), len(densa)), quantidades[1:4])]
    fundo = fundo_da_rede(obs, colunas)
    risco = f"{obs['risco']:.1%}".replace(".", ",")
    cenas = [
        ("O que aconteceu hoje?",
         "A conta gera 11 sinais por dia. À esquerda, veja cinco deles em valores originais.",
         "A rede recebe esses sinais normalizados, desde o primeiro dia da janela."),
        ("O que guardar de ontem?",
         "A primeira GRU combina os sinais de hoje com a memória que veio de ontem.",
         "A porta de atualização regula quanto da memória anterior continua no estado de hoje."),
        ("Como o histórico vira um resumo?",
         "A segunda GRU recebe o estado da primeira e atualiza sua própria memória, dia após dia.",
         "Ao fim de 90 dias, seus 128 valores de memória resumem a sequência da conta."),
        ("Como o perfil entra na previsão?",
         "A rede junta os 128 valores finais de memória a 58 indicadores, como plano e tendência de uso.",
         "Os 186 valores alimentam a camada densa. A função ReLU mantém suas respostas positivas."),
        ("Qual é o risco de cancelamento?",
         "Um neurônio combina as respostas da camada densa em um escore. A calibração o converte em risco.",
         f"Para a conta {obs['cliente_id']}, a rede estima {risco} de chance de cancelamento nos próximos 30 dias."),
    ]
    inicio = date.fromisoformat(obs["inicio_janela"])
    # Normalizamos só o brilho para o desenho. A previsão usa o modelo original.
    uso = obs["uso"]
    escala = uso.amax(dim=0).clamp_min(1)
    intens_densa = densa / densa.max().clamp_min(0.001)
    quadros_gif = []
    for q in range(quadros):
        pos = 5 * q / quadros
        etapa = int(pos)
        # As duas GRUs trabalham em cada dia. O foco muda de camada na metade
        # do histórico, sem simular duas passagens independentes pela janela.
        dia = round(min(1., max(0., (pos-1) / 2)) * (JANELA-1))
        imagem = fundo.copy()
        d = ImageDraw.Draw(imagem)
        destaque = CORES[etapa]
        for i, pontos in enumerate(colunas[:-1]):
            if (i < 2 and etapa in (1, 2)) or (i == 2 and etapa == 3) or (i == 3 and etapa == 4):
                destino = colunas[i+1]
                for j, (x, y) in enumerate(pontos):
                    u, v = destino[(2*j + q//16) % len(destino)]
                    t = ((q % 16) / 16 + j / len(pontos)) % 1
                    px, py = x + (u-x)*t, y + (v-y)*t
                    cauda = max(0., t-0.09)
                    d.line((x + (u-x)*cauda, y + (v-y)*cauda, px, py),
                           fill=misturar(FUNDO, CORES[i+1], 0.75), width=2)
                    circulo(d, px, py, 3, fill=CORES[i+1])
        for i, pontos in enumerate(colunas):
            for j, (x, y) in enumerate(pontos):
                if i == 0:
                    k, rotulo = ENTRADAS[j]
                    valor = int(uso[dia, k])
                    intensidade = float(uso[dia, k] / escala[k])
                    escrever(d, x-22, y, f"{rotulo}  {valor}", 17, TEXTO, ancora="rm")
                elif i < 3:
                    intensidade = float(estados[dia, i-1, indices[i-1][j]].abs()) if etapa >= 1 else 0.
                elif i == 3:
                    intensidade = float(intens_densa[indices[2][j]]) if etapa >= 3 else 0.
                else:
                    intensidade = float(etapa == 4)
                raio = 33 if i == 4 else 12
                cor = CORES[i]
                circulo(d, x, y, raio+6, fill=misturar(FUNDO, cor, 0.17 if i == etapa else 0.08))
                circulo(d, x, y, raio, fill=misturar(FUNDO, cor, 0.19 + 0.77 * intensidade), outline=cor, width=2)
                if i == 4:
                    escrever(d, x, y, "p", 30, FUNDO if etapa == 4 else cor, "forte", "mm")
        escrever(d, X[-1], 444, risco if etapa == 4 else "Risco em 30 dias",
                 39 if etapa == 4 else 19, CORES[-1], "forte", "mm")
        if etapa == 4:
            escrever(d, X[-1], 486, "nos próximos 30 dias", 18, TEXTO, ancora="mm")
        titulo, linha1, linha2 = cenas[etapa]
        escrever(d, 72, 612, f"ETAPA 0{etapa+1} / 05", 17, destaque, "mono")
        data = (inicio + timedelta(days=dia)).strftime("%d/%m/%Y")
        escrever(d, 1362, 612, f"DIA {dia+1:02d} / {JANELA}   ·   {data}", 18, TEXTO, "mono", "rm")
        escrever(d, 71, 658, titulo, 33, CLARO, "forte")
        escrever(d, 72, 708, linha1, 21, CLARO)
        escrever(d, 72, 743, linha2, 21, TEXTO)
        for i in range(5):
            x = 73 + 260*i
            d.line((x, 767, x+245, 767), fill=CORES[i] if i <= etapa else "#304158", width=3)
        if q == quadros-1:
            imagem.save(assets / "rede-neural-gru.png")
        # Uma paleta comum evita que fundo e cores oscilem entre quadros.
        if q == 0:
            paleta = imagem.quantize(colors=240)
        quadros_gif.append(imagem.quantize(palette=paleta, dither=Image.Dither.NONE))

    destino = assets / "rede-neural-gru.gif"
    temporario = assets / "rede-neural-gru.gerando.gif"
    quadros_gif[0].save(temporario, save_all=True, append_images=quadros_gif[1:], loop=0,
                      duration=round(100 / fps) * 10, optimize=True, disposal=1)
    with Image.open(temporario) as gif:
        gravados = gif.n_frames
        duracao = sum(frame.info["duration"] for frame in ImageSequence.Iterator(gif))
    temporario.replace(destino)
    metadata = {k: obs[k] for k in ("cliente_id", "referencia", "inicio_janela", "risco", "logit", "arquitetura")}
    metadata.update(nome_modelo=NOMES_MODELOS["gru"], descricao=DESCRICAO_GRU,
                    quadros_renderizados=quadros, quadros_gif=gravados, fps_solicitado=fps,
                    duracao_segundos=duracao/1000, dimensoes=[LARGURA, ALTURA],
                    etapas=[cena[0] for cena in cenas], unidades_visiveis=quantidades,
                    ativacoes="Brilho proporcional ao módulo do estado nas GRUs e à saída ReLU na camada densa.",
                    escopo="Previsão com unidades amostradas. Conexões esquemáticas e pulsos ilustram o fluxo.",
                    previsao_conferida_com_csv=True)
    (assets / "rede-neural-gru.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"GIF pronto: {destino.stat().st_size / 1024**2:.2f} MiB", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quadros", type=int, default=300)
    parser.add_argument("--fps", type=int, default=10)
    args = parser.parse_args()
    torch.set_num_threads(4)
    inicio = time.perf_counter()
    desenhar(observar_rede(), args.quadros, args.fps)
    print(f"Tempo de geração da animação: {time.perf_counter() - inicio:.1f}s", flush=True)
