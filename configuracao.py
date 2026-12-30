"""As escolhas do experimento ficam aqui, em vez de espalhadas pelos scripts."""

from pathlib import Path

PASTA = Path(__file__).resolve().parent
DADOS = PASTA / "dados"
CACHE = PASTA / "cache"
MODELOS = PASTA / "modelos"
RESULTADOS = PASTA / "resultados"

SEMENTE = 42
CLIENTES = 120_000
DIAS = 365
JANELA = 90
HORIZONTE = 30
PASSO = 30

# Os identificadores curtos ficam nos arquivos internos. Nas apresentações,
# usamos nomes completos para deixar explícita a técnica de cada candidato.
NOMES_MODELOS = {
    "logistica": "Regressão Logística",
    "gru": "Rede Neural Artificial (GRU)",
}
DESCRICAO_GRU = (
    "GRU significa Gated Recurrent Unit (Unidade Recorrente com Portas). "
    "É uma arquitetura de Rede Neural Artificial recorrente, usada para analisar "
    "sequências mantendo um estado de memória."
)

# Os rótulos do treino precisam terminar antes de começar a validação.
# O mesmo cuidado vale entre a validação e o teste.
FIM_TREINO = 224
INICIO_VALIDACAO = 225
FIM_VALIDACAO = 284
INICIO_TESTE = 285

PLANOS = ("essencial", "profissional", "empresarial")
SEGMENTOS = ("agencia", "consultoria", "tecnologia", "servicos")
COLUNAS_USO = (
    "usuarios_ativos", "sessoes", "acoes_principais", "minutos_uso",
    "recursos_usados", "integracoes_ativas", "chamados_abertos",
    "chamados_resolvidos", "falhas_pagamento", "dias_desde_ultimo_uso",
    "nunca_usou",
)


def criar_pastas():
    for pasta in (DADOS, CACHE, MODELOS, RESULTADOS):
        pasta.mkdir(parents=True, exist_ok=True)
