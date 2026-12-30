"""Regressão Logística e Rede Neural Artificial GRU: dois modelos independentes.

GRU = Gated Recurrent Unit, ou Unidade Recorrente com Portas.
É uma arquitetura de rede neural artificial recorrente para analisar sequências.
Os dois candidatos estimam churn nos próximos 30 dias.
"""

import sys

import torch
from torch import nn

# Neste Windows com Python 3.15, o caminho cuDNN da GRU encerrou o processo
# com erro nativo após o backward. A GRU nativa do PyTorch passou pelo mesmo
# teste e continua usando CUDA. Isso evita mudar o Python global do computador.
if sys.platform == "win32" and sys.version_info[:2] == (3, 15):
    torch.backends.cudnn.enabled = False


class RegressaoLogistica(nn.Module):
    """Regressão Logística: um peso por indicador e um viés, sem camadas ocultas."""

    def __init__(self, entradas, **_):
        super().__init__()
        # **_ recebe as opções exclusivas da GRU que a função de criação compartilha.
        # A regressão não usa essas opções: ela só precisa da quantidade de entradas.
        # Com 58 entradas, nn.Linear aprende 58 pesos e um viés: 59 parâmetros.
        self.saida = nn.Linear(entradas, 1)

    def forward(self, sequencia, resumo):
        # resumo: [quantidade de contas no lote, 58 indicadores].
        # A saída é um LOGIT, que pode ser negativo ou maior que 1.
        # BCEWithLogitsLoss inclui a sigmoid durante o cálculo do erro.
        # Na previsão, a função calibrar converte os logits em probabilidades.
        # squeeze(1) troca [lote, 1] por [lote], para combinar com os rótulos.
        return self.saida(resumo).squeeze(1)


class RedeTemporal(nn.Module):
    """Rede Neural Artificial recorrente com GRU (Gated Recurrent Unit).

    A rede lê os dias em ordem; uma camada densa combina memória e indicadores.

    Configuração padrão: 11 variáveis diárias, 58 indicadores, duas camadas
    GRU de 128 unidades, camada densa de 128 neurônios e uma saída.
    São 177.281 parâmetros treináveis, não 177.281 neurônios.

    Em uma camada GRU: 3*h*entradas + 3*h*h + 6*h parâmetros.
    O fator 3 vem das três transformações internas; 6*h são dois vieses
    por transformação, conforme a implementação do nn.GRU no PyTorch.
    Os mesmos pesos são reutilizados nos 90 passos do histórico.
    """

    def __init__(self, entradas, variaveis_diarias, neuronios=128, camadas=2):
        super().__init__()
        # GRU = Gated Recurrent Unit, ou Unidade Recorrente com Portas.
        # batch_first=True significa: [lote, dias, variáveis], nessa ordem.
        # neuronios é o tamanho da memória, não a quantidade de clientes.
        self.memoria = nn.GRU(variaveis_diarias, neuronios, num_layers=camadas,
                             batch_first=True, dropout=0.15 if camadas > 1 else 0.)
        self.saida = nn.Sequential(
            nn.Linear(neuronios + entradas, 128),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 1),
        )

    def forward(self, sequencia, resumo):
        # sequencia: [lote, 90 dias, 11 variáveis diárias].
        # A GRU devolve todas as saídas e a memória final. Aqui só usamos a segunda.
        _, memoria = self.memoria(sequencia)
        # memoria: [camadas, lote, neuronios]. memoria[-1] pega a última camada,
        # já depois de observar os 90 dias. O resumo acrescenta o contexto da conta.
        contexto = torch.cat([memoria[-1], resumo], dim=1)
        return self.saida(contexto).squeeze(1)


def criar_modelo(nome, entradas, variaveis_diarias, neuronios=128, camadas=2):
    classe = RegressaoLogistica if nome == "logistica" else RedeTemporal
    if nome not in ("logistica", "gru"):
        raise ValueError(f"Modelo desconhecido: {nome}")
    return classe(entradas=entradas, variaveis_diarias=variaveis_diarias,
                  neuronios=neuronios, camadas=camadas)


def descrever_modelo(modelo):
    """Conte os parâmetros de verdade; a descrição acompanha mudanças de tamanho."""
    if isinstance(modelo, RegressaoLogistica):
        partes = [{"parte": "saida_linear", "unidades": 1,
                   "parametros": sum(p.numel() for p in modelo.parameters())}]
    else:
        partes = []
        for camada in range(modelo.memoria.num_layers):
            nomes = (f"weight_ih_l{camada}", f"weight_hh_l{camada}",
                     f"bias_ih_l{camada}", f"bias_hh_l{camada}")
            partes.append({"parte": f"gru_camada_{camada + 1}", "unidades": modelo.memoria.hidden_size,
                           "parametros": sum(getattr(modelo.memoria, n).numel() for n in nomes)})
        for nome, camada in modelo.saida.named_children():
            if isinstance(camada, nn.Linear):
                partes.append({"parte": f"densa_{nome}", "unidades": camada.out_features,
                               "parametros": sum(p.numel() for p in camada.parameters())})
    return {"parametros_treinaveis": sum(p.numel() for p in modelo.parameters() if p.requires_grad),
            "partes": partes}
