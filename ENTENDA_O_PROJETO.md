# Um guia para entender o projeto, não só executar

Comece por este arquivo. Você não precisa compreender o monitoramento da placa ou o HTML para entender o aprendizado dos modelos.

Quando os materiais mencionarem os modelos, os nomes são **Regressão Logística** e **Rede Neural Artificial (GRU)**. **GRU = Gated Recurrent Unit (Unidade Recorrente com Portas)**, uma arquitetura de rede neural artificial recorrente para analisar sequências.

Os arquivos numerados e `executar.py` são os pontos de execução. Arquivos como `modelos.py`, `dados.py` e `avaliacao.py` definem peças que os scripts importam; rodá-los sozinhos não inicia o treinamento.

## 1. O que estamos tentando descobrir?

Imagine que hoje é uma data dentro da base. Temos uma conta empresarial ativa e sabemos como ela usou o SaaS até hoje. Queremos estimar a chance de sua assinatura encerrar sem renovação nos próximos 30 dias.

- **Entradas, ou features:** informações que já conhecemos sobre a conta e seu uso.
- **Alvo, ou rótulo:** o que realmente aconteceu nos 30 dias seguintes. É 1 para churn e 0 para ausência de churn nesse horizonte.
- **Previsão:** um risco entre 0 e 1 produzido pelo modelo.

O encerramento futuro é conhecido no histórico retrospectivo para ensinar e avaliar o modelo. Ao pontuar as contas na última data da base, esse futuro ainda não é observado; por isso essas previsões não recebem um rótulo artificial de zero.

Uma previsão de 0,20 significa risco estimado de 20% naquele horizonte. Não significa que o modelo acertou 20% dos clientes, nem que a empresa com certeza vai cancelar.

## 2. Por que os dados têm três CSVs?

Abra as versões pequenas em `exemplos/` primeiro. Elas têm somente 20 contas, para você conseguir inspecionar sem abrir milhões de linhas no Excel.

**clientes.csv** responde quem é a conta: plano, segmento, licenças, mensalidade e cadastro. **uso_diario.csv** registra o que aconteceu a cada dia. **assinaturas.csv** registra quando a assinatura começou ou encerrou.

São arquivos separados porque o cadastro tem uma linha por conta; o uso tem muitas linhas por conta; os eventos de assinatura têm outra frequência. `cliente_id` permite juntar as informações. Esse identificador nunca vira feature: não queremos que o modelo decore o nome da conta.

O script `1_gerar_dados.py` cria o cenário. Ele usa `torch.rand`, `torch.randn`, `torch.poisson`, `torch.binomial` e operações em tensores. O laço percorre os dias, enquanto o PyTorch calcula o comportamento das 120 mil contas em conjunto.

Afinidade e insatisfação são variáveis internas do simulador. Elas ajudam a produzir comportamentos correlacionados, mas são escondidas do modelo. O cancelamento continua probabilístico: contas parecidas podem ter destinos diferentes. Essa é uma simulação didática, não uma reprodução estatística comprovada de empresas reais.

## 3. O que é uma janela de 90 dias?

Para prever numa data, pegamos os 90 dias que terminam nela. Não pegamos os 90 dias posteriores.

Cada janela tem três dimensões:

```text
[contas do lote, dias observados, variáveis por dia]
[4096,           90,             11]
```

Na configuração usada neste notebook, trabalhamos com até 4.096 contas por lote. Para cada uma, existem 90 linhas diárias com 11 variáveis. Os 4.096 clientes do lote não são a quantidade total da base. O último lote pode ser menor; outras GPUs podem precisar de um lote reduzido para caber na memória.

O `DataLoader` entrega esses lotes. Em `dados.py`, `JanelasChurn` localiza o histórico correspondente a cada conta e data de referência. As janelas são buscadas quando necessárias, sem gravar todas as combinações de 90 dias como uma gigantesca cópia dos dados.

Os indicadores resumidos incluem último valor, médias de 7/30/90 dias, tendência semanal e perfil da assinatura. No total são **58 indicadores**. A lista exata está em `DICIONARIO_DADOS.md` e em `nomes_resumo()`.

## 4. Como entra o último uso?

Se a conta usou a plataforma hoje, a recência é zero. Se usou pela última vez há dez dias, é dez. O contador é recalculado para cada data histórica; não usamos a última atividade do ano inteiro para prever o que aconteceria meses antes.

Esse dado entra junto com as outras features. O modelo também pode observar que existem poucas ações, menos usuários ativos, integração abandonada ou problemas de pagamento. Dias sem uso não equivalem automaticamente a churn.

`nunca_usou` distingue uma conta sem qualquer atividade observada. Nesses casos, não existe data de último uso; o contador interno usa tempo desde cadastro como proxy e o CSV final de previsões deixa a data/recência real vazias.

## 5. Por que transformar e normalizar os números?

Uma empresa pode ter 3 licenças e outra 80. Minutos de uso podem ser muito maiores que quantidade de chamados. Se deixarmos as escalas muito diferentes, o treinamento pode ficar mais difícil.

Primeiro usamos `log1p`, que calcula `log(1 + valor)` e aceita zero. Isso comprime valores grandes sem mudar sua ordem. Depois padronizamos com média e desvio:

```text
valor_padronizado = (valor_transformado - media_do_treino) / desvio_do_treino
```

As médias semanais e mensais dos indicadores são calculadas na escala log-transformada. Portanto, seu valor no tensor não é a média bruta que você veria somando as contagens do CSV. O CSV original preserva as contagens.

A média e o desvio são aprendidos somente no treino. A validação e o teste usam essas mesmas estatísticas. Olhar os dados futuros para decidir a normalização seria dar informação extra ao experimento.

## 6. Por que temos Regressão Logística e Rede Neural Artificial (GRU)?

Abra `modelos.py`. As duas classes herdam de `nn.Module`, que é a base dos modelos do PyTorch.

**`__init__` monta as peças. `forward` explica o caminho que os dados fazem por essas peças.** O PyTorch encontra os parâmetros treináveis automaticamente.

Na regressão logística, `nn.Linear(58, 1)` aprende 58 pesos e um viés. Seu cálculo se parece com:

```text
escore = peso_1 * indicador_1 + ... + peso_58 * indicador_58 + vies
probabilidade = sigmoid(escore)
```

Por ser usada para prever uma classe 0/1, é uma classificação, apesar do nome "regressão". Ela funciona sozinha; não precisa da GRU.

**A Rede Neural Artificial usa a arquitetura GRU: Gated Recurrent Unit, ou Unidade Recorrente com Portas.** Ela percorre os dias mantendo uma memória do histórico. Suas portas controlam o que atualizar ou deixar de lado. A memória é um vetor aprendido, não uma lista textual de lembranças.

No projeto, `nn.GRU` recebe `[lote, 90, 11]`. Sua memória final tem formato `[camadas, lote, neuronios]`. Pegamos a memória final da última camada e a combinamos com os 58 indicadores. Uma pequena rede transforma isso em um escore por conta.

Essa comparação verifica se a complexidade adicional trouxe ganho. Como a GRU também tem uma saída não linear, o experimento não prova isoladamente que qualquer melhora veio apenas da memória temporal.

### Quantos neurônios e parâmetros existem?

Uma unidade processa informações. Um parâmetro é um número ajustado pelo treinamento, como peso ou viés. Uma unidade recorrente GRU tem mecanismos internos diferentes de um neurônio denso simples, então é melhor descrever as camadas separadamente.

| Parte | Unidades | Parâmetros treináveis |
|---|---:|---:|
| GRU, primeira camada | 128 recorrentes | 54.144 |
| GRU, segunda camada | 128 recorrentes | 99.072 |
| Camada densa intermediária | 128 neurônios | 23.936 |
| Saída | 1 neurônio | 129 |
| Total | | **177.281** |

Para a primeira GRU, com 11 entradas e memória de tamanho 128, a conta é `3 × 128 × 11 + 3 × 128 × 128 + 6 × 128 = 54.144`. Na segunda camada, a entrada já tem 128 valores. A camada densa recebe 128 valores da memória mais 58 indicadores, ou seja, 186 entradas: `186 × 128 + 128 = 23.936`. A saída tem `128 × 1 + 1 = 129`.

Os 90 dias não criam 90 conjuntos de pesos. A rede reutiliza os mesmos parâmetros em cada passo. Já os 58 indicadores são entradas, não 58 camadas. A regressão logística tem somente `58 + 1 = 59` parâmetros.

O script calcula essa contagem automaticamente e a imprime ao começar o treino. Se você mudar o tamanho da memória ou o número de camadas, a contagem exibida acompanha a alteração.

## 7. O que acontece no treinamento?

Leia o laço principal de `3_treinar_modelos.py`. Ele segue a mesma ideia dos seus exemplos do tutorial:

1. **Forward:** o modelo recebe entradas e calcula os escores.
2. **Erro:** `BCEWithLogitsLoss` compara os escores com os rótulos.
3. **Limpeza:** `zero_grad` evita acumular gradientes de lotes anteriores.
4. **Backward:** o autograd calcula como os pesos influenciaram o erro.
5. **Atualização:** o otimizador altera os pesos usando os gradientes.

Aqui a limpeza acontece antes do forward, o que também é válido. Ambos os modelos usam `backward()`. Na GRU, o cálculo dos gradientes atravessa os passos da sequência.

Um **logit** é o escore antes de virar probabilidade. Pode ser negativo ou maior que 1. Não colocamos sigmoid na última camada porque `BCEWithLogitsLoss` já combina essa transformação com o cálculo do erro de forma numericamente estável. Na inferência, `calibrar` converte o escore em risco.

**Época** é uma passagem pelos exemplos do treino. **Lote** é um grupo de exemplos processado por vez. Mais épocas não garantem melhor resultado: o modelo pode começar a decorar o passado.

`AdamW` é o otimizador escolhido. `Dropout` desliga aleatoriamente parte das ativações durante o treino para reduzir dependência excessiva de caminhos específicos. `modelo.eval()` desativa esse comportamento na avaliação.

Como os cancelamentos são menos frequentes, `pos_weight` aumenta o peso desses exemplos no erro. Isso ajuda o aprendizado, mas pode distorcer a escala das probabilidades. Por isso ajustamos uma calibração com a validação antes de olhar o teste.

O `GradScaler` e o contexto `autocast` aparecem para permitir o experimento opcional com precisão mista. No modo padrão estão desabilitados; nesse caso o cálculo segue em float32. O controle de gradientes evita atualizações exageradas.

## 8. Treino, validação e teste têm papéis diferentes

**Treino** altera os pesos. **Validação** escolhe a melhor época, ajusta calibração e limiar, e compara os candidatos. **Teste** mede o resultado final num período posterior.

O rótulo olha 30 dias para a frente. Por isso deixamos intervalos entre os períodos: o horizonte do treino precisa terminar antes das referências da validação, e o da validação antes do teste.

Uma conta pode aparecer em mais de uma referência. Isso corresponde à pergunta "como prever o risco futuro da minha base existente?". Não equivale a testar empresas inteiramente desconhecidas. As observações repetidas também não são independentes.

## 9. Como ler o terminal e o painel?

Uma linha de treinamento mostra nome do modelo, época, erro do treino, AP da validação e duração do treino daquela época.

**Erro menor** significa que a função de perda melhorou nos exemplos de treino. Isso, sozinho, não comprova previsão melhor no futuro. O erro ponderado também não é uma porcentagem de acerto.

**AP / PR** avalia a priorização dos casos positivos. Compare com a taxa de churn. Num exemplo didático com churn de 5%, um modelo que dá o mesmo risco para todos tem AP de 0,05. Um AP de 0,15 pode ser útil; ele não significa "15% de acurácia".

**ROC AUC** mede a capacidade de ordenar positivos acima de negativos. **Brier** e **log loss** avaliam as probabilidades; menor é melhor. **Recall** mostra a fração dos cancelamentos identificados no limiar escolhido. **Precisão** mostra a fração dos alertas que eram cancelamentos reais.

**Limiar** transforma risco em alerta. Não usamos obrigatoriamente 50%: o script escolhe um corte pelo F1 na validação. Esse corte não é apresentado como uma decisão ótima de lucro.

**Top 100** simula uma capacidade de investigação: se contatarmos as cem contas com maior risco em cada data, quantas realmente cancelariam? Isso mede priorização. Não demonstra quantas seriam salvas pela intervenção.

No painel, "sinais observados" são descrições como queda nas ações ou duas semanas sem uso. Não são uma explicação causal nem uma decomposição matemática do risco da rede.

## 10. Como saber se a NVIDIA trabalhou?

Confira `resultados/gpu_gru.csv`: utilização, memória, temperatura e potência foram lidas do driver. `benchmark.json` compara a mesma arquitetura e o mesmo lote na CPU e na GPU, excluindo geração e leitura dos CSVs.

Memória ocupada e utilização são métricas diferentes. Um pico de 100% não prova utilização constante nem 100% do desempenho teórico da placa. A média amostrada inclui pausas de validação e movimentação de dados.

Os 177.281 parâmetros em float32 ocupam cerca de **0,68 MiB**, mas os pesos são só uma parte da memória. O histórico denso de 120 mil contas ocupa aproximadamente **1,8 GiB**. Durante o treino também guardamos ativações dos 90 passos, gradientes e estados do otimizador. Por isso a placa pode ocupar vários gigabytes mesmo com uma rede relativamente pequena. A memória cresce bastante com o tamanho do lote.

No seu Gerenciador de Tarefas, a NVIDIA aparece como GPU 1. No PyTorch ela é `cuda:0`, porque essa numeração considera os dispositivos CUDA disponíveis; a Intel integrada não entra nessa lista.

A GRU nativa do PyTorch é usada neste Windows/Python 3.15 por uma incompatibilidade observada com cuDNN. Ela continua usando CUDA. Esse detalhe está documentado para que o desempenho medido seja reproduzido com o mesmo caminho de execução.

## Uma ordem de estudo que evita se perder

Antes da leitura, veja `assets/rede-neural-gru.gif`. Ele mostra o forward da **Rede Neural Artificial (GRU)** em uma conta sintética: entrada diária, atualização da memória, união com 58 indicadores e risco final. Nas colunas GRU, cada círculo representa uma unidade selecionada. Quanto mais intenso o brilho, maior o valor absoluto do estado real dessa unidade. As setas curvas indicam a memória que passa ao próximo dia. Os pulsos ilustram o fluxo pelas conexões. A **Regressão Logística** não é uma camada dessa rede: é o outro candidato do experimento.

1. Abra os três CSVs pequenos em `exemplos/` e localize uma mesma conta nos três.
2. Leia `configuracao.py` e `modelos.py`.
3. Leia o laço de treinamento em `3_treinar_modelos.py`.
4. Veja o painel e compare as métricas dos candidatos.
5. Volte a `dados.py` para entender janelas, indicadores e separação temporal.
6. Leia a geração sintética e seus limites. Deixe monitoramento e HTML por último.

Para conferir se entendeu, tente responder: por que o alvo não pode ser uma feature? Por que um risco de 20% pode gerar alerta? Por que um modelo simples pode vencer? Por que reduzir erro no treino não basta? Por que encontrar um cliente com risco não prova que uma oferta o fará ficar?
