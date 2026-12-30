# Entendendo os resultados desta execução

Comparamos **Regressão Logística** e **Rede Neural Artificial (GRU)**. GRU significa Gated Recurrent Unit (Unidade Recorrente com Portas). É uma arquitetura de Rede Neural Artificial recorrente, usada para analisar sequências mantendo um estado de memória.

A base contém **120,000 contas sintéticas distintas** e **35,436,944 registros diários**. São contas empresariais, não usuários individuais.

## Quantos exemplos foram usados?

Uma amostra corresponde a uma conta numa data de referência, observando 90 dias para prever os 30 seguintes.

| Período | Amostras | Churn observado |
|---|---:|---:|
| treino | 413,227 | 4.17% |
| validacao | 88,731 | 4.23% |
| teste | 159,612 | 4.08% |

## Qual modelo foi escolhido?

O escolhido foi **Rede Neural Artificial (GRU)**, pela maior average precision na validação. O teste não foi usado para escolher o vencedor.

No teste, **4.08%** das observações tiveram churn. Um risco constante para todos teria AP igual a essa taxa. O modelo escolhido alcançou **AP de 0.0799**. AP mede priorização; esse número não é porcentagem de acerto.

Um risco de 10% pode parecer baixo, mas é cerca de 2.4 vezes a taxa média de churn desse teste. Ainda assim, a maioria das contas com esse risco não cancelaria no horizonte. O alerta serve para priorizar investigação, não para afirmar certeza.

Seu **recall foi 44.75%** no limiar 0.090: entre os cancelamentos reais, essa foi a fração identificada pelo alerta. A **precisão foi 8.72%**: entre os alertas, essa fração realmente cancelou.

A acurácia foi 78.60%, mas responder sempre 'não cancela' já daria 95.92%. Por isso ela não decide o modelo neste problema.

O Brier do modelo calibrado foi 0.03861; antes da calibração foi 0.23685. Menor Brier significa menor erro médio das probabilidades neste conjunto, não prova calibração perfeita.

## Se o time pudesse investigar só 100 contas por data

| Dia de referência no cenário | Cancelamentos encontrados no top 100 | Precisão | Lift |
|---|---:|---:|---:|
| 2025-10-27 | 10 | 10.0% | 2.44× |
| 2025-11-26 | 15 | 15.0% | 3.69× |

Isso mede a capacidade de encontrar contas que cancelariam. Não mede quantas seriam convencidas a ficar. Uma campanha de retenção precisaria de um experimento controlado.

## A complexidade compensou?

A diferença de AP no teste (Rede Neural Artificial GRU menos Regressão Logística) foi +0.00178. O tempo de treino e avaliação da Rede Neural Artificial (GRU) foi 85.0 vezes o da Regressão Logística. Um ganho pequeno exige comparar custo e benefício. Não calculamos um intervalo de confiança nem demonstramos que essa diferença é estatisticamente significativa. O projeto também tem um objetivo de aprendizado de redes temporais e uso da GPU.

## Tamanho da rede e uso da placa

A Rede Neural Artificial (GRU) treinada possui **177,281 parâmetros**. A configuração padrão tem duas camadas GRU de 128 unidades, uma camada densa de 128 neurônios e uma saída. O guia ENTENDA_O_PROJETO.md detalha a conta.

Na Rede Neural Artificial (GRU), o pico amostrado de utilização foi 100.0% e a média amostrada foi 95.1086956521739%. A média inclui pausas entre etapas. Pico de utilização não equivale a desempenho teórico máximo.

Todos esses números pertencem ao cenário sintético. O projeto ainda não foi validado numa base real de SaaS.
