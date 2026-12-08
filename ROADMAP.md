# Roteiro de evolução do Kaelisbot

Princípio: **primeiro sobreviver, depois lucrar, depois otimizar.** Cada fase só começa quando a anterior passa no seu critério de aceite. "Mais inteligente" aqui significa decidir melhor *com evidência*, nunca contornar o risco.

## Fase 0 — Blindagem operacional (antes de qualquer dinheiro real relevante)
Reduz o risco de **falha do bot**, hoje o maior risco do projeto.
- [x] **Stops nativos na exchange** (STOP_LOSS_LIMIT na Binance, ordem condicional na OKX), com cancela-e-recria no trailing e stop por software como backstop. *Implementado; falta validar no testnet/demo.*
- [x] **Idempotência de ordens**: `clientOrderId` único gravado *antes* de enviar; na reinicialização, reconciliar ordens abertas/recentes com o estado local (fecha a brecha "caiu entre a ordem e o registro").
- [x] **Tratar execução parcial** e ordens rejeitadas/expiradas em todos os caminhos.
- [ ] **Preços por WebSocket** (stop em milissegundos, menos chamadas REST, menos rate limit) com fallback para REST.
- [x] **Heartbeat externo** (`HEARTBEAT_URL`, ex.: healthchecks.io): se o bot parar de dar sinal, você é avisado em minutos.
- [x] **Validação de dados**: candles com buracos e preço incoerente barram entradas; relógio sincronizado via `adjustForTimeDifference`.
- [ ] **Teto de exposição total** entre exchanges e **comando de emergência** (`/halt`, `/flatten` por Telegram, com autenticação do seu chat).
- [ ] Testes de integração no **testnet** (Binance Spot Testnet, OKX demo) rodando em CI.
- **Aceite:** 30 dias no testnet/paper sem divergência de estado, e um "teste de caos" (matar o processo no meio de uma ordem) recupera sozinho.

**Fase 0 concluída**, com uma exceção deliberada: WebSocket ficou de fora (a estratégia é de 1h, o stop nativo já protege entre ciclos e o REST a cada 10 s basta; só vale a pena para estratégias mais rápidas). Também feitos: teto de exposição total, `/status /halt /resume /flatten` por Telegram (só o chat autorizado), CI + teste de integração do testnet (`pytest -m integration`), testes de caos (queda após compra e após venda).

## Fase 1 — Validação rigorosa (saber se a estratégia presta)
Reduz o risco de **operar algo que não tem vantagem**.
- [x] Backtest **multi-ativo em portfólio** (capital compartilhado, mesmas regras do live).
- [x] **Walk-forward** (otimiza numa janela, testa na seguinte) e **out-of-sample** reservado, nunca tocado ao ajustar.
- [x] **Monte Carlo** (embaralhar ordem dos trades) para estimar pior drawdown plausível.
- [x] Custos reais: taxas do seu nível, spread e slippage **medidos no paper/live** e realimentados no backtest.
- [x] Métricas além do retorno: expectativa por trade, Calmar, tempo em drawdown, estabilidade dos parâmetros.
- [x] **Relatório paper vs backtest**: se divergir muito, há bug ou custo subestimado.
- Comandos: `portfolio`, `walkforward`, `validate` (critérios automáticos PASS/FAIL), `report` (real vs backtest). *Slippage real já é medido a cada ordem.*
- **Aceite (para ir ao live):** expectativa positiva após custos em vários ativos e períodos, drawdown simulado abaixo do limite configurado, e paper ≥ 4 semanas coerente com o backtest.

## Fase 2 — Execução mais barata e precisa
- [x] Ordens **limit/post-only** (`entry_mode: limit`), com timeout e fallback a mercado se o preço não fugiu. Saídas continuam a mercado/stop nativo, de propósito (urgência > taxa).
- [x] Liquidez mínima por par e teto de ordem como % do volume de 24h. *TWAP não implementado de propósito: com capital de varejo a ordem não move o book; reavaliar se o capital crescer muito.*
- [x] Taxa real da conta lida na inicialização (usa a maior entre real e configurada); `check` mostra o valor. *Ativar o desconto com BNB é ação manual na conta Binance.*
- [x] Medir e registrar **slippage real por trade**; alerta no Telegram se a média passar de 2x o assumido.

## Fase 3 — Risco adaptativo
- [x] **Dimensionamento por volatilidade**: vol realizada da referência (BTC) acima do alvo reduz o risco (nunca aumenta).
- [x] **Correlação entre pares**: posições com correlação ≥ 0,8 formam um cluster com teto de risco aberto (2% do capital).
- [x] **Filtro de regime**: referência abaixo da EMA200 = metade do risco.
- [x] Disjuntores novos: volatilidade explosiva (pausa), API lenta, sequência de perdas (risco ×0,5). *Calendário de notícias/eventos não implementado: exige fonte de dados externa; use `halt` manual em eventos.*
- [x] Kelly **fracionado** (¼), só com ≥ 50 trades e **somente para reduzir** o risco quando a vantagem medida é fraca.

*Todos os ajustes adaptativos só reduzem risco e são aplicados igualmente no backtest (paridade), então `validate` já os reflete.*

## Fase 4 — Mais estratégias, escolhidas por regime
- [x] **Reversão à média** (`meanrev`: queda abaixo da banda de Bollinger + RSI baixo, só se o ADX de 6 candles atrás indicava mercado sem tendência; sai na média, por tempo ou stop fixo). **Desligada por padrão** (`enabled_strategies: [trend]`).
- [x] **Seletor de regime** (tendência / lateral / alta volatilidade) que liga a estratégia certa ou fica fora.
- [x] Alocação entre estratégias por desempenho recente, com piso e teto (evita "perseguir o que funcionou ontem").
- [ ] Só depois: short/futuros (alavancagem multiplica erro; exige nova camada de risco: liquidação, funding, margem).
- *Short/futuros: **não implementado de propósito** — alavancagem e liquidação exigem uma camada de risco própria; só depois de meses de operação estável no spot.*
- *Seleção de regime = condições disjuntas (breakout vs. queda esticada, testado); alocação só reduz risco (peso 1,0 se os últimos 20 trades somam lucro, senão 0,5; estratégia nova começa em 0,5).*
- **Aceite:** cada estratégia passa sozinha na Fase 1 antes de entrar no conjunto: `python -m kaelisbot validate --strategy meanrev`.

## Fase 5 — Inteligência (ML) com disciplina
ML é a parte mais sujeita a autoengano. Regras: ele **filtra e dimensiona, não tem poder de ultrapassar os limites de risco**; entra primeiro em **modo sombra** (registra o que decidiria, sem operar).
- [x] **Meta-labeling** (`ml-train`): regressão logística que estima a chance de cada sinal dar certo; só FILTRA (limiar = taxa de acerto do treino + 5 pp). Nunca cria sinal nem aumenta risco.
- [x] Features (19): RSI, ADX, ATR%, distâncias às médias, força do rompimento, z-score de Bollinger, volatilidade, retornos, volume, hora, regime e vol da referência. *Funding/open interest/sentimento/on-chain NÃO implementados: dependem de fontes de dados externas (e muitas pagas) que não temos aqui; entram como features novas se você contratar uma fonte.*
- [x] Validação correta de séries temporais: **purged/embargoed k-fold** (treino nunca toca a janela do teste nem o embargo de 24 candles; limiar fixado só com dados de treino).
- [x] **Detecção de regime** (k-means em vol + distância à EMA200 da referência) como features do modelo. *Não troca estratégias sozinha: a seleção de estratégia segue as regras disjuntas da Fase 4.*
- [x] **Monitor de deriva**: features ≥ 1,5 desvios do treino em ≥ 25% delas, ou AUC real < 0,45 → desliga o modelo sozinho, avisa no Telegram e volta às regras.
- [x] Retreino periódico com registro (`models/registry.jsonl`) e **trava**: modelo novo com AUC OOS mais de 0,03 pior que o atual não o substitui. *Parâmetros da estratégia (EMA, ATR…) NÃO se auto-ajustam: use `walkforward` e decida você — auto-ajuste de parâmetros é a principal fonte de overfitting.*
- Modo sombra: `ml.mode: shadow` registra a probabilidade de cada entrada e o resultado, sem agir; `ml-report` mostra acerto de p≥limiar vs p<limiar e AUC real. `active` só liga com modelo aprovado no CV **e** ≥ 56 dias de sombra (senão o bot rebaixa para sombra sozinho).
- **Aceite:** em sombra por ≥ 8 semanas, melhora a expectativa líquida *fora da amostra* de forma estável; senão, não vai para produção.

## Fase 6 — Operação e observabilidade (contínua)
- [x] Painel (`dashboard` gera HTML estático; `serve` em 127.0.0.1 via túnel SSH): capital, drawdown, posições, trades, decisões, slippage, latência do ciclo. **Relatório diário/semanal** automático no Telegram.
- [x] Log estruturado (`log_json: true`) + trilha de auditoria de cada decisão: `python -m kaelisbot why --symbol BTC/USDT` mostra por que comprou, vendeu ou descartou um sinal.
- [x] CI (pytest + ruff), cópia versionada do `config.yaml` a cada mudança, migrações versionadas do SQLite (`PRAGMA user_version`), backup diário com rotação (`backup`).
- [x] Segredos via `NOME_FILE` (Docker/K8s secrets, systemd credentials, Vault Agent, `pass`), procedimento de rotação e **docs/RUNBOOK.md**. *Integração direta com um cofre específico (Vault/AWS Secrets Manager) não implementada: o padrão `_FILE` cobre sem acoplar o bot a um fornecedor.*
- [x] **Revisão mensal** (dia 1 UTC, ou `review` a qualquer hora): expectativa real dos últimos 90 dias vs. baseline do `validate` aprovado; abaixo de −2 erros-padrão **e** negativa → desliga a estratégia e avisa (`resume-strategy` religa).

## Regras de promoção (valem sempre)
1. Mudança nova: backtest → paper → live com **capital mínimo** → escala gradual (dobrar só após 4 semanas estáveis).
2. Uma mudança por vez, para saber o que ajudou ou piorou.
3. Mexer em risco só para **apertar**, nunca afrouxar após uma sequência de perdas.
4. Se o drawdown real passar do esperado no backtest, **parar e investigar** antes de continuar.

## Ordem sugerida
`Fase 0 → Fase 1 → (live pequeno) → Fase 3 → Fase 2 → Fase 4 → Fase 5`, com a Fase 6 em paralelo. As fases 0 e 1 são as que mais evitam perda de dinheiro; ML vem por último porque só vale a pena sobre uma base já validada.
