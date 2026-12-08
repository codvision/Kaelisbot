# Kaelisbot

Bot de trading automático (spot) para **Binance** e **OKX**, via [ccxt](https://github.com/ccxt/ccxt).
Estratégia de seguimento de tendência com gestão de risco rígida. **Inicia sempre em modo `paper`** (simulação com preços reais).

## Como decide
- **Entrada** (no fechamento do candle de 1h): preço > EMA200, EMA20 > EMA50, ADX ≥ 22, rompimento da máxima de 20 candles, RSI ≤ 75.
- **Stop** = preço − 2,5×ATR, *trailing* (só sobe). **Saída**: stop ou fechamento abaixo da EMA50.
- **Tamanho** da posição: perda até o stop (+taxas/slippage) = 1% do capital; máx. 25% do capital por posição; máx. 3 posições.
- **Disjuntores**: perda diária ≥ 3% → pausa entradas até 00:00 UTC; drawdown ≥ 12% → trava, zera posições e só volta com `resume`.
- Filtros de execução: spread máximo, não perseguir preço, cooldown após perda.
- **Teto de capital** (`capital`): o bot só usa até esse valor; o resto da conta nunca é tocado.

## Instalação (servidor Linux)
```bash
git clone <repo> /opt/kaelisbot && cd /opt/kaelisbot
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp config.example.yaml config.yaml && cp .env.example .env && chmod 600 .env
```
Ou `docker compose up -d --build`. Para systemd, use `deploy/kaelisbot.service`.

## Chaves de API (segurança)
1. Crie chaves **só com Leitura + Spot Trading**. **Nunca** habilite Saque.
2. Restrinja a chave ao **IP fixo do servidor** (whitelist).
3. OKX exige *passphrase*. Preencha `.env`.

## Fluxo recomendado
```bash
python -m kaelisbot backtest --exchange binance --symbol BTC/USDT --days 730   # histórico
python -m kaelisbot run                      # paper (padrão) — deixe ≥ 2-4 semanas
python -m kaelisbot check                    # valida chaves/saldo/pares (sem ordens)
# testnet: testnet: true no config + chaves do testnet, mode live
KAELISBOT_CONFIRM_LIVE=YES python -m kaelisbot run --mode live   # real, capital pequeno
python -m kaelisbot status | halt | resume
```
`halt` bloqueia novas entradas (posições continuam protegidas). Alertas opcionais no Telegram (`.env`).

## Fases de evolução (ver ROADMAP.md)
Fases 0-6 implementadas (ver `ROADMAP.md` e `docs/RUNBOOK.md`). Comandos úteis:
```bash
python -m kaelisbot validate --days 730                  # critérios de promoção (PASS/FAIL), custos 2x, Monte Carlo, walk-forward
python -m kaelisbot validate --strategy meanrev --fast   # uma estratégia sozinha
python -m kaelisbot report                               # real/paper vs. esperado + slippage medido
pip install -r requirements-ml.txt
python -m kaelisbot ml-train --days 1095                 # treina e valida (purged k-fold) o filtro de sinais
python -m kaelisbot ml-report                            # evidência do modo sombra
python -m kaelisbot why --symbol BTC/USDT                # por que comprou / vendeu / descartou cada sinal
python -m kaelisbot dashboard                            # painel HTML (ou `serve` em 127.0.0.1 + túnel SSH)
python -m kaelisbot backup | review | resume-strategy trend
```
Retreino mensal (cron): `0 4 1 * * cd /opt/kaelisbot && .venv/bin/python -m kaelisbot ml-train >> logs/ml.log 2>&1`.
`ml.mode` e `enabled_strategies: [trend, meanrev]` vêm **desligados**: ative um de cada vez, só depois do `validate` e de semanas em paper.

## Limitações — leia antes de usar dinheiro real
- **Sem garantia de lucro.** Nenhuma estratégia ganha sempre; backtests não preveem o futuro. Comece com valor que você aceite perder.
- **Stop nativo**: ao comprar, o bot cria um stop-loss na própria exchange (Binance `STOP_LOSS_LIMIT`, OKX condicional) e o move junto com o trailing. Se o bot cair, o stop continua valendo. O stop por software segue ativo como reserva (se o preço furar o nativo em 1%, vende a mercado). Num gap violento, a ordem limite da Binance pode não executar; por isso o reserva existe.
- **Ordens à prova de queda**: toda ordem leva um `clientOrderId` gravado antes do envio; ao reiniciar (ou após erro de rede), o bot consulta a exchange e recupera o que de fato executou.
- Enquanto o stop nativo existe, a quantidade fica travada na exchange: **não venda essa moeda manualmente** sem cancelar a ordem de stop.
- **Os parâmetros de stop nativo e de busca por clientOrderId foram conferidos contra o código do ccxt, mas ainda não contra as exchanges reais.** Rode primeiro no testnet/demo e confirme no app da exchange que a ordem de stop aparece, sobe com o trailing e some após a venda.
- Só spot, só long. Código **testado com exchanges simuladas**; a integração live com Binance/OKX ainda precisa ser validada por você no testnet/paper e com capital mínimo.
- Slippage em mercados finos pode ser maior que o estimado.

## Testes
`pip install -r requirements-dev.txt && pytest`
