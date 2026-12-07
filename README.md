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

## Limitações — leia antes de usar dinheiro real
- **Sem garantia de lucro.** Nenhuma estratégia ganha sempre; backtests não preveem o futuro. Comece com valor que você aceite perder.
- Os stops são **geridos pelo bot** (checagem a cada 10 s), não ordens na exchange: se o servidor/bot cair ou a exchange sair do ar, a posição fica sem stop. Use `Restart=always` e monitore. Stops nativos na exchange são o próximo passo natural.
- Só spot, só long. Código **testado com exchanges simuladas**; a integração live com Binance/OKX ainda precisa ser validada por você no testnet/paper e com capital mínimo.
- Slippage em mercados finos pode ser maior que o estimado.

## Testes
`pip install -r requirements-dev.txt && pytest`
