# Runbook do Kaelisbot

Comandos assumem `cd /opt/kaelisbot && source .venv/bin/activate`. Em emergência, o mais rápido é o Telegram: `/halt`, `/flatten`, `/status`.

## 0. Segredos e chaves
- **Nunca** em git. Use `.env` (chmod 600) **ou** arquivos: `BINANCE_API_KEY_FILE=/run/secrets/binance_key` (Docker/Kubernetes secrets, `systemd LoadCredential`, Vault Agent, `pass`). O bot lê `NOME` ou `NOME_FILE`.
- Permissões da chave: **Leitura + Spot Trading**. Nunca Saque. Whitelist do IP do servidor.
- **Rotação (a cada 90 dias ou ao menor sinal de vazamento):**
  1. Crie a chave nova na exchange (mesmas permissões e IP).
  2. `/halt` (bloqueia novas entradas; stops nativos continuam na exchange).
  3. Atualize o `.env`/secret e reinicie: `systemctl restart kaelisbot`.
  4. `python -m kaelisbot check` confirma saldo e pares.
  5. Revogue a chave antiga na exchange. `/resume`.

## 1. Rotina diária (automática)
Resumo diário/semanal no Telegram, backup do estado em `data/backups/` (14 dias), revisão mensal de desempenho (dia 1 UTC). Painel: `python -m kaelisbot serve` e `ssh -L 8787:127.0.0.1:8787 servidor` → http://127.0.0.1:8787.

## 2. Incidentes
| Sintoma | Ação |
|---|---|
| Alerta de heartbeat (bot parou) | `systemctl status kaelisbot`, `journalctl -u kaelisbot -n 200`. Reinicie. **Os stops nativos continuam valendo na exchange**; confira posições no app. Ao subir, o bot reconcilia ordens por `clientOrderId` sozinho. |
| `🛑 TRAVA DE SEGURANÇA` (drawdown) | Revise `python -m kaelisbot status` e `why`. Entenda a causa **antes** de `python -m kaelisbot resume`. Não afrouxe limites para "voltar logo". |
| `⏸ entradas pausadas` (perda diária) | Normal; volta às 00:00 UTC. |
| `VENDA falhou` repetido | Veja saldo/mínimos no app; se preciso, venda manualmente **depois de cancelar o stop nativo** (quantidade fica travada por ele). Depois `status`: o bot reconcilia a posição. |
| `stop NATIVO não criado` | O stop por software segue ativo. Verifique permissões da chave, saldo livre e filtros do par. |
| Posição divergente do saldo | O bot ajusta/remove na inicialização e avisa. Confira no app. |
| Exchange fora do ar / API lenta | O bot não abre posição com latência alta (`max_api_latency_s`). Stops nativos protegem. Em dúvida: `/halt`. |
| Estratégia desligada pela revisão | Entenda o porquê (`review`, `report`). Para religar: `python -m kaelisbot resume-strategy trend`. |
| ML desligado por deriva | Retreine (`ml-train`) e volte para `shadow`. As regras seguem operando normalmente. |
| Suspeita de chave vazada | Revogue a chave **primeiro** na exchange, depois `/flatten` se necessário, depois gere nova chave (seção 0). |

## 3. Restaurar estado
`systemctl stop kaelisbot && cp data/backups/<exchange>_<data>.sqlite data/<exchange>.sqlite && systemctl start kaelisbot`. Na subida o bot reconcilia o estado com o saldo real.

## 4. Mudanças
Edite `config.yaml` → cada versão fica em `data/config_history/` (hash no log). **Uma mudança por vez**, backtest → paper → live com capital mínimo. Nunca afrouxe risco após perdas.
