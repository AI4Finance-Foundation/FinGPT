-- Migration 004: an on-chain deposit can be credited only once
--
-- Fails if a deposit was already credited more than once. Find those with:
--   SELECT on_chain_tx_hash, COUNT(*) FROM agent_ledger_entries
--   WHERE entry_type = 'credit' AND on_chain_tx_hash IS NOT NULL
--   GROUP BY on_chain_tx_hash HAVING COUNT(*) > 1;
-- Correct the balances before applying this migration.

BEGIN;

CREATE UNIQUE INDEX uq_ledger_deposit_credit
    ON agent_ledger_entries(on_chain_tx_hash)
    WHERE entry_type = 'credit' AND on_chain_tx_hash IS NOT NULL;

COMMIT;
