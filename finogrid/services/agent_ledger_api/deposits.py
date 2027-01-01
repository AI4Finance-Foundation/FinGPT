"""Crediting of on-chain USDC deposits, shared by the top-up endpoint and chain_watcher."""
import uuid
from decimal import Decimal
from typing import Optional

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from ...database.models.agent_ledger import AgentAccount, AgentLedgerEntry


def normalise_tx_hash(tx_hash: str) -> str:
    """Lowercase with a 0x prefix. Some hexbytes versions omit the prefix from .hex()."""
    tx_hash = tx_hash.strip().lower()
    return tx_hash if tx_hash.startswith("0x") else f"0x{tx_hash}"


async def find_deposit_credit(db: AsyncSession, tx_hash: str) -> Optional[AgentLedgerEntry]:
    """Return the ledger entry that credited this deposit, if there is one."""
    result = await db.execute(
        select(AgentLedgerEntry).where(
            AgentLedgerEntry.on_chain_tx_hash == normalise_tx_hash(tx_hash),
            AgentLedgerEntry.entry_type == "credit",
        )
    )
    return result.scalar_one_or_none()


async def credit_deposit(
    db: AsyncSession,
    agent_account_id: uuid.UUID,
    tx_hash: str,
    amount_usdc: Decimal,
    description: str,
) -> bool:
    """
    Credit a confirmed deposit once and commit.

    Returns False if the deposit was already credited, to any account. The unique
    index uq_ledger_deposit_credit decides the winner when two callers race. The
    loser's balance change rolls back with its ledger entry.
    """
    tx_hash = normalise_tx_hash(tx_hash)

    # Lock the row and reread it, so a concurrent balance change is not overwritten.
    result = await db.execute(
        select(AgentAccount)
        .where(AgentAccount.id == agent_account_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    agent = result.scalar_one()

    if await find_deposit_credit(db, tx_hash):
        await db.rollback()
        return False

    agent.prefund_balance_usdc = Decimal(str(agent.prefund_balance_usdc)) + amount_usdc
    db.add(
        AgentLedgerEntry(
            agent_account_id=agent_account_id,
            entry_type="credit",
            amount_usdc=amount_usdc,
            balance_after=agent.prefund_balance_usdc,
            reserved_balance_after=agent.reserved_balance_usdc,
            on_chain_tx_hash=tx_hash,
            description=description,
        )
    )
    try:
        await db.commit()
    except IntegrityError:
        await db.rollback()
        if await find_deposit_credit(db, tx_hash):
            return False
        raise
    return True
