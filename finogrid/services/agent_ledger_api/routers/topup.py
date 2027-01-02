"""Top-up endpoint — link an on-chain USDC deposit to prefund balance."""
from decimal import Decimal

import httpx
import structlog
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..schemas import TopUpRequest, TopUpResponse
from ..dependencies import get_db, get_current_agent_account
from ..config import settings
from ..deposits import credit_deposit, find_deposit_credit, normalise_tx_hash
from ....database.models.agent_ledger import AgentAccount, AgentWallet

log = structlog.get_logger()
router = APIRouter()


async def _check_tx_confirmed(tx_hash: str) -> dict:
    """Ask the wallet factory to verify the tx. Returns {} if it can't answer."""
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                f"{settings.wallet_factory_mcp_url}/tools/check_tx_confirmed",
                json={
                    "tx_hash": tx_hash,
                    "deposit_address": settings.agent_ledger_deposit_address,
                    "usdc_contract": settings.usdc_contract_address_base,
                    "chain": settings.chain,
                },
            )
            if resp.status_code == 200:
                return resp.json()
            log.warning("chain_verification_failed", tx_hash=tx_hash, status=resp.status_code)
    except (httpx.HTTPError, ValueError) as exc:
        log.warning("chain_verification_failed", tx_hash=tx_hash, error=str(exc))
    return {}


async def _sent_by_agent(db: AsyncSession, agent_id, from_addresses: list[str]) -> bool:
    """True if every sender is a wallet registered to this agent."""
    senders = {address.lower() for address in from_addresses}
    result = await db.execute(
        select(AgentWallet.wallet_address).where(
            AgentWallet.agent_account_id == agent_id,
            AgentWallet.wallet_address.in_(senders),
        )
    )
    return bool(senders) and senders == set(result.scalars().all())


@router.post("/{agent_account_id}/topup", response_model=TopUpResponse)
async def topup(
    agent_account_id: str,
    request: TopUpRequest,
    db: AsyncSession = Depends(get_db),
    agent: AgentAccount = Depends(get_current_agent_account),
):
    """
    Submit a USDC deposit tx hash to be credited to this agent's prefund balance.
    The deposit must come from a wallet registered to this agent. It is credited once:
    submitting the same hash again returns status=credited without changing the balance.
    If the tx can't be confirmed yet, returns status=pending_confirmation and
    chain_watcher credits it later.
    KYA is NOT required for top-ups — agents can fund before verification completes.
    """
    if str(agent.id) != agent_account_id:
        raise HTTPException(status_code=403, detail="Access denied")

    agent_id = agent.id
    tx_hash = normalise_tx_hash(request.deposit_tx_hash)
    if len(tx_hash) != 66:
        raise HTTPException(
            status_code=400,
            detail="deposit_tx_hash must be a valid 32-byte tx hash (0x + 64 hex chars)",
        )

    def credited(message: str) -> TopUpResponse:
        return TopUpResponse(
            agent_account_id=agent_id,
            deposit_tx_hash=tx_hash,
            status="credited",
            message=message,
        )

    async def already_credited() -> TopUpResponse | None:
        entry = await find_deposit_credit(db, tx_hash)
        if entry is None:
            return None
        if entry.agent_account_id != agent_id:
            raise HTTPException(
                status_code=409, detail="Deposit was already credited to another account"
            )
        return credited("Deposit was already credited. Your balance has not changed.")

    if replay := await already_credited():
        return replay

    if settings.chain_enabled:
        # Verify now if we can. Otherwise chain_watcher credits the deposit later.
        data = await _check_tx_confirmed(tx_hash)
        if data.get("confirmed") and data.get("amount_usdc"):
            if not await _sent_by_agent(db, agent_id, data.get("from_addresses") or []):
                raise HTTPException(
                    status_code=403,
                    detail="Deposit was not sent from a wallet registered to this agent",
                )
            amount = Decimal(str(data["amount_usdc"]))
            if not await credit_deposit(
                db,
                agent_id,
                tx_hash,
                amount,
                description=f"USDC deposit confirmed: {tx_hash[:18]}...",
            ):
                return await already_credited()
            log.info(
                "topup_credited", agent_id=agent_account_id, tx_hash=tx_hash, amount=str(amount)
            )
            return credited(
                "Deposit confirmed and credited. "
                f"Amount: {amount:.2f} USDC added to your prefund balance."
            )
    else:
        log.info("topup_queued_chain_disabled", agent_id=agent_account_id, tx_hash=tx_hash)

    return TopUpResponse(
        agent_account_id=agent_id,
        deposit_tx_hash=tx_hash,
        status="pending_confirmation",
        message=(
            "Deposit not confirmed yet. The chain_watcher will verify and credit your balance "
            "within ~60 seconds. Poll GET /v1/agent-accounts/{id}/balance to confirm."
        ),
    )
