"""Deposit crediting through POST /topup and chain_watcher, on an in-memory database."""
import hashlib
from decimal import Decimal

import httpx
import pytest
import pytest_asyncio
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.pool import StaticPool

from finogrid.database.models import Base
from finogrid.database.models.agent_ledger import (
    AgentAccount, AgentLedgerEntry, AgentWallet, LoopType,
)
from finogrid.services.agent_ledger_api import chain_watcher, deposits
from finogrid.services.agent_ledger_api.dependencies import get_db
from finogrid.services.agent_ledger_api.main import app
from finogrid.services.agent_ledger_api.routers import topup

TX = "0x" + "ab" * 32
ALICE_WALLET = "0x" + "a1" * 20
BOB_WALLET = "0x" + "b0" * 20


@compiles(JSONB, "sqlite")
def _jsonb_as_json(type_, compiler, **kw):
    return "JSON"


@pytest_asyncio.fixture
async def sessions():
    engine = create_async_engine("sqlite+aiosqlite://", poolclass=StaticPool)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as db:
        for name, address in (("alice", ALICE_WALLET), ("bob", BOB_WALLET)):
            agent = AgentAccount(name=name, api_key_hash=hashlib.sha256(name.encode()).hexdigest())
            db.add(agent)
            await db.flush()
            db.add(AgentWallet(
                agent_account_id=agent.id, label=name, wallet_address=address,
                chain="base", loop_type=LoopType.OPEN,
            ))
        await db.commit()
    yield factory
    await engine.dispose()


@pytest.fixture
def chain(monkeypatch):
    """What the wallet factory answers. Alice sent 100 USDC unless a test changes it."""
    answer = {"confirmed": True, "amount_usdc": "100", "from_addresses": [ALICE_WALLET]}

    async def check(tx_hash):
        return answer

    monkeypatch.setattr(topup.settings, "chain_enabled", True)
    monkeypatch.setattr(topup, "_check_tx_confirmed", check)
    return answer


@pytest_asyncio.fixture
async def submit(sessions):
    async def _db():
        async with sessions() as db:
            yield db

    app.dependency_overrides[get_db] = _db
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:

        async def _submit(name, tx_hash=TX):
            agent = await account(sessions, name)
            return await client.post(
                f"/v1/agent-accounts/{agent.id}/topup",
                json={"deposit_tx_hash": tx_hash},
                headers={"X-Agent-API-Key": name},
            )

        yield _submit
    app.dependency_overrides.clear()


async def account(sessions, name):
    async with sessions() as db:
        return (await db.execute(select(AgentAccount).where(AgentAccount.name == name))).scalar_one()


async def balance(sessions, name):
    return Decimal(str((await account(sessions, name)).prefund_balance_usdc))


async def credits(sessions):
    async with sessions() as db:
        return (await db.execute(select(func.count()).select_from(AgentLedgerEntry))).scalar_one()


@pytest.mark.asyncio
async def test_resubmitted_deposit_is_credited_once(sessions, chain, submit):
    responses = [await submit("alice", tx) for tx in (TX, TX, TX.upper().replace("0X", "0x"))]

    assert [r.status_code for r in responses] == [200, 200, 200]
    assert [r.json()["status"] for r in responses] == ["credited"] * 3
    assert await balance(sessions, "alice") == 100
    assert await credits(sessions) == 1


@pytest.mark.asyncio
async def test_deposit_from_another_agents_wallet_is_rejected(sessions, chain, submit):
    assert (await submit("bob")).status_code == 403
    assert await balance(sessions, "bob") == 0
    assert (await submit("alice")).status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("senders", [[], [ALICE_WALLET, BOB_WALLET]])
async def test_every_sender_must_be_known_and_owned(sessions, chain, submit, senders):
    chain["from_addresses"] = senders
    assert (await submit("alice")).status_code == 403
    assert await credits(sessions) == 0


@pytest.mark.asyncio
async def test_deposit_credited_to_another_account_conflicts(sessions, chain, submit):
    await submit("alice")
    assert (await submit("bob")).status_code == 409
    assert await balance(sessions, "bob") == 0


@pytest.mark.asyncio
async def test_unconfirmed_deposit_stays_pending(sessions, chain, submit):
    chain.clear()
    response = await submit("alice")
    assert response.status_code == 200
    assert response.json()["status"] == "pending_confirmation"
    assert await credits(sessions) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("watcher_first", [True, False])
@pytest.mark.parametrize("watcher_hash", [TX, TX[2:]])
async def test_watcher_and_endpoint_credit_once_between_them(
    sessions, chain, submit, watcher_first, watcher_hash
):
    async def watch():
        async with sessions() as db:
            await chain_watcher._credit_deposit(db, watcher_hash, ALICE_WALLET, Decimal("100"))

    if watcher_first:
        await watch()
    assert (await submit("alice")).json()["status"] == "credited"
    if not watcher_first:
        await watch()

    assert await balance(sessions, "alice") == 100
    assert await credits(sessions) == 1


@pytest.mark.asyncio
async def test_unique_index_stops_a_credit_the_lookup_missed(sessions, monkeypatch):
    """Two callers can both see no credit. The index must reject the second one."""
    alice, bob = await account(sessions, "alice"), await account(sessions, "bob")
    async with sessions() as db:
        assert await deposits.credit_deposit(db, alice.id, TX, Decimal("100"), "first")

    lookup, calls = deposits.find_deposit_credit, []

    async def misses_once(db, tx_hash):
        calls.append(tx_hash)
        return None if len(calls) == 1 else await lookup(db, tx_hash)

    monkeypatch.setattr(deposits, "find_deposit_credit", misses_once)
    async with sessions() as db:
        assert not await deposits.credit_deposit(db, bob.id, TX, Decimal("100"), "second")
    assert await balance(sessions, "bob") == 0
