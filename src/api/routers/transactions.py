"""Router: GET /transactions"""
from __future__ import annotations

from datetime import date
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from api.dependencies import _txn_to_dto, get_components
from api.models import TransactionDTO

router = APIRouter()


@router.get("/transactions", response_model=list[TransactionDTO])
async def get_transactions(
    request: Request,
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
    category: Optional[str] = Query(None),
):
    store, _, _, _, _ = get_components(request)

    try:
        start = date.fromisoformat(start_date) if start_date else None
        end = date.fromisoformat(end_date) if end_date else None

        if start is None and end is None and category:
            txns = store.query_by_category(category)
        else:
            txns = store.query_by_date_range(start, end)
            if category:
                txns = [
                    t for t in txns if t.category.lower() == category.lower()
                ]
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    return [_txn_to_dto(t) for t in txns]
