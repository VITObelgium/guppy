import logging

from fastapi import APIRouter, Depends
from fastapi.responses import PlainTextResponse
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from guppy.db.dependencies import get_db

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/health",
    include_in_schema=False
)


@router.get("/live", response_class=PlainTextResponse)
async def live():
    """Liveness: the process is up and serving requests. Checks no dependencies."""
    return "OK"


@router.get("/ready", response_class=PlainTextResponse)
def ready(db: Session = Depends(get_db)):
    """Readiness: the database is reachable, otherwise 503."""
    try:
        db.execute(text('SELECT 1'))
    except SQLAlchemyError as e:
        logger.warning("Readiness check failed, database unavailable: %s", e)
        return PlainTextResponse("database unavailable", status_code=503)
    return "OK"
