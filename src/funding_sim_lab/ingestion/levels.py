"""Exchange-specific depth level normalisation.

Different exchanges accept different ``limit`` values for their depth
endpoints.  Rather than spreading this knowledge across every call-site,
callers go through :func:`resolve_supported_levels` which maps a
*requested* level count to the minimum *effective* level count that the
exchange will honour without returning an error.

Rules (as of 2026-04):
  * Bitunix: minimum supported depth limit is **15**.  Requesting 10 or
    fewer causes an API error (``code ≠ 0``).  Any request < 15 is
    automatically promoted to 15.
  * All other exchanges: pass the requested value through unchanged; each
    connector already clamps to its own maximum internally.
"""
from __future__ import annotations

# exchange_name -> minimum number of levels the depth endpoint accepts
_MINIMUMS: dict[str, int] = {
    "bitunix": 15,
}


def resolve_supported_levels(exchange: str, requested: int) -> int:
    """Return the effective depth level count for *exchange*.

    If the requested value is below the exchange-specific minimum it is
    silently promoted to that minimum.  If no minimum is registered the
    requested value is returned as-is.

    Parameters
    ----------
    exchange:
        Lower-cased exchange name (e.g. ``"bitunix"``).
    requested:
        The number of levels the caller asked for.

    Returns
    -------
    int
        Effective level count to use when calling the connector.
    """
    minimum = _MINIMUMS.get(exchange.lower(), 0)
    return max(requested, minimum)
