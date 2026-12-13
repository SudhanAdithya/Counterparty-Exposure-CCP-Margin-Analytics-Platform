"""Counterparty Exposure & CCP Margin Analytics Platform.

Layers (numbers are only ever computed in the compute layer):
  data      -> ccr.marketdata, ccr.engine.store, ccr.engine.cube_store
  compute   -> ccr.models, ccr.scenarios, ccr.pricing, ccr.exposure, ccr.regulatory, ccr.margin
  service   -> ccr.service (FastAPI, event worker, limit monitor)
  consumers -> ccr.agent (grounded tool-calling agent), scripts/, reports/
"""

__version__ = "1.0.0"
