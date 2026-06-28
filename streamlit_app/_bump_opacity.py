"""
Opacity bump log — ALREADY APPLIED to app.py + visualization.py.

All UI containers bumped ~10-15% for better readability while keeping
the neural background clearly visible through the glass effect.

Summary of changes applied:
═══════════════════════════════════════════════════════════════════════
  Component              │ Before  │ After   │ Delta
  ───────────────────────┼─────────┼─────────┼──────
  .block-container       │  0.65   │  0.78   │ +13%
  stContainer (cards)    │  0.60   │  0.72   │ +12%
  stFileUploader         │  0.50→  │  0.63   │ +13%
  stExpander             │  0.68   │  0.78   │ +10%
  tab-list               │  0.50   │  0.63   │ +13%
  table header           │  0.50   │  0.63   │ +13%
  ns-header              │  0.60   │  0.72   │ +12%
  ns-card                │  0.60   │  0.72   │ +12%
  ns-upload-card         │  0.50   │  0.63   │ +13%
  ns-upload-row          │  0.50   │  0.63   │ +13%
  ns-overview-card       │  0.68   │  0.78   │ +10%
  ns-ctrl-panel          │  0.68   │  0.78   │ +10%
  ns-inner               │  0.52   │  0.65   │ +13%
  img-frame              │  0.60   │  0.72   │ +12%
  stPlotlyChart          │  0.68   │  0.78   │ +10%
  secondary button       │  0.55   │  0.68   │ +13%
  metric-container       │  0.60→  │  0.72   │ +12%  (already done)
  status widget          │  0.70→  │  0.78   │ +8%   (already done)
  SURFACE_WHITE (viz.py) │  0.55   │  0.68   │ +13%
═══════════════════════════════════════════════════════════════════════

Text contrast unchanged:
  Primary:   #F8FAFC
  Secondary: #94A3B8

No layout, spacing, or structural changes made.
"""
