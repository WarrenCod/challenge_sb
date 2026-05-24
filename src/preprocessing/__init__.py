"""One-time CPU preprocessing scripts that emit cached features consumed by models.

Each script in this directory must be idempotent (skip if cache exists, unless
``dataset.force_recompute=true`` is passed) and must write deterministically
(sort by video_id) so re-runs are byte-identical.
"""
