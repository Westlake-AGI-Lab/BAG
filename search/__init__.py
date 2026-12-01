"""Stage 1 — offline reference-schedule search.

run_search.py  driver (sharded by prompt, resumable per cell)
optimizer.py   the local-search engine (SA / hill-climb / dual-track / burst)
schedule.py    start pools, budget repair, warm-start growth
objectives.py  search objectives (lpips / psnr / hps)
"""
