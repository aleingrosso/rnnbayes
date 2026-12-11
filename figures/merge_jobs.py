"""Merge the results of finished cluster jobs (`--job i` of a figure script) into results.

Every directory results/jobs/<figure>_<i>/ is merged row by row (rows already present are skipped) and then
moved to results/jobs_merged/. Run it once the jobs have finished; running it again merges only new jobs.

Run from the repository root: python -m figures.merge_jobs
"""
from figures import runs

if __name__ == "__main__":
    runs.merge_jobs()
