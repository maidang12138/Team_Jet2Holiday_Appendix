"""Deduplicate immutable queries; subscriber cancellation does not cancel other viewers."""
import sys as _submission_sys
from pathlib import Path as _SubmissionPath
for _submission_parent in _SubmissionPath(__file__).resolve().parents:
    if (_submission_parent / 'project_config.py').is_file():
        _submission_sys.path.insert(0, str(_submission_parent))
        break
from project_config import activate as _submission_activate
_submission_activate()
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict
import hashlib
import json
import threading
import time
from uuid import uuid4
from adapter import Cancelled


class JobManager:
    def __init__(self, adapter, workers=2, lease_seconds=60):
        self.adapter = adapter
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.lock = threading.RLock()
        self.jobs = OrderedDict()
        self.tokens = {}
        self.lease_seconds = lease_seconds
        self.stopping = threading.Event()
        self.reaper = threading.Thread(target=self._reap, daemon=True)
        self.reaper.start()

    def _reap(self):
        while not self.stopping.wait(min(5, self.lease_seconds / 2)):
            with self.lock:
                self._prune()

    def _prune(self):
        now = time.monotonic()
        for token, (_, touched) in list(self.tokens.items()):
            if now - touched > self.lease_seconds:
                self._cancel(token)
        for key, job in list(self.jobs.items()):
            if job["status"] in {"ready", "error", "cancelled"} and not job["subscribers"]:
                if now - job["updated"] > 600 or len(self.jobs) > 32:
                    del self.jobs[key]

    def start(self, raw_query, retry=False):
        query = self.adapter.normalize(raw_query)
        key = hashlib.sha256(json.dumps(query, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        with self.lock:
            self._prune()
            job = self.jobs.get(key)
            if job is None or job["cancel"].is_set() or (retry and job["status"] == "error"):
                job = {"query": query, "status": "queued", "stage": "排队等待", "progress": 0,
                       "cancel": threading.Event(), "subscribers": set(), "updated": time.monotonic(),
                       "result": None, "error": None}
                self.jobs[key] = job
                job["future"] = self.pool.submit(self._run, job)
            token = uuid4().hex
            job["subscribers"].add(token)
            self.tokens[token] = (job, time.monotonic())
            return {"token": token, **self._view(job)}

    def _run(self, job):
        try:
            with self.lock:
                job["status"] = "running"
            def progress(stage, fraction):
                with self.lock:
                    job.update(stage=stage, progress=fraction, updated=time.monotonic())
            result = self.adapter.analyze(job["query"], job["cancel"], progress)
            with self.lock:
                if job["cancel"].is_set():
                    raise Cancelled()
                job.update(status="ready", stage="完成", progress=1, result=result)
        except Cancelled:
            with self.lock:
                job.update(status="cancelled", stage="已取消")
        except Exception as exc:
            with self.lock:
                job.update(status="error", stage="计算失败", error=str(exc))
        finally:
            with self.lock:
                job["updated"] = time.monotonic()

    def _view(self, job):
        return {key: job[key] for key in ["status", "stage", "progress", "result", "error"]}

    def poll(self, token):
        with self.lock:
            self._prune()
            if token not in self.tokens:
                raise KeyError("任务订阅已失效，请重试")
            job, _ = self.tokens[token]
            self.tokens[token] = (job, time.monotonic())
            return self._view(job)

    def _cancel(self, token):
        entry = self.tokens.pop(token, None)
        if entry:
            job = entry[0]
            job["subscribers"].discard(token)
            if not job["subscribers"] and job["status"] in {"queued", "running"}:
                job["cancel"].set()
                if job["future"].cancel():
                    job.update(status="cancelled", updated=time.monotonic())

    def cancel(self, token):
        with self.lock:
            self._cancel(token)
        return {"cancelled": True}

    def close(self):
        self.stopping.set()
        self.reaper.join()
        with self.lock:
            for job in self.jobs.values():
                job["cancel"].set()
        self.pool.shutdown(wait=True, cancel_futures=True)
