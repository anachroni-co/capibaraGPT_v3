"""Process-local single-flight reads and bounded remote concurrency."""
from collections import OrderedDict
from concurrent.futures import Future
from contextlib import contextmanager
from copy import deepcopy
from threading import Lock, BoundedSemaphore
from time import monotonic


class RemoteBusy(RuntimeError):
    pass


class RemoteCoordinator:
    def __init__(self, *, readers=2, critical=1, ttl=3.0, capacity=64, wait=35):
        if min(readers,critical,capacity,wait)<1 or ttl<0:
            raise ValueError("Invalid coordinator limits")
        self.read_slots=BoundedSemaphore(readers)
        self.critical_slots=BoundedSemaphore(critical)
        self.ttl=ttl
        self.capacity=capacity
        self.wait=wait
        self.lock=Lock()
        self.pending={}
        self.cache=OrderedDict()
        self.epoch=0
        self.writers=0

    @contextmanager
    def slot(self, sem):
        if not sem.acquire(timeout=self.wait):
            raise RemoteBusy("Remote operation capacity exhausted")
        try:
            yield
        finally:
            sem.release()

    def read(self,key,fn,*,cache=True):
        with self.lock:
            now=monotonic()
            epoch=self.epoch
            if self.writers:
                raise RemoteBusy("Critical operation in progress")
            cached=self.cache.get(key)
            if cache and cached is not None and cached[0]>now:
                self.cache.move_to_end(key)
                return deepcopy(cached[1])
            token=(epoch,key)
            future=self.pending.get(token)
            leader=future is None
            if leader:
                if len(self.pending)>=self.capacity:
                    raise RemoteBusy("Too many pending remote reads")
                future=Future()
                self.pending[token]=future
        if not leader:
            return deepcopy(future.result(timeout=self.wait))
        try:
            with self.slot(self.read_slots):
                with self.lock:
                    if self.epoch!=epoch or self.writers:
                        raise RemoteBusy("Read invalidated by critical operation")
                result=fn()
            with self.lock:
                if cache and self.epoch==epoch and not self.writers:
                    self.cache[key]=(monotonic()+self.ttl,deepcopy(result))
                    self.cache.move_to_end(key)
                    while len(self.cache)>self.capacity:
                        self.cache.popitem(last=False)
            future.set_result(result)
            return deepcopy(result)
        except BaseException as exc:
            future.set_exception(exc)
            raise
        finally:
            with self.lock:
                self.pending.pop(token,None)

    def critical(self,fn):
        # Never coalesce or cache commands. Reserve separate capacity and
        # invalidate the read cache both before and after the operation.
        with self.slot(self.critical_slots):
            with self.lock:
                self.writers+=1
                self.epoch+=1
                self.cache.clear()
            try:
                return fn()
            finally:
                with self.lock:
                    self.writers-=1
                    self.epoch+=1
                    self.cache.clear()

    def stats(self):
        with self.lock:
            return {"scope":"single_api_process","inflight_reads":len(self.pending),
                    "cached_reads":sum(expiry>monotonic() for expiry,_ in self.cache.values()),
                    "critical_operations":self.writers}


class CoordinatedProvider:
    """Explicit allowlist of cached provider reads; all other methods delegate."""
    def __init__(self,provider,coordinator):
        self.provider=provider
        self.coordinator=coordinator
        self.name=provider.name

    def __getattr__(self,name):
        return getattr(self.provider,name)

    def _read(self,method,ref,*args,cache=True):
        return self.coordinator.read((self.name,ref.provider,ref.scheduler_id,method,args),
            lambda:getattr(self.provider,method)(ref,*args),cache=cache)

    def logs(self,ref,stream="out"):
        return self._read("logs",ref,stream)

    def checkpoints(self,ref):
        return self._read("checkpoints",ref)

    def accounting(self,ref):
        return self._read("accounting",ref)

    def runtime_provenance(self,ref):
        return self._read("runtime_provenance",ref)

    def status(self,ref):
        return self._read("status",ref,cache=False)

    def health(self):
        return self.coordinator.read((self.name,"health"),self.provider.health,cache=False)

    def submit(self,ident):
        return self.coordinator.critical(lambda:self.provider.submit(ident))

    def cancel(self,ref):
        return self.coordinator.critical(lambda:self.provider.cancel(ref))

    def submit_recovery(self,ident,step):
        return self.coordinator.critical(lambda:self.provider.submit_recovery(ident,step))

    def fresh_accounting(self,ref):
        return self.coordinator.critical(lambda:(self.provider.status(ref),self.provider.accounting(ref)))
