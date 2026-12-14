"""POSIX advisory process lock for trusted local workers."""
from contextlib import contextmanager
from pathlib import Path
import os


@contextmanager
def worker_lock(database):
    import fcntl
    path=Path(str(Path(database).resolve())+".dataset-worker.lock")
    fd=os.open(path,os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
    try:
        try:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Dataset worker already active") from None
        yield
    finally:
        os.close(fd)
