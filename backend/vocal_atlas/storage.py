"""Object storage: local directory or S3-compatible bucket (MinIO in development).

Workers always operate on local paths; `local_path()` downloads to a cache when using S3.
"""
import shutil
from pathlib import Path

from .config import get_settings


class LocalStorage:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, key: str) -> Path:
        p = (self.root / key).resolve()
        if self.root not in p.parents and p != self.root:
            raise ValueError("bad key")
        return p

    def put_file(self, key: str, src: Path | str) -> str:
        dst = self.path(key)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if Path(src).resolve() != dst:
            shutil.copyfile(src, dst)
        return key

    def put_bytes(self, key: str, data: bytes) -> str:
        dst = self.path(key)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        return key

    def local_path(self, key: str) -> Path:
        return self.path(key)

    def writable_path(self, key: str) -> Path:
        p = self.path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def commit(self, key: str):
        """No-op locally; uploads the cached file for S3."""

    def exists(self, key: str) -> bool:
        return self.path(key).exists()

    def delete_prefix(self, prefix: str):
        p = self.path(prefix)
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()


class S3Storage(LocalStorage):
    """Write-through cache in data_dir, mirrored to an S3 bucket."""

    def __init__(self, root: Path, settings):
        super().__init__(root)
        import boto3

        self.bucket = settings.s3_bucket
        self.s3 = boto3.client(
            "s3",
            endpoint_url=settings.s3_endpoint,
            aws_access_key_id=settings.s3_access_key,
            aws_secret_access_key=settings.s3_secret_key,
        )
        try:
            self.s3.head_bucket(Bucket=self.bucket)
        except Exception:
            self.s3.create_bucket(Bucket=self.bucket)

    def put_file(self, key, src):
        super().put_file(key, src)
        self.s3.upload_file(str(self.path(key)), self.bucket, key)
        return key

    def put_bytes(self, key, data):
        super().put_bytes(key, data)
        self.s3.upload_file(str(self.path(key)), self.bucket, key)
        return key

    def commit(self, key):
        self.s3.upload_file(str(self.path(key)), self.bucket, key)

    def local_path(self, key):
        p = self.path(key)
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            self.s3.download_file(self.bucket, key, str(p))
        return p

    def exists(self, key):
        if self.path(key).exists():
            return True
        try:
            self.s3.head_object(Bucket=self.bucket, Key=key)
            return True
        except Exception:
            return False


_storage = None


def storage():
    global _storage
    if _storage is None:
        s = get_settings()
        _storage = S3Storage(s.data_dir, s) if s.storage_backend == "s3" else LocalStorage(s.data_dir)
    return _storage


def reset_storage():
    global _storage
    _storage = None
