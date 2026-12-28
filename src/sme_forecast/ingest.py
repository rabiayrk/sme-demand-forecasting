import hashlib
import shutil
import urllib.request
from pathlib import Path

from sme_forecast import config
from sme_forecast.files import replacing


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(url: str, target: Path, expected: str) -> None:
    if target.exists() and sha256(target) == expected:
        print(f"{target.name} is already here")
        return

    with replacing(target) as tmp:
        with urllib.request.urlopen(url, timeout=60) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response, out)
        actual = sha256(tmp)
        if actual != expected:
            raise ValueError(f"unexpected checksum for {url}: {actual}")
    print(f"saved {target}")


def main() -> None:
    download(config.DATA_URL, config.RAW_ZIP, config.DATA_SHA256)


if __name__ == "__main__":
    main()
