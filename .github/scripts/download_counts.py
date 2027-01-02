"""Collect the daily download totals shown on the documentation homepage."""

import json
from datetime import datetime, timezone
from urllib.request import Request, urlopen


def fetch(url):
    """Request one complete result set from the public stats endpoints."""
    request = Request(url, headers={"User-Agent": "BraindecodeDocs/1.0 (+https://braindecode.org)"})
    with urlopen(request, timeout=30) as response:
        if 'rel="next"' in response.headers.get("Link", ""):
            raise ValueError("Refusing to publish an incomplete list of Hub models")
        return json.load(response)


def count(value):
    """Accept nonnegative integer counts, including models with no downloads."""
    if type(value) is not int or value < 0:
        raise ValueError(f"Invalid download count: {value!r}")
    return value


def download_counts():
    """Combine all-time PyPI totals and rolling 30-day model downloads."""
    packages = ("braindecode", "moabb", "eegdash", "spd-learn")
    totals = [
        count(fetch(f"https://pepy.tech/api/v2/projects/{name}")["total_downloads"])
        for name in packages
    ]
    models = fetch(
        "https://huggingface.co/api/models?author=braindecode&expand=downloads&limit=1000"
    )
    if not models or not all(totals):
        raise ValueError("Missing download data")
    return {
        "date": datetime.now(timezone.utc).date().isoformat(),
        "pypi": totals[0],
        "ecosystem": sum(totals),
        "repos": len(models),
        "hub": sum(count(model["downloads"]) for model in models),
    }


if __name__ == "__main__":
    print(json.dumps(download_counts()))
