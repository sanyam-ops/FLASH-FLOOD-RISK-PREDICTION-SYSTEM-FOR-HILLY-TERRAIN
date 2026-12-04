"""Every page renders, every internal link and asset resolves, no placeholders."""
import re

import pytest

PAGES = ["/", "/dataset", "/preprocessing", "/models", "/predict", "/explain", "/history", "/about"]


@pytest.mark.parametrize("url", PAGES)
def test_page_renders(client, url):
    r = client.get(url)
    assert r.status_code == 200
    html = r.data.decode()
    assert "<nav>" in html and "Flash Flood Risk" in html
    for bad in ("TODO", "lorem", "placeholder text", "Unit 1", "Unit I "):
        assert bad not in html


@pytest.mark.parametrize("url", PAGES)
def test_internal_links_and_assets_resolve(client, url):
    html = client.get(url).data.decode()
    refs = set(re.findall(r'(?:href|src)="(/[^"#?]*)', html))
    assert refs
    for ref in refs:
        assert client.get(ref).status_code == 200, f"{url} -> {ref} is broken"


def test_unknown_page_is_friendly_404(client):
    r = client.get("/does-not-exist")
    assert r.status_code == 404 and b"Page not found" in r.data


def test_predict_form_has_every_feature(client, metadata):
    html = client.get("/predict").data.decode()
    for f in metadata["features"]:
        assert f'name="{f["name"]}"' in html
