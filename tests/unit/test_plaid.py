import base64
import io
import json
from unittest.mock import Mock

import pytest
from mcp.types import ImageContent
from PIL import Image
from pydantic import ValidationError

from md_mcp_server.cad.plaid import Stripe, plaid_tile, windowpane
from md_mcp_server.config import ServerConfig
from md_mcp_server.server import create_server


def test_twill_phase_across_both_tile_edges():
    x = [Stripe(color="#123456", width=3), Stripe(color="#FFEECC", width=5)]
    y = [Stripe(color="#FFEECC", width=5), Stripe(color="#335588", width=7)]
    tile = plaid_tile(x, y)
    assert tile.size == (8, 12)
    assert tile.getpixel((4, 2)) == (255, 238, 204)
    expanded = plaid_tile(x * 2, y * 2)
    for left in (0, 8):
        for top in (0, 12):
            assert expanded.crop((left, top, left + 8, top + 12)).tobytes() == tile.tobytes()
    colors = windowpane()
    assert plaid_tile(colors).tobytes() == plaid_tile(colors, colors).tobytes()


@pytest.mark.parametrize(
    "color,width", [("#abcd", 4), ("#gggggg", 4), ("#ffffff", True), ("#123456", 0)]
)
def test_strict_yarn_inputs(color, width):
    with pytest.raises(ValidationError):
        Stripe(color=color, width=width)


@pytest.fixture
def plaid(tmp_path):
    out = tmp_path / "export"
    policy = dict(
        read_only_asset_roots=[str(out / "source")],
        writable_export_roots=[str(out)],
        private_runtime_dir=str(tmp_path / "private"),
        allow_overwrite_exports=True,
    )
    (tmp_path / "policy.json").write_text(json.dumps(policy), encoding="utf8")
    mcp, client = create_server(ServerConfig(state_dir=tmp_path))
    client.call = Mock(side_effect=AssertionError("Unexpected MD call"))

    async def run(**params):
        return await mcp.call_tool("md_create_plaid_texture", params)

    try:
        yield run, out
    finally:
        client.close_all()


async def test_preview_save_and_deny_overwrite(plaid):
    run, out = plaid
    preview = await run()
    assert not preview.is_error and not out.exists()
    assert not preview.structured_content["created"]
    image = next(item for item in preview.content if isinstance(item, ImageContent))
    png = base64.b64decode(image.data)
    path = out / "cloth.png"
    result = await run(output_path=str(path))
    assert result.structured_content["created"]
    assert path.read_bytes() == png
    assert list(Image.open(io.BytesIO(png)).size) == result.structured_content["size_px"]
    assert (await run(output_path=str(path), warp=[dict(color="#ff0000", width=4)])).is_error
    assert path.read_bytes() == png


async def test_custom_repeat_and_bounded_preview(plaid):
    run, out = plaid
    path = out / "wide.png"
    result = await run(
        warp=[dict(width=1024, color="#223344")],
        weft=[dict(width=512, color="#336677")],
        output_path=str(path),
    )
    assert result.structured_content["size_px"] == [1024, 512]
    with Image.open(path) as saved:
        assert saved.size == (1024, 512)
    thumb = next(item for item in result.content if isinstance(item, ImageContent))
    assert Image.open(io.BytesIO(base64.b64decode(thumb.data))).size == (512, 256)


async def test_invalid_repeat_or_path_never_writes(plaid):
    run, out = plaid
    for path in (out.parent / "outside.png", out / "source" / "file.png", out / "tile.zprj"):
        assert (await run(output_path=str(path))).is_error
        assert not path.exists()
    for widths in ([7], [2048, 4]):
        result = await run(
            output_path=str(out / "bad.png"),
            weft=[dict(width=x, color="#223344") for x in widths],
        )
        assert result.is_error
    assert not out.exists()
