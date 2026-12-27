from types import SimpleNamespace

import pytest

from md_mcp_server.protocol import BridgeRPCError
from md_mcp_server.tools.vision_tools import _capture_slices


@pytest.mark.parametrize("views", [["left"], ["back", "right", "left"]])
def test_refresh_replaces_first_angle_without_reordering_or_repeating_2d(views):
    calls = []

    def capture(method, params, **kwargs):
        if params["include_2d"]:
            calls.append("blueprint")
            return dict(revision="a", data_2d={})
        name = params["views_3d"][0]
        calls.append(name)
        return dict(revision="a", views_3d={name: {"path": str(len(calls))}})

    out = _capture_slices(SimpleNamespace(call=capture), "host", "test", True, True, views)
    assert calls == ["blueprint", *views, views[0]]
    assert list(out["views_3d"]) == views
    assert out["refreshed_view"] == views[0]
    assert out["views_3d"][views[0]]["path"] == str(len(calls))


def test_refresh_cannot_merge_versions():
    revisions = iter(["a", "b"])

    def capture(*args, **kwargs):
        return dict(revision=next(revisions), views_3d=dict(left={}))

    with pytest.raises(BridgeRPCError, match="changed"):
        _capture_slices(SimpleNamespace(call=capture), "host", "test", False, True, ["left"])
