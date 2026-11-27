import pytest
import av.logo_removal as mod

CASES = [
    ("alpha_logo_mask", (1,)),
    ("temporal_mask_stabilize", (1,)),
    ("motion_comp_inpaint", (1,)),
    ("subtitle_layer_split", (1,)),
    ("block_boundary_consistent", (1,)),
    ("cache_key_timestamp", (1,)),
    ("load_logo_video", (1,)),
    ("detect_logo", (1,)),
    ("remove_logo", (1,)),
    ("present_logo", (1,)),
    ("validate_logo", (1,)),
    ("metrics_logo", (1,)),
    ("audit_logo", (1,)),
    ("fallback_logo", (1,)),
    ("determinism_logo", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
