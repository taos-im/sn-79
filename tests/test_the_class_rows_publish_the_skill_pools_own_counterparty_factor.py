"""The per-class rows the validator publishes carry the skill pool's own counterparty factor (skill_p11_factor, what
skill_pool_share pays on) beside the making side's p11_factor, published as its own gauge so the paid skill reads as
it is paid rather than through the making side's factor."""
import importlib.util
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _report_module():
    """report.py from this tree by path, whatever taos package an earlier test left in sys.modules."""
    path = os.path.join(_ROOT, "taos", "im", "validator", "report.py")
    spec = importlib.util.spec_from_file_location("report_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_class_detail_gauges_name_the_skill_pools_own_factor():
    keys = dict(_report_module().CLASS_DETAIL_GAUGES)
    assert keys.get("skill_p11_factor") == "skill_p11_factor"
    assert keys.get("p11_factor") == "p11_factor", "the making side's stays under its name"
