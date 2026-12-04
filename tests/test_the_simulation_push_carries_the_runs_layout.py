"""The simulation push to the data service carries the run's asset-class layout (0.6.9).

The terminal's class selector needs each book's class, and no route carried it. Every simulation push now carries
layout = {classes: [{name, books}]}, the run's classes in their own order with their books as ints
(book_layout.push_layout over the simulation config, without the market hash the saved state keeps). It goes on every
push, as fee_policy and exchange_constraints do: a run boundary shows on the first push after it, and a restarted
service has it from its next push. A config without classes sends no layout key."""
from types import SimpleNamespace as NS

from taos.im.neurons.validator import Validator
from taos.im.validator.book_layout import push_layout


class _Sim:
    def __init__(self, classes, simulation_id="s1"):
        self._classes = classes
        self.simulation_id = simulation_id

    def asset_classes(self):
        return [NS(name=name, books=books) for name, books in self._classes]


FOUR = [(f"simulation_{i}", list(range(64 * i, 64 * (i + 1)))) for i in range(4)]


class _Self:
    def __init__(self, sim):
        self.config = NS(simulation=NS())
        self.simulation = sim
        self.engine = NS()
        self.wallet = None
        self.benchmark_agents = []
        self.metagraph = None

    def _build_agent_scoring_maps(self):
        return {}


def _payload(holder):
    state = NS(notices={}, accounts={}, books={}, pools={}, timestamp=1, block=2)
    return Validator._build_sim_push_payload(holder, state)


def test_the_push_carries_each_class_and_its_books():
    layout = _payload(_Self(_Sim(FOUR)))["layout"]
    assert [c["name"] for c in layout["classes"]] == ["simulation_0", "simulation_1", "simulation_2", "simulation_3"]
    assert layout["classes"][2]["books"] == list(range(128, 192))
    assert all(set(c) == {"name", "books"} for c in layout["classes"]), "no market hash: the UI needs names and books"


def test_books_go_as_ints_in_the_classes_own_order():
    layout = push_layout(_Sim([("simulation_0", ["5", 3, 4.0]), ("simulation_1", [9])]))
    assert layout == {"classes": [{"name": "simulation_0", "books": [5, 3, 4]},
                                  {"name": "simulation_1", "books": [9]}]}


def test_a_config_without_classes_sends_no_layout():
    assert "layout" not in _payload(_Self(NS(simulation_id="s1")))
    assert "layout" not in _payload(_Self(_Sim([])))
    assert push_layout(None) is None


def test_the_layout_follows_the_run():
    holder = _Self(_Sim(FOUR[:3]))
    assert len(_payload(holder)["layout"]["classes"]) == 3
    holder.simulation = _Sim(FOUR, simulation_id="s2")
    assert len(_payload(holder)["layout"]["classes"]) == 4, "the first push after a boundary shows the new layout"
