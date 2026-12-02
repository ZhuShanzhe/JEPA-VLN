"""Evaluate targeted re-observation of a confirmed close white-door candidate."""
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "door_box_area_20261202"))
from run_area_trial import UncappedDoorAgent, branch


class SecondViewAgent(UncappedDoorAgent):
    def _review_init(self):
        super()._review_init()
        self._white_seeds = set()

    def _match_remembered_white(self, obs, group, source, rows, pose, scale):
        matches = super()._match_remembered_white(obs, group, source, rows, pose, scale)
        if matches or self._pending_door_color is not None or source.frame in self._white_seeds:
            return matches
        close_white = []
        for row in rows:
            l, t, r, b = row["native"]["bbox"]
            fraction = (r-l)*(b-t)/518**2
            if row["white"] == "yes" and fraction > .42:
                close_white.append((fraction, row))
        if not close_white:
            return matches
        area, row = max(close_white, key=lambda item: item[0])
        self._white_seeds.add(source.frame)
        self._pending_door_color = SimpleNamespace(references=((source, row, pose),), start=int(obs.step_count),
                                                   group=group, checked=set(), last_check=-1, scans=0)
        group.plan = None
        self._door_event(obs, "door_second_view_seed", source_action=source.step+1, box_fraction=round(area, 4))
        return []


if __name__ == "__main__":
    ordinal, arm, output = sys.argv[1:]
    assert int(ordinal) == 32 and arm == "second_view"
    branch.PANEL[32] = 11, 28, "uncredited_white_door_second_view"
    branch.PersistentRevisitAgent = SecondViewAgent
    branch.run(32, "new", Path(output))
