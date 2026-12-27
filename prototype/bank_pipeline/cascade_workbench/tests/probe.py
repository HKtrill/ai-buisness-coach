"""What a worker process reports about itself. ``test_environment`` starts it through ``environment.run_worker``."""
import json
from pathlib import Path


def main(argv):
    from cascade_workbench import environment as V
    now = V.current()
    Path(argv[0]).write_text(json.dumps(dict(now=now, problems=V.setting_problems(now), args=argv[1:], cwd=str(Path.cwd()))), encoding="utf-8")
    print("probe finished")
    return 7
