import json
from importlib.resources import files

from ryan_spatial.functions.qgis_project import find_qgis_projects

if not (callable(find_qgis_projects)):
    message = "Base API check failed"
    raise SystemExit(message)

# Run only this project's reviewed example from the isolated candidate wheel.
recipes = json.loads(files("ryan_spatial").joinpath("capabilities.json").read_text(encoding="utf-8"))
(recipe,) = recipes
if recipe["id"] != "spatial.local_source_path":
    message = "Unexpected installed recipe"
    raise SystemExit(message)
exec(recipe["example"], {})  # noqa: S102 - trusted wheel smoke test only
