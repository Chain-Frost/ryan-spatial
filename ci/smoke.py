from ryan_spatial.functions.qgis_project import find_qgis_projects

if not (callable(find_qgis_projects)):
    message = "Base API check failed"
    raise SystemExit(message)
