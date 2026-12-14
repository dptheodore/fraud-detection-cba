"""Print the OpenAPI schema the frontend's types are generated from.

python -m fraud_cba.api.export_schema > ../frontend/openapi.json
"""

import json

from fraud_cba.api.main import create_app

if __name__ == "__main__":
    print(json.dumps(create_app().openapi(), indent=1, sort_keys=True))
