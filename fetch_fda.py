import json
import requests

URL = "https://api.fda.gov/drug/label.json"
BRANDS = ["Basaglar", "Humira", "Glumetza", "Roxicodone"]
SECTIONS = ["indications_and_usage", "contraindications", "how_supplied",
            "storage_and_handling", "storage_and_handling_table"]

labels = []
for brand in BRANDS:
    params = {"search": f'openfda.brand_name:"{brand}"', "limit": 1}
    try:
        response = requests.get(URL, params=params, timeout=30)
        response.raise_for_status()
    except requests.RequestException as error:
        print(f"{brand}: FAILED ({error})")
        continue

    result = response.json()["results"][0]
    label = {
        "brand_name": result["openfda"]["brand_name"][0],
        "generic_name": result["openfda"]["generic_name"][0],
        "manufacturer": result["openfda"]["manufacturer_name"][0],
        "effective_date": result["effective_time"],
        "set_id": result["set_id"],
        "sections": {name: result[name] for name in SECTIONS if name in result},
    }
    labels.append(label)
    print(f"{label['brand_name']} | {label['effective_date']} | {list(label['sections'])}")

with open("data/halden_ridge/fda_labels.json", "w", encoding="utf-8") as f:
    json.dump(labels, f, ensure_ascii=False, indent=2)
print(len(labels), "labels saved")