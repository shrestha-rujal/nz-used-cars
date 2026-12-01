import re
import json
import pandas as pd


def extract_listings(html):
    pattern = re.compile(
        r'<script[^>]*type="application/json"[^>]*>(.*?)</script>', re.DOTALL
    )
    rows = []
    for body in pattern.findall(html):
        if "NGRX_STATE" not in body:
            continue
        data = json.loads(body)
        try:
            entities = data["NGRX_STATE"]["listing"]["cachedSearchResults"]["entities"]
        except KeyError:
            continue

        for entity in entities.values():
            item = entity.get("item")
            if not item:
                continue

            attrs = {a.get("name"): a.get("displayValue")
                     for a in item.get("searchResultAttributes", [])}

            # canonicalPath looks like /motors/cars/toyota/yaris/listing/123
            parts = item.get("canonicalPath", "").split("/")
            make = parts[3] if len(parts) > 3 else None
            model = parts[4] if len(
                parts) > 4 and parts[4] != "listing" else None

            title = item.get("title") or ""
            year_match = re.match(r"(\d{4})\b", title)

            odo = attrs.get("Odometer")
            odo_num = int(re.sub(r"[^\d]", "", odo)) if odo and re.search(
                r"\d", odo) else None

            rows.append({
                "listing_id": item.get("listingId"),
                "title": title,
                "make": make,
                "model": model,
                "year": int(year_match.group(1)) if year_match else None,
                "price": item.get("startPrice"),
                "price_display": item.get("priceDisplay"),
                "odometer_km": odo_num,
                "region": item.get("region"),
                "suburb": item.get("suburb"),
                "is_classified": item.get("isClassified"),
                "start_date": (item.get("startDate") or "").replace("__date__:", ""),
                "end_date": (item.get("endDate") or "").replace("__date__:", ""),
                "url": "https://www.trademe.co.nz" + item.get("canonicalPath", ""),
                "all_attributes": json.dumps(attrs),
            })
    return rows


if __name__ == "__main__":
    html = open("page.html", encoding="utf-8").read()
    df = pd.DataFrame(extract_listings(html))
    print(df.shape)
    print(df[["title", "make", "model", "year", "price",
          "odometer_km", "region"]].to_string())
    df.to_csv("cars_page1.csv", index=False)
