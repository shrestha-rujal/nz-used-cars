import json
import os
import random
import time
import pandas as pd
from playwright.sync_api import sync_playwright
from parse_page import extract_listings

BASE_URL = ("https://www.trademe.co.nz/a/motors/cars/search?fuel_type=petrol&fuel_type=diesel"
            "&fuel_type=hybrid&fuel_type=plug-in%20hybrid&fuel_type=electric"
            "&vehicle_condition=used&price_max=10000&body_style=hatchback&body_style=sedan"
            "&body_style=stationwagon&body_style=suv&body_style=van&odometer_max=250000"
            "&listed_as=classifieds")

START_PAGE = 26          # continue from where the last run stopped
RAW = "cars_raw.csv"
CLEAN = "cars_clean.csv"
MAX_FAILED = 3           # consecutive failures on one page before giving up

# load what we already have so nothing is scraped twice
all_rows = {}
if os.path.exists(RAW):
    old = pd.read_csv(RAW)
    all_rows = {int(r["listing_id"]): r for r in old.to_dict("records")}
    print("Loaded", len(all_rows), "existing listings")


def fetch_rows(page, url):
    """Load a page and return its listings, retrying with longer waits if empty."""
    for attempt, wait_ms in enumerate([6000, 12000, 20000], start=1):
        try:
            page.goto(url, wait_until="domcontentloaded")
            try:
                page.wait_for_selector("a[href*='/listing/']", timeout=wait_ms)
            except Exception:
                pass
            rows = extract_listings(page.content())
            if rows:
                return rows
            print(f"    empty result (attempt {attempt}), retrying...")
        except Exception as e:
            print(f"    error on attempt {attempt}: {e}")
        time.sleep(random.uniform(8, 15))
    return []


with sync_playwright() as p:
    browser = p.chromium.launch(headless=False)
    page = browser.new_page()

    n = START_PAGE
    failed = 0

    try:
        while True:
            url = BASE_URL if n == 1 else f"{BASE_URL}&page={n}"
            rows = fetch_rows(page, url)

            if not rows:
                failed += 1
                print(
                    f"page {n}: no listings after retries ({failed}/{MAX_FAILED})")
                if failed >= MAX_FAILED:
                    print(
                        f"Stopping at page {n}. Either the results have ended or the site is blocking us.")
                    break
                print("  pausing 60 seconds, then trying this page again")
                time.sleep(60)
                continue                      # retry the same page

            failed = 0
            new = 0
            for r in rows:
                if r["listing_id"] not in all_rows:
                    all_rows[r["listing_id"]] = r
                    new += 1
            print(
                f"page {n}: {len(rows)} listings, {new} new, total {len(all_rows)}")
            pd.DataFrame(all_rows.values()).to_csv(RAW, index=False)

            n += 1
            time.sleep(random.uniform(4, 7))
            if n % 25 == 0:
                print("  short break...")
                time.sleep(random.uniform(30, 60))
    except KeyboardInterrupt:
        print(f"Stopped by you at page {n}. Progress is saved.")
    finally:
        browser.close()

df = pd.DataFrame(all_rows.values())
if not df.empty:
    attrs = df["all_attributes"].apply(json.loads).apply(pd.Series)
    df = pd.concat([df.drop(columns=["all_attributes"]),
                    attrs.drop(columns=["Location", "Odometer"], errors="ignore")], axis=1)
    df.to_csv(CLEAN, index=False)
print(df.shape)
