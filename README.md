# Used Car Prices on Trade Me (NZ): Price Model and Buyer Insights

An end-to-end data science project: collect used car listings from Trade Me, clean them, build a price prediction model, and use the model to answer practical questions for someone buying a normal second-hand car in New Zealand.

> **Scope in one line:** normal used cars (no new cars, no classics, asking price up to $100,000), based on **asking prices** from Trade Me listings collected in early December 2026.

---

## Key results

- **Model:** a tuned random forest predicts asking price with a **median error of about $1,840 (about 10%)** and a **mean absolute error of about $3,200** on a held-out test set of cars it never saw.
- **Against a simple baseline:** the model roughly halves the error of a "median price for the same make and year" lookup (MAE $3,201 vs $6,481).
- **What drives price:** year (36%), odometer (19%) and engine size (19%) carry about three quarters of the model's reliance. Make adds about 18%, fuel type about 5%, region about 2%.
- **Depreciation:** a car loses roughly 6 to 8% of its value per year up to about 15 years old, then the curve flattens. A year of age costs more than a typical year of driving.
- **Value retention:** Honda, Subaru, Kia, Mazda and MG keep about 61 to 65% of their age-3 price by age 8. Audi, BMW, Mercedes-Benz, Holden and Jaguar keep only about 41 to 47%.
- **Hybrid premium:** about +$1,340 (+10.6%) over the same petrol car.
- **Region:** no meaningful effect. Changing only the region moves the predicted price by under about $400 (2%).
- **Best value near $10,000:** Nissan Note, Mazda Demio, Honda Fit, Toyota Aqua, Suzuki Swift and Subaru Impreza give the youngest, lowest-kilometre cars for the money.
- **Main limitation:** the data is mostly dealer asking prices, so the model estimates what a dealer would ask, and it tends to overestimate cheaper cars (under about $20,000), especially under $10,000. See [Limitations](#limitations).

---

## Objectives

1. Build a model that predicts the asking price of a used car on Trade Me.
2. Understand what drives price, and by how much.
3. Turn the model into practical buyer guidance: what age and kilometres cost, where the value sweet spot is, which makes hold their value, whether a hybrid is worth the extra, and whether region matters.
4. Be clear about what the data and the model cannot tell you.

---

## Data

### Collection

- **Source:** Trade Me Motors, cars category, fixed-price ("classified") listings.
- **Filters used:** petrol, diesel, hybrid, plug-in hybrid and electric; hatchback, sedan, station wagon, SUV and van; no price or odometer cap.
- **Method:** Official API access was pending approval, so the data was read from Trade Me's search result pages with Playwright. Each page embeds the listing data as JSON, which was parsed into a table (listing ID, title, make, model, year, price, odometer, region, suburb, fuel type, transmission, engine size, start date and URL). Requests were paced with random delays, and progress was saved after every page.
- **Size:** about 54,000 listings, plus an earlier narrower scrape that was merged in and de-duplicated on listing ID.
- **When:** early December 2026. The data is a snapshot, and some listings will since have sold or been withdrawn.

### Cleaning (data wrangling)

Raw files were kept unchanged, and the cleaned file was saved separately.

- Merged the two scrapes and removed duplicates by listing ID.
- Renamed columns, converted engine size text (such as "1,373 cc") to a number, and converted dates.
- Removed 4 scrap-priced cars (under $500).
- Electric cars: engine size is meaningless, and a placeholder value of 1 was set to missing; 91 electric rows that had real-looking engine sizes were dropped as probably mislabelled (many were plug-in or ordinary hybrids).
- Engine sizes above 9,000 cc or below 450 cc were set to missing (typos such as litres entered as cc). Large engines up to about 8,200 cc were kept because they are real.
- Removed rows with odometer readings above 800,000 km (placeholders such as 999,999 and extra-digit typos).
- Flagged **new cars** (2027 models, and 2026 cars under 500 km) and **classics** (before 1980).

### Final modelling set

Normal used cars only: no new cars, no classics, and asking price up to **$100,000** (the price cap removes luxury and exotic cars that dominated the error). About 45,200 listings remain, split 80/20 into training and test sets.

Features: `year`, `odometer_km`, `engine_cc`, `make`, `model`, `fuel_type`, `transmission`, `region`. Target: asking `price`.

---

## Method

### Train/test split

An 80/20 split, stratified on five equal-sized price bands (`pd.qcut`) so that the test set covers the full price range. The test set was not looked at until the final evaluation.

### Exploration (training set)

- Price against year and against odometer are curved, not straight lines, and the spread grows with price.
- Correlations with price: year (strongest), odometer (negative), engine size.
- Median price by category: plug-in hybrid and electric are the most expensive fuel types, petrol the cheapest; manual cars are cheaper than automatic or tiptronic.
- There are 87 makes and over 1,200 make/model combinations, most of them with fewer than 10 cars.

### Preprocessing (one scikit-learn pipeline)

All preparation lives in a single `ColumnTransformer`, so the test set and any new car get identical treatment and nothing leaks across cross-validation folds.

| Branch      | Columns                                               | Steps                                                                                                          |
| ----------- | ----------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| engine      | `fuel_type`, `engine_cc`                          | electric cars set to 0; other missing values filled with the training median (non-electric cars only); scaling |
| numeric     | `year`, `odometer_km`                             | median imputation, scaling                                                                                     |
| categorical | `make`, `fuel_type`, `transmission`, `region` | missing becomes "unknown"; one-hot encoding with rare values (under 50 cars) grouped as "infrequent"           |
| make_model  | `make`, `model`                                   | joined into one column (such as "toyota corolla"), then one-hot encoded with the same rare-value grouping      |

**Why a combined make_model column:** 24 model names are shared between makes (about 3% of cars), for example "other", "c5", "500" and "3". Encoding the model name on its own would treat a Mazda 3 and an unrelated "3" as the same car.

### Model selection

Models were compared with 10-fold cross-validation on the training set (normal used cars, before the price cap), reporting mean and standard deviation of RMSE and MAE.

| Model                           | RMSE                       | MAE                      |
| ------------------------------- | -------------------------- | ------------------------ |
| Linear regression               | about $19,207 (±2,501)    | about $9,177 (±273)     |
| Decision tree                   | about $11,724 (±1,563)    | about $5,055 (±199)     |
| Random forest (default)         | about $8,958 (±1,153)     | about $3,898 (±146)     |
| **Random forest (tuned)** | **$8,610 (±1,204)** | **$3,786 (±156)** |
| HistGradientBoosting (default)  | $9,904 (±1,595)           | $4,570 (±170)           |
| LightGBM (default)              | $9,393 (±913)             | $4,545 (±137)           |
| XGBoost (default)               | $10,066 (±2,241)          | $4,289 (±205)           |

Notes:

- The linear model underfits (training and validation error are almost the same), the single tree overfits (training RMSE about $770 against $11,700 in validation), and the forest is the best balance.
- Modelling `log(price)` helped the linear model, but made no real difference to the tree or the forest, so the forest uses plain price.
- Two randomized searches over the boosting model's settings gave no gain, and a second randomized search over the forest's settings improved it by less than the noise between folds (RMSE about $8,539 vs $8,610). Tuning stopped there.
- Differences between models of a few hundred dollars in RMSE are within the fold-to-fold noise. The MAE gaps between the forest and the boosting models are larger than the noise.

### Final model

The tuned random forest (randomized search over number of trees, depth, leaf size and features per split), refit on the full training set and saved with `joblib`.

---

## Final evaluation (test set, used once)

| Metric                | Cross-validation | Test set                                         |
| --------------------- | ---------------- | ------------------------------------------------ |
| MAE                   | $3,172           | **$3,201**                                 |
| Median absolute error | $1,846           | **$1,842**                                 |
| Median % error        | 10.0%            | **10.1%**                                  |
| RMSE                  | not recorded     | **$5,497** (95% interval $5,224 to $5,758) |

The test results match cross-validation, so the model is not overfitted to the training data or the tuning.

**Baseline comparison.** A lookup that predicts the median training price for the same make and year (falling back to make, then overall):

|                | Make + year lookup | Random forest |
| -------------- | ------------------ | ------------- |
| RMSE           | $10,588            | $5,497        |
| MAE            | $6,481             | $3,201        |
| Median % error | 21.2%              | 10.1%         |

### Error analysis

- The typical car is predicted within about 10%. The RMSE is higher than the MAE because a minority of large misses remains: the worst 5% of cars account for about 65% of the squared error (83% before the $100,000 cap).
- By price band, the median percentage error is about 8 to 10% for cars above about $10,500, but about 20% for the cheapest band (up to about $10,500), where the mean percentage error is about 36%.
- The largest remaining misses are cars listed far above what their age and kilometres imply: nearly-new Chinese EVs with a few thousand kilometres (priced like new cars), enthusiast or collector cars (such as a Skyline, a 1985 Commodore, a G-500), and a few probable price errors.

### Feature importance

| Feature      | Importance |
| ------------ | ---------- |
| year         | 35.9%      |
| odometer_km  | 19.4%      |
| engine_cc    | 18.7%      |
| make         | 9.5%       |
| make_model   | 8.8%       |
| fuel_type    | 4.8%       |
| region       | 2.1%       |
| transmission | 0.9%       |

Forest importances favour numeric columns and columns with many categories. Read them as "what the model relies on", not as the true size of each factor's effect.

---

## Price-check tool

`price_check(make, model_name, year, odometer_km, fuel_type, transmission, region, engine_cc)` loads the saved model and returns an estimate with a rough range of plus or minus 10% (about half of test predictions land within that). Helper functions `find_make` and `find_model` look up the exact spellings used in the data (makes and models are lowercase with hyphens, for example `land-cruiser`; fuel type, transmission and region are capitalised, for example `Petrol`, `Tiptronic`, `Canterbury`). Unseen makes or models fall into the "infrequent" group instead of causing an error.

The saved model refers to the custom pieces `EngineFiller`, `join_make_model` and `make_model_names` by name, so they must be defined before `joblib.load` is called.

**A real-world check:** for a 2012 Holden Barina Spark (manual, about 125,000 km, Canterbury), the model estimated $8,000 while a Facebook Marketplace ad asked $4,500. Looking at Trade Me showed that most sellers there are dealers, who price higher than private sellers. This is the main reason to treat the estimate as a dealer-style asking price. See [Limitations](#limitations).

---

## What the model says about used car prices

The analysis below comes from "what if" predictions with the trained model: take real cars from the data, change one thing, and see how the predicted price moves. These describe patterns in asking prices and do not prove cause and effect. The model gives no confidence intervals, so small differences should not be ranked.

### Depreciation: age and kilometres

Values are read from the plots, so they are approximate.

**By age** (the same cars with only the year changed; the raw median asking price by year is shown for comparison):

| Age      | Model         | Raw median    |
| -------- | ------------- | ------------- |
| 0 years  | about $36,000 | about $53,000 |
| 5 years  | about $26,000 | about $26,500 |
| 10 years | about $17,000 | about $16,000 |
| 15 years | about $11,000 | about $9,000  |
| 20 years | about $9,700  | about $6,500  |

- The model's curve loses roughly 6 to 8% of value per year up to about 15 years, then flattens.
- The raw curve is steeper early on because new cars are also pricier models, more EVs and low-kilometre cars. The model holds each car's make, fuel and kilometres fixed, so it shows age on its own. In the first two or three years the model is unreliable (it prices young cars with the kilometres of old cars, which barely exists in the data), so the truth probably sits between the two lines.

**By kilometres** (age, make, fuel and region held fixed):

- About $25,000 at 10,000 km, $19,000 at 100,000 km, $16,500 at 150,000 km and $14,000 at 250,000 km.
- Roughly $700 per 10,000 km up to 100,000 km, about $450 per 10,000 km from 100,000 to 200,000 km, and almost nothing beyond 200,000 km.
- The ends of the curve (very low or very high kilometres for a car's age) are the least reliable parts, so trust roughly 30,000 to 200,000 km.

**Age costs more than driving.** From age 3 to 8, a car loses roughly $1,700 a year, while a typical year of driving (12,000 to 15,000 km) costs roughly $800 to $1,000 in kilometres alone.

### Value sweet spot

Both curves flatten out around 10 to 15 years and about 150,000 km, where the loss per year falls to a few hundred dollars. Cars about 8 to 12 years old with 100,000 to 150,000 km have taken most of their depreciation. This says nothing about reliability, and older cars can cost more to keep running.

### Which makes hold their value

Retention is the predicted price at age 8 (about 96,000 km) as a percentage of the predicted price at age 3 (about 36,000 km), using each make's own cars, at an assumed 12,000 km per year. Makes with at least 300 cars.

| Make          | Cars   | Price at age 3 | Price at age 8 | Retention |
| ------------- | ------ | -------------- | -------------- | --------- |
| MG            | 403    | $23,858        | $15,425        | 64.7%     |
| Honda         | 2,196  | $31,527        | $20,271        | 64.3%     |
| Subaru        | 2,750  | $32,492        | $20,529        | 63.2%     |
| Kia           | 1,143  | $31,773        | $19,941        | 62.8%     |
| Mazda         | 3,750  | $32,888        | $20,074        | 61.0%     |
| Suzuki        | 1,291  | $23,259        | $13,938        | 59.9%     |
| Toyota        | 10,574 | $37,296        | $21,744        | 58.3%     |
| Mitsubishi    | 2,296  | $37,019        | $21,479        | 58.0%     |
| Hyundai       | 1,455  | $37,087        | $20,244        | 54.6%     |
| Land Rover    | 801    | $86,549        | $46,544        | 53.8%     |
| Volkswagen    | 1,610  | $41,868        | $21,983        | 52.5%     |
| Lexus         | 860    | $64,331        | $33,677        | 52.3%     |
| Jeep          | 383    | $64,418        | $33,505        | 52.0%     |
| Ford          | 1,419  | $47,855        | $24,853        | 51.9%     |
| Nissan        | 4,349  | $32,192        | $16,559        | 51.4%     |
| Mini          | 507    | $38,030        | $19,555        | 51.4%     |
| Audi          | 1,353  | $53,044        | $25,137        | 47.4%     |
| BMW           | 1,656  | $52,124        | $24,314        | 46.6%     |
| Mercedes-Benz | 1,616  | $57,873        | $25,579        | 44.2%     |
| Holden        | 1,251  | $51,606        | $22,764        | 44.1%     |
| Jaguar        | 320    | $61,181        | $24,906        | 40.7%     |

Read it as three tiers, not a strict ranking:

- **Hold value best (about 61 to 65%):** MG, Honda, Subaru, Kia, Mazda.
- **Middle (about 51 to 60%):** Suzuki, Toyota, Mitsubishi, Hyundai, Land Rover, Volkswagen, Lexus, Jeep, Ford, Nissan, Mini.
- **Lose the most (about 41 to 47%):** Audi, BMW, Mercedes-Benz, Holden, Jaguar.

Caveats: gaps of a point or two are noise (MG, Honda, Subaru and Kia are effectively tied). MG's first place is shaky because its cars are probably mostly recent, so its age-8 figure is partly a guess. Percentages hide dollars: Land Rover keeps 54% but loses about $40,000, while Toyota loses about $15,500 and Suzuki about $9,300.

### Hybrid and other fuel-type premiums

Take real petrol cars of models that also exist in the other fuel type (at least 20 cars of each), change only the fuel type, and compare predicted prices.

| Compared with petrol | Models used | Model difference | Raw difference in median price |
| -------------------- | ----------- | ---------------- | ------------------------------ |
| Hybrid               | 44          | +$1,340 (+10.6%) | +$5,451                        |
| Diesel               | 36          | +$2,155 (+11.3%) | +$4,540                        |
| Plug-in hybrid       | 7           | +$4,900 (+20.8%) | +$3,041                        |
| Electric             | 2           | +$8,327 (+41.5%) | +$8,360                        |

- The hybrid result is the most reliable: about +$1,340, or roughly 10%, for the same car as a hybrid. About three quarters of the raw gap comes from hybrids being newer, lower-kilometre or higher-spec cars.
- The diesel what-if keeps the engine size unchanged, so part of the real diesel premium (bigger engines, 4WD) is not captured.
- The plug-in hybrid figure rests on 7 models and the electric figure on only 2 models (232 cars), so neither should be quoted as a general premium.
- Fuel savings and running costs are not in the data, so none of this says whether a hybrid pays for itself.

### Does region matter?

Same cars, only the region changed, compared with Auckland (regions with at least 300 cars).

| Region          | Cars   | Difference vs Auckland |
| --------------- | ------ | ---------------------- |
| Wellington      | 4,005  | +$407 (+2.1%)          |
| Hawke's Bay     | 1,062  | +$313 (+1.7%)          |
| Nelson Bays     | 963    | +$272 (+1.5%)          |
| Waikato         | 3,803  | +$247 (+1.4%)          |
| Taranaki        | 493    | +$216 (+1.2%)          |
| Northland       | 783    | +$214 (+1.2%)          |
| Otago           | 1,756  | +$201 (+1.1%)          |
| Southland       | 662    | +$195 (+1.0%)          |
| Manawatu        | 1,110  | +$172 (+0.9%)          |
| Timaru - Oamaru | 417    | +$169 (+0.9%)          |
| Bay of Plenty   | 2,004  | +$159 (+0.9%)          |
| Whanganui       | 325    | +$157 (+0.9%)          |
| Canterbury      | 7,470  | +$131 (+0.9%)          |
| Auckland        | 19,611 | $0                     |

Every region is within about $400 (2%) of Auckland, so there is no meaningful regional effect, and the order is likely noise. The raw median prices differ more (for example Hawke's Bay about $23,990 against Auckland's $18,300), but mostly because different cars are sold there, not because of the location. Regions with fewer than 300 cars were left out.

### Best value near $10,000

Cars priced from $8,500 to $11,500 (5,073 cars): the typical car is a 2013 with about 118,000 km. These models have at least 30 cars in the band and do better than that:

| Model          | Cars | Median price | Median year | Median km |
| -------------- | ---- | ------------ | ----------- | --------- |
| Nissan Note    | 191  | $10,485      | 2017        | 82,600    |
| Mazda Demio    | 124  | $10,362      | 2015        | 78,958    |
| Honda Fit      | 130  | $9,990       | 2014        | 88,088    |
| Toyota Aqua    | 433  | $9,989       | 2014        | 100,350   |
| Suzuki Swift   | 139  | $9,990       | 2014        | 105,143   |
| Subaru Impreza | 186  | $10,125      | 2014        | 109,893   |

They are mostly small Japanese-import hatchbacks. Honda and Mazda also held their value well in the make comparison, which helps at resale, while Nissan lost value fastest of the common makes, which is partly why a young Note is cheap. Some models look young for the money but are heavily used (Holden Captiva about 141,000 km, Holden Trax about 125,000 km, Hyundai Santa Fe about 220,000 km), and a few have too few cars to trust (Trax 37, VW Polo 31, Santa Fe 33).

---

## Limitations

- **Asking prices, not sale prices.** Trade Me does not publish what cars sold for, and many listings are "or near offer". Everything here describes what sellers ask.
- **Mostly dealer listings.** No seller-type column was kept, so dealer and private listings cannot be separated. The model learned dealer-style prices, and private sales (for example on Facebook Marketplace) will usually be lower. This was seen in a real-world check (model $8,000 against an ad of $4,500).
- **Overestimates cheaper cars.** In informal testing against current listings, the model was accurate for moderate and expensive cars but too high for cars under about $20,000, especially under $10,000. The cheapest price band also has the highest percentage error (median about 20%). A signed error check by price band was not run, so the size of the bias is not measured.
- **Missing information.** The model cannot see trim level, condition, WOF or registration status, accident history or service history, which drive a lot of price. WOF information appears on some listing pages but was not in the scraped data.
- **Scope.** It covers normal used cars up to $100,000, without new cars or classics. It is not meant for luxury, exotic, collector or nearly-new cars, and it is a bit less reliable close to the $100,000 cap.
- **Remaining large errors:** nearly-new cars with a few thousand kilometres that are priced like new, enthusiast or collector cars, probable price typos, and rare makes or models grouped as "infrequent".
- **Analysis caveats.** The "what if" results use one trained model, without confidence intervals. They are only reliable where the data has plenty of similar cars, the early years of the age curve are too low, and electric and plug-in premiums rest on very few models. They show association, not cause. Feature importances favour numeric and many-category columns.
- **Reliability is not in the data.** Nothing here says how often a car breaks down or what it costs to run. For a purchase, use outside sources, a vehicle history report and a mechanic's inspection.
- **Snapshot in time.** Prices and listings change, and some listings are already sold. Relisted cars may appear twice under different listing IDs (not checked).
- **Data availability.** The scraped data is not included in this repository, because Trade Me's terms restrict automated access and reuse. Check those terms before collecting or sharing data.

---

## Possible next steps

- Keep the seller (a member ID is available in the listing data) to separate dealers from private sellers, and check how much of the cheap-car overestimate it explains.
- Extract trim and variant details from the listing title (such as "Limited", "AWD", "hybrid").
- Measure the signed error by price band and calibrate the predictions, or lower the price cap.
- Add confidence intervals with a bootstrap.
- Re-scrape later to track which listings disappear, as a rough proxy for sold cars and sale prices.
- Build a "bargain list" of listings priced furthest below the model's prediction, limited to common makes and models.
- Tune LightGBM and XGBoost properly (only the default versions were run).

---

## Tools

Python, pandas, NumPy, scikit-learn (pipelines, random forest, cross-validation), LightGBM, XGBoost, matplotlib, Playwright, joblib.

## Files

- `scraping/parse_page.py`, `scraping/scrape_wide.py` (and the wider scraping script): data collection.
- `1_cleaning.ipynb, 2-3_preprocessing.ipynb, 4_model_evaluation.ipynb`: cleaning, exploration, preprocessing pipeline, model selection and final evaluation.
- `5_test_model.ipynb`: manual test model with current trademe listings
- `6_model_analysis.ipynb`: feature importance, depreciation, make comparison, fuel type, region and value analysis.
- `used_car_price_model.pkl`: the saved model.
