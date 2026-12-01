
## Project objectives

**Title:** What's a fair price? A used-car price model and bargain finder for NZ buyers under $10k

**Main question:** Given a used car's age, odometer, make/model, fuel type, transmission, engine size and region, what is a fair asking price on Trade Me, and which listings are priced well below that?

**Objectives**

* **Build a price prediction model** for asking price, using the book's workflow: train/test split, preprocessing pipeline, baseline vs linear regression vs random forest (maybe gradient boosting), cross-validation, then tuning.
* **Report error in dollars** (MAE and RMSE) and compare against a simple baseline, such as the median price per make.
* **Create a "price check" tool** where you enter a car's details and get an expected price range to judge a listing.
* **Measure depreciation:** how much value a car loses per year of age and per 10,000 km.
* **Quantify the hybrid premium:** how much more hybrids cost than petrol cars, after accounting for age and odometer.
* **Compare makes** to see which ones hold their value best.
* **Test whether region matters** (e.g. Auckland vs Canterbury) for otherwise similar cars.
* **Produce a bargain list:** the listings with the biggest gap between asking price and predicted price, treated as "worth a closer look" because the data can't see condition or damage.
