2. Development Log





Entry 1: Initial Data Acquisition and Source Selection

Date: December 12, 2026

Category: Research / Data Collection

Objective: Identify and acquire historical hurricane datasets that could be used to train, evaluate, and validate the hurricane forecast correction system.

Actions Taken:

Researched multiple websites and public databases containing historical hurricane forecast and observational data.

Identified and downloaded datasets covering 13 hurricanes (individual storm names and sources to be documented separately).

Collected data from NOAA, Google Weather Lab, NASA Earthdata, and other publicly accessible scientific databases.

Used Claude AI as an organizational and research assistance tool to help sort, categorize, and understand the downloaded datasets.

Data Sources Identified:

Dataset

Source

Purpose

NOAA IBTrACS Best Track

NOAA NCEI

Historical observed hurricane intensity, serving as the reference for actual storm intensity.

Google Weather Lab (WeatherNext)

Google DeepMind

Existing AI-generated hurricane intensity forecasts to be evaluated and corrected.

TC PRIMED

NOAA / Colorado State University

Environmental conditions, including wind shear, ocean temperature, humidity, and microwave satellite observations of storm cores.

NHC Forecast Archive

National Hurricane Center

Official hurricane forecasts for comparison, initially focusing on Hurricane Milton.

CYGNSS Satellite Winds

NASA PO.DAAC / Earthdata

Independent satellite-based surface wind observations for forecast validation.

Learning Achievement: Learned how different meteorological datasets contribute to hurricane forecasting, including the distinction between observed storm intensity, AI-generated forecasts, environmental measurements, and satellite observations.





Entry 2: Historical Data Selection and Preprocessing

Date: December 12, 2026

Category: Data Processing / Technical Decisions

Decision: Focused the initial dataset on Atlantic hurricanes from 2023–2026 to align with the available coverage of Google Weather Lab's WeatherNext forecasts.

Actions Taken:

Selected historical Atlantic hurricane observations and forecasts.

Used NOAA IBTrACS Best Track as the reference for actual hurricane intensity.

Established a rapid intensification (RI) classification:

RI = 1 when maximum sustained wind speed increases by at least 30 knots within 24 hours.

RI = 0 otherwise.

Identified 74 rapid intensification instances across 19 storms in the assembled analysis.

Matched WeatherNext forecasts with the corresponding observed wind speeds 24 hours later.

Organized the information into a structured dataset for future machine learning development.

Reasoning: Using historical observations alongside existing AI forecasts provides the information needed to evaluate forecast errors and identify patterns associated with inaccurate predictions.

Learning Achievement: Learned how to establish classification labels, align historical forecast data with observational records, and prepare time-dependent meteorological data for machine learning.





Entry 3: Environmental and Satellite Feature Engineering

Date: December 12, 2026

Category: Data Processing / Feature Engineering

Objective: Incorporate additional atmospheric, oceanic, and satellite information that could explain why an existing AI forecast might be inaccurate.

Environmental Features Added from TC PRIMED:

Vertical wind shear.

Ocean temperature.

Atmospheric humidity.

Moisture conditions.

Distance to land.

Potential intensity (the storm's environmental potential for further strengthening).

Satellite Features Added:

Used microwave satellite observations to examine the internal structure of hurricanes.

The most recent available microwave satellite pass within the six hours preceding each forecast was selected.

Extracted characteristics included:

Storm-top temperature.

Storm-core structure.

Eyewall closure.

Technical Decision: Used satellite observations from before the forecast time rather than observations collected afterward.

Reasoning: Preventing future information from entering the model is essential to avoid data leakage. A forecasting system must make predictions using only information that would actually have been available at prediction time.

Learning Achievement: Learned about feature engineering, microwave satellite observations, hurricane eyewall structure, and the importance of preventing temporal data leakage in predictive machine learning systems.





Entry 4: Dataset Integration and Organization

Date: December 12, 2026

Category: Data Engineering

Decision: Combine the forecast, observational, environmental, and satellite information into one structured dataset.

Actions Taken:

Matched the WeatherNext forecast with the actual observed hurricane intensity.

Integrated TC PRIMED environmental measurements.

Incorporated extracted microwave satellite characteristics.

Organized the information into a unified table.

Established one row per storm observation/forecast time.

Result:

673 total observations.

16 input features.

Corresponding target values for model development and evaluation.

Reasoning: Combining the different datasets allows the correction model to examine relationships between existing AI forecasts, actual hurricane intensity, environmental conditions, and storm structure.

Learning Achievement: Learned how to integrate multiple scientific datasets into a unified machine learning dataset and organize input features alongside prediction targets.





Entry 5: Preliminary Forecast Performance Analysis

Date: December 12, 2026

Category: Exploratory Data Analysis / Model Research

Objective: Examine the existing WeatherNext forecasts to identify potential systematic forecasting errors.

Preliminary Findings:

Normal forecasting conditions:

WeatherNext demonstrated an average intensity error of approximately 6.5 knots in the initial analysis.

Rapid intensification conditions:

WeatherNext underestimated hurricane intensity by approximately 12 knots on average during RI cases.

Hurricane Milton:

Identified a forecast error reaching approximately 49 knots in the initial comparison.

Environmental patterns associated with RI:

Lower wind shear.

Warmer ocean conditions.

Increased atmospheric moisture.

Smaller storm cores.

Colder storm tops.

More completely closed eyewalls.

Significance: These preliminary findings suggest that environmental and structural characteristics may provide useful information for identifying when an existing AI forecast is likely to underestimate hurricane intensity.

Learning Achievement: Learned how to examine forecast errors, identify potential systematic biases, and investigate relationships between meteorological conditions and rapid intensification.





Entry 6: Evaluation of CYGNSS as an Independent Validation Source

Date: December 12, 2026

Category: Data Evaluation / Technical Decision

Decision: Excluded CYGNSS wind measurements from the initial validation workflow because of significant underestimation in strong-storm conditions.

Observation:

CYGNSS underestimated wind speeds by approximately 61 knots in cases where actual wind speeds exceeded 96 knots in the initial comparison.

Reasoning: An independent validation source must provide sufficiently reliable measurements under the conditions being evaluated. The observed discrepancy made CYGNSS unsuitable as a straightforward independent check for strong hurricane winds in this dataset.

Learning Achievement: Learned that independent observational datasets have limitations and that validation sources must be evaluated for measurement reliability before being incorporated into a forecasting system.





Entry 7: Clean Dataset Organization

Date: December 12, 2026

Category: Data Management / Project Organization

Decision: Transferred the processed and integrated dataset into the GitHub project's data/clean directory.

Actions Taken:

Separated the processed dataset from the original downloaded data.

Organized the cleaned dataset within the designated project directory.

Established a distinction between original source data and data prepared for machine learning.

Reasoning: Maintaining separate raw and processed data directories preserves the original datasets and makes the data preparation process easier to track, reproduce, and update.

Learning Achievement: Learned the importance of maintaining an organized data pipeline and separating original datasets from processed machine learning inputs.
