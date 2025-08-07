**About the Dataset**

The dataset, titled `DisasterDeclarationsSummaries.csv`, is a structured summary of disaster declarations issued by the Federal Emergency Management Agency (FEMA) in the United States. It comprises over 67,000 records and 28 attributes detailing various aspects of federally recognized disasters, such as declaration dates, incident types, geographical identifiers, program activations, and response types. Each row corresponds to a specific disaster declaration, containing both qualitative and quantitative variables.

Key attributes in the dataset include:

* `incidentType`: The type of natural disaster (e.g., Fire, Hurricane, Flood, Severe Storm)
* `state`: The U.S. state where the disaster occurred
* `declarationDate`: The date the disaster was officially declared by FEMA
* `fyDeclared`: Fiscal year in which the disaster was declared
* `region`: FEMA-assigned region number
* `fipsStateCode` and `fipsCountyCode`: Geographical identifiers
* `declarationType`: The nature of FEMA’s declaration (e.g., DR for major disaster, EM for emergency, FM for fire management)
* `designatedArea`: Specific affected area (e.g., counties, tribal lands)

The dataset includes temporal, spatial, and categorical information, making it suitable for tasks such as classification, forecasting, and regional analysis.

**About the Selected Features for Prediction**

For the purpose of predicting the type of disaster (`incidentType`), we selected a subset of logical and informative features that are typically known or available at or before the time of disaster declaration. These features are:

1. **state**: Provides a geographic indication; disaster types are often state-specific (e.g., hurricanes in FL, wildfires in CA).
2. **region**: A numeric FEMA region that encapsulates a group of states with similar disaster trends.
3. **fyDeclared**: The fiscal year allows capturing temporal trends and seasonal variability across years.
4. **tribalRequest**: A binary flag indicating if the declaration was requested by a tribal authority; can correlate with specific regional vulnerabilities.
5. **fipsStateCode** and **fipsCountyCode**: Encoded location identifiers that help in clustering and mapping patterns.
6. **declarationType**: Indicates the type of FEMA declaration; while not a direct predictor, it can still suggest the nature or scale of the disaster.
7. **month**: Extracted from `declarationDate`, used to capture seasonality (e.g., floods during spring).
8. **season**: Derived from the month to provide higher-level seasonal grouping (Winter, Spring, Summer, Fall).

These features were selected due to their availability prior to identifying the disaster type and their logical relevance to geographic, temporal, and administrative factors that influence disaster patterns.

This selection enables the model to generalize well and make informed predictions on unseen disaster declarations, particularly when restricted to the top 5 most common types: Severe Storm, Hurricane, Flood, Biological, and Fire.
