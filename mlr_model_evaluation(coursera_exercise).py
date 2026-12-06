import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from statsmodels.formula.api import ols

penguins = sns.load_dataset("penguins")

# sns.scatterplot(data=penguins, y="bill_length_mm", x="body_mass_g", hue="species")
# sns.pairplot(penguins, hue="species", kind="reg")
# plt.show()

penguins = penguins[["body_mass_g", "bill_length_mm", "sex", "species"]]

# Rename columns
penguins.columns = ["body_mass_g", "bill_length_mm", "gender", "species"]

# Drop rows with missing values
penguins.dropna(inplace=True)

# Reset index
penguins.reset_index(inplace=True, drop=True)

print(penguins.head())

# Subset X and y variables
penguins_X = penguins[["bill_length_mm", "gender", "species"]]
penguins_y = penguins[["body_mass_g"]]


# Create training data sets and holdout (testing) data sets
X_train, X_test, y_train, y_test = train_test_split(
    penguins_X, penguins_y, test_size=0.3, random_state=42
)

ols_formula = "body_mass_g ~ bill_length_mm + C(gender) + C(species)"

# Create OLS dataframe
ols_data = pd.concat([X_train, y_train], axis=1)

# Create OLS object and fit the model
OLS = ols(formula=ols_formula, data=ols_data)
model = OLS.fit()

# Get model results
print(model.summary())
