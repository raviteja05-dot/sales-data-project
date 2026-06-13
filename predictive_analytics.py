import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Load data
data = pd.read_csv("sales_data.csv")

X = data[['Month']]
y = data['Sales']

# Train model
model = LinearRegression()
model.fit(X, y)

# Predict future months
future_months = pd.DataFrame({'Month':[13,14,15,16,17,18]})
predictions = model.predict(future_months)

print("Future Predictions:")
for month, sale in zip(future_months['Month'], predictions):
    print(f"Month {month}: {sale:.2f}")

# Plot
plt.scatter(X, y, label='Historical Data')
plt.plot(data['Month'], model.predict(X), label='Regression Line')

plt.scatter(
    future_months['Month'],
    predictions,
    marker='x',
    s=100,
    label='Predictions'
)

plt.xlabel("Month")
plt.ylabel("Sales")
plt.title("Predictive Analytics Using Historical Data")
plt.legend()
plt.show()