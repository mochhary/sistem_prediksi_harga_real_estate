import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 1. Load the Predictions
df = pd.read_csv('../outputs/final_predictions.csv')

# 2. Setup Data for Plotting
locations = df['location']
actual_prices = df['price']
predicted_prices = df['predicted_price']

x = np.arange(len(locations))  # Label locations
width = 0.35  # Width of the bars

# 3. Create the Plot
plt.figure(figsize=(10, 6))

# Create two sets of bars
rects1 = plt.bar(x - width/2, actual_prices, width, label='Actual Price', color='#1f77b4')
rects2 = plt.bar(x + width/2, predicted_prices, width, label='Predicted Price', color='#ff7f0e')

# 4. Add Labels and Title
plt.xlabel('Location')
plt.ylabel('Price (in Tens of Millions)')
plt.title('Actual vs. Predicted Property Prices')
plt.xticks(x, locations)
plt.legend()

# 5. Add Value Labels
def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        plt.annotate(f'₹{height/1000000:.1f}M',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

autolabel(rects1)
autolabel(rects2)

plt.tight_layout()

# 6. Save and Show
output_path = '../outputs/comparison_chart.png'
plt.savefig(output_path)
print(f"Chart saved to: {output_path}")
plt.show()