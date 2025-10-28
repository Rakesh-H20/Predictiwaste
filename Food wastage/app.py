import pandas as pd
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import joblib
import warnings
from ttkthemes import ThemedTk

warnings.filterwarnings("ignore")

data = pd.read_csv(r"C:\\Users\\HP\\Documents\\Food wastage\\food_wastage_data.csv")
data.fillna(method='ffill', inplace=True)

categorical_columns = ['Type of Food', 'Event Type', 'Storage Conditions', 'Preparation Method', 'Geographical Location', 'Purchase History', 'Seasonality', 'Pricing']
label_encoders = {}
encoded_value_maps = {}

for col in categorical_columns:
    if data[col].dtype == 'object':
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col])
        label_encoders[col] = le
        encoded_value_maps[col] = dict(zip(le.classes_, le.transform(le.classes_)))

X = data.drop("Wastage Food Amount", axis=1)
y = data["Wastage Food Amount"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

best_model = RandomForestRegressor(n_estimators=100, random_state=42)
best_model.fit(X_train_scaled, y_train)

model_filename = "best_food_wastage_model.pkl"
joblib.dump((best_model, scaler, label_encoders), model_filename)

def predict_food_wastage(inputs):
    model, scaler, encoders = joblib.load(model_filename)
    input_data = []

    for col, value in inputs.items():
        if col in encoders:
            input_data.append(encoders[col].transform([value])[0])
        else:
            input_data.append(float(value))

    input_data_scaled = scaler.transform([input_data])
    prediction = model.predict(input_data_scaled)[0]
    return prediction

def get_wastage_suggestion(prediction):
    if prediction < 30:
        return "Wastage is minimal. Maintain current practices.", "green"
    elif prediction < 40:
        return "Moderate wastage detected. Optimize portion sizes.", "orange"
    else:
        return "High wastage predicted. Improve storage and inventory practices.", "red"

class FoodWastageApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Food Wastage Prediction App")
        self.root.geometry("600x600")
        self.root.configure(bg="#2e2e2e")

        self.input_values = {}

        title_label = tk.Label(root, text="Food Wastage Prediction", font=("Helvetica", 18, "bold"), fg="white", bg="#2e2e2e")
        title_label.pack(pady=10)

        form_frame = tk.Frame(root, bg="#2e2e2e")
        form_frame.pack(pady=10)

        row_num = 0
        for col in X.columns:
            label = tk.Label(form_frame, text=col, font=("Arial", 12), fg="white", bg="#2e2e2e")
            label.grid(row=row_num, column=0, padx=10, pady=5, sticky='w')

            if col in categorical_columns:
                values = list(encoded_value_maps[col].keys())
                self.input_values[col] = ttk.Combobox(form_frame, values=values, state='readonly')
                self.input_values[col].grid(row=row_num, column=1, padx=10, pady=5)
            elif col == "Number of Guests":
                self.input_values[col] = ttk.Combobox(form_frame, values=list(range(205, 496)), state='readonly')
                self.input_values[col].grid(row=row_num, column=1, padx=10, pady=5)
            elif col == "Quantity of Food":
                self.input_values[col] = ttk.Combobox(form_frame, values=list(range(280, 501)), state='readonly')
                self.input_values[col].grid(row=row_num, column=1, padx=10, pady=5)
            else:
                self.input_values[col] = tk.Entry(form_frame)
                self.input_values[col].grid(row=row_num, column=1, padx=10, pady=5)

            row_num += 1

        predict_button = tk.Button(root, text="Predict", command=self.make_prediction, bg="#4CAF50", fg="white", font=("Arial", 12, "bold"))
        predict_button.pack(pady=10)

        self.result_label = tk.Label(root, text="", font=("Arial", 14), fg="white", bg="#2e2e2e")
        self.result_label.pack(pady=5)

        self.suggestion_label = tk.Label(root, text="", font=("Arial", 12), fg="white", bg="#2e2e2e")
        self.suggestion_label.pack(pady=5)

    def make_prediction(self):
        inputs = {}
        for col, widget in self.input_values.items():
            value = widget.get()
            if not value:
                messagebox.showerror("Input Error", f"Please provide a value for '{col}'")
                return

            inputs[col] = value

        try:
            prediction = predict_food_wastage(inputs)
            suggestion, color = get_wastage_suggestion(prediction)
            self.result_label.config(text=f"Predicted Wastage Amount: {prediction:.2f} units", fg=color)
            self.suggestion_label.config(text=f"Suggestion: {suggestion}", fg=color)
        except Exception as e:
            messagebox.showerror("Prediction Error", str(e))

if __name__ == "__main__":
    root = ThemedTk(theme="radiance")
    app = FoodWastageApp(root)
    root.mainloop()