import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np

class InsurancePredictorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Medical Insurance Cost Predictor")
        self.root.geometry("1000x900")
        self.root.configure(bg='#f0f8ff')  # Alice blue background
        
        # Debug: Print current working directory and check file existence
        import os
        print("[DEBUG] Current working directory:", os.getcwd())
        model_path = "./insurance_cost_xgboost_model.pkl"
        scaler_path = "./insurance_cost_scaler.pkl"
        print(f"[DEBUG] Model file exists: {os.path.exists(model_path)} ({model_path})")
        print(f"[DEBUG] Scaler file exists: {os.path.exists(scaler_path)} ({scaler_path})")
        # Try to load the model and scaler
        try:
            self.model = joblib.load(model_path)
            self.scaler = joblib.load(scaler_path)
            self.model_loaded = True
        except Exception as e:
            self.model_loaded = False
            messagebox.showerror("Error", f"Model files not found or could not be loaded. Please ensure 'insurance_cost_xgboost_model.pkl' and 'insurance_cost_scaler.pkl' are in the same directory.\nError: {str(e)}")
        
        # Create the UI
        self.create_widgets()
        
    def create_widgets(self):
        # Main title
        title_label = tk.Label(self.root, text="Medical Insurance Cost Prediction", 
                              font=("Arial", 18, "bold"), bg='#f0f8ff', fg='#2e8b57')
        title_label.pack(pady=20)
        
        # Description
        desc_label = tk.Label(self.root, 
                             text="Enter your information below to estimate your medical insurance costs",
                             font=("Arial", 10), bg='#f0f8ff', fg='#696969')
        desc_label.pack(pady=(0, 20))
        
        # Create input frame
        input_frame = tk.Frame(self.root, bg='#f0f8ff')
        input_frame.pack(pady=10)
        
        # Age input
        tk.Label(input_frame, text="Age:", font=("Arial", 10, "bold"), 
                bg='#f0f8ff').grid(row=0, column=0, padx=10, pady=10, sticky='e')
        self.age_var = tk.IntVar(value=30)
        age_spinbox = tk.Spinbox(input_frame, from_=18, to=100, textvariable=self.age_var, 
                                width=20, font=("Arial", 10))
        age_spinbox.grid(row=0, column=1, padx=10, pady=10)
        
        # Sex input
        tk.Label(input_frame, text="Sex:", font=("Arial", 10, "bold"), 
                bg='#f0f8ff').grid(row=1, column=0, padx=10, pady=10, sticky='e')
        self.sex_var = tk.StringVar(value="female")
        sex_combobox = ttk.Combobox(input_frame, textvariable=self.sex_var, 
                                   values=["female", "male"], width=18, font=("Arial", 10), state="readonly")
        sex_combobox.grid(row=1, column=1, padx=10, pady=10)
        
        # BMI input
        tk.Label(input_frame, text="BMI:", font=("Arial", 10, "bold"), 
                bg='#f0f8ff').grid(row=2, column=0, padx=10, pady=10, sticky='e')
        self.bmi_var = tk.DoubleVar(value=22.0)
        bmi_spinbox = tk.Spinbox(input_frame, from_=15.0, to=50.0, increment=0.1, 
                                textvariable=self.bmi_var, width=20, font=("Arial", 10))
        bmi_spinbox.grid(row=2, column=1, padx=10, pady=10)
        
        # Children input
        tk.Label(input_frame, text="Children:", font=("Arial", 10, "bold"), 
                bg='#f0f8ff').grid(row=3, column=0, padx=10, pady=10, sticky='e')
        self.children_var = tk.IntVar(value=0)
        children_spinbox = tk.Spinbox(input_frame, from_=0, to=10, textvariable=self.children_var, 
                                     width=20, font=("Arial", 10))
        children_spinbox.grid(row=3, column=1, padx=10, pady=10)
        
        # Smoker input
        tk.Label(input_frame, text="Smoker:", font=("Arial", 10, "bold"), 
                bg='#f0f8ff').grid(row=4, column=0, padx=10, pady=10, sticky='e')
        self.smoker_var = tk.StringVar(value="no")
        smoker_combobox = ttk.Combobox(input_frame, textvariable=self.smoker_var, 
                                      values=["no", "yes"], width=18, font=("Arial", 10), state="readonly")
        smoker_combobox.grid(row=4, column=1, padx=10, pady=10)
        
        # Region input
        tk.Label(input_frame, text="Region:", font=("Arial", 10, "bold"), 
                bg='#f0f8ff').grid(row=5, column=0, padx=10, pady=10, sticky='e')
        self.region_var = tk.StringVar(value="southwest")
        region_combobox = ttk.Combobox(input_frame, textvariable=self.region_var, 
                                      values=["northeast", "northwest", "southeast", "southwest"], 
                                      width=18, font=("Arial", 10), state="readonly")
        region_combobox.grid(row=5, column=1, padx=10, pady=10)
        
        # Prediction button
        predict_button = tk.Button(self.root, text="Predict Insurance Cost", 
                                  command=self.predict_cost, font=("Arial", 12, "bold"),
                                  bg='#2e8b57', fg='white', padx=20, pady=10)
        predict_button.pack(pady=20)
        
        # Result display
        self.result_var = tk.StringVar(value="Prediction will appear here")
        result_label = tk.Label(self.root, textvariable=self.result_var, 
                               font=("Arial", 14, "bold"), bg='#f0f8ff', fg='#2e8b57')
        result_label.pack(pady=10)
        
        # Visualization frame
        viz_frame = tk.Frame(self.root, bg='#f0f8ff')
        viz_frame.pack(pady=20, fill=tk.BOTH, expand=True)
        
        # Create a matplotlib figure
        self.fig, self.ax = plt.subplots(figsize=(7, 4), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=viz_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Initial empty plot
        self.ax.text(0.5, 0.5, 'Prediction visualization will appear here', 
                    horizontalalignment='center', verticalalignment='center', 
                    transform=self.ax.transAxes, fontsize=12)
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.canvas.draw()
        
    def predict_cost(self):
        if not self.model_loaded:
            messagebox.showerror("Error", "Model not loaded. Cannot make prediction.")
            return
            
        try:
            # Get input values
            age = self.age_var.get()
            sex = 1 if self.sex_var.get() == "male" else 0
            bmi = self.bmi_var.get()
            children = self.children_var.get()
            smoker = 1 if self.smoker_var.get() == "yes" else 0
            region = self.region_var.get()
            
            # Create a dataframe from input
            input_data = pd.DataFrame({
                'age': [age],
                'sex': [sex],
                'bmi': [bmi],
                'children': [children],
                'smoker': [smoker]
            })
            
            # Add region columns (one-hot encoding)
            regions = ['region_northwest', 'region_southeast', 'region_southwest']
            for r in regions:
                input_data[r] = [1 if r == f'region_{region}' else 0]
            
            # Ensure all columns are in the same order as training data
            # Note: You might need to adjust this based on your actual feature order
            expected_columns = ['age', 'sex', 'bmi', 'children', 'smoker', 
                               'region_northwest', 'region_southeast', 'region_southwest']
            input_data = input_data[expected_columns]
            
            # Scale the input
            input_scaled = self.scaler.transform(input_data)
            
            # Make prediction
            prediction = self.model.predict(input_scaled)
            
            # Display result
            self.result_var.set(f"Predicted Insurance Cost: ${prediction[0]:.2f}")
            
            # Update visualization
            self.update_visualization(age, sex, bmi, children, smoker, region, prediction[0])
            
        except Exception as e:
            messagebox.showerror("Error", f"An error occurred during prediction: {str(e)}")
    
    def update_visualization(self, age, sex, bmi, children, smoker, region, prediction):
        # Clear the previous plot
        self.ax.clear()
        
        # Create a bar chart showing the impact of different factors
        factors = ['Age', 'BMI', 'Children', 'Smoker', 'Region']
        
        # Calculate base values for comparison (average values)
        base_values = [30, 22, 0, 0, 0]  # Base values for comparison
        
        # Calculate impact scores (this is a simplified visualization)
        # In a real application, you might use SHAP values or other interpretability methods
        age_impact = min(1.0, (age - 18) / 50)  # Normalize age impact
        bmi_impact = min(1.0, (bmi - 18.5) / 15)  # Normalize BMI impact
        children_impact = min(1.0, children / 5)  # Normalize children impact
        smoker_impact = 1.0 if smoker else 0  # Binary impact
        region_impact = 0.2  # Fixed small impact for region (simplified)
        
        impacts = [age_impact, bmi_impact, children_impact, smoker_impact, region_impact]
        
        # Create bar chart
        bars = self.ax.bar(factors, impacts, color=['#ff9999', '#66b3ff', '#99ff99', '#ffcc99', '#c9a0dc'])
        
        # Customize the chart
        self.ax.set_ylabel('Impact Factor', fontweight='bold')
        self.ax.set_title('Factors Affecting Your Insurance Cost', fontweight='bold')
        self.ax.set_ylim(0, 1.2)
        
        # Add value labels on bars
        for bar, impact in zip(bars, impacts):
            height = bar.get_height()
            self.ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{impact:.2f}', ha='center', va='bottom', fontweight='bold')
        
        # Add text box with prediction
        textstr = f'Predicted Cost: ${prediction:.2f}'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        self.ax.text(0.95, 0.95, textstr, transform=self.ax.transAxes, fontsize=12,
                    verticalalignment='top', horizontalalignment='right', bbox=props)
        
        # Adjust layout and draw
        self.fig.tight_layout()
        self.canvas.draw()

# Create and run the application
if __name__ == "__main__":
    root = tk.Tk()
    app = InsurancePredictorApp(root)
    root.mainloop()