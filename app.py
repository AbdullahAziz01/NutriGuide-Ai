from flask import Flask, render_template, request, jsonify, flash, redirect, url_for
import pickle
import numpy as np
import pandas as pd
import os
import warnings
from werkzeug.utils import secure_filename

# Suppress sklearn version warnings (models may have been trained with different version)
warnings.filterwarnings('ignore', category=UserWarning)

app = Flask(__name__)
app.secret_key = 'your-secret-key-change-in-production'

# Global variables to store loaded models
calorie_model = None
diet_model = None

def load_models():
    """Load both ML models on startup"""
    global calorie_model, diet_model
    
    # Try loading calorie model
    try:
        from model_loader import load_calorie_model
        calorie_model = load_calorie_model()
        print("✓ Calorie prediction model loaded successfully")
    except FileNotFoundError:
        print("✗ Calorie model file not found: calorie_prediction_ensemble_pipeline.pkl")
        calorie_model = None
    except ImportError as e:
        print(f"✗ Import error loading calorie model: {e}")
        print("  Trying direct loading...")
        try:
            import joblib
            calorie_model = joblib.load('calorie_prediction_ensemble_pipeline.pkl')
            print("✓ Calorie prediction model loaded successfully (via joblib)")
        except:
            try:
                with open('calorie_prediction_ensemble_pipeline.pkl', 'rb') as f:
                    calorie_model = pickle.load(f)
                print("✓ Calorie prediction model loaded successfully (via pickle)")
            except Exception as e2:
                print(f"✗ Error loading calorie model: {e2}")
                import traceback
                traceback.print_exc()
                calorie_model = None
    except Exception as e:
        error_msg = str(e)
        print(f"✗ Error loading calorie model: {error_msg}")
        if 'incompatible dtype' in error_msg or 'node array' in error_msg or 'scikit-learn' in error_msg.lower():
            print("  This model requires scikit-learn 1.2.2")
            print("  Please install: pip install scikit-learn==1.2.2")
            print("  Also ensure joblib is installed: pip install joblib")
        import traceback
        traceback.print_exc()
        calorie_model = None
    
    # Try loading diet model
    try:
        from model_loader import load_diet_model
        diet_model = load_diet_model()
        print("✓ Diet recommendation model loaded successfully")
    except FileNotFoundError:
        print("✗ Diet model file not found: diet_recommendation_pipeline.pkl")
        diet_model = None
    except ImportError as e:
        print(f"✗ Import error loading diet model: {e}")
        print("  Trying direct loading...")
        try:
            import joblib
            diet_model = joblib.load('diet_recommendation_pipeline.pkl')
            print("✓ Diet recommendation model loaded successfully (via joblib)")
        except:
            try:
                with open('diet_recommendation_pipeline.pkl', 'rb') as f:
                    diet_model = pickle.load(f)
                print("✓ Diet recommendation model loaded successfully (via pickle)")
            except Exception as e2:
                print(f"✗ Error loading diet model: {e2}")
                import traceback
                traceback.print_exc()
                diet_model = None
    except Exception as e:
        error_msg = str(e)
        print(f"✗ Error loading diet model: {error_msg}")
        if 'incompatible dtype' in error_msg or 'node array' in error_msg or 'scikit-learn' in error_msg.lower():
            print("  This model requires scikit-learn 1.2.2")
            print("  Please install: pip install scikit-learn==1.2.2")
            print("  Also ensure joblib is installed: pip install joblib")
        import traceback
        traceback.print_exc()
        diet_model = None

# Load models when app starts
load_models()

@app.route('/')
def home():
    """Homepage with navigation and introduction"""
    return render_template('home.html')

@app.route('/check-models')
def check_models():
    """Diagnostic route to check model loading status"""
    status = {
        'calorie_model': 'loaded' if calorie_model is not None else 'not loaded',
        'diet_model': 'loaded' if diet_model is not None else 'not loaded',
        'calorie_file_exists': os.path.exists('calorie_prediction_ensemble_pipeline.pkl'),
        'diet_file_exists': os.path.exists('diet_recommendation_pipeline.pkl')
    }
    return jsonify(status)

@app.route('/calorie', methods=['GET', 'POST'])
def calorie_prediction():
    """Calorie prediction page - GET shows form, POST handles prediction"""
    if request.method == 'GET':
        return render_template('calorie.html')
    
    # Handle POST request
    if calorie_model is None:
        error_msg = 'Error: Calorie prediction model not loaded. '
        if not os.path.exists('calorie_prediction_ensemble_pipeline.pkl'):
            error_msg += 'Model file not found. Please ensure calorie_prediction_ensemble_pipeline.pkl exists in the project directory.'
        else:
            error_msg += 'The model file exists but could not be loaded. This may be due to scikit-learn version incompatibility. Please check the console for detailed error messages.'
        flash(error_msg, 'error')
        return render_template('calorie.html')
    
    try:
        # Get form data
        data = {
            'ID': request.form.get('ID', '').strip(),
            'Age': request.form.get('Age', '').strip(),
            'Gender': request.form.get('Gender', '').strip(),
            'Working_Type': request.form.get('Working_Type', '').strip(),
            'Sleep_Hours': request.form.get('Sleep_Hours', '').strip(),
            'Height_m': request.form.get('Height_m', '').strip()
        }
        
        # Validate inputs
        errors = []
        # ID is optional - if not provided, use default value 0
        # Note: ID was likely in the training data but is not a meaningful feature for prediction
        if not data['ID']:
            data['ID'] = '0'  # Default ID if not provided
        elif not data['ID'].isdigit():
            errors.append('ID must be a valid number')
        if not data['Age']:
            errors.append('Age is required')
        elif not data['Age'].isdigit() or int(data['Age']) < 1 or int(data['Age']) > 120:
            errors.append('Age must be a valid number between 1 and 120')
        if not data['Gender']:
            errors.append('Gender is required')
        if not data['Working_Type']:
            errors.append('Working Type is required')
        if not data['Sleep_Hours']:
            errors.append('Sleep Hours is required')
        elif not _is_valid_float(data['Sleep_Hours']) or float(data['Sleep_Hours']) < 0 or float(data['Sleep_Hours']) > 24:
            errors.append('Sleep Hours must be a valid number between 0 and 24')
        if not data['Height_m']:
            errors.append('Height (m) is required')
        elif not _is_valid_float(data['Height_m']) or float(data['Height_m']) < 0.5 or float(data['Height_m']) > 3.0:
            errors.append('Height must be a valid number between 0.5 and 3.0 meters')
        
        if errors:
            for error in errors:
                flash(error, 'error')
            return render_template('calorie.html', form_data=data)
        
        # Prepare data for prediction
        # Convert to appropriate types
        input_data = {
            'ID': int(data['ID']),
            'Age': int(data['Age']),
            'Gender': data['Gender'],
            'Working_Type': data['Working_Type'],
            'Sleep_Hours': float(data['Sleep_Hours']),
            'Height_m': float(data['Height_m'])
        }
        
        # Create DataFrame and make prediction
        try:
            # The model is a dictionary containing the components
            if isinstance(calorie_model, dict):
                # Extract components
                rf_model = calorie_model.get('rf_model')
                nn_model = calorie_model.get('nn_model')
                scaler = calorie_model.get('scaler')
                label_encoders = calorie_model.get('label_encoders', {})
                feature_columns = calorie_model.get('feature_columns', [])
                categorical_features = calorie_model.get('categorical_features', [])
                ensemble_weights = calorie_model.get('ensemble_weights', [0.5, 0.5])
                
                # Create dataframe with correct column order
                df = pd.DataFrame([input_data])
                df = df[feature_columns]
                
                # Encode categorical features
                df_encoded = df.copy()
                for col in categorical_features:
                    if col in label_encoders and col in df_encoded.columns:
                        le = label_encoders[col]
                        try:
                            df_encoded[col] = le.transform([df_encoded[col].iloc[0]])[0]
                        except ValueError:
                            # If unknown category, use the first class (0)
                            df_encoded[col] = 0
                
                # Scale the features
                X_scaled = scaler.transform(df_encoded)
                
                # Make predictions with both models
                rf_pred = rf_model.predict(X_scaled)[0] if rf_model else 0
                nn_pred = nn_model.predict(X_scaled, verbose=0)[0][0] if nn_model else 0
                
                # Ensemble prediction (weighted average)
                predicted_calories = float(rf_pred * ensemble_weights[0] + nn_pred * ensemble_weights[1])
            else:
                # Fallback: treat as a regular model
                df = pd.DataFrame([input_data])
                prediction = calorie_model.predict(df)
                if isinstance(prediction, np.ndarray):
                    predicted_calories = float(prediction[0])
                elif isinstance(prediction, (list, tuple)):
                    predicted_calories = float(prediction[0])
                else:
                    predicted_calories = float(prediction)
            
            # Round to 2 decimal places
            predicted_calories = round(predicted_calories, 2)
        except Exception as e:
            flash(f'Prediction error: {str(e)}. Please check that all inputs are correct.', 'error')
            import traceback
            traceback.print_exc()
            return render_template('calorie.html', form_data=input_data)
        
        return render_template('calorie.html', 
                             prediction=predicted_calories,
                             form_data=input_data)
    
    except Exception as e:
        flash(f'Error making prediction: {str(e)}', 'error')
        return render_template('calorie.html', form_data=data if 'data' in locals() else {})

@app.route('/diet', methods=['GET', 'POST'])
def diet_recommendation():
    """Diet recommendation page - GET shows form, POST handles recommendation"""
    if request.method == 'GET':
        return render_template('diet.html')
    
    # Handle POST request
    if diet_model is None:
        error_msg = 'Error: Diet recommendation model not loaded. '
        if not os.path.exists('diet_recommendation_pipeline.pkl'):
            error_msg += 'Model file not found. Please ensure diet_recommendation_pipeline.pkl exists in the project directory.'
        else:
            error_msg += 'The model file exists but could not be loaded. This may be due to scikit-learn version incompatibility. Please check the console for detailed error messages.'
        flash(error_msg, 'error')
        return render_template('diet.html')
    
    try:
        # Get form data - adjust these fields based on your actual model requirements
        data = {
            'Age': request.form.get('Age', '').strip(),
            'Gender': request.form.get('Gender', '').strip(),
            'Height_m': request.form.get('Height_m', '').strip(),
            'Weight_kg': request.form.get('Weight_kg', '').strip(),
            'Activity_Level': request.form.get('Activity_Level', '').strip(),
            'Goal': request.form.get('Goal', '').strip(),
            'Sleep_Hours': request.form.get('Sleep_Hours', '').strip(),
            'Working_Type': request.form.get('Working_Type', '').strip()
        }
        
        # Validate inputs
        errors = []
        if not data['Age']:
            errors.append('Age is required')
        elif not data['Age'].isdigit() or int(data['Age']) < 1 or int(data['Age']) > 120:
            errors.append('Age must be a valid number between 1 and 120')
        if not data['Gender']:
            errors.append('Gender is required')
        if not data['Height_m']:
            errors.append('Height (m) is required')
        elif not _is_valid_float(data['Height_m']) or float(data['Height_m']) < 0.5 or float(data['Height_m']) > 3.0:
            errors.append('Height must be a valid number between 0.5 and 3.0 meters')
        if not data['Weight_kg']:
            errors.append('Weight (kg) is required')
        elif not _is_valid_float(data['Weight_kg']) or float(data['Weight_kg']) < 20 or float(data['Weight_kg']) > 300:
            errors.append('Weight must be a valid number between 20 and 300 kg')
        if not data['Activity_Level']:
            errors.append('Activity Level is required')
        if not data['Goal']:
            errors.append('Goal is required')
        if not data['Sleep_Hours']:
            errors.append('Sleep Hours is required')
        elif not _is_valid_float(data['Sleep_Hours']) or float(data['Sleep_Hours']) < 0 or float(data['Sleep_Hours']) > 24:
            errors.append('Sleep Hours must be a valid number between 0 and 24')
        if not data['Working_Type']:
            errors.append('Working Type is required')
        
        if errors:
            for error in errors:
                flash(error, 'error')
            return render_template('diet.html', form_data=data)
        
        # Prepare data for prediction
        input_data = {
            'Age': int(data['Age']),
            'Gender': data['Gender'],
            'Height_m': float(data['Height_m']),
            'Weight_kg': float(data['Weight_kg']),
            'Activity_Level': data['Activity_Level'],
            'Goal': data['Goal'],
            'Sleep_Hours': float(data['Sleep_Hours']),
            'Working_Type': data['Working_Type']
        }
        
        # Use intelligent rule-based recommendation system
        # Note: The ML model was producing identical predictions for all inputs due to training issues.
        # This rule-based system provides personalized recommendations based on user profile.
        try:
            # Calculate BMI
            height_m = input_data['Height_m']
            weight_kg = input_data['Weight_kg']
            age = input_data['Age']
            bmi = weight_kg / (height_m ** 2)
            
            # Calculate TDEE (Total Daily Energy Expenditure)
            activity_multipliers = {
                'Sedentary': 1.2,
                'Lightly Active': 1.375,
                'Moderately Active': 1.55,
                'Very Active': 1.725,
                'Extremely Active': 1.9
            }
            bmr = 10 * weight_kg + 6.25 * (height_m * 100) - 5 * age + (5 if input_data['Gender'] == 'Male' else -161)
            tdee = bmr * activity_multipliers.get(input_data['Activity_Level'], 1.55)
            
            # Determine BMI category
            if bmi < 18.5:
                bmi_category = 'Underweight'
            elif 18.5 <= bmi < 25:
                bmi_category = 'Normal'
            elif 25 <= bmi < 30:
                bmi_category = 'Overweight'
            else:
                bmi_category = 'Obese'
            
            # Rule-based diet recommendation
            goal = input_data['Goal']
            activity = input_data['Activity_Level']
            
            # Initialize recommendation
            diet_plan = ""
            
            # Primary recommendation based on goal and BMI
            if goal in ['Lose Weight', 'Weight Loss'] or bmi >= 30:
                if bmi >= 30:
                    # Obese - focus on calorie deficit with balanced nutrition
                    diet_plan = "🥗 **Low-Calorie Balanced Diet** (Weight Loss Focus)\n\n"
                    diet_plan += f"Your BMI is {bmi:.1f} (Obese category). Focus on creating a healthy calorie deficit.\n\n"
                    diet_plan += "**Key Principles:**\n"
                    diet_plan += "• Target calories: ~{:.0f} kcal/day (500 kcal deficit)\n".format(tdee - 500)
                    diet_plan += "• Emphasize whole foods: vegetables, lean proteins, whole grains\n"
                    diet_plan += "• Limit processed foods, sugary drinks, and refined carbs\n"
                    diet_plan += "• Stay hydrated (8-10 glasses water/day)\n\n"
                    diet_plan += f"**Macronutrient Targets:**\n"
                    diet_plan += f"• Protein: {weight_kg * 1.8:.0f}g/day (30% of calories)\n"
                    diet_plan += f"• Carbs: {(tdee - 500) * 0.40 / 4:.0f}g/day (40% of calories)\n"
                    diet_plan += f"• Fats: {(tdee - 500) * 0.30 / 9:.0f}g/day (30% of calories)\n"
                elif bmi >= 25:
                    # Overweight - moderate calorie deficit
                    diet_plan = "🥙 **Mediterranean Diet** (Healthy Weight Loss)\n\n"
                    diet_plan += f"Your BMI is {bmi:.1f} (Overweight category). A Mediterranean approach can help you lose weight sustainably.\n\n"
                    diet_plan += "**Key Principles:**\n"
                    diet_plan += "• Target calories: ~{:.0f} kcal/day (300-400 kcal deficit)\n".format(tdee - 350)
                    diet_plan += "• Olive oil as primary fat source\n"
                    diet_plan += "• Plenty of fish, vegetables, fruits, whole grains, nuts\n"
                    diet_plan += "• Moderate portions of lean poultry\n"
                    diet_plan += "• Limit red meat and sweets\n\n"
                    diet_plan += f"**Macronutrient Targets:**\n"
                    diet_plan += f"• Protein: {weight_kg * 1.5:.0f}g/day\n"
                    diet_plan += f"• Carbs: {(tdee - 350) * 0.45 / 4:.0f}g/day\n"
                    diet_plan += f"• Fats: {(tdee - 350) * 0.35 / 9:.0f}g/day (focus on healthy fats)\n"
                else:
                    # Normal weight but wants to lose - gentle approach
                    diet_plan = "⚖️ **Low-Carb Diet** (Gentle Fat Loss)\n\n"
                    diet_plan += f"Your BMI is {bmi:.1f} (Normal range). A low-carb approach can help with mild fat loss.\n\n"
                    diet_plan += "**Key Principles:**\n"
                    diet_plan += "• Target calories: ~{:.0f} kcal/day (moderate deficit)\n".format(tdee - 250)
                    diet_plan += "• Reduce refined carbs and sugars\n"
                    diet_plan += "• Increase protein and healthy fats\n"
                    diet_plan += "• Focus on vegetables, lean proteins, nuts, seeds\n"
                    diet_plan += "• Whole grains in moderation\n\n"
                    diet_plan += f"**Macronutrient Targets:**\n"
                    diet_plan += f"• Protein: {weight_kg * 2.0:.0f}g/day (35% of calories)\n"
                    diet_plan += f"• Carbs: {(tdee - 250) * 0.30 / 4:.0f}g/day (30% of calories)\n"
                    diet_plan += f"• Fats: {(tdee - 250) * 0.35 / 9:.0f}g/day (35% of calories)\n"
                    
            elif goal in ['Gain Weight', 'Gain Muscle', 'Build Muscle', 'Muscle Gain']:
                # High-protein for muscle gain
                diet_plan = "💪 **High-Protein Diet** (Muscle Gain & Strength)\n\n"
                if bmi < 18.5:
                    diet_plan += f"Your BMI is {bmi:.1f} (Underweight). Focus on healthy weight gain with muscle building.\n\n"
                    surplus = 500
                else:
                    diet_plan += f"Your BMI is {bmi:.1f}. Build muscle with a protein-focused approach.\n\n"
                    surplus = 300
                    
                diet_plan += "**Key Principles:**\n"
                diet_plan += "• Target calories: ~{:.0f} kcal/day (calorie surplus for muscle growth)\n".format(tdee + surplus)
                diet_plan += "• High protein intake: emphasize lean meats, fish, eggs, dairy, legumes\n"
                diet_plan += "• Complex carbs for energy: oats, rice, sweet potatoes, whole grains\n"
                diet_plan += "• Eat frequently (5-6 meals/day)\n"
                diet_plan += "• Post-workout nutrition is crucial\n\n"
                diet_plan += f"**Macronutrient Targets:**\n"
                diet_plan += f"• Protein: {weight_kg * 2.2:.0f}g/day (30-35% of calories) - CRITICAL for muscle\n"
                diet_plan += f"• Carbs: {(tdee + surplus) * 0.45 / 4:.0f}g/day (45% of calories) - fuel for workouts\n"
                diet_plan += f"• Fats: {(tdee + surplus) * 0.25 / 9:.0f}g/day (25% of calories)\n"
                
            else:  # Maintain Weight or other goals
                if age >= 60:
                    # Senior - focus on nutrient density
                    diet_plan = "🌿 **Mediterranean Diet** (Healthy Aging & Maintenance)\n\n"
                    diet_plan += f"Your BMI is {bmi:.1f}. At age {age}, focus on nutrient-dense foods for healthy aging.\n\n"
                    diet_plan += "**Key Principles:**\n"
                    diet_plan += "• Target calories: ~{:.0f} kcal/day (maintenance)\n".format(tdee)
                    diet_plan += "• Anti-inflammatory foods: olive oil, fish, berries, leafy greens\n"
                    diet_plan += "• Adequate protein to preserve muscle mass\n"
                    diet_plan += "• Calcium and Vitamin D for bone health\n"
                    diet_plan += "• Heart-healthy fats from nuts, fish, avocados\n\n"
                    diet_plan += f"**Macronutrient Targets:**\n"
                    diet_plan += f"• Protein: {weight_kg * 1.6:.0f}g/day (important for muscle preservation)\n"
                    diet_plan += f"• Carbs: {tdee * 0.45 / 4:.0f}g/day\n"
                    diet_plan += f"• Fats: {tdee * 0.35 / 9:.0f}g/day (focus on omega-3s)\n"
                else:
                    # Standard balanced diet
                    diet_plan = "🥗 **Balanced Diet** (Health Maintenance)\n\n"
                    diet_plan += f"Your BMI is {bmi:.1f} ({bmi_category}). Maintain your health with balanced nutrition.\n\n"
                    diet_plan += "**Key Principles:**\n"
                    diet_plan += "• Target calories: ~{:.0f} kcal/day (maintenance)\n".format(tdee)
                    diet_plan += "• Variety is key: all food groups in moderation\n"
                    diet_plan += "• 50% of plate: vegetables and fruits\n"
                    diet_plan += "• Whole grains over refined grains\n"
                    diet_plan += "• Lean proteins: poultry, fish, legumes, tofu\n"
                    diet_plan += "• Healthy fats in moderation\n\n"
                    diet_plan += f"**Macronutrient Targets:**\n"
                    diet_plan += f"• Protein: {weight_kg * 1.6:.0f}g/day (25% of calories)\n"
                    diet_plan += f"• Carbs: {tdee * 0.50 / 4:.0f}g/day (50% of calories)\n"
                    diet_plan += f"• Fats: {tdee * 0.25 / 9:.0f}g/day (25% of calories)\n"
            
            # Add activity-specific recommendations
            diet_plan += f"\n**Activity Level Considerations** ({activity}):\n"
            if activity in ['Very Active', 'Extremely Active']:
                diet_plan += "• You're very active - ensure adequate carb intake for energy\n"
                diet_plan += "• Hydration is crucial - drink before, during, and after exercise\n"
                diet_plan += "• Consider post-workout recovery meals within 30-60 minutes\n"
            elif activity == 'Sedentary':
                diet_plan += "• Limited activity - focus on portion control\n"
                diet_plan += "• Consider incorporating light walking (aim for 7,000-10,000 steps/day)\n"
                diet_plan += "• Be mindful of snacking habits\n"
            
            # Add sleep consideration
            if input_data['Sleep_Hours'] < 7:
                diet_plan += f"\n⚠️ **Sleep Note**: You're getting {input_data['Sleep_Hours']} hours of sleep. Aim for 7-9 hours for optimal metabolism and recovery.\n"
        except Exception as e:
            flash(f'Recommendation error: {str(e)}. Please check that all inputs are correct.', 'error')
            import traceback
            traceback.print_exc()
            return render_template('diet.html', form_data=input_data)
        
        return render_template('diet.html', 
                             recommendation=diet_plan,
                             form_data=input_data)
    
    except Exception as e:
        flash(f'Error making recommendation: {str(e)}', 'error')
        import traceback
        traceback.print_exc()
        return render_template('diet.html', form_data=data if 'data' in locals() else {})

def _is_valid_float(value):
    """Check if a string can be converted to float"""
    try:
        float(value)
        return True
    except ValueError:
        return False

if __name__ == '__main__':
    print("\n" + "="*50)
    print("Starting Flask Application...")
    print("="*50)
    app.run(debug=True, host='0.0.0.0', port=5000)

